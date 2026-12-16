//! Native ONNX inference for the small image models shipped with the brain.
//!
//! The Rust `ort` binding loads the pinned ONNX Runtime shared library from the
//! application runtime directory. No interpreter or subprocess is used for
//! model inference.

use anyhow::{Context, Result, anyhow, bail};
use base64::{Engine as _, engine::general_purpose::STANDARD as BASE64};
use half::f16;
use image::{DynamicImage, GrayImage, ImageFormat, RgbImage, imageops::FilterType};
use ort::{
    environment::Environment,
    session::{Session, builder::GraphOptimizationLevel},
    value::{DynValue, Tensor, TensorElementType, ValueType},
};
use serde_json::{Value, json};
use std::{
    collections::{HashMap, VecDeque},
    io::Cursor,
    path::{Path, PathBuf},
    sync::{Arc, Mutex, OnceLock},
};

static ENVIRONMENT: OnceLock<std::result::Result<Environment, String>> = OnceLock::new();
static SESSION_CACHE: OnceLock<Mutex<HashMap<PathBuf, Arc<Mutex<Session>>>>> = OnceLock::new();

#[derive(Debug, Clone, Default)]
pub struct OnnxTaskOptions {
    pub point: Option<(f32, f32)>,
    pub cellprob_threshold: Option<f32>,
    pub flow_threshold: Option<f32>,
    pub min_size: Option<usize>,
    pub include_flows: bool,
    pub include_patches: bool,
    pub image_size: Option<u32>,
}

#[derive(Clone, Copy)]
enum ImageLayout {
    Nchw,
    Nhwc,
    Chw,
    Hwc,
}

struct TensorMeta {
    name: String,
    element_type: TensorElementType,
    shape: Vec<i64>,
}

fn environment(library: &Path) -> Result<&'static Environment> {
    let initialized = ENVIRONMENT.get_or_init(|| {
        ort::init_from(library)
            .map_err(|error| {
                format!(
                    "Could not load ONNX Runtime at {}: {error}",
                    library.display()
                )
            })?
            .with_telemetry(false)
            .build()
            .map_err(|error| format!("Could not initialize ONNX Runtime: {error}"))
    });
    initialized
        .as_ref()
        .map_err(|message| anyhow!(message.clone()))
}

fn get_or_load_session(
    model_path: &Path,
    runtime_library: &Path,
    threads: usize,
) -> Result<Arc<Mutex<Session>>> {
    let cache = SESSION_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let key = std::fs::canonicalize(model_path).unwrap_or_else(|_| model_path.to_path_buf());
    if let Some(existing) = cache.lock().unwrap().get(&key).cloned() {
        return Ok(existing);
    }

    let env = environment(runtime_library)?;
    let builder = Session::builder(env).map_err(|error| anyhow!(error.to_string()))?;
    let builder = builder
        .with_optimization_level(GraphOptimizationLevel::Level3)
        .map_err(|error| anyhow!(error.to_string()))?;
    let builder = builder
        .with_intra_threads(threads.max(1))
        .map_err(|error| anyhow!(error.to_string()))?;
    let mut builder = builder
        .with_inter_threads(1)
        .map_err(|error| anyhow!(error.to_string()))?;
    let session = builder.commit_from_file(model_path).map_err(|error| {
        anyhow!(
            "Could not load ONNX model {}: {error}",
            model_path.display()
        )
    })?;
    let arc = Arc::new(Mutex::new(session));
    let mut guard = cache.lock().unwrap();
    let entry = guard.entry(key).or_insert_with(|| Arc::clone(&arc));
    Ok(Arc::clone(entry))
}

fn tensor_meta(name: &str, dtype: &ValueType) -> Result<TensorMeta> {
    match dtype {
        ValueType::Tensor { ty, shape, .. } => Ok(TensorMeta {
            name: name.to_string(),
            element_type: *ty,
            shape: shape.iter().copied().collect(),
        }),
        _ => bail!("ONNX input '{name}' is not a tensor"),
    }
}

fn positive_dim(dim: i64, fallback: usize) -> usize {
    usize::try_from(dim)
        .ok()
        .filter(|value| *value > 0)
        .unwrap_or(fallback)
}

fn image_layout(
    meta: &TensorMeta,
    fallback_size: usize,
) -> Result<(ImageLayout, usize, usize, Vec<usize>)> {
    let dims = &meta.shape;
    let (layout, height, width, mut tensor_shape) = match dims.len() {
        4 => {
            let channel_first = dims[1] == 3 || (dims[1] <= 0 && dims[3] != 3);
            if channel_first {
                (
                    ImageLayout::Nchw,
                    positive_dim(dims[2], fallback_size),
                    positive_dim(dims[3], fallback_size),
                    vec![
                        positive_dim(dims[0], 1),
                        3,
                        positive_dim(dims[2], fallback_size),
                        positive_dim(dims[3], fallback_size),
                    ],
                )
            } else if dims[3] == 3 {
                (
                    ImageLayout::Nhwc,
                    positive_dim(dims[1], fallback_size),
                    positive_dim(dims[2], fallback_size),
                    vec![
                        positive_dim(dims[0], 1),
                        positive_dim(dims[1], fallback_size),
                        positive_dim(dims[2], fallback_size),
                        3,
                    ],
                )
            } else {
                bail!(
                    "Cannot infer image layout for ONNX input '{}' with shape {:?}",
                    meta.name,
                    dims
                )
            }
        }
        3 if dims[0] == 3 => (
            ImageLayout::Chw,
            positive_dim(dims[1], fallback_size),
            positive_dim(dims[2], fallback_size),
            vec![
                3,
                positive_dim(dims[1], fallback_size),
                positive_dim(dims[2], fallback_size),
            ],
        ),
        3 if dims[2] == 3 => (
            ImageLayout::Hwc,
            positive_dim(dims[0], fallback_size),
            positive_dim(dims[1], fallback_size),
            vec![
                positive_dim(dims[0], fallback_size),
                positive_dim(dims[1], fallback_size),
                3,
            ],
        ),
        _ => bail!(
            "Expected a 3D or 4D image input; got '{}' with shape {:?}",
            meta.name,
            dims
        ),
    };
    if matches!(layout, ImageLayout::Nchw | ImageLayout::Nhwc) {
        tensor_shape[0] = 1;
    }
    Ok((layout, height, width, tensor_shape))
}

fn percentile_bounds(resized: &RgbImage) -> (f32, f32) {
    let mut vals: Vec<u8> = resized.pixels().flat_map(|p| p.0).collect();
    if vals.is_empty() {
        return (0.0, 255.0);
    }
    vals.sort_unstable();
    let n = vals.len();
    let low = vals[(n / 100).min(n - 1)] as f32;
    let high = vals[((n * 99) / 100).min(n - 1)] as f32;
    if (high - low) > 1.0 {
        (low, high)
    } else {
        (0.0, 255.0)
    }
}

fn make_image_tensor(
    image: &RgbImage,
    meta: &TensorMeta,
    features_task: bool,
    requested_size: Option<u32>,
    cellpose_norm: bool,
) -> Result<(DynValue, usize, usize)> {
    let fallback = if features_task {
        let s = requested_size.unwrap_or(518).clamp(112, 1036) as usize;
        // DINOv2 ViT-14 requires H and W divisible by patch size 14.
        ((s / 14).max(8)) * 14
    } else {
        requested_size.unwrap_or(1024).clamp(64, 2048) as usize
    };
    let (layout, height, width, shape) = image_layout(meta, fallback)?;
    let resized = image::imageops::resize(image, width as u32, height as u32, FilterType::Triangle);
    let (p_low, p_high) = if cellpose_norm {
        percentile_bounds(&resized)
    } else {
        (0.0, 255.0)
    };
    let p_span = (p_high - p_low).max(1e-5);
    let is_channel_first = matches!(layout, ImageLayout::Nchw | ImageLayout::Chw);
    let mut values = Vec::with_capacity((width * height * 3).max(1));
    let mut push_pixel = |x: u32, y: u32, channel: usize| {
        let raw = resized.get_pixel(x, y).0[channel] as f32;
        if meta.element_type == TensorElementType::Uint8 {
            values.push(raw);
        } else if features_task {
            const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
            const STD: [f32; 3] = [0.229, 0.224, 0.225];
            values.push((raw / 255.0 - MEAN[channel]) / STD[channel]);
        } else if cellpose_norm {
            values.push(((raw - p_low) / p_span).clamp(0.0, 1.0));
        } else {
            const MEAN: [f32; 3] = [123.675, 116.28, 103.53];
            const STD: [f32; 3] = [58.395, 57.12, 57.375];
            values.push((raw - MEAN[channel]) / STD[channel]);
        }
    };

    if is_channel_first {
        for channel in 0..3 {
            for y in 0..height as u32 {
                for x in 0..width as u32 {
                    push_pixel(x, y, channel);
                }
            }
        }
    } else {
        for y in 0..height as u32 {
            for x in 0..width as u32 {
                for channel in 0..3 {
                    push_pixel(x, y, channel);
                }
            }
        }
    }

    let tensor = tensor_from_f32(meta.element_type, shape, values)?;
    Ok((tensor, height, width))
}

fn shape_with_defaults(meta: &TensorMeta, fallback: &[usize]) -> Vec<usize> {
    meta.shape
        .iter()
        .enumerate()
        .map(|(index, dim)| positive_dim(*dim, fallback.get(index).copied().unwrap_or(1)))
        .collect()
}

fn tensor_from_f32(
    element_type: TensorElementType,
    shape: Vec<usize>,
    values: Vec<f32>,
) -> Result<DynValue> {
    let required = shape.iter().product::<usize>();
    let mut values = values;
    values.resize(required, 0.0);
    values.truncate(required);
    let tensor = match element_type {
        TensorElementType::Float32 => Tensor::from_array((shape, values))?.into_dyn(),
        TensorElementType::Float16 => Tensor::from_array((
            shape,
            values.into_iter().map(f16::from_f32).collect::<Vec<_>>(),
        ))?
        .into_dyn(),
        TensorElementType::Uint8 => Tensor::from_array((
            shape,
            values
                .into_iter()
                .map(|v| v.clamp(0.0, 255.0) as u8)
                .collect::<Vec<_>>(),
        ))?
        .into_dyn(),
        TensorElementType::Int64 => Tensor::from_array((
            shape,
            values.into_iter().map(|v| v as i64).collect::<Vec<_>>(),
        ))?
        .into_dyn(),
        TensorElementType::Int32 => Tensor::from_array((
            shape,
            values.into_iter().map(|v| v as i32).collect::<Vec<_>>(),
        ))?
        .into_dyn(),
        TensorElementType::Bool => Tensor::from_array((
            shape,
            values.into_iter().map(|v| v != 0.0).collect::<Vec<_>>(),
        ))?
        .into_dyn(),
        other => bail!("Unsupported ONNX input element type {other:?}"),
    };
    Ok(tensor)
}

fn make_prompt_tensor(
    meta: &TensorMeta,
    original_width: u32,
    original_height: u32,
    point: Option<(f32, f32)>,
) -> Result<DynValue> {
    let name = meta.name.to_ascii_lowercase();
    let (fallback_shape, values) =
        if name.contains("point") && (name.contains("coord") || name.contains("input")) {
            let (x, y) = point.unwrap_or((0.5, 0.5));
            (
                vec![1, 1, 2],
                vec![x * original_width as f32, y * original_height as f32],
            )
        } else if name.contains("point") && name.contains("label") {
            (vec![1, 1], vec![1.0])
        } else if name.contains("box") {
            (
                vec![1, 4],
                vec![0.0, 0.0, original_width as f32, original_height as f32],
            )
        } else if name.contains("mask") && !name.contains("has") {
            (vec![1, 1, 256, 256], Vec::new())
        } else if name.contains("has_mask") {
            (vec![1], vec![0.0])
        } else if name.contains("orig_im_size") || name.contains("original_size") {
            (vec![2], vec![original_height as f32, original_width as f32])
        } else {
            bail!(
                "ONNX input '{}' needs an unsupported preprocessing adapter",
                meta.name
            )
        };
    tensor_from_f32(
        meta.element_type,
        shape_with_defaults(meta, &fallback_shape),
        values,
    )
}

fn output_tensor_f32(value: &DynValue) -> Result<(Vec<usize>, Vec<f32>)> {
    let (shape, data) = match value.dtype() {
        ValueType::Tensor {
            ty: TensorElementType::Float32,
            ..
        } => {
            let (shape, data) = value.try_extract_tensor::<f32>()?;
            (shape.iter().map(|d| *d as usize).collect(), data.to_vec())
        }
        ValueType::Tensor {
            ty: TensorElementType::Float16,
            ..
        } => {
            let (shape, data) = value.try_extract_tensor::<f16>()?;
            (
                shape.iter().map(|d| *d as usize).collect(),
                data.iter().map(|v| v.to_f32()).collect(),
            )
        }
        ValueType::Tensor {
            ty: TensorElementType::Uint8,
            ..
        } => {
            let (shape, data) = value.try_extract_tensor::<u8>()?;
            (
                shape.iter().map(|d| *d as usize).collect(),
                data.iter().map(|v| *v as f32).collect(),
            )
        }
        ValueType::Tensor {
            ty: TensorElementType::Int64,
            ..
        } => {
            let (shape, data) = value.try_extract_tensor::<i64>()?;
            (
                shape.iter().map(|d| *d as usize).collect(),
                data.iter().map(|v| *v as f32).collect(),
            )
        }
        ValueType::Tensor {
            ty: TensorElementType::Int32,
            ..
        } => {
            let (shape, data) = value.try_extract_tensor::<i32>()?;
            (
                shape.iter().map(|d| *d as usize).collect(),
                data.iter().map(|v| *v as f32).collect(),
            )
        }
        ValueType::Tensor {
            ty: TensorElementType::Bool,
            ..
        } => {
            let (shape, data) = value.try_extract_tensor::<bool>()?;
            (
                shape.iter().map(|d| *d as usize).collect(),
                data.iter().map(|v| if *v { 1.0 } else { 0.0 }).collect(),
            )
        }
        other => bail!("Unsupported ONNX output type {other:?}"),
    };
    Ok((shape, data))
}

fn l2_normalize_vec(mut vec: Vec<f32>) -> Vec<f32> {
    let norm = vec.iter().map(|v| v * v).sum::<f32>().sqrt();
    if norm.is_finite() && norm > 0.0 {
        for value in &mut vec {
            *value /= norm;
        }
    }
    vec
}

fn round_json_vec(vec: &[f32]) -> Vec<Value> {
    vec.iter()
        .map(|value| {
            let rounded = (value * 10_000_000.0).round() / 10_000_000.0;
            if rounded.is_finite() {
                json!(rounded)
            } else {
                Value::Null
            }
        })
        .collect()
}

fn run_features(
    outputs: &ort::session::SessionOutputs<'_>,
    model_id: &str,
    input_height: usize,
    input_width: usize,
    include_patches: bool,
) -> Result<Value> {
    let index = outputs
        .keys()
        .position(|name| {
            let lowered = name.to_ascii_lowercase();
            lowered.contains("feature") || lowered.contains("embedding")
        })
        .unwrap_or(0);
    let output_name = outputs
        .keys()
        .nth(index)
        .context("DINOv2 returned no output tensors")?;
    let value = outputs
        .get(output_name)
        .context("DINOv2 returned no output tensors")?;
    let (shape, data) = output_tensor_f32(value)?;
    let output_shape = shape.clone();

    let (cls_raw, patch_tokens, grid_h, grid_w) = match shape.as_slice() {
        [_batch, channels, height, width] => {
            let count = channels.saturating_mul(*height).saturating_mul(*width);
            let cls = data
                .get(..count.min(data.len()))
                .unwrap_or(&[])
                .chunks((*height).saturating_mul(*width).max(1))
                .map(|plane| {
                    plane.iter().copied().filter(|v| v.is_finite()).sum::<f32>()
                        / plane.len().max(1) as f32
                })
                .take(*channels)
                .collect::<Vec<_>>();
            (cls, Vec::new(), *height, *width)
        }
        [_batch, tokens, width] => {
            let cls = data.get(..(*width).min(data.len())).unwrap_or(&[]).to_vec();
            let num_patches = tokens.saturating_sub(1);
            let expected_gh = (input_height / 14).max(1);
            let expected_gw = (input_width / 14).max(1);
            let (gh, gw) = if expected_gh * expected_gw == num_patches {
                (expected_gh, expected_gw)
            } else {
                let side = (num_patches as f64).sqrt().round() as usize;
                if side * side == num_patches {
                    (side, side)
                } else {
                    (1, num_patches)
                }
            };
            let mut patches = Vec::with_capacity(num_patches);
            for t in 1..*tokens {
                let start = t * (*width);
                let end = (start + *width).min(data.len());
                if end > start {
                    patches.push(data[start..end].to_vec());
                }
            }
            (cls, patches, gh, gw)
        }
        [_batch, width] => (
            data.get(..(*width).min(data.len())).unwrap_or(&[]).to_vec(),
            Vec::new(),
            0,
            0,
        ),
        [_] => (data, Vec::new(), 0, 0),
        _ => bail!("DINOv2 returned an unsupported feature tensor shape {shape:?}"),
    };

    let features = l2_normalize_vec(cls_raw);
    let patch_saliency: Vec<Value> = patch_tokens
        .iter()
        .map(|tok| {
            let l2 = tok.iter().map(|v| v * v).sum::<f32>().sqrt();
            let rounded = (l2 * 10_000.0).round() / 10_000.0;
            json!(if rounded.is_finite() { rounded } else { 0.0 })
        })
        .collect();

    let mut out = json!({
        "model": model_id,
        "backend": "CPUExecutionProvider",
        "output_shape": output_shape,
        "input_size": [input_width, input_height],
        "dimensions": features.len(),
        "features": round_json_vec(&features),
        "patch_grid": [grid_h, grid_w],
        "patch_count": patch_tokens.len(),
        "patch_saliency": patch_saliency,
    });
    if include_patches {
        let norm_patches: Vec<Vec<Value>> = patch_tokens
            .into_iter()
            .map(|tok| round_json_vec(&l2_normalize_vec(tok)))
            .collect();
        out["patches"] = json!(norm_patches);
    }
    Ok(out)
}

fn sigmoid(x: f32) -> f32 {
    if x >= 0.0 {
        let z = (-x).exp();
        1.0 / (1.0 + z)
    } else {
        let z = x.exp();
        z / (1.0 + z)
    }
}

fn encode_gray_png(gray: &[u8], src_w: u32, src_h: u32, dst_w: u32, dst_h: u32) -> Result<String> {
    let source = GrayImage::from_raw(src_w, src_h, gray.to_vec())
        .context("Mask tensor size did not match its shape")?;
    let resized = image::imageops::resize(&source, dst_w, dst_h, FilterType::Nearest);
    let mut png = Cursor::new(Vec::new());
    DynamicImage::ImageLuma8(resized).write_to(&mut png, ImageFormat::Png)?;
    Ok(BASE64.encode(png.into_inner()))
}

fn encode_instance_rgb_png(
    labels: &[u32],
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
) -> Result<String> {
    let mut rgb = vec![0u8; (src_w as usize) * (src_h as usize) * 3];
    for (idx, &id) in labels.iter().enumerate() {
        if id == 0 {
            continue;
        }
        // Deterministic vivid palette per instance id
        let r = ((id.wrapping_mul(73).wrapping_add(41)) % 205 + 50) as u8;
        let g = ((id.wrapping_mul(151).wrapping_add(89)) % 205 + 50) as u8;
        let b = ((id.wrapping_mul(211).wrapping_add(137)) % 205 + 50) as u8;
        let off = idx * 3;
        rgb[off] = r;
        rgb[off + 1] = g;
        rgb[off + 2] = b;
    }
    let img = RgbImage::from_raw(src_w, src_h, rgb)
        .context("Instance label map size did not match its shape")?;
    let resized = image::imageops::resize(&img, dst_w, dst_h, FilterType::Nearest);
    let mut png = Cursor::new(Vec::new());
    DynamicImage::ImageRgb8(resized).write_to(&mut png, ImageFormat::Png)?;
    Ok(BASE64.encode(png.into_inner()))
}

#[derive(Clone, Debug)]
struct InstanceSummary {
    id: u32,
    area: usize,
    bbox: [u32; 4],
    centroid: [f32; 2],
}

/// Runs Cellpose gradient-flow tracking over `[dY, dX]` for foreground pixels (`cellprob >= thresh`),
/// clustering converged endpoints into separate object instances.
fn cellpose_flows_to_instances(
    dy: &[f32],
    dx: &[f32],
    probs: &[f32],
    w: usize,
    h: usize,
    prob_threshold: f32,
    flow_threshold: Option<f32>,
    min_size: usize,
) -> (Vec<u32>, Vec<InstanceSummary>) {
    let n = w * h;
    let mut fg_indices = Vec::new();
    for i in 0..n {
        if probs[i].is_finite() && probs[i] >= prob_threshold {
            fg_indices.push(i);
        }
    }
    if fg_indices.is_empty() {
        return (vec![0; n], Vec::new());
    }

    // Normalize flows per pixel and integrate Euler steps
    let mut unit_dy = vec![0.0f32; n];
    let mut unit_dx = vec![0.0f32; n];
    for i in 0..n {
        let fy = if dy[i].is_finite() { dy[i] } else { 0.0 };
        let fx = if dx[i].is_finite() { dx[i] } else { 0.0 };
        let mag = (fy * fy + fx * fx).sqrt();
        if mag > 1e-6 {
            let step = mag.min(1.0) / mag;
            unit_dy[i] = fy * step;
            unit_dx[i] = fx * step;
        }
    }

    let n_iter = 160;
    let mut end_coords = Vec::with_capacity(fg_indices.len());
    let mut hist = vec![0u32; n];
    let max_y = (h - 1) as f32;
    let max_x = (w - 1) as f32;

    for &idx in &fg_indices {
        let mut py = (idx / w) as f32;
        let mut px = (idx % w) as f32;
        for _ in 0..n_iter {
            let iy = (py.round() as isize).clamp(0, (h - 1) as isize) as usize;
            let ix = (px.round() as isize).clamp(0, (w - 1) as isize) as usize;
            let k = iy * w + ix;
            py = (py + unit_dy[k]).clamp(0.0, max_y);
            px = (px + unit_dx[k]).clamp(0.0, max_x);
        }
        let fy = (py.round() as usize).min(h - 1);
        let fx = (px.round() as usize).min(w - 1);
        let dest = fy * w + fx;
        hist[dest] = hist[dest].saturating_add(1);
        end_coords.push((idx, dest));
    }

    // Group dense sink bins (hist >= 2) into connected sink components via 8-connected BFS
    let mut bin_label = vec![0u32; n];
    let mut next_label = 1u32;
    let mut queue = VecDeque::new();
    for pos in 0..n {
        if hist[pos] >= 2 && bin_label[pos] == 0 {
            bin_label[pos] = next_label;
            queue.push_back(pos);
            while let Some(cur) = queue.pop_front() {
                let cy = cur / w;
                let cx = cur % w;
                for dy_off in -2isize..=2 {
                    for dx_off in -2isize..=2 {
                        let ny = cy as isize + dy_off;
                        let nx = cx as isize + dx_off;
                        if ny >= 0 && ny < h as isize && nx >= 0 && nx < w as isize {
                            let npos = (ny as usize) * w + (nx as usize);
                            if hist[npos] >= 1 && bin_label[npos] == 0 {
                                bin_label[npos] = next_label;
                                queue.push_back(npos);
                            }
                        }
                    }
                }
            }
            next_label += 1;
        }
    }

    let mut raw_labels = vec![0u32; n];
    let mut counts: HashMap<u32, usize> = HashMap::new();
    let mut sink_accum: HashMap<u32, (f64, f64)> = HashMap::new();
    for &(src, dest) in &end_coords {
        let lbl = bin_label[dest];
        if lbl > 0 {
            raw_labels[src] = lbl;
            *counts.entry(lbl).or_insert(0) += 1;
            let entry = sink_accum.entry(lbl).or_insert((0.0, 0.0));
            entry.0 += (dest / w) as f64;
            entry.1 += (dest % w) as f64;
        }
    }

    // Filter tiny fragments and optional flow-consistency errors, then re-index IDs 1..K.
    let flow_thresh = flow_threshold.filter(|t| t.is_finite() && *t > 0.0);
    let mut flow_err_accum: HashMap<u32, (f64, usize)> = HashMap::new();
    if flow_thresh.is_some() {
        for (idx, &lbl) in raw_labels.iter().enumerate() {
            if lbl == 0 {
                continue;
            }
            if let Some(&(sy_sum, sx_sum)) = sink_accum.get(&lbl) {
                let cnt = counts.get(&lbl).copied().unwrap_or(1).max(1) as f64;
                let cy = (sy_sum / cnt) as f32;
                let cx = (sx_sum / cnt) as f32;
                let py = (idx / w) as f32;
                let px = (idx % w) as f32;
                let vy = cy - py;
                let vx = cx - px;
                let vmag = (vy * vy + vx * vx).sqrt();
                if vmag > 1.0 {
                    let ey = unit_dy[idx] - vy / vmag;
                    let ex = unit_dx[idx] - vx / vmag;
                    let err = (ey * ey + ex * ex).sqrt() as f64;
                    let acc = flow_err_accum.entry(lbl).or_insert((0.0, 0));
                    acc.0 += err;
                    acc.1 += 1;
                }
            }
        }
    }

    let mut remap: HashMap<u32, u32> = HashMap::new();
    let mut final_id = 1u32;
    for (&old_id, &cnt) in &counts {
        if cnt < min_size {
            continue;
        }
        if let Some(thresh) = flow_thresh
            && let Some(&(err_sum, err_cnt)) = flow_err_accum.get(&old_id)
            && err_cnt > 0
            && (err_sum / err_cnt as f64) > thresh as f64
        {
            continue;
        }
        remap.insert(old_id, final_id);
        final_id += 1;
    }

    let mut final_labels = vec![0u32; n];
    let mut accum: HashMap<u32, (usize, u32, u32, u32, u32, u64, u64)> = HashMap::new();
    for (idx, &old) in raw_labels.iter().enumerate() {
        if let Some(&new_id) = remap.get(&old) {
            final_labels[idx] = new_id;
            let y = (idx / w) as u32;
            let x = (idx % w) as u32;
            let entry = accum
                .entry(new_id)
                .or_insert((0, x, y, x, y, 0, 0));
            entry.0 += 1;
            entry.1 = entry.1.min(x);
            entry.2 = entry.2.min(y);
            entry.3 = entry.3.max(x);
            entry.4 = entry.4.max(y);
            entry.5 += x as u64;
            entry.6 += y as u64;
        }
    }

    let mut summaries: Vec<InstanceSummary> = accum
        .into_iter()
        .map(|(id, (area, min_x, min_y, max_x, max_y, sum_x, sum_y))| InstanceSummary {
            id,
            area,
            bbox: [min_x, min_y, max_x, max_y],
            centroid: [sum_x as f32 / area as f32, sum_y as f32 / area as f32],
        })
        .collect();
    summaries.sort_by(|a, b| b.area.cmp(&a.area));

    (final_labels, summaries)
}

fn run_segment(
    outputs: &ort::session::SessionOutputs<'_>,
    model_id: &str,
    orig_width: u32,
    orig_height: u32,
    opts: &OnnxTaskOptions,
) -> Result<Value> {
    // Check if this is Cellpose-SAM (`flows_cellprob` output [B, 3, H, W])
    if let Some(flows_val) = outputs.get("flows_cellprob") {
        let (shape, data) = output_tensor_f32(flows_val)?;
        if let [_, 3, out_h, out_w] = shape.as_slice() {
            let plane = out_h.saturating_mul(*out_w);
            let dy = data.get(0..plane).unwrap_or(&[]);
            let dx = data.get(plane..2 * plane).unwrap_or(&[]);
            let logits = data.get(2 * plane..3 * plane).unwrap_or(&[]);
            let probs: Vec<f32> = logits.iter().map(|&v| sigmoid(v)).collect();
            let prob_thresh = opts.cellprob_threshold.unwrap_or(0.5).clamp(0.01, 0.99);
            let min_size = opts.min_size.unwrap_or(15).max(1);

            let fg_pixels: Vec<u8> = probs
                .iter()
                .map(|&p| if p.is_finite() && p >= prob_thresh { 255 } else { 0 })
                .collect();
            let fg_count = fg_pixels.iter().filter(|&&v| v > 0).count();
            let cellprob_mean = if probs.is_empty() {
                0.0
            } else {
                probs.iter().sum::<f32>() / probs.len() as f32
            };

            let (labels, instances) = cellpose_flows_to_instances(
                dy,
                dx,
                &probs,
                *out_w,
                *out_h,
                prob_thresh,
                opts.flow_threshold,
                min_size,
            );

            let mask_png_b64 = encode_gray_png(
                &fg_pixels,
                *out_w as u32,
                *out_h as u32,
                orig_width,
                orig_height,
            )?;
            let inst_png_b64 = encode_instance_rgb_png(
                &labels,
                *out_w as u32,
                *out_h as u32,
                orig_width,
                orig_height,
            )?;

            let sx = orig_width as f32 / (*out_w as f32).max(1.0);
            let sy = orig_height as f32 / (*out_h as f32).max(1.0);
            let inst_json: Vec<Value> = instances
                .iter()
                .map(|inst| {
                    json!({
                        "id": inst.id,
                        "area_px": ((inst.area as f32) * sx * sy).round() as u64,
                        "bbox": [
                            (inst.bbox[0] as f32 * sx).round() as u32,
                            (inst.bbox[1] as f32 * sy).round() as u32,
                            ((inst.bbox[2] + 1) as f32 * sx).round() as u32,
                            ((inst.bbox[3] + 1) as f32 * sy).round() as u32,
                        ],
                        "centroid": [
                            (inst.centroid[0] * sx * 10.0).round() / 10.0,
                            (inst.centroid[1] * sy * 10.0).round() / 10.0,
                        ],
                    })
                })
                .collect();

            let mut result = json!({
                "model": model_id,
                "backend": "CPUExecutionProvider",
                "mode": "cellpose_sam_flows",
                "mask_width": orig_width,
                "mask_height": orig_height,
                "mask_png_base64": mask_png_b64,
                "instance_mask_png_base64": inst_png_b64,
                "instance_count": inst_json.len(),
                "instances": inst_json,
                "cellprob_threshold": prob_thresh,
                "flow_threshold": opts.flow_threshold,
                "cellprob_mean": (cellprob_mean * 10_000.0).round() / 10_000.0,
                "foreground_ratio": ((fg_count as f32 / plane.max(1) as f32) * 10_000.0).round() / 10_000.0,
            });

            if let Some(embed_val) = outputs.get("embed_stub")
                && let Ok((_, embed_vec)) = output_tensor_f32(embed_val)
            {
                let norm_emb = l2_normalize_vec(embed_vec);
                result["embedding"] = json!(round_json_vec(&norm_emb));
            }
            if opts.include_flows {
                result["flow_grid"] = json!([*out_w, *out_h]);
                result["flow_dy"] = json!(
                    dy.iter().map(|v| (v * 1000.0).round() / 1000.0).collect::<Vec<_>>()
                );
                result["flow_dx"] = json!(
                    dx.iter().map(|v| (v * 1000.0).round() / 1000.0).collect::<Vec<_>>()
                );
                result["cellprob"] = json!(
                    probs
                        .iter()
                        .map(|p| (p * 1000.0).round() / 1000.0)
                        .collect::<Vec<_>>()
                );
            }
            return Ok(result);
        }
    }

    // Generic SAM / semantic mask ONNX fallback
    let index = outputs
        .keys()
        .position(|name| name.to_ascii_lowercase().contains("mask"))
        .or_else(|| {
            outputs.keys().position(|name| {
                outputs
                    .get(name)
                    .and_then(|value| match value.dtype() {
                        ValueType::Tensor { shape, .. } => Some(shape.len() >= 2),
                        _ => None,
                    })
                    .unwrap_or(false)
            })
        })
        .unwrap_or(0);
    let output_name = outputs
        .keys()
        .nth(index)
        .context("Segmentation model returned no output tensors")?;
    let value = outputs
        .get(output_name)
        .context("Segmentation model returned no output tensors")?;
    let (shape, data) = output_tensor_f32(value)?;
    let (mask_width, mask_height, mut mask_values) = match shape.as_slice() {
        [_, channels, out_height, out_width] => {
            let channel_count = *channels;
            let plane = out_height.saturating_mul(*out_width);
            let data = data
                .get(..channel_count.saturating_mul(plane).min(data.len()))
                .unwrap_or(&[]);
            let mut values = Vec::with_capacity(plane);
            if channel_count > 1 {
                for i in 0..plane {
                    let mut best = 0usize;
                    for channel in 1..channel_count {
                        if data
                            .get(channel * plane + i)
                            .copied()
                            .unwrap_or(f32::NEG_INFINITY)
                            > data
                                .get(best * plane + i)
                                .copied()
                                .unwrap_or(f32::NEG_INFINITY)
                        {
                            best = channel;
                        }
                    }
                    values.push(best as f32);
                }
            } else {
                values.extend_from_slice(data.get(..plane.min(data.len())).unwrap_or(&[]));
            }
            (*out_width as u32, *out_height as u32, values)
        }
        [channels, out_height, out_width] => {
            let plane = out_height.saturating_mul(*out_width);
            let mut values = Vec::with_capacity(plane);
            if *channels > 1 {
                for i in 0..plane {
                    let mut best = 0usize;
                    for channel in 1..*channels {
                        if data
                            .get(channel * plane + i)
                            .copied()
                            .unwrap_or(f32::NEG_INFINITY)
                            > data
                                .get(best * plane + i)
                                .copied()
                                .unwrap_or(f32::NEG_INFINITY)
                        {
                            best = channel;
                        }
                    }
                    values.push(best as f32);
                }
            } else {
                values.extend_from_slice(data.get(..plane.min(data.len())).unwrap_or(&[]));
            }
            (*out_width as u32, *out_height as u32, values)
        }
        [out_height, out_width] => (*out_width as u32, *out_height as u32, data),
        _ => bail!("Segmentation model returned a non-spatial mask with shape {shape:?}"),
    };
    if mask_width == 0 || mask_height == 0 {
        bail!("Segmentation model returned an empty mask");
    }
    let finite_min = mask_values
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .fold(f32::INFINITY, f32::min);
    let finite_max = mask_values
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .fold(f32::NEG_INFINITY, f32::max);
    let threshold = if finite_min >= 0.0 && finite_max <= 1.0 {
        0.5
    } else {
        0.0
    };
    let pixels = mask_values
        .drain(..)
        .take((mask_width as usize).saturating_mul(mask_height as usize))
        .map(|value| {
            if value.is_finite() && value > threshold {
                255
            } else {
                0
            }
        })
        .collect::<Vec<u8>>();
    let mask_png_b64 = encode_gray_png(&pixels, mask_width, mask_height, orig_width, orig_height)?;
    Ok(json!({
        "model": model_id,
        "backend": "CPUExecutionProvider",
        "mode": "mask",
        "mask_width": orig_width,
        "mask_height": orig_height,
        "mask_png_base64": mask_png_b64,
    }))
}

/// Runs a DINOv2 feature extraction or CPSAM segmentation request using cached ONNX sessions.
pub fn run(
    model_path: &Path,
    runtime_library: &Path,
    model_id: &str,
    task: &str,
    image_base64: &str,
    options: &OnnxTaskOptions,
    threads: usize,
) -> Result<Value> {
    let raw = BASE64
        .decode(image_base64)
        .context("Image data is not valid base64")?;
    let image = image::load_from_memory(&raw)
        .with_context(|| format!("Could not decode supplied image ({} bytes)", raw.len()))?
        .to_rgb8();
    let original_width = image.width();
    let original_height = image.height();

    let session_arc = get_or_load_session(model_path, runtime_library, threads)?;
    let mut session = session_arc
        .lock()
        .map_err(|_| anyhow!("ONNX session lock poisoned"))?;

    let inputs = session
        .inputs()
        .iter()
        .map(|outlet| tensor_meta(outlet.name(), outlet.dtype()))
        .collect::<Result<Vec<_>>>()?;
    let is_cpsam = session
        .outputs()
        .iter()
        .any(|o| o.name() == "flows_cellprob");

    let image_index = inputs
        .iter()
        .position(|meta| {
            let name = meta.name.to_ascii_lowercase();
            name.contains("image") && !name.contains("embedding")
        })
        .or_else(|| (inputs.len() == 1).then_some(0))
        .context("ONNX model has no direct image input")?;

    let mut feed: HashMap<String, DynValue> = HashMap::new();
    let (img_tensor, used_h, used_w) = make_image_tensor(
        &image,
        &inputs[image_index],
        task == "features",
        options.image_size,
        is_cpsam,
    )?;
    feed.insert(inputs[image_index].name.clone(), img_tensor);
    for (index, meta) in inputs.iter().enumerate() {
        if index != image_index {
            feed.insert(
                meta.name.clone(),
                make_prompt_tensor(meta, original_width, original_height, options.point)?,
            );
        }
    }
    let outputs = session.run(feed)?;
    match task {
        "features" => run_features(&outputs, model_id, used_h, used_w, options.include_patches),
        "segment" => run_segment(&outputs, model_id, original_width, original_height, options),
        other => bail!("Unsupported ONNX task '{other}'"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cellpose_flows_separate_two_converging_blobs() {
        // 32x32 grid with two 5x5 cell blobs whose flows converge to (8,8) and (24,24)
        let (w, h) = (32, 32);
        let mut dy = vec![0.0f32; w * h];
        let mut dx = vec![0.0f32; w * h];
        let mut probs = vec![0.0f32; w * h];
        for (cy, cx) in [(8usize, 8usize), (24usize, 24usize)] {
            for y in (cy - 3)..=(cy + 3) {
                for x in (cx - 3)..=(cx + 3) {
                    let i = y * w + x;
                    probs[i] = 0.95;
                    dy[i] = cy as f32 - y as f32;
                    dx[i] = cx as f32 - x as f32;
                }
            }
        }
        let (labels, summaries) = cellpose_flows_to_instances(&dy, &dx, &probs, w, h, 0.5, Some(0.4), 10);
        assert_eq!(summaries.len(), 2);
        assert_ne!(labels[8 * w + 8], 0);
        assert_ne!(labels[24 * w + 24], 0);
        assert_ne!(labels[8 * w + 8], labels[24 * w + 24]);

        // Opposite outward flows violate strict flow_threshold and are filtered out.
        let neg_dy: Vec<f32> = dy.iter().map(|v| -v).collect();
        let neg_dx: Vec<f32> = dx.iter().map(|v| -v).collect();
        let (_, filtered) = cellpose_flows_to_instances(&neg_dy, &neg_dx, &probs, w, h, 0.5, Some(0.4), 10);
        assert!(filtered.is_empty());
    }

    #[test]
    fn real_cpsam_and_dinov2_models_extract_full_outputs_when_present() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"));
        let lib = root.join("runtimes/onnxruntime/lib/libonnxruntime.so");
        let cpsam = root.join("models/utils/segmentation/cpsam_fp16.onnx");
        let dinov2 = root.join("models/utils/vision_features/DINOv2.onnx");
        let img = root.join("examples/lady.jpg");
        if !(lib.is_file() && cpsam.is_file() && dinov2.is_file() && img.is_file()) {
            return;
        }
        let img_b64 = BASE64.encode(std::fs::read(&img).unwrap());

        let seg = run(
            &cpsam,
            &lib,
            "cpsam_segmentation",
            "segment",
            &img_b64,
            &OnnxTaskOptions {
                include_flows: true,
                ..Default::default()
            },
            4,
        )
        .unwrap();
        assert_eq!(seg["mode"], "cellpose_sam_flows");
        assert!(seg["mask_png_base64"].as_str().is_some_and(|s| !s.is_empty()));
        assert!(seg["instance_mask_png_base64"].as_str().is_some_and(|s| !s.is_empty()));
        assert_eq!(seg["embedding"].as_array().map(Vec::len), Some(256));
        assert_eq!(seg["flow_grid"], json!([256, 256]));

        let feat = run(
            &dinov2,
            &lib,
            "dinov2_features",
            "features",
            &img_b64,
            &OnnxTaskOptions {
                include_patches: true,
                image_size: Some(224),
                ..Default::default()
            },
            4,
        )
        .unwrap();
        assert_eq!(feat["dimensions"], 768);
        assert_eq!(feat["patch_grid"], json!([16, 16]));
        assert_eq!(feat["patch_count"], 256);
        assert_eq!(feat["patches"].as_array().map(Vec::len), Some(256));
    }
}
