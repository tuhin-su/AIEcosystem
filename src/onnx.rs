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
use std::{collections::HashMap, io::Cursor, path::Path, sync::OnceLock};

static ENVIRONMENT: OnceLock<std::result::Result<Environment, String>> = OnceLock::new();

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

fn make_image_tensor(image: &RgbImage, meta: &TensorMeta, features_task: bool) -> Result<DynValue> {
    let (layout, height, width, shape) =
        image_layout(meta, if features_task { 518 } else { 1024 })?;
    let resized = image::imageops::resize(image, width as u32, height as u32, FilterType::Triangle);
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

    tensor_from_f32(meta.element_type, shape, values)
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
                "CPSAM input '{}' needs an unsupported preprocessing adapter",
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

fn run_features(outputs: &ort::session::SessionOutputs<'_>, model_id: &str) -> Result<Value> {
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
    let mut features = match shape.as_slice() {
        [_batch, channels, height, width] => {
            let count = channels.saturating_mul(*height).saturating_mul(*width);
            data.get(..count.min(data.len()))
                .unwrap_or(&[])
                .chunks((*height).saturating_mul(*width).max(1))
                .map(|plane| {
                    plane.iter().copied().filter(|v| v.is_finite()).sum::<f32>()
                        / plane.len().max(1) as f32
                })
                .take(*channels)
                .collect::<Vec<_>>()
        }
        [_batch, _tokens, width] => data.get(..(*width).min(data.len())).unwrap_or(&[]).to_vec(),
        [_batch, width] => data.get(..(*width).min(data.len())).unwrap_or(&[]).to_vec(),
        [_] => data,
        _ => bail!("DINOv2 returned an unsupported feature tensor shape {shape:?}"),
    };
    let norm = features.iter().map(|v| v * v).sum::<f32>().sqrt();
    if norm.is_finite() && norm > 0.0 {
        for value in &mut features {
            *value /= norm;
        }
    }
    let rounded = features
        .iter()
        .map(|value| {
            let rounded = (value * 10_000_000.0).round() / 10_000_000.0;
            if rounded.is_finite() {
                json!(rounded)
            } else {
                Value::Null
            }
        })
        .collect::<Vec<_>>();
    Ok(json!({
        "model": model_id,
        "backend": "CPUExecutionProvider",
        "output_shape": output_shape,
        "dimensions": features.len(),
        "features": rounded,
    }))
}

fn run_segment(
    outputs: &ort::session::SessionOutputs<'_>,
    model_id: &str,
    width: u32,
    height: u32,
) -> Result<Value> {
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
        .context("CPSAM returned no output tensors")?;
    let value = outputs
        .get(output_name)
        .context("CPSAM returned no output tensors")?;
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
        _ => bail!("CPSAM returned a non-spatial mask with shape {shape:?}"),
    };
    if mask_width == 0 || mask_height == 0 {
        bail!("CPSAM returned an empty mask");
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
    let source = GrayImage::from_raw(mask_width, mask_height, pixels)
        .context("CPSAM mask tensor size did not match its shape")?;
    let resized = image::imageops::resize(&source, width, height, FilterType::Nearest);
    let mut png = Cursor::new(Vec::new());
    DynamicImage::ImageLuma8(resized).write_to(&mut png, ImageFormat::Png)?;
    Ok(json!({
        "model": model_id,
        "backend": "CPUExecutionProvider",
        "mask_width": width,
        "mask_height": height,
        "mask_png_base64": BASE64.encode(png.into_inner()),
    }))
}

/// Runs a DINOv2 feature extraction or CPSAM segmentation request.
pub fn run(
    model_path: &Path,
    runtime_library: &Path,
    model_id: &str,
    task: &str,
    image_base64: &str,
    point: Option<(f32, f32)>,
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
    let environment = environment(runtime_library)?;
    let builder = Session::builder(environment).map_err(|error| anyhow!(error.to_string()))?;
    let builder = builder
        .with_optimization_level(GraphOptimizationLevel::Level3)
        .map_err(|error| anyhow!(error.to_string()))?;
    let builder = builder
        .with_intra_threads(threads.max(1))
        .map_err(|error| anyhow!(error.to_string()))?;
    let mut builder = builder
        .with_inter_threads(1)
        .map_err(|error| anyhow!(error.to_string()))?;
    let mut session = builder.commit_from_file(model_path).map_err(|error| {
        anyhow!(
            "Could not load ONNX model {}: {error}",
            model_path.display()
        )
    })?;
    let inputs = session
        .inputs()
        .iter()
        .map(|outlet| tensor_meta(outlet.name(), outlet.dtype()))
        .collect::<Result<Vec<_>>>()?;
    let image_index = inputs
        .iter()
        .position(|meta| {
            let name = meta.name.to_ascii_lowercase();
            name.contains("image") && !name.contains("embedding")
        })
        .or_else(|| (inputs.len() == 1).then_some(0))
        .context("ONNX model has no direct image input")?;
    let mut feed: HashMap<String, DynValue> = HashMap::new();
    feed.insert(
        inputs[image_index].name.clone(),
        make_image_tensor(&image, &inputs[image_index], task == "features")?,
    );
    for (index, meta) in inputs.iter().enumerate() {
        if index != image_index {
            feed.insert(
                meta.name.clone(),
                make_prompt_tensor(meta, original_width, original_height, point)?,
            );
        }
    }
    let outputs = session.run(feed)?;
    match task {
        "features" => run_features(&outputs, model_id),
        "segment" => run_segment(&outputs, model_id, original_width, original_height),
        other => bail!("Unsupported ONNX task '{other}'"),
    }
}
