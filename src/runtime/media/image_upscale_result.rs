use std::path::PathBuf;

pub struct ImageUpscaleResult {
    pub output_path: Option<PathBuf>,
    pub bytes: Vec<u8>,
    pub input_width: u32,
    pub input_height: u32,
    pub output_width: u32,
    pub output_height: u32,
}