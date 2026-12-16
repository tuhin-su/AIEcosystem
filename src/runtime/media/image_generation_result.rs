use std::path::PathBuf;

pub struct ImageGenerationResult {
    pub output_path: Option<PathBuf>,
    pub bytes: Vec<u8>,
    pub model_chain: Vec<String>,
}