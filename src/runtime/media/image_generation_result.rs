use std::path::PathBuf;

pub struct ImageGenerationResult {
    pub output_path: PathBuf,
    pub bytes: Vec<u8>,
    pub model_chain: Vec<String>,
}
