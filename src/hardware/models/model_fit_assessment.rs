#[derive(Debug, Clone)]
pub struct ModelFitAssessment {
    pub runnable: bool,
    pub warning: Option<String>,
    pub recommended_ngl: i32,
    pub use_nkvo: bool,
    pub recommended_ctx: u32,
    pub cpu_only: bool,
    #[allow(dead_code)]
    pub tensor_split: Option<String>,
}
