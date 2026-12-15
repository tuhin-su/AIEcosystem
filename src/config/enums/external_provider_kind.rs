use super::ExternalProtocolFamily;
use serde::{Deserialize, Serialize};

/// Built-in and custom external model provider presets supported as Brain components.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExternalProviderKind {
    Nvidia,
    OpenRouter,
    Anthropic,
    Google,
    OpenAi,
    Groq,
    Together,
    DeepSeek,
    Mistral,
    CustomOpenAi,
}

impl ExternalProviderKind {
    pub fn all_presets() -> &'static [Self] {
        &[
            Self::Nvidia,
            Self::OpenRouter,
            Self::Anthropic,
            Self::Google,
            Self::OpenAi,
            Self::Groq,
            Self::Together,
            Self::DeepSeek,
            Self::Mistral,
            Self::CustomOpenAi,
        ]
    }

    pub fn from_str_name(raw: &str) -> Option<Self> {
        let norm = raw.trim().to_ascii_lowercase().replace(['-', ' '], "_");
        match norm.as_str() {
            "nvidia" | "nim" | "nvidia_nim" | "nv" => Some(Self::Nvidia),
            "openrouter" | "open_router" => Some(Self::OpenRouter),
            "anthropic" | "claude" => Some(Self::Anthropic),
            "google" | "gemini" | "google_gemini" | "google_ai" => Some(Self::Google),
            "openai" | "open_ai" => Some(Self::OpenAi),
            "groq" => Some(Self::Groq),
            "together" | "togetherai" | "together_ai" => Some(Self::Together),
            "deepseek" | "deep_seek" => Some(Self::DeepSeek),
            "mistral" | "mistralai" | "mistral_ai" => Some(Self::Mistral),
            "custom" | "custom_openai" | "openai_compat" | "openai_compatible" => {
                Some(Self::CustomOpenAi)
            }
            _ => None,
        }
    }

    pub fn canonical_name(&self) -> &'static str {
        match self {
            Self::Nvidia => "nvidia",
            Self::OpenRouter => "openrouter",
            Self::Anthropic => "anthropic",
            Self::Google => "google",
            Self::OpenAi => "openai",
            Self::Groq => "groq",
            Self::Together => "together",
            Self::DeepSeek => "deepseek",
            Self::Mistral => "mistral",
            Self::CustomOpenAi => "custom_openai",
        }
    }

    pub fn display_name(&self) -> &'static str {
        match self {
            Self::Nvidia => "NVIDIA NIM",
            Self::OpenRouter => "OpenRouter",
            Self::Anthropic => "Anthropic",
            Self::Google => "Google Gemini",
            Self::OpenAi => "OpenAI",
            Self::Groq => "Groq",
            Self::Together => "Together AI",
            Self::DeepSeek => "DeepSeek",
            Self::Mistral => "Mistral AI",
            Self::CustomOpenAi => "Custom OpenAI-Compatible",
        }
    }

    pub fn default_base_url(&self) -> &'static str {
        match self {
            Self::Nvidia => "https://integrate.api.nvidia.com/v1",
            Self::OpenRouter => "https://openrouter.ai/api/v1",
            Self::Anthropic => "https://api.anthropic.com/v1",
            Self::Google => "https://generativelanguage.googleapis.com/v1beta",
            Self::OpenAi => "https://api.openai.com/v1",
            Self::Groq => "https://api.groq.com/openai/v1",
            Self::Together => "https://api.together.xyz/v1",
            Self::DeepSeek => "https://api.deepseek.com/v1",
            Self::Mistral => "https://api.mistral.ai/v1",
            Self::CustomOpenAi => "http://127.0.0.1:8000/v1",
        }
    }

    pub fn default_env_var(&self) -> &'static str {
        match self {
            Self::Nvidia => "NVIDIA_API_KEY",
            Self::OpenRouter => "OPENROUTER_API_KEY",
            Self::Anthropic => "ANTHROPIC_API_KEY",
            Self::Google => "GEMINI_API_KEY",
            Self::OpenAi => "OPENAI_API_KEY",
            Self::Groq => "GROQ_API_KEY",
            Self::Together => "TOGETHER_API_KEY",
            Self::DeepSeek => "DEEPSEEK_API_KEY",
            Self::Mistral => "MISTRAL_API_KEY",
            Self::CustomOpenAi => "CUSTOM_OPENAI_API_KEY",
        }
    }

    pub fn protocol(&self) -> ExternalProtocolFamily {
        match self {
            Self::Anthropic => ExternalProtocolFamily::Anthropic,
            Self::Google => ExternalProtocolFamily::GoogleGemini,
            Self::Nvidia
            | Self::OpenRouter
            | Self::OpenAi
            | Self::Groq
            | Self::Together
            | Self::DeepSeek
            | Self::Mistral
            | Self::CustomOpenAi => ExternalProtocolFamily::OpenAiCompat,
        }
    }
}
