mod internal_delegation_request;
pub mod soul;

pub use internal_delegation_request::{InternalDelegationRequest, parse_internal_delegations};
pub(crate) use internal_delegation_request::{
    extract_latest_image_from_messages, format_model_brain_line, format_model_mini_line,
    inject_internal_brain_system_prompt, model_delegation_param_spec, split_data_url,
};
