use crate::runtime::ModelSupervisor;
use std::process::Child;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Instant;

pub struct ManagedChild {
    pub model_id: String,
    #[allow(dead_code)]
    pub port: u16,
    pub child: Child,
}

pub struct EphemeralServerHandle(pub(crate) Option<ManagedChild>);

impl Drop for EphemeralServerHandle {
    fn drop(&mut self) {
        if let Some(mut mc) = self.0.take() {
            let _ = mc.child.kill();
            let _ = mc.child.wait();
        }
    }
}

pub struct OwnedInferenceGuard(Arc<ModelSupervisor>);

impl OwnedInferenceGuard {
    pub(crate) fn new(supervisor: Arc<ModelSupervisor>) -> Self {
        supervisor.active_inference_count.fetch_add(1, Ordering::SeqCst);
        Self(supervisor)
    }
}

impl Drop for OwnedInferenceGuard {
    fn drop(&mut self) {
        self.0.active_inference_count.fetch_sub(1, Ordering::SeqCst);
        *self.0.gaming_last_used_at.lock().unwrap() = Some(Instant::now());
    }
}

pub struct OwnedChatLease {
    pub(crate) _gate: Option<tokio::sync::OwnedMutexGuard<()>>,
    pub(crate) _inference: Option<OwnedInferenceGuard>,
    pub(crate) _ephemeral: Option<EphemeralServerHandle>,
}
