//! The signal that shuts a runtime down.

use std::sync::Arc;

use tokio::sync::watch;

/// Tells a runtime to shut down: cheap to clone, and triggered once from
/// anywhere, such as a signal handler.
#[derive(Clone, Debug)]
pub struct Shutdown {
    sender: Arc<watch::Sender<bool>>,
}

impl Shutdown {
    /// A signal not yet triggered.
    pub fn new() -> Self {
        Self {
            sender: Arc::new(watch::Sender::new(false)),
        }
    }

    /// Triggers the shutdown; later calls change nothing.
    pub fn trigger(&self) {
        self.sender
            .send_if_modified(|triggered| !std::mem::replace(triggered, true));
    }

    /// Whether the shutdown has been triggered.
    pub fn is_triggered(&self) -> bool {
        *self.sender.borrow()
    }

    /// Resolves once the shutdown has been triggered.
    pub async fn triggered(&self) {
        let mut receiver = self.sender.subscribe();
        // The sender lives as long as `self`, so this only waits.
        let _ = receiver.wait_for(|triggered| *triggered).await;
    }
}

impl Default for Shutdown {
    fn default() -> Self {
        Self::new()
    }
}
