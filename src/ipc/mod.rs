pub mod client;
pub mod server;

use serde::{Deserialize, Serialize};
use tokio::sync::oneshot;

/// Requests sent from the settings UI or CLI clients to the daemon.
#[derive(Debug, Serialize, Deserialize)]
#[serde(tag = "type")]
pub enum IpcRequest {
    GetStatus,
    ReloadConfig,
    Shutdown,
    MeetingStart {
        title: Option<String>,
        source_app: Option<String>,
    },
    MeetingStop,
    MeetingStatus,
}

/// Responses sent from the daemon back to clients.
#[derive(Debug, Serialize, Deserialize)]
#[serde(tag = "type")]
pub enum IpcResponse {
    Status {
        state: String,
        is_recording: bool,
    },
    Ok,
    MeetingStarted {
        id: String,
        title: String,
    },
    MeetingStopped {
        id: String,
        markdown_path: String,
        segment_count: usize,
        duration_sec: u64,
        #[serde(default)]
        incomplete: bool,
    },
    MeetingStatus {
        active: bool,
        id: Option<String>,
        title: Option<String>,
        source_app: Option<String>,
        elapsed_sec: u64,
        segment_count: usize,
    },
    Error {
        message: String,
    },
}

/// An incoming IPC request bundled with a one-shot reply channel so the daemon
/// can return synchronous results (e.g. saved Markdown path on `MeetingStop`).
pub struct IpcEnvelope {
    pub request: IpcRequest,
    pub reply: oneshot::Sender<IpcResponse>,
}

/// Return the IPC socket path.
pub fn socket_path() -> std::path::PathBuf {
    let runtime_dir = std::env::var("XDG_RUNTIME_DIR").unwrap_or_else(|_| "/tmp".to_string());
    std::path::PathBuf::from(runtime_dir).join("koe.sock")
}
