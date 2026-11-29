use anyhow::{Context, Result};
use std::sync::mpsc;
use std::time::Duration;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::net::UnixListener;
use tokio::sync::oneshot;

use super::{IpcEnvelope, IpcRequest, IpcResponse};

/// Remove the IPC socket file if it exists.
pub fn cleanup_socket() {
    let sock_path = super::socket_path();
    if sock_path.exists() {
        if let Err(e) = std::fs::remove_file(&sock_path) {
            tracing::warn!("Failed to remove socket {}: {}", sock_path.display(), e);
        } else {
            tracing::info!("Removed socket {}", sock_path.display());
        }
    }
}

/// Start the IPC server on a Unix Domain Socket.
/// Returns a channel receiver for incoming requests bundled with reply channels,
/// plus a sender so other in-process front ends (the D-Bus interface) can
/// submit requests to the same daemon event loop.
pub async fn start(
    mut shutdown_rx: tokio::sync::watch::Receiver<bool>,
    max_ipc_message_bytes: usize,
) -> Result<(mpsc::Sender<IpcEnvelope>, mpsc::Receiver<IpcEnvelope>)> {
    let sock_path = super::socket_path();

    // Check for already-running instance via the socket
    if sock_path.exists() {
        match std::os::unix::net::UnixStream::connect(&sock_path) {
            Ok(_) => {
                anyhow::bail!(
                    "koe daemon is already running (socket {} is active)",
                    sock_path.display()
                );
            }
            Err(e) if e.kind() == std::io::ErrorKind::ConnectionRefused => {
                // Socket is stale (no listener) — remove and continue
                std::fs::remove_file(&sock_path)
                    .with_context(|| format!("removing stale socket {}", sock_path.display()))?;
            }
            Err(e) => {
                // Unexpected error (permission denied, etc.) — do not remove, propagate
                anyhow::bail!(
                    "cannot check existing socket {}: {}",
                    sock_path.display(),
                    e
                );
            }
        }
    }

    let listener = UnixListener::bind(&sock_path)
        .with_context(|| format!("binding {}", sock_path.display()))?;

    tracing::info!("IPC server listening on {}", sock_path.display());

    let (tx, rx) = mpsc::channel();
    let request_tx = tx.clone();

    tokio::spawn(async move {
        loop {
            tokio::select! {
                result = shutdown_rx.changed() => {
                    let explicit = result.is_ok() && *shutdown_rx.borrow();
                    tracing::info!("IPC server shutting down (explicit={})", explicit);
                    break;
                }
                result = listener.accept() => {
                    match result {
                        Ok((stream, _)) => {
                            let tx = tx.clone();
                            tokio::spawn(async move {
                                if let Err(e) = handle_connection_with_limit(stream, tx, max_ipc_message_bytes).await {
                                    tracing::error!("IPC connection error: {}", e);
                                }
                            });
                        }
                        Err(e) => {
                            tracing::error!("IPC accept error: {}", e);
                            // Sleep briefly to avoid busy-looping on persistent errors
                            tokio::time::sleep(Duration::from_secs(1)).await;
                        }
                    }
                }
            }
        }
    });

    Ok((request_tx, rx))
}

/// Read a single newline-terminated line into `buf`, reading at most
/// `max_bytes` before giving up. Returns `Ok(true)` when a complete
/// line was read, `Ok(false)` on EOF, and sets `*oversize = true` when
/// the limit was hit before a newline appeared.
async fn read_line_limited(
    reader: &mut BufReader<tokio::net::unix::OwnedReadHalf>,
    buf: &mut Vec<u8>,
    max_bytes: usize,
    oversize: &mut bool,
) -> std::io::Result<bool> {
    buf.clear();
    *oversize = false;
    loop {
        let available = reader.fill_buf().await?;
        if available.is_empty() {
            return Ok(!buf.is_empty()); // EOF
        }
        if let Some(pos) = available.iter().position(|&b| b == b'\n') {
            let to_consume = pos + 1; // include the newline
            if buf.len() + to_consume > max_bytes {
                reader.consume(to_consume);
                *oversize = true;
                return Ok(true);
            }
            buf.extend_from_slice(&available[..to_consume]);
            reader.consume(to_consume);
            return Ok(true);
        }
        let len = available.len();
        if buf.len() + len > max_bytes {
            reader.consume(len);
            *oversize = true;
            loop {
                let rest = reader.fill_buf().await?;
                if rest.is_empty() {
                    return Ok(true);
                }
                if let Some(pos) = rest.iter().position(|&b| b == b'\n') {
                    reader.consume(pos + 1);
                    return Ok(true);
                }
                let rlen = rest.len();
                reader.consume(rlen);
            }
        }
        buf.extend_from_slice(available);
        reader.consume(len);
    }
}

async fn handle_connection_with_limit(
    stream: tokio::net::UnixStream,
    tx: mpsc::Sender<IpcEnvelope>,
    max_message_bytes: usize,
) -> Result<()> {
    let (reader, mut writer) = stream.into_split();
    let mut reader = BufReader::new(reader);
    let mut buf = Vec::new();
    let mut oversize = false;

    while read_line_limited(&mut reader, &mut buf, max_message_bytes, &mut oversize).await? {
        if oversize {
            let response = IpcResponse::Error {
                message: format!(
                    "message too large (exceeded limit of {} bytes)",
                    max_message_bytes
                ),
            };
            let mut resp_json = serde_json::to_string(&response)?;
            resp_json.push('\n');
            writer.write_all(resp_json.as_bytes()).await?;
            continue;
        }

        let line = std::str::from_utf8(&buf)
            .map_err(|e| anyhow::anyhow!("invalid UTF-8 in IPC message: {}", e))?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }

        match serde_json::from_str::<IpcRequest>(trimmed) {
            Ok(request) => {
                tracing::debug!("IPC request: {:?}", request);
                let reply_timeout = match request {
                    IpcRequest::MeetingStop => Duration::from_secs(120),
                    _ => Duration::from_secs(10),
                };
                let (reply_tx, reply_rx) = oneshot::channel();
                let response = if tx
                    .send(IpcEnvelope {
                        request,
                        reply: reply_tx,
                    })
                    .is_err()
                {
                    IpcResponse::Error {
                        message: "daemon event loop is not running".to_string(),
                    }
                } else {
                    match tokio::time::timeout(reply_timeout, reply_rx).await {
                        Ok(Ok(resp)) => resp,
                        Ok(Err(_)) => IpcResponse::Error {
                            message: "daemon closed IPC reply channel".to_string(),
                        },
                        Err(_) => IpcResponse::Error {
                            message: "timed out waiting for daemon response".to_string(),
                        },
                    }
                };

                let mut resp_json = serde_json::to_string(&response)?;
                resp_json.push('\n');
                writer.write_all(resp_json.as_bytes()).await?;
            }
            Err(e) => {
                let response = IpcResponse::Error {
                    message: format!("invalid request: {}", e),
                };
                let mut resp_json = serde_json::to_string(&response)?;
                resp_json.push('\n');
                writer.write_all(resp_json.as_bytes()).await?;
            }
        }
    }

    Ok(())
}
