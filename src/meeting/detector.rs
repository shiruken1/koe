use anyhow::{Context, Result};
use std::process::Stdio;
use std::time::{Duration, Instant};
use tokio::process::Command;

/// A running PipeWire audio capture stream extracted from `pw-dump`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DetectedStream {
    pub node_id: u64,
    pub node_name: String,
    pub app_name: String,
    pub binary: String,
    pub pid: Option<u32>,
}

/// High-level events emitted by `MeetingDetector::tick`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DetectorEvent {
    /// A watched application has continuously used the mic for `debounce`.
    MeetingDetected { source_app: String },
    /// The watched application's mic stream disappeared for `end_grace`.
    MeetingEnded { source_app: String },
}

/// Parse `pw-dump` JSON output and return all currently running `Stream/Input/Audio` nodes.
pub fn parse_running_input_streams(pw_dump_json: &str) -> Result<Vec<DetectedStream>> {
    let values: Vec<serde_json::Value> =
        serde_json::from_str(pw_dump_json).context("parsing pw-dump JSON")?;
    let mut out = Vec::new();

    for obj in values {
        if obj.get("type").and_then(|v| v.as_str()) != Some("PipeWire:Interface:Node") {
            continue;
        }
        let Some(info) = obj.get("info") else {
            continue;
        };
        if info.get("state").and_then(|v| v.as_str()) != Some("running") {
            continue;
        }
        let Some(props) = info.get("props") else {
            continue;
        };
        if props.get("media.class").and_then(|v| v.as_str()) != Some("Stream/Input/Audio") {
            continue;
        }

        let node_id = obj.get("id").and_then(|v| v.as_u64()).unwrap_or(0);
        let node_name = props
            .get("node.name")
            .and_then(|v| v.as_str())
            .unwrap_or_default()
            .to_string();
        let app_name = props
            .get("application.name")
            .and_then(|v| v.as_str())
            .unwrap_or_default()
            .to_string();
        let binary = props
            .get("application.process.binary")
            .and_then(|v| v.as_str())
            .unwrap_or_default()
            .to_string();
        let pid = props.get("application.process.id").and_then(|v| {
            v.as_u64()
                .and_then(|n| u32::try_from(n).ok())
                .or_else(|| v.as_str().and_then(|s| s.parse::<u32>().ok()))
        });

        out.push(DetectedStream {
            node_id,
            node_name,
            app_name,
            binary,
            pid,
        });
    }

    Ok(out)
}

/// Check whether a running input stream belongs to a watched meeting application
/// (excluding Koe itself and PipeWire helper tools like `pw-record`).
pub fn match_watch_app(
    stream: &DetectedStream,
    watch_apps: &[String],
    self_pid: u32,
) -> Option<String> {
    if stream.pid == Some(self_pid) {
        return None;
    }

    let bin_lower = stream.binary.trim().to_ascii_lowercase();
    let app_lower = stream.app_name.trim().to_ascii_lowercase();
    let node_lower = stream.node_name.trim().to_ascii_lowercase();

    for ignored in ["koe", "pw-record", "pw-cat"] {
        if bin_lower == ignored || app_lower == ignored || node_lower == ignored {
            return None;
        }
    }

    for pattern in watch_apps {
        let pat = pattern.trim().to_ascii_lowercase();
        if pat.is_empty() {
            continue;
        }
        if bin_lower.contains(&pat) || app_lower.contains(&pat) {
            let label = if !stream.binary.trim().is_empty() {
                stream.binary.trim().to_string()
            } else if !stream.app_name.trim().is_empty() {
                stream.app_name.trim().to_string()
            } else {
                pat
            };
            return Some(label);
        }
    }

    None
}

/// Stateful meeting detection and end-detection state machine.
pub struct MeetingDetector {
    watch_apps: Vec<String>,
    self_pid: u32,
    debounce: Duration,
    end_grace: Duration,
    candidate: Option<(String, Instant)>,
    tracked_app: Option<String>,
    last_seen_tracked: Option<Instant>,
}

impl MeetingDetector {
    pub fn new(
        watch_apps: Vec<String>,
        self_pid: u32,
        debounce_sec: u64,
        end_grace_sec: u64,
    ) -> Self {
        Self {
            watch_apps,
            self_pid,
            debounce: Duration::from_secs(debounce_sec.max(1)),
            end_grace: Duration::from_secs(end_grace_sec.max(1)),
            candidate: None,
            tracked_app: None,
            last_seen_tracked: None,
        }
    }

    pub fn update_config(
        &mut self,
        watch_apps: Vec<String>,
        debounce_sec: u64,
        end_grace_sec: u64,
    ) {
        self.watch_apps = watch_apps;
        self.debounce = Duration::from_secs(debounce_sec.max(1));
        self.end_grace = Duration::from_secs(end_grace_sec.max(1));
    }

    /// Suppress further notifications for `source_app` until its stream ends
    /// for at least `end_grace`.
    pub fn mark_dismissed(&mut self, source_app: &str, now: Instant) {
        self.candidate = None;
        self.tracked_app = Some(source_app.to_string());
        self.last_seen_tracked = Some(now);
    }

    /// Clear tracked state after a meeting finishes or is stopped manually.
    pub fn reset(&mut self) {
        self.candidate = None;
        self.tracked_app = None;
        self.last_seen_tracked = None;
    }

    /// Whether the detector is still actively tracking `source_app` (i.e. it has
    /// not yet timed out past `end_grace`).
    pub fn is_tracking(&self, source_app: &str) -> bool {
        self.tracked_app
            .as_deref()
            .is_some_and(|t| t.eq_ignore_ascii_case(source_app))
    }

    /// Advance the detector with the latest `pw-dump` input streams snapshot.
    ///
    /// When `can_notify` is `false` (for example while ordinary dictation is
    /// busy), candidate tracking continues but `MeetingDetected` is deferred
    /// without committing `tracked_app` until the daemon becomes idle.
    pub fn tick(
        &mut self,
        streams: &[DetectedStream],
        now: Instant,
        is_recording_auto_meeting: bool,
        can_notify: bool,
    ) -> Option<DetectorEvent> {
        let matched: Vec<String> = streams
            .iter()
            .filter_map(|s| match_watch_app(s, &self.watch_apps, self.self_pid))
            .collect();

        // 1. If we are tracking an already-notified, dismissed, or active meeting app:
        if let Some(ref tracked) = self.tracked_app.clone() {
            let still_present = matched.iter().any(|app| app.eq_ignore_ascii_case(tracked));
            if still_present {
                self.last_seen_tracked = Some(now);
                return None;
            }
            if let Some(last_seen) = self.last_seen_tracked {
                if now.saturating_duration_since(last_seen) >= self.end_grace {
                    let ended_app = tracked.clone();
                    self.tracked_app = None;
                    self.last_seen_tracked = None;
                    self.candidate = None;
                    if is_recording_auto_meeting {
                        return Some(DetectorEvent::MeetingEnded {
                            source_app: ended_app,
                        });
                    }
                }
            }
            return None;
        }

        // 2. Not tracking an app yet. If an auto-meeting is somehow active without tracked_app, skip.
        if is_recording_auto_meeting {
            return None;
        }

        // 3. Debounce candidate detection.
        let Some(first_match) = matched.into_iter().next() else {
            self.candidate = None;
            return None;
        };

        match &self.candidate {
            Some((cand_app, since)) if cand_app.eq_ignore_ascii_case(&first_match) => {
                if can_notify && now.saturating_duration_since(*since) >= self.debounce {
                    let app = cand_app.clone();
                    self.candidate = None;
                    self.tracked_app = Some(app.clone());
                    self.last_seen_tracked = Some(now);
                    return Some(DetectorEvent::MeetingDetected { source_app: app });
                }
            }
            _ => {
                self.candidate = Some((first_match, now));
            }
        }

        None
    }
}

/// Run `pw-dump` with a short timeout and parse running `Stream/Input/Audio` nodes.
pub async fn poll_running_input_streams() -> Result<Vec<DetectedStream>> {
    let output = tokio::time::timeout(
        Duration::from_secs(3),
        Command::new("pw-dump")
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .kill_on_drop(true)
            .output(),
    )
    .await
    .context("pw-dump timed out")?
    .context("executing pw-dump")?;

    if !output.status.success() {
        anyhow::bail!("pw-dump exited with status {}", output.status);
    }

    let stdout = String::from_utf8(output.stdout).context("pw-dump output is not valid UTF-8")?;
    parse_running_input_streams(&stdout)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_pw_dump() -> &'static str {
        r#"[
            {
                "id": 42,
                "type": "PipeWire:Interface:Node",
                "info": {
                    "state": "running",
                    "props": {
                        "media.class": "Stream/Input/Audio",
                        "node.name": "Chromium input",
                        "application.name": "Google Chrome",
                        "application.process.binary": "chrome",
                        "application.process.id": 12345
                    }
                }
            },
            {
                "id": 43,
                "type": "PipeWire:Interface:Node",
                "info": {
                    "state": "running",
                    "props": {
                        "media.class": "Stream/Input/Audio",
                        "node.name": "pw-record",
                        "application.name": "pw-record",
                        "application.process.binary": "pw-record",
                        "application.process.id": 99999
                    }
                }
            },
            {
                "id": 44,
                "type": "PipeWire:Interface:Node",
                "info": {
                    "state": "suspended",
                    "props": {
                        "media.class": "Stream/Input/Audio",
                        "node.name": "zoom",
                        "application.name": "zoom",
                        "application.process.binary": "zoom",
                        "application.process.id": 55555
                    }
                }
            },
            {
                "id": 45,
                "type": "PipeWire:Interface:Node",
                "info": {
                    "state": "running",
                    "props": {
                        "media.class": "Stream/Output/Audio",
                        "node.name": "Chromium",
                        "application.name": "Google Chrome",
                        "application.process.binary": "chrome",
                        "application.process.id": 12345
                    }
                }
            }
        ]"#
    }

    #[test]
    fn parses_only_running_input_streams() {
        let streams = parse_running_input_streams(sample_pw_dump()).unwrap();
        assert_eq!(streams.len(), 2);
        assert_eq!(streams[0].binary, "chrome");
        assert_eq!(streams[0].pid, Some(12345));
        assert_eq!(streams[1].binary, "pw-record");
    }

    #[test]
    fn excludes_self_pid_and_pw_record() {
        let streams = parse_running_input_streams(sample_pw_dump()).unwrap();
        let watch = vec!["chrome".to_string(), "pw-record".to_string()];

        assert_eq!(
            match_watch_app(&streams[0], &watch, 777),
            Some("chrome".to_string())
        );
        // Self PID excluded even if binary matches
        assert_eq!(match_watch_app(&streams[0], &watch, 12345), None);
        // pw-record always excluded
        assert_eq!(match_watch_app(&streams[1], &watch, 777), None);
    }

    #[test]
    fn debounce_detects_suppresses_duplicates_and_detects_end() {
        let streams = parse_running_input_streams(sample_pw_dump()).unwrap();
        let mut det = MeetingDetector::new(vec!["chrome".to_string()], 777, 8, 20);
        let t0 = Instant::now();

        // First sighting starts debounce
        assert_eq!(det.tick(&streams, t0, false, true), None);
        // 5s < 8s -> still waiting
        assert_eq!(
            det.tick(&streams, t0 + Duration::from_secs(5), false, true),
            None
        );
        // 8s -> detected!
        assert_eq!(
            det.tick(&streams, t0 + Duration::from_secs(8), false, true),
            Some(DetectorEvent::MeetingDetected {
                source_app: "chrome".to_string()
            })
        );
        // Subsequent ticks while still streaming -> no duplicate notification
        assert_eq!(
            det.tick(&streams, t0 + Duration::from_secs(12), true, false),
            None
        );

        // Stream disappears at t0 + 15s (last seen was t0 + 12s)
        // 19s after last_seen -> still within 20s grace
        assert_eq!(
            det.tick(&[], t0 + Duration::from_secs(31), true, false),
            None
        );
        // 20s after last_seen -> MeetingEnded!
        assert_eq!(
            det.tick(&[], t0 + Duration::from_secs(32), true, false),
            Some(DetectorEvent::MeetingEnded {
                source_app: "chrome".to_string()
            })
        );
    }

    #[test]
    fn dismissed_meeting_does_not_renotify_until_stream_ends() {
        let streams = parse_running_input_streams(sample_pw_dump()).unwrap();
        let mut det = MeetingDetector::new(vec!["chrome".to_string()], 777, 8, 20);
        let t0 = Instant::now();

        assert_eq!(det.tick(&streams, t0, false, true), None);
        assert_eq!(
            det.tick(&streams, t0 + Duration::from_secs(8), false, true),
            Some(DetectorEvent::MeetingDetected {
                source_app: "chrome".to_string()
            })
        );

        det.mark_dismissed("chrome", t0 + Duration::from_secs(9));
        // Still streaming -> never re-notifies
        assert_eq!(
            det.tick(&streams, t0 + Duration::from_secs(60), false, true),
            None
        );

        // Stream disappears for 20s -> suppression clears without emitting MeetingEnded
        assert_eq!(
            det.tick(&[], t0 + Duration::from_secs(80), false, true),
            None
        );

        // New meeting starts later -> detects cleanly after debounce
        assert_eq!(
            det.tick(&streams, t0 + Duration::from_secs(90), false, true),
            None
        );
        assert_eq!(
            det.tick(&streams, t0 + Duration::from_secs(98), false, true),
            Some(DetectorEvent::MeetingDetected {
                source_app: "chrome".to_string()
            })
        );
    }

    #[test]
    fn busy_daemon_defers_detection_until_idle() {
        let streams = parse_running_input_streams(sample_pw_dump()).unwrap();
        let mut det = MeetingDetector::new(vec!["chrome".to_string()], 777, 8, 20);
        let t0 = Instant::now();

        assert_eq!(det.tick(&streams, t0, false, false), None);
        // Debounce elapsed while daemon is busy -> deferred, tracked_app not committed
        assert_eq!(
            det.tick(&streams, t0 + Duration::from_secs(10), false, false),
            None
        );
        assert!(!det.is_tracking("chrome"));

        // Daemon returns to idle -> next tick emits immediately
        assert_eq!(
            det.tick(&streams, t0 + Duration::from_secs(11), false, true),
            Some(DetectorEvent::MeetingDetected {
                source_app: "chrome".to_string()
            })
        );
        assert!(det.is_tracking("chrome"));
    }

    #[test]
    fn stale_tracking_clears_after_end_grace() {
        let streams = parse_running_input_streams(sample_pw_dump()).unwrap();
        let mut det = MeetingDetector::new(vec!["chrome".to_string()], 777, 8, 20);
        let t0 = Instant::now();

        assert_eq!(det.tick(&streams, t0, false, true), None);
        assert!(det
            .tick(&streams, t0 + Duration::from_secs(8), false, true)
            .is_some());
        assert!(det.is_tracking("chrome"));

        // Stream disappears and end_grace elapses before user clicks Start
        assert_eq!(
            det.tick(&[], t0 + Duration::from_secs(28), false, true),
            None
        );
        assert!(!det.is_tracking("chrome"));
    }
}
