use anyhow::{Context, Result};
use std::collections::VecDeque;
use std::process::Stdio;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use tokio::io::AsyncReadExt;
use tokio::process::Command;
use tokio::sync::{mpsc, watch};

use super::writer::Speaker;
use crate::audio::AudioData;

pub const SAMPLE_RATE: u32 = 16_000;
/// Frame granularity for chunking (200 ms = 3,200 samples = 12,800 bytes of f32).
const FRAME_SAMPLES: usize = (SAMPLE_RATE as usize) / 5;
/// Pre-roll kept before speech onset so word starts are not clipped (400 ms = 2 frames).
const PREROLL_FRAMES: usize = 2;
/// Default RMS energy gate for cheap silence pre-filtering (approx -44 dBFS).
const DEFAULT_RMS_THRESHOLD: f32 = 0.006;

#[derive(Debug, Clone)]
pub struct AudioChunk {
    pub speaker: Speaker,
    pub start_sec: f64,
    pub end_sec: f64,
    pub audio: AudioData,
}

/// Stateful per-channel utterance chunker operating on fixed 16 kHz mono f32 frames.
pub struct UtteranceChunker {
    speaker: Speaker,
    sample_rate: u32,
    rms_threshold: f32,
    silence_split_samples: usize,
    max_chunk_samples: usize,
    min_chunk_samples: usize,
    total_samples: u64,
    preroll: VecDeque<Vec<f32>>,
    active_samples: Vec<f32>,
    active_start_sample: u64,
    trailing_silence_samples: usize,
    in_speech: bool,
}

impl UtteranceChunker {
    pub fn new(
        speaker: Speaker,
        silence_split_ms: u64,
        max_chunk_sec: u64,
        min_chunk_ms: u64,
    ) -> Self {
        let sr = SAMPLE_RATE as u64;
        Self {
            speaker,
            sample_rate: SAMPLE_RATE,
            rms_threshold: DEFAULT_RMS_THRESHOLD,
            silence_split_samples: ((silence_split_ms.max(200) * sr) / 1000) as usize,
            max_chunk_samples: (max_chunk_sec.max(2) * sr) as usize,
            min_chunk_samples: ((min_chunk_ms.max(100) * sr) / 1000) as usize,
            total_samples: 0,
            preroll: VecDeque::with_capacity(PREROLL_FRAMES + 1),
            active_samples: Vec::new(),
            active_start_sample: 0,
            trailing_silence_samples: 0,
            in_speech: false,
        }
    }

    /// Push a slice of 16 kHz mono f32 samples and emit any completed utterance chunk.
    pub fn push_frame(&mut self, frame: &[f32]) -> Option<AudioChunk> {
        if frame.is_empty() {
            return None;
        }
        let frame_start = self.total_samples;
        self.total_samples += frame.len() as u64;
        let active = rms(frame) >= self.rms_threshold;

        if !self.in_speech {
            if active {
                self.in_speech = true;
                self.trailing_silence_samples = 0;
                let preroll_len: usize = self.preroll.iter().map(Vec::len).sum();
                self.active_start_sample = frame_start.saturating_sub(preroll_len as u64);
                self.active_samples.clear();
                for prev in self.preroll.drain(..) {
                    self.active_samples.extend_from_slice(&prev);
                }
                self.active_samples.extend_from_slice(frame);
            } else {
                if self.preroll.len() >= PREROLL_FRAMES {
                    self.preroll.pop_front();
                }
                self.preroll.push_back(frame.to_vec());
            }
            return None;
        }

        // Currently inside a speech utterance.
        self.active_samples.extend_from_slice(frame);
        if active {
            self.trailing_silence_samples = 0;
        } else {
            self.trailing_silence_samples += frame.len();
        }

        if self.active_samples.len() >= self.max_chunk_samples
            || self.trailing_silence_samples >= self.silence_split_samples
        {
            return self.finalize_active();
        }
        None
    }

    /// Flush any remaining speech buffer when recording stops.
    pub fn flush(&mut self) -> Option<AudioChunk> {
        if !self.in_speech {
            return None;
        }
        self.finalize_active()
    }

    fn finalize_active(&mut self) -> Option<AudioChunk> {
        self.in_speech = false;
        self.trailing_silence_samples = 0;
        let samples = std::mem::take(&mut self.active_samples);
        if samples.len() < self.min_chunk_samples {
            return None;
        }
        let sr = self.sample_rate as f64;
        let start_sec = self.active_start_sample as f64 / sr;
        let end_sec = (self.active_start_sample + samples.len() as u64) as f64 / sr;
        Some(AudioChunk {
            speaker: self.speaker,
            start_sec,
            end_sec,
            audio: AudioData {
                samples,
                sample_rate: self.sample_rate,
            },
        })
    }
}

fn rms(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let sum_sq: f64 = samples.iter().map(|&s| (s as f64) * (s as f64)).sum();
    (sum_sq / samples.len() as f64).sqrt() as f32
}

/// Build the `pw-record` argument list for a channel.
pub fn build_pw_record_args(speaker: Speaker, target: Option<&str>) -> Vec<String> {
    let mut args = vec![
        "--raw".to_string(),
        format!("--rate={}", SAMPLE_RATE),
        "--channels=1".to_string(),
        "--format=f32".to_string(),
    ];
    if let Some(t) = target.map(str::trim).filter(|s| !s.is_empty()) {
        args.push("--target".to_string());
        args.push(t.to_string());
    }
    if speaker == Speaker::Others {
        args.push("-P".to_string());
        args.push("{ stream.capture.sink=true }".to_string());
    }
    args.push("-".to_string());
    args
}

/// Spawn a `pw-record` capture task that reads 16 kHz mono f32 PCM and emits
/// utterance chunks until `stop_rx` signals `true` or the process exits.
pub struct CaptureOptions {
    pub speaker: Speaker,
    pub target: Option<String>,
    pub silence_split_ms: u64,
    pub max_chunk_sec: u64,
    pub min_chunk_ms: u64,
}

pub fn spawn_channel_capture(
    opts: CaptureOptions,
    chunk_tx: mpsc::Sender<AudioChunk>,
    mut stop_rx: watch::Receiver<bool>,
    active_channels: Arc<AtomicUsize>,
    capture_error: Arc<Mutex<Option<String>>>,
) -> Result<tokio::task::JoinHandle<()>> {
    let CaptureOptions {
        speaker,
        target,
        silence_split_ms,
        max_chunk_sec,
        min_chunk_ms,
    } = opts;
    let args = build_pw_record_args(speaker, target.as_deref());
    let mut child = Command::new("pw-record")
        .args(&args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .kill_on_drop(true)
        .spawn()
        .with_context(|| {
            format!(
                "spawning pw-record for {:?} (ensure pipewire-bin is installed)",
                speaker
            )
        })?;

    let mut stdout = child
        .stdout
        .take()
        .context("taking stdout from pw-record")?;

    active_channels.fetch_add(1, Ordering::AcqRel);

    let handle = tokio::spawn(async move {
        let mut unexpected_reason: Option<String> = None;
        let mut chunker =
            UtteranceChunker::new(speaker, silence_split_ms, max_chunk_sec, min_chunk_ms);
        let frame_bytes = FRAME_SAMPLES * std::mem::size_of::<f32>();
        let mut raw_buf = vec![0u8; frame_bytes];
        let mut carry = Vec::<u8>::with_capacity(frame_bytes);
        let mut samples = Vec::<f32>::with_capacity(FRAME_SAMPLES);

        loop {
            if *stop_rx.borrow() {
                break;
            }
            let read_res = tokio::select! {
                _ = stop_rx.changed() => {
                    if *stop_rx.borrow() {
                        break;
                    }
                    continue;
                }
                res = stdout.read(&mut raw_buf) => res,
            };

            match read_res {
                Ok(0) => {
                    if !*stop_rx.borrow() {
                        unexpected_reason = Some(format!(
                            "pw-record ({:?}) exited unexpectedly (EOF)",
                            speaker
                        ));
                    } else {
                        tracing::debug!("pw-record ({:?}) reached EOF", speaker);
                    }
                    break;
                }
                Ok(n) => {
                    carry.extend_from_slice(&raw_buf[..n]);
                    while carry.len() >= frame_bytes {
                        samples.clear();
                        for chunk in carry[..frame_bytes].chunks_exact(4) {
                            let val = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                            samples.push(if val.is_finite() { val } else { 0.0 });
                        }
                        carry.drain(..frame_bytes);
                        if let Some(utterance) = chunker.push_frame(&samples) {
                            if chunk_tx.send(utterance).await.is_err() {
                                break;
                            }
                        }
                    }
                }
                Err(e) => {
                    if !*stop_rx.borrow() {
                        unexpected_reason =
                            Some(format!("pw-record ({:?}) read error: {}", speaker, e));
                    }
                    tracing::warn!("pw-record ({:?}) read error: {}", speaker, e);
                    break;
                }
            }
        }

        // Process any partial tail samples remaining in `carry`.
        let aligned = (carry.len() / 4) * 4;
        if aligned > 0 {
            samples.clear();
            for chunk in carry[..aligned].chunks_exact(4) {
                let val = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                samples.push(if val.is_finite() { val } else { 0.0 });
            }
            if let Some(utterance) = chunker.push_frame(&samples) {
                let _ = chunk_tx.send(utterance).await;
            }
        }

        if let Some(final_chunk) = chunker.flush() {
            let _ = chunk_tx.send(final_chunk).await;
        }

        if *stop_rx.borrow() {
            let _ = child.kill().await;
            let _ = child.wait().await;
            tracing::debug!("pw-record ({:?}) stopped cleanly", speaker);
        } else {
            let status = child.wait().await;
            let reason = match (unexpected_reason, status) {
                (Some(r), Ok(st)) => format!("{} (status: {})", r, st),
                (Some(r), Err(e)) => format!("{} (wait err: {})", r, e),
                (None, Ok(st)) => format!("pw-record ({:?}) exited unexpectedly: {}", speaker, st),
                (None, Err(e)) => format!("pw-record ({:?}) wait error: {}", speaker, e),
            };
            tracing::error!("{}", reason);
            if let Ok(mut guard) = capture_error.lock() {
                if guard.is_none() {
                    *guard = Some(reason);
                }
            }
        }
        active_channels.fetch_sub(1, Ordering::AcqRel);
    });

    Ok(handle)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn silence_frame() -> Vec<f32> {
        vec![0.0; FRAME_SAMPLES]
    }

    fn tone_frame(amplitude: f32) -> Vec<f32> {
        vec![amplitude; FRAME_SAMPLES]
    }

    #[test]
    fn silence_emits_nothing() {
        let mut chunker = UtteranceChunker::new(Speaker::Me, 1200, 25, 400);
        for _ in 0..20 {
            assert!(chunker.push_frame(&silence_frame()).is_none());
        }
        assert!(chunker.flush().is_none());
    }

    #[test]
    fn speech_followed_by_silence_emits_chunk_with_preroll() {
        let mut chunker = UtteranceChunker::new(Speaker::Me, 600, 25, 400);
        // 3 frames (0.6s) silence
        for _ in 0..3 {
            assert!(chunker.push_frame(&silence_frame()).is_none());
        }
        // 4 frames (0.8s) speech
        for _ in 0..4 {
            assert!(chunker.push_frame(&tone_frame(0.1)).is_none());
        }
        // 2 frames silence (< 600ms)
        assert!(chunker.push_frame(&silence_frame()).is_none());
        assert!(chunker.push_frame(&silence_frame()).is_none());
        // 3rd silence frame hits 600ms -> emits chunk
        let chunk = chunker
            .push_frame(&silence_frame())
            .expect("chunk should be emitted after trailing silence");
        assert_eq!(chunk.speaker, Speaker::Me);
        // Preroll kept 2 frames (0.4s) before speech onset at 0.6s -> start at 0.2s
        assert!((chunk.start_sec - 0.2).abs() < 1e-6);
        assert!(chunk.end_sec > 1.8);
    }

    #[test]
    fn continuous_speech_splits_at_max_chunk_sec() {
        let mut chunker = UtteranceChunker::new(Speaker::Others, 1200, 2, 400);
        let mut emitted = None;
        for _ in 0..10 {
            if let Some(c) = chunker.push_frame(&tone_frame(0.2)) {
                emitted = Some(c);
                break;
            }
        }
        let chunk = emitted.expect("should force split at 2s");
        assert_eq!(chunk.speaker, Speaker::Others);
        assert_eq!(chunk.audio.samples.len(), (SAMPLE_RATE * 2) as usize);
    }

    #[test]
    fn short_blip_below_min_chunk_is_dropped_on_flush() {
        let mut chunker = UtteranceChunker::new(Speaker::Me, 1200, 25, 400);
        // Single 200ms frame (< 400ms min)
        assert!(chunker.push_frame(&tone_frame(0.1)).is_none());
        assert!(chunker.flush().is_none());
    }

    #[test]
    fn test_build_pw_record_args() {
        let mic = build_pw_record_args(Speaker::Me, None);
        assert!(mic.contains(&"--raw".to_string()));
        assert!(!mic.iter().any(|a| a.contains("stream.capture.sink")));

        let sys = build_pw_record_args(Speaker::Others, Some("my_sink"));
        assert!(sys.contains(&"--target".to_string()));
        assert!(sys.contains(&"my_sink".to_string()));
        assert!(sys.iter().any(|a| a.contains("stream.capture.sink=true")));
    }
}
