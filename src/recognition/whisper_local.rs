use std::sync::{Arc, Mutex};

use anyhow::{Context, Result};
use async_trait::async_trait;
use whisper_rs::{
    FullParams, SamplingStrategy, WhisperContext, WhisperContextParameters, WhisperState,
};

use crate::audio::AudioData;
use crate::config::WhisperLocalConfig;

use super::SpeechRecognizer;

/// VRAM that must still be free after the model is loaded before the whisper
/// state is allocated on the GPU. The state needs about 0.7 GB for large-v3
/// (KV caches plus compute buffers); the rest is margin for other processes.
///
/// When ggml fails to allocate a compute buffer on the GPU it dereferences a
/// null buffer instead of returning an error, so the whole daemon dies with
/// SIGSEGV. This check is the only point where Koe can still choose the CPU.
const GPU_STATE_HEADROOM_BYTES: usize = 1024 * 1024 * 1024;

pub struct WhisperLocalRecognizer {
    /// Allocated once at load time and reused for every transcription, so no
    /// GPU allocation happens while dictating. The mutex also serializes
    /// concurrent callers (hotkey dictation and meeting transcription share
    /// this recognizer), which keeps VRAM use at a single state.
    state: Arc<Mutex<WhisperState>>,
    language: String,
    prompt_hint: Mutex<String>,
}

impl WhisperLocalRecognizer {
    pub fn new(config: &WhisperLocalConfig) -> Result<Self> {
        let model_path = shellexpand::tilde(&config.model_path);
        let path = std::path::Path::new(model_path.as_ref());

        if !path.exists() {
            anyhow::bail!(
                "Whisper model not found: {}. Download from https://huggingface.co/ggerganov/whisper.cpp",
                path.display()
            );
        }
        let path_str = path
            .to_str()
            .ok_or_else(|| anyhow::anyhow!("model path is not valid UTF-8"))?;

        tracing::info!("Loading whisper model: {}", path.display());
        let gpu_params = WhisperContextParameters::default();
        let (use_gpu, gpu_device) = (gpu_params.use_gpu, gpu_params.gpu_device);
        let ctx = WhisperContext::new_with_params(path_str, gpu_params)
            .context("failed to load whisper model")?;

        let ctx = if use_gpu {
            match gpu_free_bytes(gpu_device) {
                Some(free) if free < GPU_STATE_HEADROOM_BYTES => {
                    tracing::warn!(
                        "Only {} MiB of GPU memory is free after loading the model \
                         (need {} MiB for transcription); using the CPU instead. \
                         Another process (for example a local LLM) is probably using the GPU.",
                        free / (1024 * 1024),
                        GPU_STATE_HEADROOM_BYTES / (1024 * 1024),
                    );
                    drop(ctx);
                    let mut cpu_params = WhisperContextParameters::default();
                    cpu_params.use_gpu(false);
                    WhisperContext::new_with_params(path_str, cpu_params)
                        .context("failed to load whisper model on the CPU")?
                }
                Some(free) => {
                    tracing::info!(
                        "GPU memory free after loading the model: {} MiB",
                        free / (1024 * 1024)
                    );
                    ctx
                }
                // No GPU backend (CPU-only build or no device): whisper uses the CPU.
                None => ctx,
            }
        } else {
            ctx
        };

        let state = ctx.create_state().context("creating whisper state")?;

        Ok(Self {
            state: Arc::new(Mutex::new(state)),
            language: config.language.clone(),
            prompt_hint: Mutex::new(String::new()),
        })
    }
}

/// Free memory of the GPU whisper.cpp picks for `gpu_device`, using the same
/// selection rule as `whisper_backend_init_gpu` (count GPU and iGPU devices).
fn gpu_free_bytes(gpu_device: i32) -> Option<usize> {
    use whisper_rs_sys::{
        ggml_backend_dev_count, ggml_backend_dev_get, ggml_backend_dev_memory,
        ggml_backend_dev_type, ggml_backend_dev_type_GGML_BACKEND_DEVICE_TYPE_GPU as GPU,
        ggml_backend_dev_type_GGML_BACKEND_DEVICE_TYPE_IGPU as IGPU,
    };

    let target = usize::try_from(gpu_device).ok()?;
    let mut seen = 0usize;
    // SAFETY: the ggml device registry is initialized by loading the model and
    // these calls only read device properties.
    unsafe {
        for i in 0..ggml_backend_dev_count() {
            let dev = ggml_backend_dev_get(i);
            if dev.is_null() {
                continue;
            }
            let kind = ggml_backend_dev_type(dev);
            if kind != GPU && kind != IGPU {
                continue;
            }
            if seen == target {
                let (mut free, mut total) = (0usize, 0usize);
                ggml_backend_dev_memory(dev, &mut free, &mut total);
                return Some(free);
            }
            seen += 1;
        }
    }
    None
}

#[async_trait]
impl SpeechRecognizer for WhisperLocalRecognizer {
    fn set_prompt_hint(&self, hint: &str) {
        if let Ok(mut h) = self.prompt_hint.lock() {
            *h = hint.to_string();
        }
    }

    fn supports_live(&self) -> bool {
        true
    }

    async fn transcribe(&self, audio: &AudioData) -> Result<String> {
        let samples = audio.resample_to_16khz();

        if samples.is_empty() {
            return Ok(String::new());
        }

        let language = self.language.clone();
        let prompt_hint = self
            .prompt_hint
            .lock()
            .map(|h| h.clone())
            .unwrap_or_default();

        // whisper-rs is blocking, so run in a blocking thread.
        // The blocking task holds its own reference, so the state stays
        // alive even if this recognizer is dropped (config reload, shutdown).
        let state = Arc::clone(&self.state);
        let result = tokio::task::spawn_blocking(move || -> Result<String> {
            let mut state = state
                .lock()
                .map_err(|_| anyhow::anyhow!("whisper state lock poisoned"))?;
            let mut params = FullParams::new(SamplingStrategy::Greedy { best_of: 1 });

            params.set_language(Some(&language));
            params.set_print_special(false);
            params.set_print_progress(false);
            params.set_print_realtime(false);
            params.set_print_timestamps(false);
            params.set_suppress_blank(true);
            params.set_suppress_nst(true);
            // The state is reused, so drop the text decoded by the previous
            // call; otherwise it would leak into this utterance as context.
            params.set_no_context(true);

            if !prompt_hint.is_empty() {
                params.set_initial_prompt(&prompt_hint);
            }

            state
                .full(params, &samples)
                .map_err(|e| anyhow::anyhow!("whisper transcription failed: {}", e))?;

            let num_segments = state.full_n_segments();
            let mut text = String::new();
            for i in 0..num_segments {
                if let Some(segment) = state.get_segment(i) {
                    if let Ok(s) = segment.to_str() {
                        text.push_str(s);
                    }
                }
            }

            Ok(text.trim().to_string())
        })
        .await
        .context("whisper task panicked")??;

        tracing::debug!("Whisper transcription: {}", result);
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Runs against a real model:
    /// `KOE_WHISPER_TEST_MODEL=~/.local/share/koe/models/ggml-large-v3.bin
    ///  cargo test --release reused_state -- --ignored --nocapture`
    #[tokio::test]
    #[ignore = "needs a whisper model; set KOE_WHISPER_TEST_MODEL"]
    async fn reused_state_transcribes_repeatedly_and_concurrently() {
        let Ok(model_path) = std::env::var("KOE_WHISPER_TEST_MODEL") else {
            eprintln!("KOE_WHISPER_TEST_MODEL not set; skipping");
            return;
        };
        let recognizer = Arc::new(
            WhisperLocalRecognizer::new(&WhisperLocalConfig {
                model_path,
                language: "ja".into(),
            })
            .unwrap(),
        );
        let audio = AudioData {
            sample_rate: 16_000,
            samples: (0..16_000 * 2)
                .map(|i| 0.05 * (i as f32 * 440.0 * std::f32::consts::TAU / 16_000.0).sin())
                .collect(),
        };

        for _ in 0..3 {
            recognizer.transcribe(&audio).await.unwrap();
        }
        // Hotkey dictation and meeting transcription can call at the same time.
        let (a, b) = tokio::join!(recognizer.transcribe(&audio), recognizer.transcribe(&audio));
        a.unwrap();
        b.unwrap();
    }
}
