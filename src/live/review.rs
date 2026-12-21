//! Short local replies to a single verified post review. The tap only exists
//! inside the browser call that owns this Live mic. It cannot open a recorder.
use crate::asr::OnnxAsrEngine;
use crate::duplex::VadDetector;
use crate::types::Config;
use crate::wake::SileroVadSession;
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::sync::mpsc;

tokio::task_local! {
    pub(super) static REVIEW_MIC: ReviewMic;
}

#[derive(Clone)]
pub(super) struct ReviewMic {
    tap: Arc<Mutex<Option<ReviewTap>>>,
    vad: Arc<Mutex<SileroVadSession>>,
    asr: Arc<OnnxAsrEngine>,
}

// Separate mic ownership from answer validity. On failure, local input
// stays muted for the rest of the on-screen review, even for async tools.
struct ReviewTap {
    tx: Option<mpsc::Sender<Vec<i16>>>,
}

impl ReviewTap {
    fn feed(&mut self, pcm: &[i16], unsafe_route: bool) {
        if let Some(tx) = self.tx.as_ref() {
            if unsafe_route || tx.try_send(pcm.to_vec()).is_err() {
                // Wake the receiver immediately, even with no further audio.
                self.tx = None;
            }
        }
    }
}

impl ReviewMic {
    pub(super) fn new(cfg: &Config, vad: Option<Arc<Mutex<SileroVadSession>>>) -> Option<Self> {
        if !cfg.browser.voice_post_review {
            return None;
        }
        let root = &cfg.asr.models_dir;
        let dedicated = root.join("reviews");
        let engine = OnnxAsrEngine::new(
            if dedicated.is_dir() {
                dedicated
            } else {
                root.clone()
            },
            cfg.asr.ort_dylib_path.clone(),
            30,
            1,
        );
        engine.is_installed().then_some(Self {
            tap: Arc::default(),
            vad: vad?,
            asr: Arc::new(engine),
        })
    }

    /// A dropped frame can lose a negation. Invalidate the whole answer on
    /// backpressure or playback, and never wait for inference on the audio loop.
    pub(super) fn intercept(&self, pcm: &[i16], unsafe_route: bool) -> bool {
        let mut slot = self.tap.lock().unwrap_or_else(|e| e.into_inner());
        let Some(tap) = slot.as_mut() else {
            return false;
        };
        tap.feed(pcm, unsafe_route);
        true
    }
}

/// Dropping a pending review stops the local audio tap synchronously.
pub struct PostListener {
    mic: ReviewMic,
    audio: mpsc::Receiver<Vec<i16>>,
}

impl Drop for PostListener {
    fn drop(&mut self) {
        let mut slot = self.mic.tap.lock().unwrap_or_else(|e| e.into_inner());
        // Only this owner can remove its tap. Failed taps stay reserved.
        slot.take();
    }
}

impl PostListener {
    /// Unavailable outside a live, mic-open browser action, including IPC, URL
    /// approvals and text requests. Only one approval can ever own the tap.
    pub fn begin() -> Option<Self> {
        let mic = REVIEW_MIC.try_with(Clone::clone).ok()?;
        let (tx, audio) = mpsc::channel(100);
        {
            let mut slot = mic.tap.lock().ok()?;
            if slot.is_some() {
                return None;
            }
            *slot = Some(ReviewTap { tx: Some(tx) });
        }
        Some(Self { mic, audio })
    }

    fn accepting(&self) -> bool {
        self.mic
            .tap
            .lock()
            .is_ok_and(|slot| slot.as_ref().is_some_and(|tap| tap.tx.is_some()))
    }

    pub async fn listen(&mut self) -> Option<bool> {
        let answer = tokio::time::timeout(Duration::from_secs(10), self.capture())
            .await
            .ok()
            .flatten();
        // Seal the input under the same lock as the producer. Reject late
        // audio rather than accepting a partial "yes" over a correction.
        let mut slot = self.mic.tap.lock().ok()?;
        let valid = slot.as_mut()?.tx.take().is_some() && self.audio.is_empty();
        self.audio.close();
        if valid {
            answer
        } else {
            None
        }
    }

    async fn capture(&mut self) -> Option<bool> {
        let mut vad = VadDetector::silero_only(self.mic.vad.clone());
        // All capture frames are 32 ms. Discard the notification chime and
        // require quiet before onset. Keep 192 ms of lead-in for clipped words.
        let mut samples = Vec::new();
        let mut spoken = 0;
        let mut quiet = 0;
        for index in 0..250 {
            let frame = self.audio.recv().await?;
            if !self.accepting() {
                return None;
            }
            if index < 10 {
                continue;
            }
            let score = vad.score_frame(frame.clone()).await;
            if score >= 0.55 {
                if spoken == 0 && quiet < 3 {
                    return None;
                }
                spoken += 1;
                quiet = 0;
            } else {
                quiet += 1;
            }
            if spoken == 0 && samples.len() >= 6 * frame.len() {
                samples.drain(..frame.len());
            }
            samples.extend(frame);
            if samples.len() > 4 * 16000 {
                return None;
            }
            if spoken >= 4 && quiet >= 32 {
                // User has finished the entire answer. A prefix of a longer
                // utterance must never count, even when the prefix is "yes".
                let engine = self.mic.asr.clone();
                let answer =
                    tokio::task::spawn_blocking(move || engine.transcribe_review(&samples))
                        .await
                        .ok()?
                        .ok()?;
                while let Ok(extra) = self.audio.try_recv() {
                    if vad.score_frame(extra).await >= 0.4 {
                        return None;
                    }
                }
                if !self.accepting() {
                    return None;
                }
                return parse_reply(&answer.transcript_raw);
            }
        }
        None
    }
}

fn parse_reply(reply: &str) -> Option<bool> {
    let normalized = reply
        .trim()
        .trim_end_matches(['.', '!'])
        .replace(',', " ")
        .to_ascii_lowercase();
    match normalized.split_whitespace().collect::<Vec<_>>().as_slice() {
        ["yes", "publish"] | ["yes", "publish", "it"] | ["yes", "post", "it"] => Some(true),
        ["no"] | ["cancel"] | ["stop"] | ["don't", "post"] => Some(false),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_dropped_review_frame_or_playback_invalidates_all_remaining_audio() {
        for unsafe_route in [false, true] {
            let (tx, mut audio) = mpsc::channel(1);
            let mut tap = ReviewTap { tx: Some(tx) };
            tap.feed(&[1], false);
            if unsafe_route {
                assert_eq!(audio.try_recv().unwrap(), vec![1]);
            }
            tap.feed(&[2], unsafe_route);
            assert!(tap.tx.is_none());
            if !unsafe_route {
                assert_eq!(audio.try_recv().unwrap(), vec![1]);
            }
            tap.feed(&[3], false);
            assert!(audio.try_recv().is_err());
        }
    }

    #[tokio::test]
    #[ignore = "requires local Silero and Moonshine models and synthetic 16 kHz PCM cases"]
    async fn local_review_audio() {
        let mut cfg = Config::default();
        let dir = std::path::PathBuf::from(std::env::var_os("ORCA_REVIEW_FIXTURES").unwrap());
        cfg.asr.models_dir = dir.join("moonshine");
        cfg.browser.voice_post_review = true;
        let vad = crate::wake::try_load_silero_vad(&cfg.wake.models_dir, &cfg.wake.ort_dylib_path)
            .unwrap();
        let mic = ReviewMic::new(&cfg, Some(Arc::new(Mutex::new(vad)))).unwrap();
        for (file, target) in [
            ("publish", Some(true)),
            ("cancel", Some(false)),
            ("correction", None),
        ] {
            let bytes = std::fs::read(dir.join(format!("{file}.pcm"))).unwrap();
            let audio = crate::audio::le_bytes_to_i16_vec(&bytes);
            let mut frames = vec![0; 16000];
            frames.extend_from_slice(&audio);
            frames.extend_from_slice(&[0; 32000]);
            let mut listener = REVIEW_MIC
                .scope(mic.clone(), async { PostListener::begin().unwrap() })
                .await;
            let feed = async {
                for frame in frames.as_chunks::<512>().0 {
                    if !mic.intercept(frame, false) {
                        break;
                    }
                    tokio::time::sleep(Duration::from_millis(12)).await;
                }
            };
            let (answer, _) = tokio::join!(listener.listen(), feed);
            assert_eq!(answer, target, "{file}");
            assert!(mic.intercept(&[0; 512], false));
            assert!(!listener.accepting());
            drop(listener);
            assert!(!mic.intercept(&[0; 512], false));
        }
    }

    #[test]
    fn review_requires_an_exact_whole_answer_and_an_active_browser_call() {
        assert!(PostListener::begin().is_none());
        for reply in ["Yes, publish!", "Yes publish it.", "yes, post it"] {
            assert_eq!(parse_reply(reply), Some(true));
        }
        for reply in ["Cancel", "no.", "Stop!"] {
            assert_eq!(parse_reply(reply), Some(false));
        }
        for reply in [
            "Yes",
            "Yes, but change it",
            "Yes, publish it tomorrow",
            "Yes, publish it, wait",
            "Orca says yes, publish",
            "Yes publish?",
            "",
            "Publish",
        ] {
            assert_eq!(parse_reply(reply), None);
        }
    }
}
