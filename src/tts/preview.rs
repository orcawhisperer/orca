//! A short-lived head start for local speech. During the trailing silence,
//! prepare one possible sentence in memory. Playback must still receive the
//! same sentence from the *final* turn. No playback or tools in this worker.
use super::{sanitize_for_speech, split_sentences, TtsAudio, TtsEngine};
use std::{cell::RefCell, future::Future, sync::Arc, time::Duration};
use tokio::{sync::oneshot, time::Instant};
use tokio_util::{sync::CancellationToken, task::AbortOnDropHandle};

tokio::task_local! {
    static PREVIEW: RefCell<Option<SpeechPreview>>;
}

struct Sentence {
    text: String,
    audio: oneshot::Receiver<TtsAudio>,
}

/// One in-flight computation owned by one wake capture. Dropping the
/// capture, resuming speech or cancelling playback aborts any pending work.
pub struct SpeechPreview {
    engine: Arc<dyn TtsEngine>,
    sentence: oneshot::Receiver<Sentence>,
    expires: Instant,
    resumed: CancellationToken,
    _worker: AbortOnDropHandle<()>,
}

impl SpeechPreview {
    /// The predictor is local-only and must not execute a proposed command.
    pub fn start(
        engine: Arc<dyn TtsEngine>,
        resumed: CancellationToken,
        predict: impl Future<Output = Option<String>> + Send + 'static,
    ) -> Self {
        let expires = Instant::now() + Duration::from_secs(3);
        let (send, sentence) = oneshot::channel();
        let stop = resumed.clone();
        let tts = Arc::clone(&engine);
        let worker = tokio::spawn(async move {
            let prepare = async move {
                let Some(reply) = predict.await else { return };
                let Some(first) = split_sentences(&reply).into_iter().next() else {
                    return;
                };
                let text = sanitize_for_speech(&first);
                if text.is_empty() || text.len() > 160 {
                    return;
                }
                let (ready, audio) = oneshot::channel();
                if send
                    .send(Sentence {
                        text: text.clone(),
                        audio,
                    })
                    .is_err()
                {
                    return;
                }
                if let Ok(pcm) = tts.synthesize(&text).await {
                    let _ = ready.send(pcm);
                }
            };
            tokio::select! {
                biased;
                _ = stop.cancelled() => {},
                _ = tokio::time::sleep_until(expires) => {},
                _ = prepare => {},
            }
        });
        Self {
            engine,
            sentence,
            expires,
            resumed,
            _worker: AbortOnDropHandle::new(worker),
        }
    }

    /// A task-local scope avoids a shared cache or any cross-turn lookup.
    pub async fn during<T>(preview: Option<Self>, turn: impl Future<Output = T>) -> T {
        PREVIEW.scope(RefCell::new(preview), turn).await
    }

    pub(super) fn take() -> Option<Self> {
        PREVIEW.try_with(RefCell::take).ok().flatten()
    }

    async fn matching(mut self, engine: &Arc<dyn TtsEngine>, text: &str) -> Option<TtsAudio> {
        // Never wait for a *guess*. Only join already-running synthesis of
        // the exact final sentence, with the exact same voice instance.
        let predicted = self.sentence.try_recv().ok()?;
        if predicted.text != text
            || !Arc::ptr_eq(engine, &self.engine)
            || Instant::now() >= self.expires
        {
            return None;
        }
        tokio::select! {
            biased;
            _ = self.resumed.cancelled() => None,
            _ = tokio::time::sleep_until(self.expires) => None,
            audio = predicted.audio => audio.ok(),
        }
    }
}

pub(super) async fn synthesize(
    preview: Option<SpeechPreview>,
    engine: &Arc<dyn TtsEngine>,
    text: &str,
) -> Result<TtsAudio, super::TtsError> {
    if let Some(preview) = preview {
        if let Some(audio) = preview.matching(engine, text).await {
            tracing::debug!("Matched prepared local speech");
            return Ok(audio);
        }
    }
    engine.synthesize(text).await
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tts::TtsError;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tokio::sync::Notify;

    #[derive(Default)]
    struct Counter {
        calls: AtomicUsize,
        ready: Notify,
    }

    #[async_trait::async_trait]
    impl TtsEngine for Counter {
        fn name(&self) -> &'static str {
            "test"
        }
        fn sample_rate_hz(&self) -> u32 {
            16000
        }
        async fn synthesize(&self, text: &str) -> Result<TtsAudio, TtsError> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            self.ready.notify_one();
            Ok(TtsAudio {
                pcm_i16: text.bytes().map(i16::from).collect(),
                sample_rate_hz: 16000,
            })
        }
    }

    async fn ready(counter: &Arc<Counter>, token: CancellationToken) -> SpeechPreview {
        let prepared = SpeechPreview::start(counter.clone(), token, async {
            Some("It's 4:59 PM.".into())
        });
        tokio::time::timeout(Duration::from_secs(2), counter.ready.notified())
            .await
            .unwrap();
        prepared
    }

    #[tokio::test]
    async fn scoped_to_one_sentence_one_engine_one_task() {
        let first = Arc::new(Counter::default());
        let engine: Arc<dyn TtsEngine> = first.clone();
        let prepared = ready(&first, CancellationToken::new()).await;
        SpeechPreview::during(Some(prepared), async {
            assert!(tokio::spawn(async { SpeechPreview::take().is_none() })
                .await
                .unwrap());
            let capture = SpeechPreview::take().expect("same task");
            assert!(SpeechPreview::take().is_none());
            let sound = synthesize(Some(capture), &engine, "It's 4:59 PM.")
                .await
                .unwrap();
            assert_eq!(sound.pcm_i16[0], i16::from(b'I'));
            assert_eq!(first.calls.load(Ordering::SeqCst), 1);
        })
        .await;
        assert!(SpeechPreview::take().is_none());
    }

    #[tokio::test]
    async fn final_words_voice_revocation_and_expiry_win_even_when_audio_is_ready() {
        for case in ["changed", "switched", "resumed", "expired"] {
            let first = Arc::new(Counter::default());
            let mut engine: Arc<dyn TtsEngine> = first.clone();
            let mut text = "It's 4:59 PM.";
            let token = CancellationToken::new();
            let mut p = ready(&first, token.clone()).await;
            match case {
                "changed" => text = "It's 5:00 PM.",
                "switched" => engine = Arc::new(Counter::default()),
                "resumed" => token.cancel(),
                "expired" => p.expires = Instant::now(),
                _ => unreachable!(),
            };
            assert!(p.matching(&engine, text).await.is_none(), "{case}");
        }
    }

    #[tokio::test]
    async fn pending_recognition_never_delays_a_verified_answer_and_is_aborted_on_drop() {
        let engine: Arc<dyn TtsEngine> = Arc::new(Counter::default());
        let (dropped, closed) = oneshot::channel::<()>();
        let p = SpeechPreview::start(Arc::clone(&engine), CancellationToken::new(), async move {
            let _hold = dropped;
            std::future::pending().await
        });
        let result = tokio::time::timeout(
            Duration::from_secs(1),
            synthesize(Some(p), &engine, "Final."),
        )
        .await
        .unwrap()
        .unwrap();
        assert_eq!(result.pcm_i16[0], i16::from(b'F'));
        assert!(tokio::time::timeout(Duration::from_secs(1), closed)
            .await
            .unwrap()
            .is_err());
    }
}
