//! Verify the packaged openWakeWord classifier locally. A high detector
//! confidence alone does not rule out similar names. Never write this extra
//! context to a WAV, put it in the ledger or send it to a remote recognizer.

use crate::asr::OnnxAsrEngine;
use crate::ort_runtime::InferenceRun;
use futures_util::future::{BoxFuture, Shared};
use futures_util::FutureExt;
use std::{fmt, sync::Arc, time::Duration};
use tokio::sync::Notify;
use tokio_util::sync::CancellationToken;

pub(super) const JARVIS: &str = "hey_jarvis_v0.1.onnx";
pub(super) const LOOKBACK_MS: u64 = 1600;
const PRIMARY_MS: usize = 1350;
const SAMPLES_PER_MS: usize = super::CAPTURE_SAMPLE_RATE_HZ as usize / 1000;
const AFTER_TRIGGER: usize = 256 * SAMPLES_PER_MS;

#[derive(Debug, PartialEq, Eq)]
enum Address {
    Absent,
    Direct,
    Linked,
}

fn address(text: &str) -> Address {
    let mut words = text
        .split(|c: char| c.is_whitespace() || ",.!?:;“”\"".contains(c))
        .filter(|s| !s.is_empty());
    for required in ["hey", "jarvis"] {
        if !words
            .next()
            .is_some_and(|w| w.eq_ignore_ascii_case(required))
        {
            return Address::Absent;
        }
    }
    // A longer surname can sound like "Jarvis and...". It can also be
    // a group address. Require agreement from both alternate crops.
    if words
        .next()
        .is_some_and(|w| w.eq_ignore_ascii_case("and") || w.eq_ignore_ascii_case("or"))
    {
        Address::Linked
    } else {
        Address::Direct
    }
}

/// A short crop can erase the start of "she said hey Jarvis". Check
/// for earlier sound relative to the address, independent of microphone
/// gain. Background noise can only require another check, never approve one.
fn earlier_sound(before: &[i16]) -> bool {
    let peak = |s: &[i16]| s.iter().map(|v| v.unsigned_abs() as u32).max().unwrap_or(0);
    let prefix = &before[..before.len().saturating_sub(1440 * SAMPLES_PER_MS)];
    let address = &before[before.len().saturating_sub(PRIMARY_MS * SAMPLES_PER_MS)..];
    let prior = peak(prefix);
    prior > 0 && prior * 8 >= peak(address)
}

fn verify(before: &[i16], mut recognize: impl FnMut(usize, usize) -> Address) -> bool {
    match recognize(PRIMARY_MS, AFTER_TRIGGER) {
        Address::Absent => false,
        Address::Direct if !earlier_sound(before) => true,
        Address::Linked if recognize(PRIMARY_MS, AFTER_TRIGGER / 2) != Address::Direct => false,
        _ => recognize(LOOKBACK_MS as usize, AFTER_TRIGGER) == Address::Direct,
    }
}

#[derive(Clone)]
pub(super) struct PhraseCheck {
    recognizer: Arc<OnnxAsrEngine>,
    state_change: Arc<Notify>,
    pending: Option<Shared<BoxFuture<'static, bool>>>,
}

impl fmt::Debug for PhraseCheck {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PhraseCheck").finish_non_exhaustive()
    }
}

impl PhraseCheck {
    pub(super) fn new(recognizer: Arc<OnnxAsrEngine>, state_change: Arc<Notify>) -> Self {
        Self {
            recognizer,
            state_change,
            pending: None,
        }
    }

    /// Run in parallel with command capture. The only result crossing the
    /// worker boundary is a boolean. Dropping the last handle cancels the graph.
    fn start(&self, before: &[i16], after: &[i16]) -> Shared<BoxFuture<'static, bool>> {
        let start = before
            .len()
            .saturating_sub(LOOKBACK_MS as usize * SAMPLES_PER_MS);
        let before = before[start..].to_vec();
        let after = after[..AFTER_TRIGGER].to_vec();
        let recognizer = Arc::clone(&self.recognizer);
        let (run, guard) = InferenceRun::owned();
        let worker = tokio::task::spawn_blocking(move || {
            verify(&before, |ms, tail| {
                if run.cancelled() {
                    return Address::Absent;
                }
                let mut samples =
                    before[before.len().saturating_sub(ms * SAMPLES_PER_MS)..].to_vec();
                samples.extend_from_slice(&after[..tail]);
                samples.resize(samples.len() + 160 * SAMPLES_PER_MS, 0);
                recognizer
                    .transcribe_short_local(&samples, &run)
                    .map_or(Address::Absent, |text| address(&text.transcript_raw))
            })
        });
        let deadline = tokio::time::Instant::now() + Duration::from_secs(4);
        async move {
            let _guard = guard;
            matches!(
                tokio::time::timeout_at(deadline, worker).await,
                Ok(Ok(true))
            )
        }
        .boxed()
        .shared()
    }

    pub(super) fn verified(&self) -> bool {
        self.pending
            .as_ref()
            .and_then(|check| check.clone().now_or_never())
            == Some(true)
    }

    /// Early frames can continue while recognition runs. A finished command
    /// or bare wake may only proceed on a positive result. A state change
    /// (mute, wake off, PTT, Escape) or a timeout discards pending audio.
    pub(super) async fn can_continue(
        &mut self,
        before: &[i16],
        after: &[i16],
        finished: bool,
        shutdown: &CancellationToken,
    ) -> bool {
        if after.len() < AFTER_TRIGGER {
            return !finished;
        }
        if self.pending.is_none() {
            self.pending = Some(self.start(before, after));
        }
        let Some(pending) = self.pending.as_ref() else {
            return false;
        };
        if !finished {
            return pending.clone().now_or_never().unwrap_or(true);
        }
        tokio::select! {
            biased;
            _ = shutdown.cancelled() => false,
            _ = self.state_change.notified() => false,
            accepted = pending.clone() => accepted,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn a_partial_or_interrupted_phrase_never_approves_a_command() {
        let recognizer = crate::asr::AsrEngine::new(Default::default()).local_recognizer();
        let mut check = PhraseCheck::new(recognizer, Arc::new(Notify::new()));
        let shutdown = CancellationToken::new();
        assert!(check.can_continue(&[], &[], false, &shutdown).await);
        assert!(!check.can_continue(&[], &[], true, &shutdown).await);
        check.pending = Some(futures_util::future::pending().boxed().shared());
        let speech = vec![123; AFTER_TRIGGER];
        assert!(check.can_continue(&[], &speech, false, &shutdown).await);
        let state_change = Arc::clone(&check.state_change);
        state_change.notify_one();
        assert!(!check.can_continue(&[], &speech, true, &shutdown).await);
        for accepted in [false, true] {
            check.pending = Some(futures_util::future::ready(accepted).boxed().shared());
            assert_eq!(
                check.can_continue(&[], &speech, true, &shutdown).await,
                accepted
            );
        }
        shutdown.cancel();
        assert!(!check.can_continue(&[], &speech, true, &shutdown).await);
    }

    #[test]
    fn only_an_unambiguous_address_can_proceed() {
        use Address::*;
        assert_eq!(address("Hey Jarvis and what?"), Linked);
        assert_eq!(address("Hey, Jarvis or Anna"), Linked);
        let mut samples = vec![0; LOOKBACK_MS as usize * SAMPLES_PER_MS];
        let end = samples.len() - 1;
        samples[end] = i16::MIN;
        assert!(!earlier_sound(&samples));
        assert!(verify(&samples, |ms, n| {
            assert_eq!((ms, n), (PRIMARY_MS, AFTER_TRIGGER));
            Direct
        }));
        samples[0] = i16::MAX;
        assert!(earlier_sound(&samples));
        for (answers, permitted) in [
            (vec![Absent], false),
            (vec![Direct, Absent], false),
            (vec![Direct, Linked], false),
            (vec![Direct, Direct], true),
            (vec![Linked, Absent], false),
            (vec![Linked, Direct, Linked], false),
            (vec![Linked, Direct, Direct], true),
        ] {
            let mut replies = answers.into_iter();
            assert_eq!(verify(&samples, |_, _| replies.next().unwrap()), permitted);
            assert!(replies.next().is_none());
        }
    }

    #[test]
    fn address_check_requires_both_words_at_the_start() {
        for text in ["Hey Jarvis", "Hey, JARVIS, what time?", "“Hey Jarvis!”"] {
            assert_eq!(address(text), Address::Direct);
        }
        for text in [
            "",
            "Hey",
            "Hey Travis",
            "Jarvis",
            "Hey Orca",
            "Hey Jarvison",
            "Hey JARVIS-like",
            "I said hey Jarvis",
        ] {
            assert_eq!(address(text), Address::Absent);
        }
    }
}
