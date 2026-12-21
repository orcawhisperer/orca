//! Explicitly enabled, manual, time-bounded chat. No wake, tools, history or screen feed.
use super::*;
use crate::live::interactions::{self as wire, Decoder, Event};
use std::collections::VecDeque;
use tokio::time::{timeout, MissedTickBehavior};

const CAP: Duration = Duration::from_secs(180);
const TICK: Duration = Duration::from_millis(20);
const OUTPUT_TICK: usize = 24 * 2 * 20;
const MAX_QUEUE: usize = 24 * 2 * 250;

pub(super) fn eligible(p: &LiveBridgeParams) -> bool {
    p.config.runtime.duplex_preview
        && p.config.runtime.mode == RuntimeMode::Cloud
        && !p.single_turn
        && p.trigger_mode == TriggerMode::Ptt
}

fn allowed(p: &LiveBridgeParams) -> bool {
    !p.cancel.is_cancelled()
        && !p.shutdown.is_cancelled()
        && is_cloud_mode_active(p.runtime_mode_gate.as_ref())
}

async fn read_event(
    reader: &mut LiveWsReader,
    writer: &mut LiveWsWriter,
    decoder: &mut Decoder,
) -> Result<Event, LiveError> {
    let Some(frame) = reader.recv_event().await? else {
        return Ok(Event::Completed);
    };
    match frame {
        WsIncoming::Close { .. } => Ok(Event::Completed),
        WsIncoming::Ping(data) => {
            writer.send_pong(&data).await?;
            Ok(Event::Ignored)
        }
        frame => match decode_ws_json_frame(frame)? {
            Some(text) => decoder.parse(&text),
            None => Ok(Event::Ignored),
        },
    }
}

async fn handshake(key: &str) -> Result<(LiveWsReader, LiveWsWriter, Decoder), LiveError> {
    let socket = LiveWsClient::connect(wire::ENDPOINT, key, DEFAULT_CONNECT_TIMEOUT).await?;
    let (mut reader, mut writer) = socket.split();
    let mut decoder = Decoder::default();
    writer.send_text(&wire::create()).await?;
    loop {
        match read_event(&mut reader, &mut writer, &mut decoder).await? {
            Event::Created(_) => return Ok((reader, writer, decoder)),
            Event::Ignored | Event::Connected => (),
            _ => return Err(LiveError::Protocol("Duplex preview could not start".into())),
        }
    }
}

// Bound *time*, not the number of server frames. Omit stale audio after a jitter burst.
fn queue_audio(queue: &mut VecDeque<u8>, bytes: &[u8]) {
    let keep = MAX_QUEUE.saturating_sub(bytes.len()).min(queue.len());
    queue.drain(..queue.len() - keep);
    queue.extend(&bytes[bytes.len().saturating_sub(MAX_QUEUE)..]);
}

pub(super) async fn run(mut p: LiveBridgeParams) -> Result<LiveSessionOutcome, LiveError> {
    let cancelled = LiveSessionOutcome::UserCancelled { turns_completed: 0 };
    if !allowed(&p) {
        return Ok(cancelled);
    }
    if p.builtin_speaker.load(Ordering::Acquire) && !p.aec_active {
        return Err(LiveError::Audio(
            "Use headphones or enable echo cancellation for Duplex.".into(),
        ));
    }
    let (mut reader, mut writer, mut decoder) = tokio::select! {
        biased;
        _ = p.cancel.cancelled() => return Ok(cancelled),
        _ = p.shutdown.cancelled() => return Ok(cancelled),
        res = timeout(DEFAULT_SETUP_TIMEOUT, handshake(p.api_key.trim())) => res.map_err(|_| LiveError::SetupTimeout)??,
    };
    if !allowed(&p) {
        return Ok(cancelled);
    }
    let target = if p.aec_active {
        Some(ORCA_AEC_SOURCE_NODE)
    } else {
        p.config.audio.capture_target.as_deref()
    };
    let mut mic = LiveMicCapture::spawn(target)?;
    p.timing.mark(Stage::CaptureStart);
    let generation = p.ui.set_listening(p.ui_trigger);
    p.ui.duplex_caption(generation, wire::MODEL, true, "Duplex preview · voice only");
    let mut level = AudioLevelWriter::new(p.level_path.clone());
    let mut player = LiveAudioPlayer::new(
        p.config.audio.playback_target.clone(),
        Arc::clone(&p.speaking_flag),
        p.level_path.clone(),
    );
    if let Some(done) = p.on_setup_complete.take() {
        let _ = done.send(());
    }
    let idle = Duration::from_secs(p.config.runtime.effective_live_idle_timeout_secs().min(45));
    let mut turns = 0u32;
    let result = {
        // A blocked write must never prevent Escape, shutdown or the duration limit.
        let stream = async {
            for chunk in p.initial_pcm.chunks(3200) {
                if !allowed(&p) {
                    return Ok(LiveCloseReason::UserCancelled);
                }
                writer.send_text(&wire::audio(chunk)).await?;
            }
            let mut last_speech = Instant::now();
            let mut last_send = Instant::now();
            let mut input = Vec::with_capacity(3200);
            let mut output = VecDeque::with_capacity(MAX_QUEUE);
            let mut clock = tokio::time::interval(TICK);
            clock.set_missed_tick_behavior(MissedTickBehavior::Skip);
            loop {
                if !allowed(&p) {
                    return Ok(LiveCloseReason::UserCancelled);
                }
                tokio::select! {
                    _ = clock.tick() => {
                        if last_speech.elapsed() >= idle { return Ok(LiveCloseReason::IdleTimeout); }
                        let speaker = p.builtin_speaker.load(Ordering::Acquire);
                        if speaker && !p.aec_active { return Err(LiveError::Audio("Duplex stopped after audio route change.".into())); }
                        player.soften_speaker = speaker;
                        if !output.is_empty() {
                            let bytes: Vec<_> = output.drain(..OUTPUT_TICK.min(output.len())).collect();
                            player.write_pcm_bytes(&bytes, &mut level).await?;
                        }
                        if last_send.elapsed() >= Duration::from_millis(240) {
                            if !allowed(&p) { return Ok(LiveCloseReason::UserCancelled); }
                            input.resize(3840, 0);
                            writer.send_text(&wire::audio(&input)).await?;
                            input.clear();
                            last_send = Instant::now();
                        }
                    }
                    frame = mic.next_frame() => {
                        let Some(pcm) = frame? else { return Err(LiveError::Audio("Duplex microphone closed".into())); };
                        if !allowed(&p) { return Ok(LiveCloseReason::UserCancelled); }
                        level.push_samples(&pcm);
                        input.extend_from_slice(&pcm);
                        if input.len() >= 1600 {
                            writer.send_text(&wire::audio(&input)).await?;
                            input.clear();
                            last_send = Instant::now();
                        }
                    }
                    event = read_event(&mut reader, &mut writer, &mut decoder) => {
                        match event? {
                            Event::Audio(bytes) => queue_audio(&mut output, &bytes),
                            Event::Transcript { user, text, final_text } => {
                                if text.trim().is_empty() { continue; }
                                last_speech = Instant::now();
                                if final_text && user {
                                    turns = turns.saturating_add(1);
                                    if crate::duplex::is_explicit_disable_conversation_mode_phrase(&text) {
                                        return Ok(LiveCloseReason::ConversationDisabled);
                                    }
                                    if crate::duplex::is_conversation_exit_phrase(&text) {
                                        return Ok(LiveCloseReason::ExitPhrase);
                                    }
                                }
                                if !p.config.ledger.privacy_mode {
                                    p.ui.duplex_caption(generation, wire::MODEL, user, &text);
                                }
                            }
                            Event::Cancelled | Event::Completed => return Ok(LiveCloseReason::RemoteClosed {
                                code: None, reason: "Duplex preview ended".into(),
                            }),
                            Event::Reconnect => return Err(LiveError::Protocol("Duplex maintenance. Start a fresh preview.".into())),
                            Event::Connected | Event::Created(_) | Event::Ignored => (),
                        }
                    }
                }
            }
        };
        tokio::select! {
            biased;
            _ = p.cancel.cancelled() => Ok(LiveCloseReason::UserCancelled),
            _ = p.shutdown.cancelled() => Ok(LiveCloseReason::UserCancelled),
            res = timeout(CAP, stream) => res.unwrap_or(Ok(LiveCloseReason::IdleTimeout)),
        }
    };
    player.stop_immediate(&mut level).await;
    mic.stop_and_reap().await;
    p.timing.mark(Stage::CaptureStopped);
    p.ui.transition_to_idle_if_gen(generation);
    let closing = match result {
        Ok(LiveCloseReason::UserCancelled) | Err(_) => wire::cancel(),
        _ => wire::complete(),
    };
    let _ = timeout(Duration::from_millis(300), async {
        if writer.send_text(&closing).await.is_ok() {
            while let Ok(evt) = read_event(&mut reader, &mut writer, &mut decoder).await {
                if matches!(evt, Event::Completed | Event::Cancelled) {
                    break;
                }
            }
        }
        let _ = writer.send_close(1000, "finished").await;
    })
    .await;
    Ok(LiveSessionOutcome::from_close_reason(result?, turns))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn jitter_buffer_is_bounded_by_audio_time_and_retains_latest_samples() {
        let mut queue = VecDeque::new();
        queue_audio(&mut queue, &vec![1; MAX_QUEUE + 200]);
        queue_audio(&mut queue, &vec![2; OUTPUT_TICK]);
        assert_eq!(queue.len(), MAX_QUEUE);
        assert_eq!(queue.front(), Some(&1));
        assert_eq!(queue.back(), Some(&2));
        assert_eq!(queue.iter().filter(|&&n| n == 2).count(), OUTPUT_TICK);
    }
}
