//! Audio-only Gemini Live Interactions WebSocket adapter. This is a separate
//! protocol from BidiGenerateContent. No tools, video, saved sessions or audio
//! history. See <https://aistudio.google.com/docs/live-api/live-interactions>
//! and <https://aistudio.google.com/docs/live-api/duplex>.

use std::collections::HashMap;

use serde_json::{json, Value};

use super::protocol::{decode_base64, LIVE_INPUT_MIME_TYPE};
use super::LiveError;
use crate::audio::i16_slice_to_le_bytes;
use crate::codec::encode_base64;

pub(super) const ENDPOINT: &str =
    "wss://generativelanguage.googleapis.com/v1beta/interactions/live";
pub(super) const MODEL: &str = "gemini-live-duplex-1";

/// API credentials belong only in the WebSocket handshake header.
pub(super) fn create() -> String {
    json!({
        "event_type": "interaction.create",
        "model": MODEL,
        "store": false,
        "system_instruction": "You are Orca in a voice-only conversation. Wait for the user to speak. Keep replies concise and natural. Yield promptly when the user interrupts. A brief acknowledgment like mm-hmm lets you continue. Keep track of corrections and return to unfinished ideas after a detour. You have no screen, action tools or desktop access in this session. Never claim to have taken an action.",
        "generation_config": {
            "thinking_level": "low",
            "speech_config": [{"voice": "Fola", "language": "en-US"}],
            "audio_config": { "input_stream": LIVE_INPUT_MIME_TYPE }
        }
    }).to_string()
}

/// Continuous mono 16 kHz S16_LE. Send zero PCM at real-time cadence during silence.
pub(super) fn audio(pcm: &[i16]) -> String {
    json!({
        "event_type": "input.audio.append",
        "data": encode_base64(&i16_slice_to_le_bytes(pcm))
    })
    .to_string()
}

pub(super) fn complete() -> String {
    json!({"event_type":"interaction.complete"}).to_string()
}

pub(super) fn cancel() -> String {
    json!({"event_type":"interaction.cancel"}).to_string()
}

/// Avoid Debug. Events can carry microphone transcripts and playback audio.
#[derive(PartialEq, Eq)]
pub(super) enum Event {
    Created(String),
    Connected,
    Audio(Vec<u8>),
    /// Replace the current speaker caption in place. A final transcript
    /// closes that caption only. It is never an authorization or turn boundary.
    Transcript {
        user: bool,
        text: String,
        final_text: bool,
    },
    Reconnect,
    Completed,
    Cancelled,
    Ignored,
}

#[derive(Default)]
pub(super) struct Decoder {
    streams: HashMap<String, Caption>,
}

struct Caption {
    user: bool,
    confirmed: String,
}

// Bound both orphaned transcript streams and never-ending captions. Raw audio
// leaves parse() immediately and is never retained in the decoder.
const MAX_STREAMS: usize = 8;
const MAX_CAPTION_BYTES: usize = 16 * 1024;
const MAX_ID_BYTES: usize = 512;

fn invalid() -> LiveError {
    LiveError::Protocol("Invalid Live Interactions event".into())
}

fn id<'a>(event: &'a Value, field: &str) -> Result<&'a str, LiveError> {
    event[field]
        .as_str()
        .filter(|id| !id.is_empty() && id.len() <= MAX_ID_BYTES)
        .ok_or_else(invalid)
}

impl Decoder {
    pub(super) fn parse(&mut self, text: &str) -> Result<Event, LiveError> {
        // Never return raw service messages, IDs, or payloads in diagnostics.
        let frame: Value = serde_json::from_str(text).map_err(|_| invalid())?;
        let event_type = frame["event_type"].as_str().ok_or_else(invalid)?;
        match event_type {
            "interaction.created" => Ok(Event::Created(id(&frame, "interaction_id")?.to_owned())),
            "interaction.connected" => Ok(Event::Connected),
            "interaction.requires_reconnection" => Ok(Event::Reconnect),
            "interaction.completed" | "interaction.cancelled" => {
                self.streams.clear();
                Ok(if event_type == "interaction.completed" {
                    Event::Completed
                } else {
                    Event::Cancelled
                })
            }
            "error" => Err(LiveError::Protocol(
                "Live Interactions service returned an error".into(),
            )),
            "interaction.status_update" if frame["status"] == "failed" => Err(LiveError::Protocol(
                "Live Interactions session failed".into(),
            )),
            "function_call" => Err(LiveError::Protocol(
                "Unexpected tool request in voice-only mode".into(),
            )),
            "output.audio.start" | "output.audio.append" => {
                if let Some(mime) = frame["mime_type"].as_str() {
                    let mut parts = mime.split(';').map(str::trim);
                    if parts.next() != Some("audio/pcm")
                        || parts.any(|p| p.starts_with("rate=") && p != "rate=24000")
                    {
                        return Err(invalid());
                    }
                }
                if event_type == "output.audio.start" {
                    return Ok(Event::Ignored);
                }
                let data = frame["data"].as_str().ok_or_else(invalid)?;
                let pcm = decode_base64(data).map_err(|_| invalid())?;
                if !pcm.len().is_multiple_of(2) {
                    return Err(invalid());
                }
                Ok(if pcm.is_empty() {
                    Event::Ignored
                } else {
                    Event::Audio(pcm)
                })
            }
            "output.transcript.start" => {
                let stream = id(&frame, "transcript_id")?;
                if self.streams.contains_key(stream) {
                    return Ok(Event::Ignored);
                }
                if self.streams.len() >= MAX_STREAMS {
                    return Err(invalid());
                }
                let user = match frame["source"].as_str() {
                    Some("user") => true,
                    Some("model") | None => false,
                    _ => return Err(invalid()),
                };
                self.streams.insert(
                    stream.to_owned(),
                    Caption {
                        user,
                        confirmed: String::new(),
                    },
                );
                Ok(Event::Ignored)
            }
            "output.transcript.delta" => {
                let Some(caption) = self.streams.get_mut(id(&frame, "transcript_id")?) else {
                    return Ok(Event::Ignored);
                };
                let Some(delta) = frame["text"].as_str().filter(|s| !s.is_empty()) else {
                    return Ok(Event::Ignored);
                };
                if caption.confirmed.len().saturating_add(delta.len()) > MAX_CAPTION_BYTES {
                    return Err(invalid());
                }
                let text = match frame["transcription_type"].as_str() {
                    Some("interim") => format!("{}{delta}", caption.confirmed),
                    Some("final") | None => {
                        caption.confirmed.push_str(delta);
                        caption.confirmed.clone()
                    }
                    _ => return Err(invalid()),
                };
                Ok(Event::Transcript {
                    user: caption.user,
                    text,
                    final_text: false,
                })
            }
            "output.transcript.stop" => {
                let Some(caption) = self.streams.remove(id(&frame, "transcript_id")?) else {
                    return Ok(Event::Ignored);
                };
                if caption.confirmed.is_empty() {
                    return Ok(Event::Ignored);
                }
                Ok(Event::Transcript {
                    user: caption.user,
                    text: caption.confirmed,
                    final_text: true,
                })
            }
            // In particular, output.audio.stop isn't a turn boundary. Duplex
            // is continuous and never sends output.interrupted.
            _ => Ok(Event::Ignored),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn create_is_voice_only_stateless_and_uses_the_interactions_protocol() {
        let setup: Value = serde_json::from_str(&create()).unwrap();
        assert_eq!(setup["event_type"], "interaction.create");
        assert_eq!(setup["model"], "gemini-live-duplex-1");
        assert_eq!(setup["store"], false);
        assert_eq!(
            setup["generation_config"]["audio_config"],
            json!({"input_stream":"audio/pcm;rate=16000"})
        );
        for key in [
            "tools",
            "previous_interaction_id",
            "input",
            "api_key",
            "setup",
        ] {
            assert!(setup.get(key).is_none());
        }
        assert_eq!(complete(), r#"{"event_type":"interaction.complete"}"#);
        assert_eq!(cancel(), r#"{"event_type":"interaction.cancel"}"#);
        let mut decoder = Decoder::default();
        assert!(
            matches!(decoder.parse(r#"{"event_type":"interaction.created","interaction_id":"abc"}"#), Ok(Event::Created(id)) if id == "abc")
        );
        assert!(matches!(
            decoder.parse(r#"{"event_type":"interaction.requires_reconnection"}"#),
            Ok(Event::Reconnect)
        ));
        assert!(matches!(
            decoder.parse(r#"{"event_type":"interaction.cancelled"}"#),
            Ok(Event::Cancelled)
        ));
    }

    #[test]
    fn silence_and_samples_round_trip_with_little_endian_byte_order() {
        for pcm in [vec![0i16; 1600], vec![1, -11, 256, i16::MIN, i16::MAX]] {
            let append: Value = serde_json::from_str(&audio(&pcm)).unwrap();
            assert_eq!(append["event_type"], "input.audio.append");
            let output = json!({
                "event_type":"output.audio.append",
                "mime_type":"audio/pcm;rate=24000",
                "data":append["data"]
            });
            let mut decoder = Decoder::default();
            let expected: Vec<_> = pcm.into_iter().flat_map(i16::to_le_bytes).collect();
            assert!(
                matches!(decoder.parse(&output.to_string()), Ok(Event::Audio(bytes)) if bytes == expected)
            );
            assert!(decoder.streams.is_empty());
        }
    }

    #[test]
    fn speakers_overlap_and_interim_hypotheses_never_become_final_words() {
        let mut decoder = Decoder::default();
        let mut next = |value: Value| decoder.parse(&value.to_string()).unwrap();
        next(json!({"event_type":"output.transcript.start","transcript_id":"m","source":"model"}));
        next(json!({"event_type":"output.transcript.start","transcript_id":"u","source":"user"}));
        next(json!({"event_type":"output.transcript.delta","transcript_id":"m","text":"The beta"}));
        let hypothesis = next(
            json!({"event_type":"output.transcript.delta","transcript_id":"u","text":"Yes","transcription_type":"interim"}),
        );
        assert!(
            matches!(hypothesis, Event::Transcript {user:true, text, final_text:false} if text == "Yes")
        );
        next(
            json!({"event_type":"output.transcript.delta","transcript_id":"u","text":"Wait","transcription_type":"final"}),
        );
        next(json!({"event_type":"output.transcript.delta","transcript_id":"m","text":" is live"}));
        assert!(matches!(
            next(json!({"event_type":"output.audio.stop"})),
            Event::Ignored
        ));
        assert!(
            matches!(next(json!({"event_type":"output.transcript.stop","transcript_id":"m"})), Event::Transcript {user:false, text, final_text:true} if text == "The beta is live")
        );
        assert!(
            matches!(next(json!({"event_type":"output.transcript.stop","transcript_id":"u"})), Event::Transcript {user:true, text, final_text:true} if text == "Wait")
        );
        assert!(matches!(
            next(json!({"event_type":"output.transcript.stop","transcript_id":"u"})),
            Event::Ignored
        ));
        assert!(decoder.streams.is_empty());
    }

    #[test]
    fn malformed_audio_and_unexpected_calls_fail_without_echoing_payloads() {
        let mut decoder = Decoder::default();
        for message in [
            r#"{"event_type":"output.audio.append","data":"AQ=="}"#,
            r#"{"event_type":"output.audio.append","data":"not base64"}"#,
            r#"{"event_type":"output.audio.start","mime_type":"audio/pcm;rate=8000"}"#,
            r#"{"event_type":"function_call","name":"private-data"}"#,
            r#"{"event_type":"error","error":{"message":"private-data"}}"#,
            r#"{"event_type":"interaction.created"}"#,
            "private-data",
        ] {
            let Err(err) = decoder.parse(message) else {
                panic!("bad frame accepted")
            };
            assert!(!err.to_string().contains("private-data"));
        }
    }

    #[test]
    fn lost_transcript_stops_cannot_grow_memory_without_limit() {
        let mut decoder = Decoder::default();
        for i in 0..=MAX_STREAMS {
            let start =
                json!({"event_type":"output.transcript.start","transcript_id":i.to_string()});
            assert_eq!(decoder.parse(&start.to_string()).is_ok(), i < MAX_STREAMS);
        }
        let delta = json!({"event_type":"output.transcript.delta","transcript_id":"0","text":"x".repeat(MAX_CAPTION_BYTES+1)});
        assert!(decoder.parse(&delta.to_string()).is_err());
        assert!(matches!(
            decoder.parse(r#"{"event_type":"interaction.completed"}"#),
            Ok(Event::Completed)
        ));
        assert!(decoder.streams.is_empty());
    }
}
