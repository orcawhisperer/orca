//! Basic local speech for machines that have eSpeak NG but no voice pack.
//! Feed plain text over stdin. Pipe audio into Orca's usual playback path
//! so the selected output, interruption, and voice meter work as usual.

use std::os::unix::fs::PermissionsExt;
use std::path::PathBuf;
use std::process::Stdio;
use std::time::Duration;

use async_trait::async_trait;
use tokio::io::{AsyncReadExt, AsyncWriteExt};

use super::{TtsAudio, TtsEngine, TtsError};

const RATE: u32 = 22_050;
const MAX_BYTES: u64 = 44 + RATE as u64 * 2 * 60;

pub(super) struct Espeak(PathBuf);

impl Espeak {
    pub(super) fn find() -> Option<Self> {
        std::env::split_paths(&std::env::var_os("PATH")?)
            .filter(|dir| dir.is_absolute())
            .map(|dir| dir.join("espeak-ng"))
            .find(|path| {
                path.metadata()
                    .is_ok_and(|m| m.is_file() && m.permissions().mode() & 0o111 != 0)
            })
            .map(Self)
    }

    async fn speak(&self, text: &str) -> Result<TtsAudio, TtsError> {
        let mut child = crate::proc::audio_command(&self.0)
            .args(["-v", "en-us", "-b", "1", "--stdin", "--stdout"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .kill_on_drop(true)
            .spawn()?;
        let mut input = child.stdin.take().expect("piped stdin");
        let mut output = child
            .stdout
            .take()
            .expect("piped stdout")
            .take(MAX_BYTES + 1);
        let mut bytes = Vec::new();
        tokio::try_join!(
            async move {
                input.write_all(text.as_bytes()).await?;
                input.shutdown().await
            },
            output.read_to_end(&mut bytes)
        )?;
        if bytes.len() as u64 > MAX_BYTES || !child.wait().await?.success() {
            return Err(TtsError::SynthesisFailed(
                "eSpeak NG failed or exceeded the speech limit".into(),
            ));
        }
        decode(&bytes)
    }
}

// eSpeak streams a 44-byte PCM header with placeholder RIFF and data
// lengths on stdout. Never allocate from those sizes or play the header.
fn decode(wav: &[u8]) -> Result<TtsAudio, TtsError> {
    if wav.len() <= 44
        || !wav.len().is_multiple_of(2)
        || &wav[..4] != b"RIFF"
        || &wav[8..16] != b"WAVEfmt "
        || wav[16..24] != [16, 0, 0, 0, 1, 0, 1, 0]
        || wav[24..28] != RATE.to_le_bytes()
        || wav[32..36] != [2, 0, 16, 0]
        || &wav[36..40] != b"data"
    {
        return Err(TtsError::SynthesisFailed(
            "Unexpected eSpeak NG audio format".into(),
        ));
    }
    Ok(TtsAudio {
        pcm_i16: wav[44..]
            .as_chunks::<2>()
            .0
            .iter()
            .copied()
            .map(i16::from_le_bytes)
            .collect(),
        sample_rate_hz: RATE,
    })
}

#[async_trait]
impl TtsEngine for Espeak {
    fn name(&self) -> &'static str {
        "espeak-ng"
    }

    fn sample_rate_hz(&self) -> u32 {
        RATE
    }

    async fn synthesize(&self, text: &str) -> Result<TtsAudio, TtsError> {
        if text.trim().is_empty() {
            return Ok(TtsAudio {
                pcm_i16: vec![],
                sample_rate_hz: RATE,
            });
        }
        tokio::time::timeout(Duration::from_secs(6), self.speak(text))
            .await
            .map_err(|_| TtsError::SynthesisFailed("eSpeak NG timed out".into()))?
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stream_sizes_are_untrusted_and_framing_is_checked() {
        let mut wav = *b"RIFF\x24\xf0\xff\x7fWAVEfmt \x10\0\0\0\x01\0\x01\0\x22\x56\0\0D\xac\0\0\x02\0\x10\0data\0\xf0\xff\x7f\xff\xff";
        assert_eq!(decode(&wav).unwrap().pcm_i16, vec![-1]);
        for len in 0..wav.len() {
            assert!(decode(&wav[..len]).is_err());
        }
        for index in [0, 12, 16, 20, 22, 24, 32, 34, 36] {
            wav[index] ^= 1;
            assert!(decode(&wav).is_err());
            wav[index] ^= 1;
        }
    }
}
