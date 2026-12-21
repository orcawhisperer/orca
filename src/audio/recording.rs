//! Private push-to-talk files. A crash releases the kernel lock, but leaves
//! proof of ownership for the next daemon. Never infer ownership from age or
//! the filename alone.

use std::fs::{self, File, Metadata};
use std::io::{self, Read, Write};
use std::os::unix::fs::{MetadataExt, PermissionsExt};
use std::path::{Path, PathBuf};

use super::{pcm_duration_ms, AudioError};
use crate::fs_safe;

#[derive(Debug)]
pub struct PttRecording {
    wav_path: PathBuf,
    wav: File,
    pub duration_ms: i64,
    pub sample_count: usize,
}

fn stem(base: &Path) -> &str {
    base.file_stem().and_then(|s| s.to_str()).unwrap_or("ptt")
}

fn owner_stamp(meta: &Metadata) -> String {
    format!("orca-ptt-v1 {} {}\n", meta.dev(), meta.ino())
}

fn is_private_file(meta: &Metadata) -> bool {
    meta.is_file()
        && meta.uid() == fs_safe::current_euid()
        && meta.mode() & 0o777 == 0o600
        && meta.nlink() == 1
}

impl PttRecording {
    pub fn write(base_path: &Path, samples: &[i16], rate: u32) -> Result<Self, AudioError> {
        let wav_path = base_path.with_file_name(format!(
            "{}-{}.wav",
            stem(base_path),
            uuid::Uuid::new_v4().simple()
        ));
        fs_safe::reject_symlink_path(&wav_path)?;
        if let Some(parent) = wav_path.parent().filter(|p| !p.as_os_str().is_empty()) {
            let existed = parent.exists();
            fs::create_dir_all(parent)?;
            if !existed || parent.file_name().is_some_and(|name| name == "orca") {
                fs::set_permissions(parent, fs::Permissions::from_mode(0o700))?;
            }
        }
        let wav = fs_safe::create_new_file_0600_nofollow(&wav_path)?;
        let recording = Self {
            wav_path,
            wav,
            duration_ms: pcm_duration_ms(samples.len(), rate),
            sample_count: samples.len(),
        };
        // Publish the marker only while locked, before writing even one sample.
        // ASR receives the path only after finalize succeeds.
        recording.wav.try_lock().map_err(io::Error::from)?;
        let mut stamp = fs_safe::create_new_file_0600_nofollow(&recording.marker())?;
        stamp.write_all(owner_stamp(&recording.wav.metadata()?).as_bytes())?;
        let spec = hound::WavSpec {
            channels: 1,
            sample_rate: rate.max(1),
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let mut writer = hound::WavWriter::new(io::BufWriter::new(&recording.wav), spec)?;
        for &sample in samples {
            writer.write_sample(sample)?;
        }
        writer.finalize()?;
        Ok(recording)
    }

    pub fn wav_path(&self) -> &Path {
        &self.wav_path
    }

    fn marker(&self) -> PathBuf {
        self.wav_path.with_extension("orca-ptt")
    }

    /// Skip shared directories, legacy recordings without proof of ownership,
    /// open recordings, symlinks, extra hard links and replacement files.
    pub fn cleanup_abandoned(base: &Path) -> io::Result<usize> {
        let Some(dir) = base.parent().filter(|p| !p.as_os_str().is_empty()) else {
            return Ok(0);
        };
        fs_safe::reject_symlink_path(dir)?;
        let parent = match fs::symlink_metadata(dir) {
            Ok(m) => m,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(0),
            Err(e) => return Err(e),
        };
        if !parent.is_dir() || parent.uid() != fs_safe::current_euid() || parent.mode() & 0o077 != 0
        {
            return Ok(0);
        }
        let prefix = format!("{}-", stem(base));
        let mut removed = 0;
        for entry in fs::read_dir(dir)? {
            let path = entry?.path();
            let Some(id) = path
                .file_name()
                .and_then(|s| s.to_str())
                .and_then(|s| s.strip_prefix(&prefix))
                .and_then(|s| s.strip_suffix(".orca-ptt"))
            else {
                continue;
            };
            if id.len() != 32 || !id.bytes().all(|b| b.is_ascii_hexdigit()) {
                continue;
            }
            let wav_path = path.with_extension("wav");
            let Ok(wav) = fs_safe::open_file_nofollow(&wav_path) else {
                continue;
            };
            let meta = wav.metadata()?;
            if !is_private_file(&meta) || wav.try_lock().is_err() {
                continue;
            }
            let Ok(stamp) = fs_safe::open_file_nofollow(&path) else {
                continue;
            };
            let mut bytes = Vec::new();
            if !is_private_file(&stamp.metadata()?)
                || stamp.take(96).read_to_end(&mut bytes).is_err()
                || bytes != owner_stamp(&meta).as_bytes()
            {
                continue;
            }
            fs::remove_file(wav_path)?;
            fs::remove_file(path)?;
            removed += 1;
        }
        Ok(removed)
    }
}

impl Drop for PttRecording {
    fn drop(&mut self) {
        let Ok(meta) = self.wav.metadata() else {
            return;
        };
        if fs::symlink_metadata(&self.wav_path)
            .is_ok_and(|m| m.dev() == meta.dev() && m.ino() == meta.ino())
        {
            if let Err(err) = fs::remove_file(&self.wav_path) {
                tracing::warn!(error = %err, "Could not remove temporary voice recording");
                return;
            }
        }
        let marker = self.marker();
        if fs_safe::open_file_nofollow(&marker).is_ok_and(|file| {
            let mut stamp = Vec::new();
            file.take(96).read_to_end(&mut stamp).is_ok() && stamp == owner_stamp(&meta).as_bytes()
        }) {
            let _ = fs::remove_file(marker);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::symlink;

    #[test]
    fn recovery_preserves_concurrent_recordings_unrelated_files_and_replacements() {
        let dir = std::env::temp_dir().join(format!("orca-crash-{}", uuid::Uuid::new_v4()));
        let base = dir.join("custom.wav");
        let capture = || PttRecording::write(&base, &[123; 160], 16_000).unwrap();
        let current = capture();
        let stale = capture();
        let replaced = capture();
        let linked = capture();
        fs::write(&base, "user file").unwrap();
        fs::remove_file(&replaced.wav_path).unwrap();
        fs::write(&replaced.wav_path, "replacement").unwrap();
        fs::set_permissions(&replaced.wav_path, fs::Permissions::from_mode(0o600)).unwrap();
        fs::remove_file(&linked.wav_path).unwrap();
        symlink(&base, &linked.wav_path).unwrap();
        assert_eq!(PttRecording::cleanup_abandoned(&base).unwrap(), 0);
        stale.wav.unlock().unwrap();
        assert_eq!(PttRecording::cleanup_abandoned(&base).unwrap(), 1);
        assert!(!stale.wav_path.exists() && !stale.marker().exists());
        assert!(current.wav_path.exists() && current.marker().exists());
        assert_eq!(fs::read_to_string(&base).unwrap(), "user file");
        assert_eq!(
            fs::read_to_string(&replaced.wav_path).unwrap(),
            "replacement"
        );
        assert!(linked.wav_path.is_symlink());
        drop((current, stale, replaced, linked));
        fs::remove_dir_all(dir).unwrap();
    }
}
