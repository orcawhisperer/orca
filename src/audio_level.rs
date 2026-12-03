//! Layer-0 RAM-backed audio level RMS meter (`$XDG_RUNTIME_DIR/orca/level`) for Orca's
//! native `omarchy-shell` presence plugin (`orca.presence`).
//!
//! Architectural invariant: this module is a Layer-0 leaf that imports ONLY [`crate::fs_safe`]
//! (another Layer-0 leaf) and NEVER depends on higher-layer modules like `ui_state` or `audio`.

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use tracing::debug;

use crate::fs_safe::write_atomic_0600;

/// Minimum write interval (~15 Hz) for `$XDG_RUNTIME_DIR/orca/level`.
pub const LEVEL_THROTTLE_INTERVAL: Duration = Duration::from_millis(65);

/// Computes a perceptual, noise-floor-gated normalized RMS level (`0.0..=1.0`) from mono S16_LE PCM.
///
/// - Silence and room noise below `-38 dBFS` (`RMS <= 0.0126`) gate cleanly to `0.0`.
/// - Audible speech (`-38 dBFS` to `-8 dBFS`) maps smoothly across `0.0..=1.0`.
pub fn pcm_rms_level(samples: &[i16]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let sum_sq: f64 = samples
        .iter()
        .map(|&s| {
            let v = f64::from(s) / 32768.0;
            v * v
        })
        .sum();
    let rms = (sum_sq / samples.len() as f64).sqrt();
    if !rms.is_finite() || rms <= 0.0 {
        return 0.0;
    }

    const NOISE_FLOOR_DB: f64 = -38.0;
    const CEILING_DB: f64 = -8.0;
    let db = 20.0 * rms.log10();
    if db <= NOISE_FLOOR_DB {
        return 0.0;
    }
    ((db - NOISE_FLOOR_DB) / (CEILING_DB - NOISE_FLOOR_DB)).clamp(0.0, 1.0) as f32
}

/// Exponentially smooths an audio level with fast attack (responsive onset) and gentler decay.
pub fn smooth_audio_level(prev: f32, target: f32) -> f32 {
    let target = target.clamp(0.0, 1.0);
    let prev = prev.clamp(0.0, 1.0);
    let alpha = if target >= prev { 0.55 } else { 0.28 };
    let next = prev + alpha * (target - prev);
    if next < 0.01 && target == 0.0 {
        0.0
    } else {
        next.clamp(0.0, 1.0)
    }
}

/// Immediately writes `"0.00\n"` (`0o600`, atomic rename) to `$XDG_RUNTIME_DIR/orca/level`.
pub fn write_zero_audio_level(path: &Path) {
    if let Err(err) = write_atomic_0600(path, b"0.00\n") {
        debug!(path = %path.display(), error = %err, "failed to reset audio level file");
    }
}

/// Throttled (~15 Hz) RAM-tmpfs writer for `$XDG_RUNTIME_DIR/orca/level`.
///
/// Writes plain ASCII `"0.00\n"`..`"1.00\n"` ONLY while active frames are pushed, and resets
/// immediately to `"0.00\n"` via [`Self::reset`] when capture or playback ends.
pub struct AudioLevelWriter {
    path: PathBuf,
    min_interval: Duration,
    smoothed: f32,
    last_write: Option<Instant>,
    last_written: Option<String>,
}

impl AudioLevelWriter {
    pub fn new(path: PathBuf) -> Self {
        Self::with_interval(path, LEVEL_THROTTLE_INTERVAL)
    }

    pub fn with_interval(path: PathBuf, min_interval: Duration) -> Self {
        Self {
            path,
            min_interval,
            smoothed: 0.0,
            last_write: None,
            last_written: None,
        }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn current_level(&self) -> f32 {
        self.smoothed
    }

    /// Processes a PCM frame, updates the smoothed RMS level, and writes to tmpfs if the
    /// ~15 Hz throttle window has elapsed (and the 2-decimal formatted level changed or is first).
    /// Returns `(smoothed_level, wrote_file)`.
    pub fn push_samples(&mut self, samples: &[i16]) -> (f32, bool) {
        self.push_samples_at(samples, Instant::now())
    }

    /// Deterministic timestamp variant of [`Self::push_samples`] for unit tests.
    pub fn push_samples_at(&mut self, samples: &[i16], now: Instant) -> (f32, bool) {
        let target = pcm_rms_level(samples);
        self.smoothed = smooth_audio_level(self.smoothed, target);

        let due = self
            .last_write
            .map(|prev| now.saturating_duration_since(prev) >= self.min_interval)
            .unwrap_or(true);
        if !due {
            return (self.smoothed, false);
        }

        let formatted = format!("{:.2}\n", self.smoothed.clamp(0.0, 1.0));
        self.last_write = Some(now);
        if self.last_written.as_deref() == Some(formatted.as_str()) {
            return (self.smoothed, false);
        }

        if let Err(err) = write_atomic_0600(&self.path, formatted.as_bytes()) {
            debug!(path = %self.path.display(), error = %err, "failed to write audio level");
            return (self.smoothed, false);
        }
        self.last_written = Some(formatted);
        (self.smoothed, true)
    }

    /// Resets smoothed level to `0.0` and writes `"0.00\n"` immediately.
    pub fn reset(&mut self) {
        self.smoothed = 0.0;
        self.last_write = None;
        if self.last_written.as_deref() != Some("0.00\n") {
            write_zero_audio_level(&self.path);
            self.last_written = Some("0.00\n".to_string());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rms_level_smoothing_and_writer_throttle() {
        assert_eq!(pcm_rms_level(&[]), 0.0);
        assert_eq!(pcm_rms_level(&vec![0i16; 256]), 0.0);
        assert_eq!(pcm_rms_level(&vec![150i16; 256]), 0.0);

        let loud: Vec<i16> = (0..512)
            .map(|i| ((i as f32 * 0.25).sin() * 22_000.0) as i16)
            .collect();
        assert!(pcm_rms_level(&loud) > 0.90);

        let risen = smooth_audio_level(0.0, 1.0);
        let decayed = smooth_audio_level(1.0, 0.0);
        assert!(risen > 0.5 && (1.0 - decayed) < risen);

        let root = std::env::temp_dir().join(format!("orca-audio-lvl-{}", uuid::Uuid::new_v4()));
        let level_path = root.join("orca").join("level");
        let mut writer = AudioLevelWriter::new(level_path.clone());
        let t0 = Instant::now();
        let (_, wrote1) = writer.push_samples_at(&loud, t0);
        assert!(wrote1);
        let (_, wrote2) = writer.push_samples_at(&loud, t0 + Duration::from_millis(10));
        assert!(!wrote2);
        writer.reset();
        assert_eq!(std::fs::read_to_string(&level_path).unwrap(), "0.00\n");

        let _ = std::fs::remove_dir_all(&root);
    }
}
