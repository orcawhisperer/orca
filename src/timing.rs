//! Opt-in, content-free measurements of the software voice path.
//! Enable with RUST_LOG=orca::timing=debug. The wall clock on the log line is
//! irrelevant. Only subtract offsets from the same request.

use std::time::Instant;
use uuid::Uuid;

/// A closed vocabulary keeps transcripts and other user content out of timing logs.
#[derive(Debug, Clone, Copy)]
pub enum Stage {
    CaptureStart,
    Release,
    CaptureStopped,
    WakeSegmentReady,
    AsrStart,
    AsrEnd,
    ContextStart,
    RouteStart,
    RouteEnd,
    ToolStart,
    ToolEnd,
    LiveSetupStart,
    LiveSetupEnd,
    UploadEnd,
    LiveTranscript,
    FirstAudio,
    PlaybackStopped,
    Cancel,
    Complete,
}

#[derive(Clone, Copy, Debug)]
pub struct TurnTiming {
    id: Uuid,
    start: Instant,
}

impl Default for TurnTiming {
    fn default() -> Self {
        Self {
            id: Uuid::new_v4(),
            start: Instant::now(),
        }
    }
}

impl TurnTiming {
    pub fn id(self) -> Uuid {
        self.id
    }

    pub fn mark(self, stage: Stage) {
        tracing::debug!(target: "orca::timing", "orca_timing {} {:?} {}", self.id, stage, self.start.elapsed().as_micros());
    }
}
