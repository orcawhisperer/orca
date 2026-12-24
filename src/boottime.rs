//! Elapsed time on this boot, including Linux suspend. Use for expiring
//! permissions and countdowns, never as an identifier or a persisted date.
//! Regular monotonic instants are still appropriate for work timings.
use rustix::time::{
    clock_gettime, timerfd_create, timerfd_settime, ClockId, Itimerspec, TimerfdClockId,
    TimerfdFlags, TimerfdTimerFlags,
};
use std::{io, ops::Add, time::Duration};
use tokio::io::unix::AsyncFd;

/// A point on Linux's suspend-aware monotonic clock.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct BootInstant(Duration);

impl BootInstant {
    pub fn now() -> Self {
        Self(
            clock_gettime(ClockId::Boottime)
                .try_into()
                .expect("nonnegative Linux boot time"),
        )
    }

    pub fn elapsed(self) -> Duration {
        Self::now().saturating_duration_since(self)
    }

    pub fn saturating_duration_since(self, earlier: Self) -> Duration {
        self.0.saturating_sub(earlier.0)
    }

    /// A one-shot timerfd becomes readable on resume if the countdown elapsed
    /// while suspended. It never requests permission to wake a sleeping host.
    async fn wait_readable(self) -> io::Result<()> {
        let fd = timerfd_create(
            TimerfdClockId::Boottime,
            TimerfdFlags::CLOEXEC | TimerfdFlags::NONBLOCK,
        )?;
        timerfd_settime(
            &fd,
            TimerfdTimerFlags::ABSTIME,
            &Itimerspec {
                it_interval: Default::default(),
                it_value: self.0.try_into().map_err(|_| io::ErrorKind::InvalidInput)?,
            },
        )?;
        // SAFETY: this fresh, nonblocking OwnedFd is moved into the registration.
        // Neither the descriptor nor its file description is closed or replaced
        // during registration. Only borrowed reads occur before it is dropped.
        let timer = unsafe { AsyncFd::register(fd) }?;
        loop {
            let mut ready = timer.readable().await?;
            match ready.try_io(|fd| {
                let mut expirations = [0u8; 8];
                rustix::io::read(fd.get_ref(), &mut expirations[..]).map_err(io::Error::from)
            }) {
                Ok(result) => return result.map(|_| ()),
                Err(_) => continue,
            }
        }
    }

    pub(crate) async fn sleep_until(self) {
        if self <= Self::now() {
            return;
        }
        if let Err(error) = self.wait_readable().await {
            // A restricted runtime or exhausted descriptor table must not
            // silently discard an already committed timer.
            tracing::warn!(%error, "Countdown using a periodic clock check");
            while let Some(left) = self.0.checked_sub(Self::now().0).filter(|d| !d.is_zero()) {
                tokio::time::sleep(left.min(Duration::from_secs(1))).await;
            }
        }
    }
}

impl Add<Duration> for BootInstant {
    type Output = Self;

    fn add(self, rhs: Duration) -> Self {
        Self(self.0.saturating_add(rhs))
    }
}

/// An input stream may never join audio recorded on opposite sides of
/// suspend. Nested sampling ensures scheduler delays can only shrink the
/// measured gap. Ordinary stalls, clock corrections and process pauses
/// do not count as system sleep.
#[derive(Debug, Clone, Copy)]
pub(crate) struct SuspendWatch {
    awake: std::time::Instant,
    boot: BootInstant,
}

impl SuspendWatch {
    pub(crate) fn start() -> Self {
        Self {
            awake: std::time::Instant::now(),
            boot: BootInstant::now(),
        }
    }

    pub(crate) fn resumed(&self) -> bool {
        let total = self.boot.elapsed();
        Self::has_gap(total, self.awake.elapsed())
    }

    fn has_gap(total: Duration, awake: Duration) -> bool {
        total.saturating_sub(awake) >= Duration::from_millis(250)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_power_transitions_separate_the_two_monotonic_clocks() {
        let long_stall = Duration::from_secs(3600);
        assert!(!SuspendWatch::has_gap(long_stall, long_stall));
        assert!(!SuspendWatch::has_gap(Duration::ZERO, long_stall));
        assert!(!SuspendWatch::has_gap(
            long_stall + Duration::from_millis(20),
            long_stall
        ));
        assert!(SuspendWatch::has_gap(long_stall, Duration::from_secs(5)));
        assert!(!SuspendWatch::start().resumed());
    }

    #[tokio::test]
    async fn absolute_timer_is_readable_once_the_deadline_passes() {
        let deadline = BootInstant::now() + Duration::from_millis(25);
        tokio::time::timeout(Duration::from_secs(2), deadline.wait_readable())
            .await
            .unwrap()
            .unwrap();
        assert!(BootInstant::now() >= deadline);
        // Restoring an overdue timer never arms an all-zero (disarmed) timerfd.
        tokio::time::timeout(
            Duration::from_millis(200),
            BootInstant(Duration::ZERO).sleep_until(),
        )
        .await
        .unwrap();
    }
}
