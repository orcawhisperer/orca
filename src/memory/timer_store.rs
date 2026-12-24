//! Minimal restart state, distinct from the searchable turn history.
//! Normal running timers use a monotonic deadline. UTC is only a bridge
//! across process lifetimes. A restart never grants a fresh full duration.
use super::*;
use crate::fs_safe;

/// The production runtime has multiple workers. Hand off the scheduler
/// while committing instead of detaching an uncancellable background write.
/// In a synchronous caller or a single-threaded test, run inline.
pub(super) fn commit<T>(operation: impl FnOnce() -> T) -> T {
    use tokio::runtime::{Handle, RuntimeFlavor};
    if Handle::try_current().is_ok_and(|rt| rt.runtime_flavor() == RuntimeFlavor::MultiThread) {
        tokio::task::block_in_place(operation)
    } else {
        operation()
    }
}

const MAX_BYTES: u64 = 64 * 1024;

pub(super) struct Store {
    path: PathBuf,
    private: bool,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct StoredTimer {
    id: String,
    label: String,
    duration_secs: u64,
    started_at_utc: String,
    expires_at_utc: String,
}

impl Store {
    fn read(&self) -> Result<Vec<StoredTimer>, String> {
        use std::os::unix::fs::MetadataExt;
        let file = match fs_safe::open_file_nofollow(&self.path) {
            Ok(file) => file,
            Err(e) if e.kind() == ErrorKind::NotFound => return Ok(Vec::new()),
            Err(_) => return Err("Cannot open the timer file safely.".into()),
        };
        let meta = file.metadata().map_err(|_| "Cannot verify timer file.")?;
        if meta.mode() & 0o077 != 0 || meta.uid() != fs_safe::current_euid() || meta.nlink() != 1 {
            return Err("The timer file must be private and owned by this user.".into());
        }
        let mut bytes = Vec::new();
        file.take(MAX_BYTES + 1)
            .read_to_end(&mut bytes)
            .map_err(|_| "Cannot read timer file.")?;
        if bytes.len() as u64 > MAX_BYTES {
            return Err("Timer file too large.".into());
        }
        let records: Vec<StoredTimer> =
            serde_json::from_slice(&bytes).map_err(|_| "Malformed timer file.")?;
        if records.len() > MAX_CONCURRENT_TIMERS {
            return Err("Too many saved timers.".into());
        }
        Ok(records)
    }

    fn write(&self, entries: impl Iterator<Item = StoredTimer>) -> Result<(), String> {
        let timers: Vec<_> = entries.collect();
        let bytes = serde_json::to_vec(&timers).map_err(|_| "Cannot encode active timers.")?;
        fs_safe::write_atomic_0600_synced(&self.path, &bytes).map_err(|_| {
            "Cannot save timer state. Check available disk space and permissions.".into()
        })
    }
}

impl TimerManagerInner {
    pub(super) fn ensure_available(&self) -> Result<(), String> {
        if self.suspended {
            return Err(
                "Timer storage is unavailable. Check the saved timer file and restart Orca.".into(),
            );
        }
        Ok(())
    }

    pub(super) fn persist(&self) -> Result<(), String> {
        let Some(store) = &self.store else {
            return Ok(());
        };
        let mut entries: Vec<_> = self.timers.values().collect();
        entries.sort_by_key(|e| e.seq);
        store.write(entries.into_iter().map(|entry| StoredTimer {
            id: entry.id.clone(),
            label: if store.private {
                "Timer".into()
            } else {
                entry.label.clone()
            },
            duration_secs: entry.duration_secs,
            started_at_utc: entry.started_at_utc.clone(),
            expires_at_utc: entry.expires_at_utc.clone(),
        }))
    }

    // Do not acknowledge a cancellation that a restart could undo.
    pub(super) fn remove(&mut self, id: &str) -> Result<TimerEntry, String> {
        let timer = self.timers.remove(id).ok_or("No matching timer.")?;
        if let Err(error) = self.persist() {
            self.timers.insert(timer.id.clone(), timer);
            return Err(error);
        }
        timer.cancel.cancel();
        Ok(timer)
    }

    pub(super) fn drain(&mut self) -> Result<Vec<TimerEntry>, String> {
        if let Some(store) = &self.store {
            store.write(std::iter::empty())?;
        }
        let mut entries: Vec<_> = self.timers.drain().map(|(_, entry)| entry).collect();
        entries.sort_by_key(|e| e.seq);
        for entry in &entries {
            entry.cancel.cancel();
        }
        Ok(entries)
    }
}

impl TimerManager {
    /// Call once after the daemon owns the IPC socket. A corrupt file is
    /// rejected as a whole before scheduling any task or changing the file.
    pub fn resume(
        &self,
        path: PathBuf,
        private: bool,
        tx: mpsc::Sender<TimerCompletion>,
    ) -> Result<usize, String> {
        let store = Store { path, private };
        let records = store.read()?;
        let now = BootInstant::now();
        let utc = Utc::now();
        let mut restored = HashMap::new();
        let mut tasks = Vec::new();
        for (index, record) in records.into_iter().enumerate() {
            let start = record
                .started_at_utc
                .parse::<chrono::DateTime<Utc>>()
                .map_err(|_| "Invalid timer start.")?;
            let end = record
                .expires_at_utc
                .parse::<chrono::DateTime<Utc>>()
                .map_err(|_| "Invalid timer deadline.")?;
            if !(MIN_TIMER_DURATION_SECS..=MAX_TIMER_DURATION_SECS).contains(&record.duration_secs)
                || end.signed_duration_since(start)
                    != ChronoDuration::seconds(record.duration_secs as i64)
                || !record
                    .id
                    .strip_prefix("tmr_")
                    .is_some_and(|id| id.len() == 12 && id.bytes().all(|b| b.is_ascii_hexdigit()))
                || restored.contains_key(&record.id)
                || record.label.is_empty()
                || sanitize_single_line(&record.label, MAX_TIMER_LABEL_CHARS) != record.label
            {
                return Err("Invalid stored timer.".into());
            }
            let duration = Duration::from_secs(record.duration_secs);
            let remaining = (end - utc).to_std().unwrap_or_default().min(duration);
            let deadline = now + remaining;
            let cancel = CancellationToken::new();
            tasks.push((record.id.clone(), deadline, cancel.clone()));
            restored.insert(
                record.id.clone(),
                TimerEntry {
                    id: record.id,
                    label: if private {
                        "Timer".into()
                    } else {
                        record.label
                    },
                    duration_secs: record.duration_secs,
                    deadline,
                    started_at_utc: record.started_at_utc,
                    expires_at_utc: record.expires_at_utc,
                    cancel,
                    seq: (index + 1) as u64,
                },
            );
        }
        let count = tasks.len();
        {
            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            guard.ensure_available()?;
            if guard.store.is_some() || !guard.timers.is_empty() {
                return Err("Timer manager has already started.".into());
            }
            let loaded = TimerManagerInner {
                next_seq: count as u64,
                timers: restored,
                store: Some(store),
                suspended: false,
            };
            if private && count > 0 {
                loaded.persist()?;
            }
            *guard = loaded;
        }
        for (id, deadline, cancel) in tasks {
            self.arm(id, deadline, cancel, tx.clone());
        }
        Ok(count)
    }

    /// Stop the current process's sleepers, retaining the last committed file.
    pub fn suspend(&self) {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        guard.suspended = true;
        for (_, timer) in guard.timers.drain() {
            timer.cancel.cancel();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::{symlink, PermissionsExt};

    struct Scratch(PathBuf);
    impl Scratch {
        fn new() -> Self {
            let path = std::env::temp_dir().join(format!("orca-timers-{}", Uuid::new_v4()));
            fs::create_dir(&path).unwrap();
            Self(path)
        }

        fn file(&self) -> PathBuf {
            self.0.join("state.json")
        }
    }
    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn restart_preserves_identity_expiry_and_committed_cancellations() {
        let tmp = Scratch::new();
        let (tx, _rx) = mpsc::channel(8);
        let mgr = TimerManager::new();
        assert_eq!(mgr.resume(tmp.file(), false, tx.clone()).unwrap(), 0);
        let keep = mgr.start_timer(240, "Green tea", tx.clone()).unwrap();
        let remove = mgr.start_timer(60, "Coffee", tx.clone()).unwrap();
        assert_eq!(
            fs::metadata(tmp.file()).unwrap().permissions().mode() & 0o777,
            0o600
        );
        mgr.suspend();
        assert!(mgr.try_cancel_all_timers().is_err());
        assert!(mgr.start_timer(12, "Stale owner", tx.clone()).is_err());
        let second = TimerManager::new();
        assert_eq!(second.resume(tmp.file(), false, tx.clone()).unwrap(), 2);
        assert_eq!(second.try_list_timers().unwrap()[0].id, remove.id);
        assert_eq!(
            second.cancel_timer(Some(&remove.id)).unwrap().label,
            "Coffee"
        );
        second.suspend();
        let third = TimerManager::new();
        assert_eq!(third.resume(tmp.file(), false, tx.clone()).unwrap(), 1);
        let saved = third.try_cancel_all_timers().unwrap().pop().unwrap();
        assert_eq!(saved.id, keep.id);
        assert_eq!(saved.expires_at_utc, keep.expires_at_utc);
        assert_eq!(saved.label, keep.label);
        third.suspend();
        assert_eq!(
            TimerManager::new().resume(tmp.file(), false, tx).unwrap(),
            0
        );
    }

    #[tokio::test]
    async fn overdue_countdown_fires_once_with_private_state() {
        let tmp = Scratch::new();
        let (tx, mut rx) = mpsc::channel(4);
        let mgr = TimerManager::new();
        mgr.resume(tmp.file(), true, tx.clone()).unwrap();
        let timer = mgr.start_timer(90, "Never write this", tx.clone()).unwrap();
        mgr.suspend();
        let bytes = fs::read_to_string(tmp.file()).unwrap();
        assert!(!bytes.contains("Never write this"));
        let mut records: Vec<StoredTimer> = serde_json::from_str(&bytes).unwrap();
        let end = Utc::now() - ChronoDuration::seconds(15);
        records[0].started_at_utc = (end - ChronoDuration::seconds(90)).to_rfc3339();
        records[0].expires_at_utc = end.to_rfc3339();
        records[0].label = "Previously non-private".into();
        fs_safe::write_atomic_0600(&tmp.file(), &serde_json::to_vec(&records).unwrap()).unwrap();
        let restarted = TimerManager::new();
        assert_eq!(restarted.resume(tmp.file(), true, tx.clone()).unwrap(), 1);
        let done = tokio::time::timeout(Duration::from_secs(3), rx.recv())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(done.id, timer.id);
        assert_eq!(done.label, "Timer");
        assert_eq!(fs::read_to_string(tmp.file()).unwrap(), "[]");
        restarted.suspend();
        assert_eq!(
            TimerManager::new()
                .resume(tmp.file(), true, tx.clone())
                .unwrap(),
            0
        );
        assert!(rx.try_recv().is_err());
    }

    #[tokio::test]
    async fn failed_write_preserves_countdown_and_rejects_false_acknowledgement() {
        let tmp = Scratch::new();
        let (tx, _rx) = mpsc::channel(4);
        let mgr = TimerManager::new();
        mgr.resume(tmp.file(), false, tx.clone()).unwrap();
        let original = mgr.start_timer(120, "Tea", tx.clone()).unwrap();
        let target = tmp.0.join("untouched.json");
        fs::rename(tmp.file(), &target).unwrap();
        let bytes = fs::read(&target).unwrap();
        symlink(&target, tmp.file()).unwrap();
        assert!(mgr.cancel_timer(Some(&original.id)).is_err());
        assert!(mgr.try_cancel_all_timers().is_err());
        assert!(mgr.start_timer(60, "Phantom", tx.clone()).is_err());
        assert_eq!(mgr.list_timers().len(), 1);
        assert_eq!(mgr.list_timers()[0].id, original.id);
        assert_eq!(fs::read(&target).unwrap(), bytes);
        mgr.suspend();
        assert!(TimerManager::new()
            .resume(tmp.file(), false, tx.clone())
            .is_err());
        fs::remove_file(tmp.file()).unwrap();
        fs_safe::write_atomic_0600(&tmp.file(), b"[{}]").unwrap();
        assert!(TimerManager::new()
            .resume(tmp.file(), false, tx.clone())
            .is_err());
        fs_safe::write_atomic_0600(&tmp.file(), &bytes).unwrap();
        fs::set_permissions(tmp.file(), fs::Permissions::from_mode(0o644)).unwrap();
        assert!(TimerManager::new().resume(tmp.file(), false, tx).is_err());
    }
}
