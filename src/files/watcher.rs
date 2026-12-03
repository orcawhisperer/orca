//! Scoped Linux `inotify` watcher (cap 4096 watches, >200/s per-dir circuit breaker,
//! kernel move cookie pairing, 350 ms coalescing debounce, and `IN_Q_OVERFLOW` reconciliation).

#[cfg(target_os = "linux")]
use std::collections::{HashMap, HashSet};
#[cfg(target_os = "linux")]
use std::fs;
#[cfg(target_os = "linux")]
use std::path::{Path, PathBuf};
#[cfg(target_os = "linux")]
use std::sync::atomic::Ordering;
use std::sync::Arc;
#[cfg(target_os = "linux")]
use std::time::{Duration, Instant};

use tokio_util::sync::CancellationToken;

#[cfg(target_os = "linux")]
use crate::fs_safe;

#[cfg(target_os = "linux")]
use super::index::{
    has_hidden_or_sensitive_relative, inspect_directory, is_hidden_or_sensitive_name,
    is_network_or_fuse_mount, is_temp_artifact_name, is_work_root, DirInspection,
};
use super::{FileError, FileIndex, FileIndexStatus};

/// Coalescing debounce window for `inotify` events.
#[cfg(target_os = "linux")]
const WATCHER_DEBOUNCE: Duration = Duration::from_millis(350);

/// Per-directory event-rate circuit breaker threshold (filtered events per 1-second window).
#[cfg(target_os = "linux")]
const WATCHER_CIRCUIT_BREAKER_PER_SEC: usize = 200;

/// Automatic cooldown before re-arming a burst-degraded directory watch via scoped rescan.
#[cfg(target_os = "linux")]
const WATCHER_DEGRADED_COOLDOWN: Duration = Duration::from_secs(15);

#[cfg(target_os = "linux")]
const WATCH_MASK: u32 = fs_safe::inotify::IN_CREATE
    | fs_safe::inotify::IN_DELETE
    | fs_safe::inotify::IN_MOVED_FROM
    | fs_safe::inotify::IN_MOVED_TO
    | fs_safe::inotify::IN_CLOSE_WRITE
    | fs_safe::inotify::IN_DELETE_SELF
    | fs_safe::inotify::IN_MOVE_SELF
    | fs_safe::inotify::IN_ONLYDIR
    | fs_safe::inotify::IN_DONT_FOLLOW;

#[cfg(target_os = "linux")]
#[derive(Debug, Clone, Copy)]
enum PendingEvent {
    Upsert,
    Delete,
}

#[cfg(target_os = "linux")]
struct WatcherState<'a> {
    index: &'a FileIndex,
    handle: fs_safe::inotify::InotifyHandle,
    max_watches: usize,
    wd_to_path: HashMap<i32, PathBuf>,
    path_to_wd: HashMap<PathBuf, i32>,
    dir_rates: HashMap<i32, (Instant, usize)>,
    degraded_at: HashMap<PathBuf, Instant>,
    pending_moves: HashMap<u32, (PathBuf, bool, Instant)>,
    debounced: HashMap<PathBuf, (PendingEvent, Instant)>,
}

#[cfg(target_os = "linux")]
impl<'a> WatcherState<'a> {
    fn new(index: &'a FileIndex, handle: fs_safe::inotify::InotifyHandle) -> Self {
        Self {
            index,
            handle,
            max_watches: index.config.max_watches.max(1),
            wd_to_path: HashMap::new(),
            path_to_wd: HashMap::new(),
            dir_rates: HashMap::new(),
            degraded_at: HashMap::new(),
            pending_moves: HashMap::new(),
            debounced: HashMap::new(),
        }
    }

    fn sync_watched_count(&self) {
        self.index
            .watched_dirs
            .store(self.wd_to_path.len(), Ordering::Relaxed);
    }

    fn register_watch(&mut self, dir: &Path) {
        if self.path_to_wd.contains_key(dir) {
            return;
        }
        // Walk ancestors up to matching allowed root — refuse if opted out or inside landmark.
        if !self.index.is_dir_watchable(dir) {
            return;
        }
        if self.wd_to_path.len() >= self.max_watches {
            let _ = self.index.mark_dir_degraded(dir);
            return;
        }
        if let Ok(wd) = self.handle.add_watch(dir, WATCH_MASK) {
            if let Some(old_path) = self.wd_to_path.insert(wd, dir.to_path_buf()) {
                self.path_to_wd.remove(&old_path);
            }
            self.path_to_wd.insert(dir.to_path_buf(), wd);
            self.sync_watched_count();
        }
    }

    fn register_watch_recursive(&mut self, start_dir: &Path) {
        let Some(root) = self.index.owner_root_for(start_dir) else {
            return;
        };
        if !self.index.is_dir_watchable(start_dir) {
            return;
        }
        let Ok(start_canon) = fs::canonicalize(start_dir) else {
            return;
        };
        let start_depth = start_canon
            .strip_prefix(root)
            .map(|r| r.components().count())
            .unwrap_or(0);
        let work_root = is_work_root(root);
        let mut visited: HashSet<PathBuf> = HashSet::new();
        let mut stack: Vec<(PathBuf, usize)> = vec![(start_canon, start_depth)];

        while let Some((dir, depth)) = stack.pop() {
            let Ok(meta) = fs::symlink_metadata(&dir) else {
                continue;
            };
            if meta.file_type().is_symlink() || !meta.is_dir() {
                continue;
            }
            let Ok(canon_dir) = fs::canonicalize(&dir) else {
                continue;
            };
            if !canon_dir.starts_with(root) || is_network_or_fuse_mount(&canon_dir) {
                continue;
            }
            if canon_dir != *root && has_hidden_or_sensitive_relative(&canon_dir, root) {
                continue;
            }
            if !visited.insert(canon_dir.clone()) {
                continue;
            }
            let (inspection, children) =
                inspect_directory(&canon_dir, depth, work_root, &self.index.non_utf8_skipped);
            if inspection != DirInspection::Traverse {
                continue;
            }
            self.register_watch(&canon_dir);
            for child in children {
                if child.is_dir {
                    stack.push((child.path, depth + 1));
                }
            }
        }
    }

    fn unwatch_subtree(&mut self, prefix: &Path) {
        let removed: Vec<(i32, PathBuf)> = self
            .wd_to_path
            .iter()
            .filter(|(_, p)| *p == prefix || p.starts_with(prefix))
            .map(|(&w, p)| (w, p.clone()))
            .collect();
        for (w, p) in removed {
            self.handle.rm_watch(w);
            self.wd_to_path.remove(&w);
            self.path_to_wd.remove(&p);
            self.dir_rates.remove(&w);
            self.degraded_at.remove(&p);
        }
        self.degraded_at
            .retain(|p, _| p != prefix && !p.starts_with(prefix));
        self.sync_watched_count();
    }

    fn seed_all_watches(&mut self) {
        let mut list = Vec::new();
        if let Ok(conn) = self.index.reader.lock() {
            if let Ok(mut stmt) = conn.prepare("SELECT path FROM directories WHERE degraded = 0") {
                if let Ok(iter) = stmt.query_map([], |r| r.get::<_, String>(0)) {
                    for p in iter.flatten() {
                        list.push(PathBuf::from(p));
                    }
                }
            }
        }
        for root in &self.index.allowed_roots {
            list.push(root.clone());
        }
        for dir in list {
            self.register_watch(&dir);
            if self.path_to_wd.contains_key(&dir) {
                self.degraded_at.remove(&dir);
            }
        }
        // Drop any previously held watches that became opted-out or deleted during scan.
        let stale: Vec<(i32, PathBuf)> = self
            .wd_to_path
            .iter()
            .filter(|(_, p)| !self.index.is_dir_watchable(p))
            .map(|(&w, p)| (w, p.clone()))
            .collect();
        for (w, p) in stale {
            self.handle.rm_watch(w);
            self.wd_to_path.remove(&w);
            self.path_to_wd.remove(&p);
            self.dir_rates.remove(&w);
            self.degraded_at.remove(&p);
        }
        self.sync_watched_count();
    }

    fn drain_inotify_events(&mut self, buf: &mut [u8]) -> bool {
        use fs_safe::inotify::InotifyEventHeader;

        let hdr_size = std::mem::size_of::<InotifyEventHeader>();
        let mut overflowed = false;
        loop {
            let n = self.handle.read_raw(buf);
            if n <= 0 {
                break;
            }
            let n = n as usize;
            let mut offset = 0usize;
            let now = Instant::now();

            while offset + hdr_size <= n {
                // SAFETY: `offset + hdr_size <= n` and `InotifyEventHeader` is POD (`#[repr(C)]`).
                let hdr: InotifyEventHeader = unsafe {
                    std::ptr::read_unaligned(buf.as_ptr().add(offset).cast::<InotifyEventHeader>())
                };
                let name_start = offset + hdr_size;
                let name_len = hdr.len as usize;
                let next_offset = name_start.saturating_add(name_len);
                if next_offset > n {
                    break;
                }
                offset = next_offset;

                let name_slice = (name_len > 0).then_some(&buf[name_start..name_start + name_len]);
                if self.handle_raw_event(hdr, name_slice, now) {
                    overflowed = true;
                }
            }
        }
        overflowed
    }

    /// Processes a single decoded inotify header + optional raw NUL-padded filename.
    /// Returns `true` iff `IN_Q_OVERFLOW` was observed.
    fn handle_raw_event(
        &mut self,
        hdr: fs_safe::inotify::InotifyEventHeader,
        raw_name: Option<&[u8]>,
        now: Instant,
    ) -> bool {
        use fs_safe::inotify::*;

        if (hdr.mask & IN_Q_OVERFLOW) != 0 {
            return true;
        }

        if (hdr.mask & IN_IGNORED) != 0 {
            if let Some(old_p) = self.wd_to_path.remove(&hdr.wd) {
                if self.path_to_wd.get(&old_p) == Some(&hdr.wd) {
                    self.path_to_wd.remove(&old_p);
                }
                self.dir_rates.remove(&hdr.wd);
                self.sync_watched_count();
            }
            return false;
        }

        let Some(dir_path) = self.wd_to_path.get(&hdr.wd).cloned() else {
            return false;
        };

        if (hdr.mask & IN_DELETE_SELF) != 0 {
            self.handle.rm_watch(hdr.wd);
            self.wd_to_path.remove(&hdr.wd);
            if self.path_to_wd.get(&dir_path) == Some(&hdr.wd) {
                self.path_to_wd.remove(&dir_path);
            }
            self.dir_rates.remove(&hdr.wd);
            self.degraded_at.remove(&dir_path);
            self.sync_watched_count();
            self.debounced.insert(dir_path, (PendingEvent::Delete, now));
            return false;
        }
        if (hdr.mask & IN_MOVE_SELF) != 0 {
            // Do NOT drop the watch descriptor on IN_MOVE_SELF: kernel watch
            // descriptors follow the same inode across renames, and the parent
            // dir's paired IN_MOVED_FROM/IN_MOVED_TO updates `wd_to_path` &
            // descendant watches (while unpaired moves outside roots expire and
            // drop the watch subtree cleanly).
            return false;
        }

        let Some(raw_name) = raw_name else {
            return false;
        };
        let nul_pos = raw_name
            .iter()
            .position(|&b| b == 0)
            .unwrap_or(raw_name.len());
        let name_bytes = &raw_name[..nul_pos];
        if name_bytes.is_empty() {
            return false;
        }
        let Ok(name_str) = std::str::from_utf8(name_bytes) else {
            self.index.non_utf8_skipped.fetch_add(1, Ordering::Relaxed);
            return false;
        };

        if name_str == ".orcaignore" || name_str == "CACHEDIR.TAG" {
            self.handle_opt_out_marker(hdr, &dir_path, now);
            return false;
        }

        let child_ignored =
            is_hidden_or_sensitive_name(name_str) || is_temp_artifact_name(name_str);
        let child_path = dir_path.join(name_str);
        let is_dir_evt = (hdr.mask & IN_ISDIR) != 0;

        // Per-directory burst circuit breaker (> 200 filtered events/s -> rm_watch
        // + degraded = 1, automatically re-armed after cooldown). Never double-counts
        // regular-file `IN_CREATE` + `IN_CLOSE_WRITE` and ignores temp/hidden noise.
        let counts_for_rate = !child_ignored
            && ((hdr.mask & (IN_CLOSE_WRITE | IN_MOVED_TO | IN_MOVED_FROM | IN_DELETE)) != 0
                || ((hdr.mask & IN_CREATE) != 0 && is_dir_evt));
        if counts_for_rate && self.check_dir_rate_tripped(hdr.wd, &dir_path, now) {
            return false;
        }

        // Pair `IN_MOVED_FROM` / `IN_MOVED_TO` cookies BEFORE applying the
        // temp/hidden filename filter so editor backup saves (`notes.md -> notes.md~`)
        // and atomic saves (`notes.md.tmp -> notes.md`) consume cookies cleanly.
        if (hdr.mask & IN_MOVED_FROM) != 0 {
            if hdr.cookie != 0 {
                self.pending_moves
                    .insert(hdr.cookie, (child_path, child_ignored, now));
            } else if !child_ignored {
                self.debounced
                    .insert(child_path, (PendingEvent::Delete, now));
            }
        } else if (hdr.mask & IN_MOVED_TO) != 0 {
            self.handle_moved_to(hdr.cookie, child_path, child_ignored, is_dir_evt, now);
        } else if child_ignored {
            return false;
        } else if (hdr.mask & IN_DELETE) != 0 {
            self.debounced
                .insert(child_path, (PendingEvent::Delete, now));
        } else if (hdr.mask & (IN_CREATE | IN_CLOSE_WRITE)) != 0 {
            self.debounced
                .insert(child_path.clone(), (PendingEvent::Upsert, now));
            if is_dir_evt && (hdr.mask & IN_CREATE) != 0 {
                self.register_watch_recursive(&child_path);
            }
        }
        false
    }

    fn handle_opt_out_marker(
        &mut self,
        hdr: fs_safe::inotify::InotifyEventHeader,
        dir_path: &Path,
        now: Instant,
    ) {
        use fs_safe::inotify::*;

        if hdr.cookie != 0 && (hdr.mask & IN_MOVED_TO) != 0 {
            if let Some((old_path, old_ignored, _)) = self.pending_moves.remove(&hdr.cookie) {
                if !old_ignored && old_path != dir_path && !old_path.starts_with(dir_path) {
                    self.unwatch_subtree(&old_path);
                    self.debounced.insert(old_path, (PendingEvent::Delete, now));
                }
            }
        }
        // Only unwatch & purge entire subtree when an opt-out marker is
        // added/written (never when `.orcaignore` / `CACHEDIR.TAG` is deleted).
        if (hdr.mask & (IN_CREATE | IN_MOVED_TO | IN_CLOSE_WRITE)) != 0 {
            self.unwatch_subtree(dir_path);
            self.debounced
                .retain(|p, _| p != dir_path && !p.starts_with(dir_path));
            self.pending_moves
                .retain(|_, (p, _, _)| p != dir_path && !p.starts_with(dir_path));
            let _ = self.index.delete_path(dir_path);
        }
    }

    fn check_dir_rate_tripped(&mut self, wd: i32, dir_path: &Path, now: Instant) -> bool {
        let rate = self.dir_rates.entry(wd).or_insert((now, 0));
        if now.duration_since(rate.0) >= Duration::from_secs(1) {
            *rate = (now, 1);
            return false;
        }
        rate.1 += 1;
        if rate.1 > WATCHER_CIRCUIT_BREAKER_PER_SEC {
            self.handle.rm_watch(wd);
            self.wd_to_path.remove(&wd);
            self.path_to_wd.remove(dir_path);
            self.dir_rates.remove(&wd);
            self.sync_watched_count();
            let _ = self.index.mark_dir_degraded(dir_path);
            self.degraded_at.insert(dir_path.to_path_buf(), now);
            tracing::warn!(
                dir = %dir_path.display(),
                "inotify circuit breaker tripped (>200 filtered events/s); marked degraded"
            );
            return true;
        }
        false
    }

    fn handle_moved_to(
        &mut self,
        cookie: u32,
        child_path: PathBuf,
        child_ignored: bool,
        is_dir_evt: bool,
        now: Instant,
    ) {
        if cookie != 0 {
            if let Some((old_path, old_ignored, _)) = self.pending_moves.remove(&cookie) {
                match (old_ignored, child_ignored) {
                    (false, true) => {
                        // Moved to temp/hidden (e.g. vim `notes.md -> notes.md~`
                        // or `Dir -> .Dir`): consume cookie cleanly!
                        self.unwatch_subtree(&old_path);
                        let keep_newer_upsert = matches!(
                            self.debounced.get(&old_path),
                            Some((PendingEvent::Upsert, up_ts)) if *up_ts > now
                        );
                        if !keep_newer_upsert {
                            self.debounced.insert(old_path, (PendingEvent::Delete, now));
                        }
                    }
                    (true, false) => {
                        // Atomic save (`notes.md.tmp -> notes.md`): upsert target!
                        self.debounced
                            .insert(child_path.clone(), (PendingEvent::Upsert, now));
                        if is_dir_evt {
                            self.register_watch_recursive(&child_path);
                        }
                    }
                    (true, true) => {
                        // Temp-to-temp rename: consume cookie and ignore.
                    }
                    (false, false) => {
                        self.debounced.remove(&old_path);
                        self.debounced.remove(&child_path);
                        let _ = self.index.rename_entry(&old_path, &child_path);
                        self.remap_moved_watches(&old_path, &child_path, is_dir_evt);
                    }
                }
                return;
            }
        }
        if child_ignored {
            return;
        }
        self.debounced
            .insert(child_path.clone(), (PendingEvent::Upsert, now));
        if is_dir_evt {
            self.register_watch_recursive(&child_path);
        }
    }

    fn remap_moved_watches(&mut self, old_path: &Path, child_path: &Path, is_dir_evt: bool) {
        // Remap both the renamed directory AND all descendant watched
        // subdirectories so child watches stay synced with disk paths.
        let moved_watches: Vec<(i32, PathBuf)> = self
            .wd_to_path
            .iter()
            .filter(|(_, p)| *p == old_path || p.starts_with(old_path))
            .map(|(&w, p)| (w, p.clone()))
            .collect();
        // If overwriting an existing watched directory (e.g.
        // `rename(DirA, EmptyDirB)`), drop the overwritten
        // target's stale `wd` BEFORE remapping so its impending
        // `IN_DELETE_SELF` never purges the moved subtree!
        let stale_target_wds: Vec<(i32, PathBuf)> = self
            .wd_to_path
            .iter()
            .filter(|(w, p)| {
                (*p == child_path || p.starts_with(child_path))
                    && !moved_watches.iter().any(|(mw, _)| mw == *w)
            })
            .map(|(&w, p)| (w, p.clone()))
            .collect();
        for (stale_wd, stale_p) in stale_target_wds {
            self.handle.rm_watch(stale_wd);
            self.wd_to_path.remove(&stale_wd);
            self.path_to_wd.remove(&stale_p);
            self.dir_rates.remove(&stale_wd);
            self.degraded_at.remove(&stale_p);
        }
        if !moved_watches.is_empty() {
            if self.index.is_dir_watchable(child_path) {
                for (w, old_p) in moved_watches {
                    self.path_to_wd.remove(&old_p);
                    let new_p = if old_p == old_path {
                        child_path.to_path_buf()
                    } else if let Ok(rel) = old_p.strip_prefix(old_path) {
                        child_path.join(rel)
                    } else {
                        continue;
                    };
                    self.wd_to_path.insert(w, new_p.clone());
                    self.path_to_wd.insert(new_p, w);
                }
            } else {
                // Moved into a landmark root or opted-out dir -> unwatch.
                for (w, old_p) in moved_watches {
                    self.handle.rm_watch(w);
                    self.wd_to_path.remove(&w);
                    self.path_to_wd.remove(&old_p);
                    self.dir_rates.remove(&w);
                    self.degraded_at.remove(&old_p);
                }
            }
            self.sync_watched_count();
        } else if is_dir_evt {
            // Moved in from a landmark root (`~/Work`) or previously
            // unwatched dir -> recursively watch eligible subdirs!
            self.register_watch_recursive(child_path);
        }
    }

    fn handle_overflow(&mut self) -> u64 {
        tracing::warn!("inotify queue overflow detected; reconciling index");
        self.pending_moves.clear();
        self.debounced.clear();
        self.degraded_at.clear();
        let _ = self.index.reconcile_startup();
        let reseed_gen = self.index.watch_reseed_gen.load(Ordering::Acquire);
        self.seed_all_watches();
        reseed_gen
    }

    fn expire_pending_moves(&mut self, now: Instant) {
        // Expire unpaired IN_MOVED_FROM events into deletes after debounce window, and drop
        // any watches under directories moved outside watched roots. Never overwrite a newer
        // pending Upsert for the same path!
        let expired_cookies: Vec<u32> = self
            .pending_moves
            .iter()
            .filter(|(_, (_, _, ts))| now.duration_since(*ts) >= WATCHER_DEBOUNCE)
            .map(|(&c, _)| c)
            .collect();
        for c in expired_cookies {
            if let Some((old_path, old_ignored, ts)) = self.pending_moves.remove(&c) {
                self.unwatch_subtree(&old_path);
                if !old_ignored {
                    let keep_newer_upsert = matches!(
                        self.debounced.get(&old_path),
                        Some((PendingEvent::Upsert, up_ts)) if *up_ts >= ts
                    );
                    if !keep_newer_upsert {
                        self.debounced.insert(old_path, (PendingEvent::Delete, ts));
                    }
                }
            }
        }
    }

    fn flush_debounced(&mut self, now: Instant) {
        let ready: Vec<(PathBuf, PendingEvent)> = self
            .debounced
            .iter()
            .filter(|(_, (_, ts))| now.duration_since(*ts) >= WATCHER_DEBOUNCE)
            .map(|(p, (ev, _))| (p.clone(), *ev))
            .collect();

        for (path, ev) in ready {
            self.debounced.remove(&path);
            match ev {
                PendingEvent::Upsert => {
                    let _ = self.index.upsert_single_path(&path);
                }
                PendingEvent::Delete => {
                    // Before deleting from DB, verify on disk: if a regular file/dir still
                    // exists (e.g. editor save replaced file via rename+recreate), upsert it!
                    match fs::symlink_metadata(&path) {
                        Ok(meta)
                            if !meta.file_type().is_symlink()
                                && (meta.is_file() || meta.is_dir()) =>
                        {
                            let _ = self.index.upsert_single_path(&path);
                            if meta.is_dir() {
                                self.register_watch_recursive(&path);
                            }
                        }
                        _ => {
                            let _ = self.index.delete_path(&path);
                        }
                    }
                }
            }
        }
    }

    fn rearm_degraded_dirs(&mut self, now: Instant, degraded_cooldown: Duration) {
        if self.degraded_at.is_empty() {
            return;
        }
        let rearm_dirs: Vec<PathBuf> = self
            .degraded_at
            .iter()
            .filter(|(_, ts)| now.duration_since(**ts) >= degraded_cooldown)
            .map(|(p, _)| p.clone())
            .collect();
        for dir in rearm_dirs {
            self.degraded_at.remove(&dir);
            match fs::symlink_metadata(&dir) {
                Ok(meta) if !meta.file_type().is_symlink() && meta.is_dir() => {
                    let _ = self.index.upsert_single_path(&dir);
                    self.register_watch_recursive(&dir);
                }
                _ => {
                    let _ = self.index.delete_path(&dir);
                }
            }
        }
    }
}

impl FileIndex {
    /// Spawns a background scoped Linux `inotify` watcher respecting `cfg.max_watches`,
    /// the `> 200/s` per-directory circuit breaker, kernel move cookie pairing, `350 ms`
    /// coalescing debounce, `IN_Q_OVERFLOW` reconciliation, and `CancellationToken` shutdown.
    pub fn spawn_watcher(
        self: &Arc<Self>,
        cancel: CancellationToken,
    ) -> Result<tokio::task::JoinHandle<()>, FileError> {
        self.spawn_watcher_with_on_ready(cancel, |_| {})
    }

    /// Like [`Self::spawn_watcher`], but invokes `on_ready(self.status())` once initial
    /// `inotify` watch seeding completes so callers immediately observe the live `watched_dirs`
    /// count without racing against startup reconciliation.
    #[cfg(target_os = "linux")]
    pub fn spawn_watcher_with_on_ready<F>(
        self: &Arc<Self>,
        cancel: CancellationToken,
        on_ready: F,
    ) -> Result<tokio::task::JoinHandle<()>, FileError>
    where
        F: FnOnce(FileIndexStatus) + Send + 'static,
    {
        self.spawn_watcher_with_options(cancel, WATCHER_DEGRADED_COOLDOWN, on_ready)
    }

    #[cfg(target_os = "linux")]
    pub(super) fn spawn_watcher_with_options<F>(
        self: &Arc<Self>,
        cancel: CancellationToken,
        degraded_cooldown: Duration,
        on_ready: F,
    ) -> Result<tokio::task::JoinHandle<()>, FileError>
    where
        F: FnOnce(FileIndexStatus) + Send + 'static,
    {
        if !self.config.watch_enabled {
            let index = Arc::clone(self);
            return Ok(tokio::spawn(async move {
                on_ready(index.status());
            }));
        }

        let handle = fs_safe::inotify::InotifyHandle::new()
            .map_err(|e| FileError::Watcher(format!("inotify_init1 failed: {e}")))?;

        let index = Arc::clone(self);
        let join = tokio::task::spawn_blocking(move || {
            index.run_watcher_loop(handle, cancel, degraded_cooldown, on_ready);
        });
        Ok(join)
    }

    #[cfg(not(target_os = "linux"))]
    pub fn spawn_watcher_with_on_ready<F>(
        self: &Arc<Self>,
        _cancel: CancellationToken,
        on_ready: F,
    ) -> Result<tokio::task::JoinHandle<()>, FileError>
    where
        F: FnOnce(FileIndexStatus) + Send + 'static,
    {
        let index = Arc::clone(self);
        Ok(tokio::spawn(async move {
            on_ready(index.status());
        }))
    }

    #[cfg(target_os = "linux")]
    fn run_watcher_loop<F>(
        &self,
        handle: fs_safe::inotify::InotifyHandle,
        cancel: CancellationToken,
        degraded_cooldown: Duration,
        on_ready: F,
    ) where
        F: FnOnce(FileIndexStatus),
    {
        let mut state = WatcherState::new(self, handle);

        // Snapshot reseed generation BEFORE initial seed so any concurrent startup reconcile
        // finishing mid-seed triggers a re-seed pass on the first loop tick (zero race window).
        let mut last_reseed_gen = self.watch_reseed_gen.load(Ordering::Acquire);
        state.seed_all_watches();
        on_ready(self.status());

        let mut buf = vec![0u8; 32 * 1024];

        while !cancel.is_cancelled() {
            if state.handle.poll_readable(60) && state.drain_inotify_events(&mut buf) {
                last_reseed_gen = state.handle_overflow();
            }

            // Re-seed watches whenever startup reconciliation or full reindex completes so
            // first-start subdirectories discovered after watcher launch are always watched.
            let cur_reseed_gen = self.watch_reseed_gen.load(Ordering::Acquire);
            if cur_reseed_gen != last_reseed_gen {
                last_reseed_gen = cur_reseed_gen;
                state.seed_all_watches();
            }

            let now = Instant::now();
            state.expire_pending_moves(now);
            state.flush_debounced(now);
            state.rearm_degraded_dirs(now, degraded_cooldown);
        }

        self.watched_dirs.store(0, Ordering::Relaxed);
    }
}
