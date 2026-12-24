# Orca handoff · 24 December 2026

**Start here.** The engineering checkpoint is `b863c40`, based on `b0592a1` on `main`. The follow-up commit adds this handoff, the synthetic MP4 and an editor test. The working product is a **supervised alpha**. No public release is approved. The earlier [engineering review](review/ASSISTANT_IMPLEMENTATION.md) contains results on earlier builds. Its last section, hashes and timings refer to those builds. Use this file for the checkpoint status.

## Restore the project

When using the supplied bundle on a new machine, run the following from the directory containing it.

```sh
git clone Orca-Handoff.bundle orca
cd orca
git status --short --branch
git log -2 --oneline
git remote -v
```

A bundle clone initially names the bundle file as its remote. The original project remote is `git@github.com:orcawhisperer/orca.git`. To reconnect an authorized clone, use `git remote set-url origin git@github.com:orcawhisperer/orca.git` then `git fetch origin`. Check for upstream changes before publishing. With an existing checkout, keep local edits safe by fetching the bundle into a separate branch with `git fetch /absolute/path/Orca-Handoff.bundle main:orca-handoff`. No push was made during the handoff.

The bundle includes Git history and source. Rebuild the binaries. Bring your own credentials and model weights. No real user memory, chat database, API keys, operating system image or running processes are required to restore the source. For the daemon, see [configuration](README.md#configuration) and [Gemini notes](review/ASSISTANT_CLOUD.md). A private one-line key file under a directory with mode 0700 is supported. Keep the file at 0600 or 0400. Avoid putting keys in shell history, build scripts or the repository.

## Product direction and current boundaries

Build a voice-first assistant that can take a goal, work across steps, survive a correction, and show what actually happened. Cloud reasoning comes first. Keep speech and authorization local where possible, then improve offline quality. Use [Skydive](https://openai.com/index/meet-skydive/) as the reference for spoken corrections and visible takeover. [Omadive](https://github.com/ribeck18/omadive) was compared separately. The [coverage map](review/ASSISTANT_COVERAGE.md) and [pilot](review/ASSISTANT_PILOT.md) describe what to exercise.

- **Daemon and shell.** Start in Hybrid with push-to-talk. The browser extension is optional for desktop use and needed for tab and DOM control. Wake detection is opt-in. Broader commands require the explicit `[wake] full_assistant = true` setting. Nearby audio can trigger them. Live streaming has separate behavior.
- **Memory and drafts.** Saved facts, temporary chat notes, history and unsent drafts have different lifetimes. Source selection and one-time approval are revision-bound. Recent additions include changing the selected note, returning after a detour and applying a saved update format. See [the guide](review/ASSISTANT_GUIDE.md), `src/daemon/draft/`, `src/daemon/memory_review.rs` and `src/memory/update_format.rs`.
- **Experimental editor.** `desktop/` is a separate Python controller. It drives real Blender Video Sequencer operations through a constrained bridge and real Mousepad input through XTest. The guest runs in a disposable Bubblewrap namespace with a private Xvfb display. The parent can send only the test workspace to Gemini in the supplied test. Never point this development harness at a personal desktop. There is no installed editor UI, speech-to-editor connection, DaVinci Resolve bridge or unrestricted computer control yet.

## Reproduce the checks

Use Linux with the native build dependencies in [README](README.md) and [CI](.github/workflows/ci.yml). Rust 1.89 is the declared minimum. Run from the repository root, with no live user session or credentials needed for these checks.

```sh
cargo build --locked --bins
cargo fmt --all -- --check
ORCA_REQUIRE_BWRAP_TESTS=1 cargo test --locked --workspace --all-targets --no-fail-fast -- --test-threads=3
cargo clippy --locked --workspace --all-targets -- -D warnings
python3 -B review/assistant_checks.py --strict
python3 -B review/assistant_pilot.py
python3 -B review/assistant_memory_control.py
```

The editor test is independent of Cargo. It needs Linux with unprivileged user namespaces, Bubblewrap, Xvfb, xkbcomp, libX11, libXtst, Mousepad, Blender with the Video Editing template, FFmpeg, ffprobe and Python with NumPy. The development host used Python 3.14, Blender 5.2 and software graphics. The launcher checks system packages and Blender's extracted distribution via a symlink at `~/.local/bin/blender`. Use a new output directory for each run.

```sh
python3 -I -B review/assistant_workspace.py --output ./orca-demo-local
```

This test uses scripted decisions by default. It creates isolated apps, checks a cancelled action, rejects stale input and Ctrl+O, edits and corrects a list, trims a clip, adds a title, and checks text, audio signal, frame alignment and the unchanged source. The video and text cases also run separately with `--app video` or `--app text`. For a paid replay, explicitly set `GEMINI_API_KEY` in the test process environment and add `--gemini`. Use only eligible synthetic data. That path uses Gemini 3.5 Flash Lite, stateless interactions, and up to 16 requests per goal. Model decisions can vary. Tests fail when the actual output misses expectations.

## Evidence at transfer

| Check | What happened |
| --- | --- |
| Rust workspace, checkpoint source | 1,143 passed, 0 failed and 7 ignored across eight suites. Clippy passed with warnings denied. |
| Real Gemini with synthetic data | Earlier exercises covered text, search, speech and browser actions. For the new editor a successful two-goal Blender run used five calls. The original 12-second clip became six seconds without giving timestamps, then five seconds with the bottom title “In Orbit” for exactly two seconds. All 144 and 120 output frames were compared to the intended frame and its neighbors outside the title area. The audio signal remained present. |
| Mousepad | Two real Gemini requests to number and reorder a list took five model calls total in the successful run. Both files matched expected text byte for byte. |
| Regression and recovery | One early attempt trimmed one second repeatedly, another rotated the list twice. Also observed repeated Save, extra frame requests and stale controls. Added one change per operation per request, terminal save and render checks, and cut detection. Passing examples do not establish a reliability rate. |
| Endurance | An earlier staging daemon completed eight hours, 720 fixed turns and 280 scripted turns with zero harness errors. A superseded second run stopped during handoff. The checkpoint still needs its own endurance run. |
| Release | Physical microphones, interruptions on real hardware and the uncoached user pilot remain open. Use [the release plan](review/A_PLUS_PLAN.md) and [scorecard](review/ASSISTANT_SCORECARD.md). Never count synthetic runs as physical or user evidence. |

## Next session, in priority order

1. **Make the edit visible and interruptible.** Start at `desktop/agent.py`, `planner.py`, `sandbox.py` and `guest/`. Add an opt-in single-workspace viewer with a live preview, Stop, takeover, undo and Save a copy. Keep the original untouched. Revoke the old grant before a correction, stop a running Blender render, and reject late proposals before input or upload. Test takeover during a blocked model call. Check partial writes and group multi-step undo by request. Harden and format the experimental code before installation.
2. **Connect speech.** Route explicit “in the editor” requests through the private path in `src/daemon/turn.rs`. Bind a same-user Unix socket under the private runtime directory to the session that was armed before speech began. Check `FocusTarget::started_ms`. Wire cancellation through `voice.rs` and mode changes through `state.rs`. Block uploads in Local, privacy and clock-only modes. Keep editor content out of ordinary history. Never infer approval from a model or screen. Demonstrate a fully spoken edit, interruption and correction without keyboard input after opt-in.
3. **Test continuity with real Gemini.** Find two synthetic notes, select the second, change to the first, revoke the stale approval, draft for review, interrupt, detour to the time and resume using a saved style. Check failed selections cannot block later formatting. Exercise compound requests and inspect the saved result for invented facts.
4. **Freeze a fresh build.** Rerun CI, browser and shell checks, latency and the eight-hour workload on that exact binary. Measure microphone, wake, interruption, local fallback and cold-start behavior separately. Update the report and scorecard with new hashes. Test Resolve on a licensed installation before claiming support.

**Suggested continuation prompt**

> Read HANDOFF.md and review/A_PLUS_PLAN.md. Continue the supervised Orca alpha from the checked-out commit. Start with the offline editor regression, then build the visible interruptible workspace and opt-in voice bridge. Prioritize a verified, reversible spoken video edit with correction. Keep real Gemini tests synthetic, preserve user control and report unsupported capabilities honestly.
