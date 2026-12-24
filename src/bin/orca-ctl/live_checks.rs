//! On-demand desktop checks. No recording, speech, model generation or page access.
//! Only fixed summaries leave this module. Device names, bindings and raw process
//! output may contain private text and must never be echoed to the drawer.
use super::{
    build_doctor_report, default_xdg_config_dir, expand_tilde, is_executable_file_path,
    load_config_read_only, print_doctor, Cli, Config, DoctorCheckResult as Check, DoctorStatus,
    IpcClient, IpcRequest, IpcResponse, RuntimeMode,
};
use serde_json::Value;
use std::os::unix::fs::MetadataExt;
use std::path::Path;
use std::process::{ExitCode, Stdio};
use std::time::Duration;
use tokio::io::AsyncReadExt;
use tokio::time::timeout;

const DEADLINE: Duration = Duration::from_millis(1800);
const MAX_BYTES: u64 = 512 * 1024;

fn check(name: &str, status: DoctorStatus, summary: &str, tip: &str) -> Check {
    Check {
        name: name.into(),
        status,
        summary: summary.into(),
        issues: if tip.is_empty() {
            Vec::new()
        } else {
            vec![tip.into()]
        },
    }
}

// An installed filename is not a verified model. Read only distribution
// files for the active engine on this explicit check, never on each turn.
async fn verified_models(dir: &Path, specs: Vec<orca::ort_runtime::ModelDownloadSpec>) -> bool {
    let dir = dir.to_path_buf();
    tokio::task::spawn_blocking(move || {
        !specs.is_empty()
            && specs
                .iter()
                .all(|spec| spec.verify_file(&dir.join(spec.filename)).is_ok())
    })
    .await
    .unwrap_or(false)
}

fn executable(name: &str) -> bool {
    let path = Path::new(name);
    if path.is_absolute() {
        return is_executable_file_path(path);
    }
    path.components().count() == 1
        && std::env::var_os("PATH").is_some_and(|paths| {
            std::env::split_paths(&paths)
                .any(|dir| dir.is_absolute() && is_executable_file_path(&dir.join(path)))
        })
}

async fn output(program: &str, args: &[&str]) -> Option<String> {
    timeout(DEADLINE, async {
        let mut child = orca::proc::tokio_command(program)
            .args(args)
            .env("LC_ALL", "C.UTF-8")
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .kill_on_drop(true)
            .spawn()
            .ok()?;
        let mut text = String::new();
        child
            .stdout
            .take()?
            .take(MAX_BYTES + 1)
            .read_to_string(&mut text)
            .await
            .ok()?;
        if text.len() as u64 > MAX_BYTES || !child.wait().await.ok()?.success() {
            return None;
        }
        Some(text)
    })
    .await
    .ok()
    .flatten()
}

fn audio_device(input: bool, mute: Option<&str>) -> Check {
    use DoctorStatus::*;
    let label = if input { "Microphone" } else { "Speakers" };
    match mute.map(str::trim) {
        Some("Mute: no") => check(label, Pass, "Available and unmuted", ""),
        Some("Mute: yes") => check(label, Warn, "Muted", "Unmute in Sound settings."),
        _ => check(
            label,
            Warn,
            "Could not verify the audio device",
            "Check the selected device in Sound settings.",
        ),
    }
}

fn bindings(raw: Option<&str>) -> bool {
    let Some(Value::Array(items)) = raw.and_then(|s| serde_json::from_str(s).ok()) else {
        return false;
    };
    [
        "Orca push-to-talk (hold)",
        "Orca push-to-talk (release)",
        "Cancel Orca",
    ]
    .iter()
    .all(|label| items.iter().any(|b| b["description"] == *label))
}

fn shell_check(raw: Option<&str>, bundle: Option<&str>) -> Check {
    use DoctorStatus::*;
    let shell: Value = raw
        .and_then(|s| serde_json::from_str(s).ok())
        .unwrap_or_default();
    if shell["loaded"] != true {
        check(
            "Voice glow",
            Warn,
            "Shell status unavailable",
            "Enable Orca in the Omarchy bar and reload plugins.",
        )
    } else if bundle.is_some() && shell["bundle"].as_str() != bundle {
        check(
            "Voice glow",
            Warn,
            "Older shell files are running",
            "Run omarchy-shell shell reloadPlugins.",
        )
    } else if shell["mode"] == "off" {
        check(
            "Voice glow",
            Info,
            "Off by choice",
            "Select Pill or Edge below to preview.",
        )
    } else {
        check("Voice glow", Pass, "Loaded on the desktop", "")
    }
}

fn running_install(pid: u32, installed: &Path) -> Option<bool> {
    let running = std::fs::metadata(format!("/proc/{pid}/exe")).ok()?;
    let disk = installed.metadata().ok()?;
    Some(running.dev() == disk.dev() && running.ino() == disk.ino())
}

// Check the loopback model catalog only in Local mode. No auth, redirects,
// proxy, user input or inference. A missing catalog is inconclusive.
async fn local_model(cfg: &Config) -> Option<bool> {
    let base = orca::config::validate_runtime_local_base_url(&cfg.runtime.local_base_url).ok()?;
    let client = reqwest::Client::builder()
        .no_proxy()
        .redirect(reqwest::redirect::Policy::none())
        .timeout(DEADLINE)
        .build()
        .ok()?;
    let mut response = client
        .get(format!("{base}/models"))
        .send()
        .await
        .ok()?
        .error_for_status()
        .ok()?;
    let mut buf = Vec::new();
    while let Some(chunk) = response.chunk().await.ok()? {
        if buf.len() + chunk.len() > MAX_BYTES as usize {
            return None;
        }
        buf.extend(chunk);
    }
    let json: Value = serde_json::from_slice(&buf).ok()?;
    catalog_contains(&json, cfg.runtime.local_model.trim())
}

fn catalog_contains(json: &Value, model: &str) -> Option<bool> {
    let wire = model
        .strip_prefix("ollama/")
        .or_else(|| model.strip_prefix("local/"))
        .unwrap_or(model);
    let entries = json.get("data").unwrap_or(json).as_array()?;
    Some(
        entries
            .iter()
            .any(|item| item["id"] == model || item["id"] == wire),
    )
}

pub(super) async fn run(cli: &Cli) -> ExitCode {
    use DoctorStatus::*;
    let Ok(mut cfg) = load_config_read_only(cli.config.as_deref()) else {
        return print_doctor(
            build_doctor_report(vec![check(
                "Settings",
                Fail,
                "Settings could not be read",
                "Run orca-ctl doctor.",
            )]),
            cli.json,
        );
    };
    if let Some(key) = cfg.effective_brain_api_key_env() {
        orca::proc::register_extra_scrubbed_env_var(key);
    }
    if let Some(path) = &cli.socket {
        cfg.ipc.socket_path = expand_tilde(path);
    }
    let client = IpcClient::new(&cfg.ipc.socket_path);
    let source = cfg
        .audio
        .capture_target
        .as_deref()
        .filter(|v| !v.is_empty())
        .unwrap_or("@DEFAULT_SOURCE@");
    let sink = cfg
        .audio
        .playback_target
        .as_deref()
        .filter(|v| !v.is_empty())
        .unwrap_or("@DEFAULT_SINK@");
    let mic_args = ["get-source-mute", source];
    let out_args = ["get-sink-mute", sink];
    let (daemon, duplex, browser, shell, binds, mic, speaker) = tokio::join!(
        client.send_with_timeout(&IpcRequest::Status, DEADLINE),
        client.send_with_timeout(&IpcRequest::DuplexStatus, DEADLINE),
        client.send_with_timeout(&IpcRequest::BrowserStatus, DEADLINE),
        output("omarchy-shell", &["orca.voice", "status"]),
        output("hyprctl", &["-j", "binds"]),
        output("pactl", &mic_args),
        output("pactl", &out_args),
    );
    let mut checks = Vec::new();
    if let Ok(IpcResponse::Status(status)) = daemon {
        let same = std::env::current_exe()
            .ok()
            .and_then(|ctl| running_install(status.pid, &ctl.with_file_name("orcad")));
        checks.push(match same {
            Some(true) => check("Orca", Pass, "Running the installed build", ""),
            Some(false) => check(
                "Orca",
                Warn,
                "Running a different build",
                "Restart orcad when idle.",
            ),
            None => check("Orca", Info, "Connected, build unverified", ""),
        });
        if status.runtime_mode == RuntimeMode::Local {
            checks.push(match local_model(&cfg).await {
                Some(true) => check("Local model", Pass, "Available in the local catalog", ""),
                Some(false) => check(
                    "Local model",
                    Warn,
                    "Model missing from the local catalog",
                    "Check the configured model name or download it.",
                ),
                None => check(
                    "Local model",
                    Warn,
                    "Local catalog unreachable",
                    "Check the local server. Built-in commands work offline.",
                ),
            });
        }
        checks.push(match (status.wake_available, status.wake_enabled) {
            (true, true) => check(
                "Wake word",
                Pass,
                "Listening enabled",
                "Use orca-ctl wake off to disable.",
            ),
            (true, false) => check("Wake word", Info, "Available and off", ""),
            (false, _) if cfg.wake.enabled => check(
                "Wake word",
                Warn,
                "Requested but unavailable",
                "Check orca-ctl status for model or runtime errors. Push-to-talk still works.",
            ),
            _ => check(
                "Wake word",
                Info,
                "Off",
                "Optional. Push-to-talk works without wake models.",
            ),
        });
        checks.push(match status.asr_backend.as_deref() {
            Some("onnx") if status.asr_onnx_installed => {
                if verified_models(&cfg.asr.models_dir, orca::asr::asr_model_specs().to_vec()).await
                {
                    check("Local recognition", Pass, "Moonshine files verified", "")
                } else {
                    check(
                        "Local recognition",
                        Warn,
                        "Moonshine files unverified",
                        "Check custom models or run orca-ctl download-models --verify --asr.",
                    )
                }
            }
            Some("superwhisper") if executable(&cfg.asr.superwhisper_bin) => {
                check("Local recognition", Pass, "Superwhisper installed", "")
            }
            _ => check(
                "Local recognition",
                Warn,
                "Recognizer unverified",
                "Check Superwhisper or run orca-ctl download-models --asr.",
            ),
        });
        checks.push(
            if status.tts_engine.starts_with("noop") || !executable("pw-play") {
                check(
                    "Voice output",
                    Warn,
                    "Local playback unavailable",
                    "Check pw-play and install espeak-ng or a voice model. Restart Orca.",
                )
            } else if status.tts_engine.starts_with("espeak-ng") {
                check(
                    "Voice output",
                    Pass,
                    "Basic eSpeak NG voice configured",
                    "Try Hear the time. For a neural voice run orca-ctl download-models --kokoro, then restart Orca.",
                )
            } else {
                let kokoro=status.tts_engine.starts_with("kokoro");
                let specs = orca::tts::tts_model_specs().into_iter()
                    .filter(|spec| if kokoro { !spec.filename.contains("lessac") }
                        else {status.tts_engine.starts_with("piper") && spec.filename.contains("lessac")})
                    .collect();
                if verified_models(&cfg.tts.models_dir,specs).await {
                    check("Voice output", Pass, "Voice files verified. Player installed.", "Try Hear the time to check playback.")
                } else {
                    check("Voice output", Warn, "Voice files unverified", "Check custom models or run orca-ctl download-models --verify.")
                }
            },
        );
    } else {
        checks.push(check(
            "Orca",
            Fail,
            "Daemon unreachable",
            "Run systemctl --user start orcad.",
        ));
    }
    checks.push(if executable("pw-record") {
        audio_device(true, mic.as_deref())
    } else {
        check(
            "Microphone",
            Fail,
            "Recorder missing",
            "Install PipeWire audio tools.",
        )
    });
    checks.push(audio_device(false, speaker.as_deref()));
    checks.push(match duplex {
        Ok(IpcResponse::ConversationMode {
            conversation_mode: false,
            ..
        }) => check("Interruptions", Info, "Conversation off", ""),
        Ok(IpcResponse::ConversationMode {
            duplex_barge_in_armed: true,
            aec_active: true,
            ..
        }) => check("Interruptions", Pass, "Ready with echo cancellation", ""),
        Ok(IpcResponse::ConversationMode {
            duplex_barge_in_armed: true,
            ..
        }) => check("Interruptions", Pass, "Ready", ""),
        Ok(IpcResponse::ConversationMode {
            vad_loaded: false, ..
        }) => check(
            "Interruptions",
            Warn,
            "Speech detector unavailable",
            "Run orca-ctl audio download-vad.",
        ),
        _ => check(
            "Interruptions",
            Warn,
            "Voice interruption unavailable",
            "Check echo cancellation or try headphones.",
        ),
    });
    checks.push(if bindings(binds.as_deref()) {
        check("Shortcuts", Pass, "Hold, release and cancel registered", "")
    } else {
        check(
            "Shortcuts",
            Warn,
            "Standard shortcuts unverified",
            "Check the Orca bindings in Hyprland.",
        )
    });
    let plugin = default_xdg_config_dir().join("omarchy/plugins/orca.presence/manifest.json");
    let manifest: Value = std::fs::read(plugin)
        .ok()
        .and_then(|b| serde_json::from_slice(&b).ok())
        .unwrap_or_default();
    let bundle = manifest["entryPoints"]["service"]
        .as_str()
        .and_then(|path| path.strip_suffix("/Service.qml"));
    checks.push(shell_check(shell.as_deref(), bundle));
    checks.push(match browser {
        Ok(IpcResponse::BrowserStatus { enabled: false, .. }) => {
            check("Browser", Info, "Disabled", "")
        }
        Ok(IpcResponse::BrowserStatus {
            connected: true,
            capabilities,
            ..
        }) if capabilities
            .iter()
            .any(|c| c == "youtube_player_fullscreen")
            && capabilities.iter().any(|c| c == "focused_video_close") =>
        {
            check("Browser", Pass, "Connected with player controls", "")
        }
        Ok(IpcResponse::BrowserStatus {
            connected: true, ..
        }) => check(
            "Browser",
            Warn,
            "Player controls missing",
            "Reload Orca Browser Bridge in Extensions.",
        ),
        _ => check(
            "Browser",
            Warn,
            "Bridge disconnected",
            "Open your browser and enable Orca Browser Bridge.",
        ),
    });
    print_doctor(build_doctor_report(checks), cli.json)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn live_check_reports_stale_glow_missing_shortcuts_and_muted_audio() {
        let status = r#"{"loaded":true,"mode":"edge","bundle":"ui-rev2"}"#;
        assert_eq!(
            shell_check(Some(status), Some("ui-rev2")).status,
            DoctorStatus::Pass
        );
        assert_eq!(
            shell_check(Some(status), Some("ui-rev1")).status,
            DoctorStatus::Warn
        );
        assert_eq!(shell_check(None, None).status, DoctorStatus::Warn);
        assert_eq!(
            audio_device(true, Some("Mute: yes")).status,
            DoctorStatus::Warn
        );
        assert_eq!(audio_device(false, None).status, DoctorStatus::Warn);
        assert!(!bindings(Some(r#"[{"description":"Cancel Orca"}]"#)));
        assert!(bindings(Some(
            r#"[{"description":"Orca push-to-talk (hold)"},{"description":"Orca push-to-talk (release)"},{"description":"Cancel Orca"}]"#
        )));
        let catalog = serde_json::json!({"data": [{"id": "qwen3:8b"}]});
        assert_eq!(catalog_contains(&catalog, "ollama/qwen3:8b"), Some(true));
        assert_eq!(catalog_contains(&catalog, "local/qwen3:4b"), Some(false));
        assert_eq!(
            catalog_contains(&serde_json::Value::Null, "local/test"),
            None
        );
        let exe = std::env::current_exe().unwrap();
        assert_eq!(running_install(std::process::id(), &exe), Some(true));
    }
}
