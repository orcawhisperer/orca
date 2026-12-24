//! Cross-language golden JSON contract tests guaranteeing Rust <-> QML `Model.js` <-> MV3 `protocol.js` parity.
//!
//! Every fixture under `tests/fixtures/contracts/*.json` is validated BOTH here in Rust AND
//! by `scripts/check-contracts.mjs` against the real `shell-plugin/orca.presence/Model.js`
//! and `extension/orca-browser-bridge/protocol.js`.

use std::collections::BTreeSet;
use std::fs;
use std::path::PathBuf;

use serde::Deserialize;
use serde_json::{json, Value};

use orca::a2ui::{
    validate_surface, A2UiButtonStyle, A2UiComponent, A2UiPlacement, A2UiSurface, A2UiTone,
    A2UI_VERSION,
};
use orca::browser::{
    is_allowed_http_url, is_expected_extension_id, IncomingBridgeMessage, RpcErrorPayload,
    NATIVE_HOST_NAME, ORCA_EXPECTED_EXTENSION_ID, PROTOCOL_VERSION,
};
use orca::metrics::UiUsageSummary;
use orca::types::{GlowMode, JobEffort, JobMode, JobStatus, RouteKind, RuntimeMode};
use orca::ui_state::{
    UiBrainOption, UiFileIndexSummary, UiJobAnnouncement, UiJobItem, UiLocality, UiPresenceState,
    UiRecentTurn, UiRoute, UiStateSnapshot, UiTriggerMode, UI_STATE_VERSION,
};

fn fixture_path(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
        .join("contracts")
        .join(name)
}

fn load_fixture_json(name: &str) -> Value {
    let path = fixture_path(name);
    let raw = fs::read_to_string(&path)
        .unwrap_or_else(|err| panic!("failed to read fixture {}: {err}", path.display()));
    serde_json::from_str(&raw)
        .unwrap_or_else(|err| panic!("invalid JSON in fixture {}: {err}", path.display()))
}

fn collect_component_types(components: &[A2UiComponent], out: &mut BTreeSet<&'static str>) {
    for comp in components {
        match comp {
            A2UiComponent::Card { children, .. } => {
                out.insert("card");
                collect_component_types(children, out);
            }
            A2UiComponent::Column { children, .. } => {
                out.insert("column");
                collect_component_types(children, out);
            }
            A2UiComponent::Row { children, .. } => {
                out.insert("row");
                collect_component_types(children, out);
            }
            A2UiComponent::Text { .. } => {
                out.insert("text");
            }
            A2UiComponent::Badge { .. } => {
                out.insert("badge");
            }
            A2UiComponent::KeyValue { .. } => {
                out.insert("key_value");
            }
            A2UiComponent::CodeBlock { .. } => {
                out.insert("code_block");
            }
            A2UiComponent::Divider => {
                out.insert("divider");
            }
            A2UiComponent::Button { .. } => {
                out.insert("button");
            }
            A2UiComponent::ProgressBar { .. } => {
                out.insert("progress_bar");
            }
            A2UiComponent::MetricTile { .. } => {
                out.insert("metric_tile");
            }
            A2UiComponent::ListRow { .. } => {
                out.insert("list_row");
            }
            A2UiComponent::CopyButton { .. } => {
                out.insert("copy_button");
            }
        }
    }
}

fn build_golden_all_primitives_surface() -> A2UiSurface {
    A2UiSurface {
        version: A2UI_VERSION,
        surface_id: "golden_all_primitives_01".to_string(),
        placement: A2UiPlacement::Drawer,
        category: "usage_metrics".to_string(),
        nonce: "0123456789abcdef0123456789abcdef".to_string(),
        title: "Workspace Usage & Diagnostics".to_string(),
        subtitle: Some("All 13 A2UI v1.1 primitives".to_string()),
        risk: Some("low".to_string()),
        components: vec![A2UiComponent::Column {
            spacing: Some(8),
            children: vec![
                A2UiComponent::Card {
                    title: Some("Summary Card".to_string()),
                    children: vec![
                        A2UiComponent::Row {
                            spacing: Some(6),
                            children: vec![
                                A2UiComponent::MetricTile {
                                    label: "Turns".to_string(),
                                    value: "24".to_string(),
                                    sublabel: Some("Today".to_string()),
                                    tone: Some(A2UiTone::Accent),
                                },
                                A2UiComponent::MetricTile {
                                    label: "Est. Cost".to_string(),
                                    value: "$0.01".to_string(),
                                    sublabel: None,
                                    tone: Some(A2UiTone::Success),
                                },
                            ],
                        },
                        A2UiComponent::Text {
                            text: "Local reflex handled 62% of requests on-device.".to_string(),
                            tone: Some("muted".to_string()),
                            weight: Some("bold".to_string()),
                        },
                        A2UiComponent::Badge {
                            label: "HEALTHY".to_string(),
                            tone: Some("success".to_string()),
                        },
                        A2UiComponent::KeyValue {
                            key: "Active Brain".to_string(),
                            value: "gemini / gemini-3.5-flash-lite".to_string(),
                        },
                    ],
                },
                A2UiComponent::ProgressBar {
                    label: "On-device routing ratio".to_string(),
                    value: 62,
                    value_text: Some("62% local".to_string()),
                    tone: Some(A2UiTone::Success),
                },
                A2UiComponent::ListRow {
                    label: "ASR stage".to_string(),
                    sublabel: Some("Whisper local".to_string()),
                    value: Some("184 ms".to_string()),
                    badge: Some("FAST".to_string()),
                    tone: Some(A2UiTone::Accent),
                },
                A2UiComponent::CodeBlock {
                    text: "route=t0_fixed p50=184ms\nroute=brain p50=410ms".to_string(),
                    max_lines: Some(8),
                },
                A2UiComponent::Divider,
                A2UiComponent::Row {
                    spacing: Some(6),
                    children: vec![
                        A2UiComponent::CopyButton {
                            label: "Copy report".to_string(),
                            copy_text: "Turns: 24\nLocal: 62%".to_string(),
                            style: Some(A2UiButtonStyle::Secondary),
                        },
                        A2UiComponent::Button {
                            action_id: "window_7".to_string(),
                            label: "7 Days".to_string(),
                            style: Some("primary".to_string()),
                            hotkey: Some("1".to_string()),
                        },
                        A2UiComponent::Button {
                            action_id: "dismiss".to_string(),
                            label: "Dismiss".to_string(),
                            style: Some("ghost".to_string()),
                            hotkey: Some("escape".to_string()),
                        },
                    ],
                },
            ],
        }],
        created_at_ms: 1_764_354_600_000,
        expires_at_ms: None,
    }
}

fn build_golden_ui_state_snapshot() -> UiStateSnapshot {
    let overlay = A2UiSurface {
        version: A2UI_VERSION,
        surface_id: "approval_aabbccddeeff".to_string(),
        placement: A2UiPlacement::Overlay,
        category: "approval".to_string(),
        nonce: "fedcba9876543210fedcba9876543210".to_string(),
        title: "Approve Browser Action".to_string(),
        subtitle: Some("https://example.com".to_string()),
        risk: Some("medium".to_string()),
        components: vec![A2UiComponent::Column {
            spacing: Some(8),
            children: vec![
                A2UiComponent::KeyValue {
                    key: "Action".to_string(),
                    value: "Click 'Delete Draft'".to_string(),
                },
                A2UiComponent::Row {
                    spacing: Some(8),
                    children: vec![
                        A2UiComponent::Button {
                            action_id: "approve_execute".to_string(),
                            label: "Approve".to_string(),
                            style: Some("primary".to_string()),
                            hotkey: Some("enter".to_string()),
                        },
                        A2UiComponent::Button {
                            action_id: "deny".to_string(),
                            label: "Deny".to_string(),
                            style: Some("danger".to_string()),
                            hotkey: Some("escape".to_string()),
                        },
                    ],
                },
            ],
        }],
        created_at_ms: 1_764_354_600_000,
        expires_at_ms: Some(1_764_354_690_000),
    };

    let glance = A2UiSurface {
        version: A2UI_VERSION,
        surface_id: "glance_weather_01".to_string(),
        placement: A2UiPlacement::Drawer,
        category: "info_card".to_string(),
        nonce: "11112222333344445555666677778888".to_string(),
        title: "Seattle Weather".to_string(),
        subtitle: Some("Updated just now".to_string()),
        risk: None,
        components: vec![
            A2UiComponent::Row {
                spacing: Some(6),
                children: vec![
                    A2UiComponent::MetricTile {
                        label: "Temp".to_string(),
                        value: "18 C".to_string(),
                        sublabel: None,
                        tone: Some(A2UiTone::Accent),
                    },
                    A2UiComponent::MetricTile {
                        label: "Wind".to_string(),
                        value: "8 km/h".to_string(),
                        sublabel: None,
                        tone: None,
                    },
                ],
            },
            A2UiComponent::CopyButton {
                label: "Copy".to_string(),
                copy_text: "Seattle 18 C".to_string(),
                style: Some(A2UiButtonStyle::Secondary),
            },
        ],
        created_at_ms: 1_764_354_600_000,
        expires_at_ms: Some(1_764_354_612_000),
    };

    UiStateSnapshot {
        version: UI_STATE_VERSION,
        state: UiPresenceState::ToolRunning,
        trigger_mode: Some(UiTriggerMode::Toggle),
        transcript: Some("Check my build status and show today's usage".to_string()),
        reply: Some("Running workspace checks and summarizing today's usage.".to_string()),
        route: Some(UiRoute::Brain),
        locality: Some(UiLocality::Cloud),
        model_id: Some("gemini-3.5-flash-lite".to_string()),
        tool_name: Some("delegate_task".to_string()),
        error_message: None,
        ttfa_ms: Some(285),
        total_ms: Some(1420),
        tts_engine: "kokoro".to_string(),
        wake_enabled: true,
        wake_available: true,
        wake_phrase: None,
        wake_full_assistant: false,
        stats_turns_total: 42,
        stats_t0_hit_rate_pct: 64.5,
        stats_p50_ttfa_ms: Some(210),
        updated_at_ms: 1_764_354_600_000,
        seq: 108,
        draft_epoch: None,
            control_guide: None,
        memory_epoch: None,
        recent_turns: vec![
            UiRecentTurn {
                id: "turn-0001-local".to_string(),
                ts_utc: "2026-11-28T18:19:00Z".to_string(),
                trigger_mode: UiTriggerMode::Ptt,
                route: RouteKind::T0Fixed,
                locality: Some(UiLocality::Local),
                transcript: "mute audio".to_string(),
                full_transcript: None,
                reply: Some("Muted system output.".to_string()),
                tool_names: vec!["audio_mute".to_string()],
                ttfa_ms: Some(112),
                total_ms: Some(340),
                ok: true,
                user_feedback: None,
            },
            UiRecentTurn {
                id: "turn-0002-cloud".to_string(),
                ts_utc: "2026-11-28T18:20:00Z".to_string(),
                trigger_mode: UiTriggerMode::Cli,
                route: RouteKind::Brain,
                locality: Some(UiLocality::Cloud),
                transcript:
                    "Summarize the latest repository build status and review pending worktree changes"
                        .to_string(),
                full_transcript: Some(
                    "Summarize the latest repository build status and review pending worktree changes before we merge into main"
                        .to_string(),
                ),
                reply: Some("Build passed with 3 modified files ready for review.".to_string()),
                tool_names: vec!["delegate_task".to_string(), "usage_metrics".to_string()],
                ttfa_ms: Some(285),
                total_ms: Some(1420),
                ok: true,
                user_feedback: Some("thumbs_up".to_string()),
            },
        ],
        active_jobs: vec![UiJobItem {
            id: "job-active-001".to_string(),
            harness: "agy".to_string(),
            conversation_id: Some("conv-aaaa-1111".to_string()),
            title: "Audit browser state machine".to_string(),
            mode: JobMode::Plan,
            effort: JobEffort::Medium,
            status: JobStatus::Running,
            current_step: Some("Checking transition coverage".to_string()),
            summary: None,
            error_text: None,
            created_at_utc: "2026-11-28T18:20:00Z".to_string(),
            started_at_utc: Some("2026-11-28T18:20:01Z".to_string()),
            finished_at_utc: None,
            duration_ms: None,
            worktree_state: Some("none".to_string()),
            diff_stat: None,
        }],
        recent_jobs: vec![UiJobItem {
            id: "job-done-001".to_string(),
            harness: "claude".to_string(),
            conversation_id: Some("conv-bbbb-2222".to_string()),
            title: "Refactor contract fixtures".to_string(),
            mode: JobMode::Execute,
            effort: JobEffort::High,
            status: JobStatus::Completed,
            current_step: None,
            summary: Some("Added cross-language golden contract fixtures.".to_string()),
            error_text: None,
            created_at_utc: "2026-11-28T18:10:00Z".to_string(),
            started_at_utc: Some("2026-11-28T18:10:01Z".to_string()),
            finished_at_utc: Some("2026-11-28T18:10:15Z".to_string()),
            duration_ms: Some(14_200),
            worktree_state: Some("pending_review".to_string()),
            diff_stat: Some("3 files changed, 42 insertions(+)".to_string()),
        }],
        job_announcement: Some(UiJobAnnouncement {
            job_id: "job-done-001".to_string(),
            title: "Refactor contract fixtures".to_string(),
            status: JobStatus::Completed,
            message: "Your task is done and ready to review.".to_string(),
        }),
        active_overlay: Some(overlay),
        drawer_surfaces: vec![build_golden_all_primitives_surface()],
        active_glance: Some(glance),
        usage_summary: Some(UiUsageSummary {
            today_turns: 24,
            today_local_pct: 62,
            today_est_cost_usd: 0.014,
            cost_note: None,
            today_tokens: 88_120,
            active_timers: 2,
        }),
        file_index_summary: Some(UiFileIndexSummary {
            state: "ready".to_string(),
            roots_done: 3,
            roots_total: 3,
            total_files: 4820,
            total_folders: 312,
            total_snippets: 940,
            watched_dirs: 295,
            degraded_dirs: 0,
            last_scan_label: "2m ago".to_string(),
        }),
        active_thread_turns: 3,
        discourse_mode: Some("continue_thread".to_string()),
        browser_connected: true,
        browser_activity: Some("Clicking 'Merge'...".to_string()),
        conversation_mode: true,
        duplex_barge_in_armed: true,
        live_mic_open: false,
        capture_deadline_ms: None,
        awaiting_followup: false,
        glow_mode: GlowMode::Edge,
        brain_provider: Some("gemini".to_string()),
        brain_model: Some("gemini-3.5-flash-lite".to_string()),
        brain_label: Some("Gemini 3.5 Flash Lite".to_string()),
        brain_options: vec![
            UiBrainOption {
                provider: "gemini".to_string(),
                model: "gemini-3.5-flash-lite".to_string(),
                label: "Gemini 3.5 Flash Lite".to_string(),
                short_label: "Flash Lite".to_string(),
                available: true,
            },
            UiBrainOption {
                provider: "anthropic".to_string(),
                model: "claude-haiku-4-5".to_string(),
                label: "Claude Haiku 4.5".to_string(),
                short_label: "Haiku 4.5".to_string(),
                available: true,
            },
        ],
        runtime_mode: RuntimeMode::Hybrid,
        runtime_mode_label: "Hybrid · Claude Haiku 5.5".to_string(),
        local_available: true,
        cloud_live_available: true,
    }
}

#[test]
fn golden_a2ui_surface_matches_fixture_and_covers_all_13_primitives() {
    let surface = build_golden_all_primitives_surface();
    let actions =
        validate_surface(&surface).expect("golden A2UI surface must pass Rust validation");
    assert!(actions.contains("window_7"));
    assert!(actions.contains("dismiss"));

    let mut seen_types = BTreeSet::new();
    collect_component_types(&surface.components, &mut seen_types);
    let expected_types: BTreeSet<&'static str> = [
        "badge",
        "button",
        "card",
        "code_block",
        "column",
        "copy_button",
        "divider",
        "key_value",
        "list_row",
        "metric_tile",
        "progress_bar",
        "row",
        "text",
    ]
    .into_iter()
    .collect();
    assert_eq!(
        seen_types, expected_types,
        "golden A2UI surface must exercise all 13 primitives"
    );

    let actual = serde_json::to_value(&surface).expect("serialize A2UiSurface");
    let expected = load_fixture_json("a2ui_surface_all_primitives.json");
    assert_eq!(actual, expected);

    let roundtrip: A2UiSurface =
        serde_json::from_value(expected).expect("deserialize golden A2UiSurface");
    assert_eq!(roundtrip, surface);
}

#[test]
fn golden_ui_state_snapshot_matches_fixture_and_validates_all_surfaces() {
    let snapshot = build_golden_ui_state_snapshot();
    validate_surface(
        snapshot
            .active_overlay
            .as_ref()
            .expect("golden overlay present"),
    )
    .expect("golden overlay must validate");
    validate_surface(
        snapshot
            .active_glance
            .as_ref()
            .expect("golden glance present"),
    )
    .expect("golden glance must validate");
    for surf in &snapshot.drawer_surfaces {
        validate_surface(surf).expect("golden drawer surface must validate");
    }

    let actual = serde_json::to_value(&snapshot).expect("serialize UiStateSnapshot");
    let expected = load_fixture_json("ui_state_snapshot.json");
    assert_eq!(actual, expected);

    let roundtrip: UiStateSnapshot =
        serde_json::from_value(expected).expect("deserialize golden UiStateSnapshot");
    assert_eq!(roundtrip, snapshot);
}

#[test]
fn golden_browser_bridge_envelopes_match_rust_protocol_types_and_constants() {
    let fixture = load_fixture_json("browser_bridge_envelopes.json");
    assert_eq!(fixture["protocol_version"], json!(PROTOCOL_VERSION));
    assert_eq!(fixture["native_host_name"], json!(NATIVE_HOST_NAME));
    assert_eq!(
        fixture["expected_extension_id"],
        json!(ORCA_EXPECTED_EXTENSION_ID)
    );
    assert!(is_expected_extension_id(
        fixture["expected_extension_id"].as_str().unwrap()
    ));

    let capabilities: Vec<String> = serde_json::from_value(fixture["capabilities"].clone())
        .expect("capabilities array in fixture");
    assert_eq!(capabilities.len(), 16);
    assert!(capabilities.iter().any(|c| c == "guide_control"));
    assert!(capabilities.iter().any(|c| c == "active_input"));
    assert!(capabilities.iter().any(|c| c == "focused_video_close"));
    assert!(capabilities
        .iter()
        .any(|c| c == "youtube_player_fullscreen"));

    let hello = IncomingBridgeMessage::Hello {
        v: PROTOCOL_VERSION,
        extension_id: ORCA_EXPECTED_EXTENSION_ID.to_string(),
        extension_version: "0.5.0".to_string(),
        browser_user_agent: "Brave/158".to_string(),
        capabilities,
    };
    let pong = IncomingBridgeMessage::Pong {
        v: PROTOCOL_VERSION,
        id: "req-golden-1".to_string(),
        ts_ms: 1_764_354_600_123,
    };
    let ok = IncomingBridgeMessage::Response {
        v: PROTOCOL_VERSION,
        id: "req-golden-2".to_string(),
        ok: true,
        result: Some(json!({ "closed": true, "tab_id": 7 })),
        error: None,
    };
    let err = IncomingBridgeMessage::Response {
        v: PROTOCOL_VERSION,
        id: "req-golden-3".to_string(),
        ok: false,
        result: None,
        error: Some(RpcErrorPayload {
            code: "stale_snapshot".to_string(),
            message: "snapshot epoch expired".to_string(),
            stale: true,
        }),
    };

    assert_eq!(
        serde_json::to_value(&hello).unwrap(),
        fixture["envelopes"]["hello"]
    );
    assert_eq!(
        serde_json::to_value(&pong).unwrap(),
        fixture["envelopes"]["pong"]
    );
    assert_eq!(
        serde_json::to_value(&ok).unwrap(),
        fixture["envelopes"]["ok"]
    );
    assert_eq!(
        serde_json::to_value(&err).unwrap(),
        fixture["envelopes"]["err"]
    );

    // Verify wire deserialization round-trips for every golden envelope.
    for key in ["hello", "pong", "ok", "err"] {
        let parsed: IncomingBridgeMessage =
            serde_json::from_value(fixture["envelopes"][key].clone())
                .unwrap_or_else(|e| panic!("failed to deserialize '{key}' envelope: {e}"));
        let reencoded = serde_json::to_value(&parsed).unwrap();
        assert_eq!(reencoded, fixture["envelopes"][key]);
    }
}

#[derive(Debug, Deserialize)]
struct AdversarialUrlCase {
    url: String,
    allowed: bool,
    category: String,
}

#[test]
fn golden_adversarial_url_corpus_matches_rust_is_allowed_http_url() {
    let fixture = load_fixture_json("adversarial_urls.json");
    let cases: Vec<AdversarialUrlCase> =
        serde_json::from_value(fixture).expect("deserialize adversarial_urls.json");
    assert!(
        cases.len() >= 30,
        "expected comprehensive adversarial URL corpus"
    );

    for case in &cases {
        let actual = is_allowed_http_url(&case.url).is_ok();
        assert_eq!(
            actual, case.allowed,
            "URL parity mismatch for category '{}' ({:?}): expected allowed={}, got {}",
            case.category, case.url, case.allowed, actual
        );
    }
}
