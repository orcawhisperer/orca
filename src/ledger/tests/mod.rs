use super::*;
use crate::embed::dot_f32_f16_le;
use crate::embed::encode_f16_le;
use crate::embed::EmbedError;
use crate::embed::EmbeddingBackend;
use crate::types::RiskClass;
use crate::types::RouteKind;
use crate::types::ToolResult;
use crate::types::TriggerMode;
use crate::types::TurnRecord;
use serde_json::json;
use serde_json::Value;
use std::fs;
use uuid::Uuid;

// Old databases can contain labelled credentials that are no longer
// accepted by the write API. Preserve both the indexed text and row IDs.
fn set_legacy_memory_text(ledger: &Ledger, id: &str, text: &str) {
    let conn = ledger.writer.lock().unwrap();
    for sql in [
        "UPDATE memories SET content=?1 WHERE id=?2",
        "UPDATE memories_fts SET content=?1 WHERE id=?2",
    ] {
        assert_eq!(conn.execute(sql, [text, id]).unwrap(), 1);
    }
}

fn sample_turn(
    id: &str,
    ts_utc: &str,
    route: RouteKind,
    total_ms: i64,
    prompt_tokens: Option<i64>,
) -> TurnRecord {
    TurnRecord {
        id: id.to_string(),
        ts_utc: ts_utc.to_string(),
        session_id: "sess-1".to_string(),
        trigger_mode: TriggerMode::WakeWord,
        wake_score: Some(0.91),
        transcript_raw: "switch to workspace 2".to_string(),
        audio_duration_ms: Some(1200),
        active_window_class: Some("Alacritty".to_string()),
        active_window_title: Some("nvim".to_string()),
        active_workspace: Some(1),
        open_apps: vec!["Alacritty".to_string(), "chromium".to_string()],
        route: route.clone(),
        matched_rule: Some("workspace_switch".to_string()),
        model_id: if route == RouteKind::Brain {
            Some("gemini-3.8-flash".to_string())
        } else {
            None
        },
        thinking_level: Some("MINIMAL".to_string()),
        prompt_tokens,
        completion_tokens: prompt_tokens.map(|p| p / 4),
        tool_calls: vec![ToolResult {
            name: "workspace_switch".to_string(),
            args: json!({"workspace": 2}),
            risk: RiskClass::Safe,
            ok: true,
            exec_ms: 8,
            summary: "Switched to workspace 2.".to_string(),
            data: None,
        }],
        reply_text: Some("Switched to workspace 2.".to_string()),
        error_text: None,
        latency_asr_ms: Some(300),
        latency_route_ms: Some(2),
        latency_exec_ms: Some(8),
        latency_ttfa_ms: Some(110),
        latency_total_ms: Some(total_ms),
        barge_in_interrupted: false,
        user_feedback: None,
        correction_note: None,
        thread_id: None,
        discourse_mode: None,
        decision_json: None,
        decision_ms: None,
    }
}

#[test]
fn schema_matches_all_28_spec_columns_and_enables_wal() {
    let dir = std::env::temp_dir().join(format!("orca-ledger-{}", uuid::Uuid::new_v4()));
    let db_path = dir.join("ledger.db");
    let ledger = Ledger::open(&db_path).unwrap();

    let conn = ledger.writer.lock().unwrap();
    let journal: String = conn
        .pragma_query_value(None, "journal_mode", |r| r.get(0))
        .unwrap();
    assert_eq!(journal.to_lowercase(), "wal");

    let mut stmt = conn.prepare("PRAGMA table_info(turns)").unwrap();
    let cols: Vec<String> = stmt
        .query_map([], |r| r.get::<_, String>(1))
        .unwrap()
        .collect::<Result<_, _>>()
        .unwrap();

    let expected = vec![
        "id",
        "ts_utc",
        "session_id",
        "trigger_mode",
        "wake_score",
        "transcript_raw",
        "audio_duration_ms",
        "active_window_class",
        "active_window_title",
        "active_workspace",
        "open_apps_json",
        "route",
        "matched_rule",
        "model_id",
        "thinking_level",
        "prompt_tokens",
        "completion_tokens",
        "tool_calls_json",
        "reply_text",
        "error_text",
        "latency_asr_ms",
        "latency_route_ms",
        "latency_exec_ms",
        "latency_ttfa_ms",
        "latency_total_ms",
        "barge_in_interrupted",
        "user_feedback",
        "correction_note",
        "thread_id",
        "discourse_mode",
        "decision_json",
        "decision_ms",
        "fts_excluded",
        "cache_read_tokens",
        "cache_creation_tokens",
        "web_search_requests",
        "live_token_counts",
    ];
    assert_eq!(cols, expected);
    drop(stmt);
    drop(conn);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn migrates_legacy_28_column_turns_table_safely_with_discourse_columns() {
    let dir = std::env::temp_dir().join(format!("orca-ledger-mig-{}", uuid::Uuid::new_v4()));
    fs::create_dir_all(&dir).unwrap();
    let db_path = dir.join("ledger.db");

    // Create a pre-discourse 28-column `turns` table with a legacy row.
    {
        let conn = Connection::open(&db_path).unwrap();
        conn.execute_batch(
            r#"
                CREATE TABLE turns (
                  id TEXT PRIMARY KEY,
                  ts_utc TEXT NOT NULL,
                  session_id TEXT NOT NULL,
                  trigger_mode TEXT NOT NULL,
                  wake_score REAL,
                  transcript_raw TEXT NOT NULL,
                  audio_duration_ms INTEGER,
                  active_window_class TEXT,
                  active_window_title TEXT,
                  active_workspace INTEGER,
                  open_apps_json TEXT,
                  route TEXT NOT NULL,
                  matched_rule TEXT,
                  model_id TEXT,
                  thinking_level TEXT,
                  prompt_tokens INTEGER,
                  completion_tokens INTEGER,
                  tool_calls_json TEXT NOT NULL,
                  reply_text TEXT,
                  error_text TEXT,
                  latency_asr_ms INTEGER,
                  latency_route_ms INTEGER,
                  latency_exec_ms INTEGER,
                  latency_ttfa_ms INTEGER,
                  latency_total_ms INTEGER,
                  barge_in_interrupted INTEGER DEFAULT 0,
                  user_feedback TEXT,
                  correction_note TEXT
                );
                INSERT INTO turns (
                  id, ts_utc, session_id, trigger_mode, transcript_raw,
                  route, tool_calls_json, reply_text
                ) VALUES (
                  'legacy-0001', '2026-11-28T09:00:00Z', 'sess-old', 'cli_text',
                  'what time is it', 't0_fixed', '[]', 'It is 9:00 AM.'
                );
                "#,
        )
        .unwrap();
    }

    // Opening via Ledger runs idempotent ALTER TABLE migration without losing legacy data.
    let ledger = Ledger::open(&db_path).unwrap();
    let mut new_turn = sample_turn(
        "new-0002",
        "2026-11-28T10:00:00Z",
        RouteKind::Brain,
        800,
        Some(250),
    );
    new_turn.thread_id = Some("thread-xyz".to_string());
    new_turn.discourse_mode = Some("continue_thread".to_string());
    new_turn.decision_json =
        Some(r#"{"model":"gemini-decision-1","ms":215,"fired_reflex":false}"#.to_string());
    new_turn.decision_ms = Some(215);
    ledger.insert_turn(&new_turn).unwrap();

    let mut reflex_turn = sample_turn(
        "reflex-0003",
        "2026-11-28T10:01:00Z",
        RouteKind::T05Decision("volume_down".to_string()),
        250,
        None,
    );
    reflex_turn.discourse_mode = Some("ephemeral_t0".to_string());
    reflex_turn.decision_json =
        Some(r#"{"model":"gemini-decision-1","ms":220,"fired_reflex":true}"#.to_string());
    reflex_turn.decision_ms = Some(220);
    ledger.insert_turn(&reflex_turn).unwrap();

    let all = ledger.all_turns().unwrap();
    assert_eq!(all.len(), 3);
    assert_eq!(all[0].id, "legacy-0001");
    assert_eq!(all[0].thread_id, None);
    assert_eq!(all[0].discourse_mode, None);
    assert_eq!(all[0].decision_json, None);
    assert_eq!(all[0].decision_ms, None);
    assert_eq!(all[1].id, "new-0002");
    assert_eq!(all[1].thread_id.as_deref(), Some("thread-xyz"));
    assert_eq!(all[1].discourse_mode.as_deref(), Some("continue_thread"));
    assert_eq!(all[1].decision_ms, Some(215));
    assert!(all[1]
        .decision_json
        .as_deref()
        .unwrap()
        .contains("gemini-decision-1"));
    assert_eq!(
        all[2].route,
        RouteKind::T05Decision("volume_down".to_string())
    );
    assert_eq!(all[2].decision_ms, Some(220));

    // Re-opening again is 100% idempotent.
    drop(ledger);
    let reopened = Ledger::open(&db_path).unwrap();
    assert_eq!(reopened.all_turns().unwrap().len(), 3);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn migrates_legacy_db_adding_cache_and_web_search_columns_with_zero_defaults() {
    let dir = std::env::temp_dir().join(format!("orca-ledger-cache-mig-{}", uuid::Uuid::new_v4()));
    fs::create_dir_all(&dir).unwrap();
    let db_path = dir.join("ledger.db");

    // Create a legacy 33-column `turns` table (lacking cache_read_tokens,
    // cache_creation_tokens, and web_search_requests) with existing cloud & local rows.
    {
        let conn = Connection::open(&db_path).unwrap();
        conn.execute_batch(
            r#"
                CREATE TABLE turns (
                  id TEXT PRIMARY KEY,
                  ts_utc TEXT NOT NULL,
                  session_id TEXT NOT NULL,
                  trigger_mode TEXT NOT NULL,
                  wake_score REAL,
                  transcript_raw TEXT NOT NULL,
                  audio_duration_ms INTEGER,
                  active_window_class TEXT,
                  active_window_title TEXT,
                  active_workspace INTEGER,
                  open_apps_json TEXT,
                  route TEXT NOT NULL,
                  matched_rule TEXT,
                  model_id TEXT,
                  thinking_level TEXT,
                  prompt_tokens INTEGER,
                  completion_tokens INTEGER,
                  tool_calls_json TEXT NOT NULL,
                  reply_text TEXT,
                  error_text TEXT,
                  latency_asr_ms INTEGER,
                  latency_route_ms INTEGER,
                  latency_exec_ms INTEGER,
                  latency_ttfa_ms INTEGER,
                  latency_total_ms INTEGER,
                  barge_in_interrupted INTEGER DEFAULT 0,
                  user_feedback TEXT,
                  correction_note TEXT,
                  thread_id TEXT,
                  discourse_mode TEXT,
                  decision_json TEXT,
                  decision_ms INTEGER,
                  fts_excluded INTEGER NOT NULL DEFAULT 0
                );
                INSERT INTO turns (
                  id, ts_utc, session_id, trigger_mode, transcript_raw,
                  route, model_id, prompt_tokens, completion_tokens,
                  tool_calls_json, reply_text
                ) VALUES (
                  'legacy-cloud-1', '2026-12-01T10:00:00Z', 'sess-legacy', 'cli_text',
                  'summarize my notes', 'gemini_flash', 'gemini-3.5-flash-lite',
                  2000, 400, '[]', 'Here is the summary.'
                );
                "#,
        )
        .unwrap();
    }

    // Opening via Ledger runs idempotent ALTER TABLE migration without losing legacy data.
    let ledger = Ledger::open(&db_path).unwrap();
    let legacy_snap = ledger.query_usage_snapshot(None).unwrap();
    assert_eq!(legacy_snap.total_turns, 1);
    assert_eq!(legacy_snap.cloud_turns, 1);
    assert_eq!(legacy_snap.tokens_by_model.len(), 1);
    let legacy_model = &legacy_snap.tokens_by_model[0];
    assert_eq!(legacy_model.model_id, "gemini-3.5-flash-lite");
    assert_eq!(legacy_model.prompt_tokens, 2000);
    assert_eq!(legacy_model.completion_tokens, 400);
    assert_eq!(legacy_model.cache_read_tokens, 0);
    assert_eq!(legacy_model.cache_creation_tokens, 0);
    assert_eq!(legacy_model.web_search_requests, 0);
    assert_eq!(
        ledger.get_turn_cache_usage("legacy-cloud-1").unwrap(),
        Some(TurnCacheUsage::default())
    );

    // Insert a Claude turn via `insert_turn_with_cache` and a second turn updated via
    // `record_turn_cache_usage`, verifying per-model aggregation and idempotent re-open.
    let mut claude_turn_1 = sample_turn(
        "claude-0001",
        "2026-12-01T11:00:00Z",
        RouteKind::Brain,
        600,
        Some(1_000),
    );
    claude_turn_1.model_id = Some("claude-haiku-5-5".to_string());
    claude_turn_1.completion_tokens = Some(250);
    claude_turn_1.tool_calls.clear();
    ledger
        .insert_turn_with_cache(
            &claude_turn_1,
            true,
            TurnCacheUsage {
                cache_read_tokens: Some(4_500),
                cache_creation_tokens: Some(6_000),
                web_search_requests: Some(2),
            },
        )
        .unwrap();

    let mut claude_turn_2 = sample_turn(
        "claude-0002",
        "2026-12-01T11:05:00Z",
        RouteKind::Brain,
        450,
        Some(500),
    );
    claude_turn_2.model_id = Some("claude-haiku-5-5".to_string());
    claude_turn_2.completion_tokens = Some(150);
    claude_turn_2.tool_calls.clear();
    ledger.insert_turn(&claude_turn_2).unwrap();
    assert!(ledger
        .record_turn_cache_usage("claude-0002", Some(5_500), Some(0), Some(1))
        .unwrap());
    assert!(!ledger
        .record_turn_cache_usage("nonexistent-id", Some(100), None, None)
        .unwrap());

    let snap = ledger.query_usage_snapshot(None).unwrap();
    assert_eq!(snap.total_turns, 3);
    assert_eq!(snap.web_search_calls, 3);

    let claude = snap
        .tokens_by_model
        .iter()
        .find(|m| m.model_id == "claude-haiku-5-5")
        .expect("claude-haiku-5-5 usage entry");
    assert_eq!(claude.prompt_tokens, 1_500);
    assert_eq!(claude.completion_tokens, 400);
    assert_eq!(claude.cache_read_tokens, 10_000);
    assert_eq!(claude.cache_creation_tokens, 6_000);
    assert_eq!(claude.web_search_requests, 3);

    let gemini = snap
        .tokens_by_model
        .iter()
        .find(|m| m.model_id == "gemini-3.5-flash-lite")
        .expect("legacy gemini entry preserved");
    assert_eq!(gemini.prompt_tokens, 2_000);
    assert_eq!(gemini.completion_tokens, 400);
    assert_eq!(gemini.cache_read_tokens, 0);
    assert_eq!(gemini.cache_creation_tokens, 0);
    assert_eq!(gemini.web_search_requests, 0);

    // Re-opening is 100% idempotent and preserves all rows & cache metrics.
    drop(ledger);
    let reopened = Ledger::open(&db_path).unwrap();
    assert_eq!(reopened.all_turns().unwrap().len(), 3);
    let reopened_snap = reopened.query_usage_snapshot(None).unwrap();
    let claude_after = reopened_snap
        .tokens_by_model
        .iter()
        .find(|m| m.model_id == "claude-haiku-5-5")
        .unwrap();
    assert_eq!(claude_after.cache_read_tokens, 10_000);
    assert_eq!(claude_after.cache_creation_tokens, 6_000);
    assert_eq!(claude_after.web_search_requests, 3);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn insert_tail_feedback_stats_and_jsonl_export() {
    let ledger = Ledger::open_in_memory().unwrap();
    let t1 = sample_turn(
        "11111111-aaaa-4bbb-8ccc-000000000001",
        "2026-11-28T10:00:00Z",
        RouteKind::T0Fixed,
        400,
        None,
    );
    let t2 = sample_turn(
        "22222222-aaaa-4bbb-8ccc-000000000002",
        "2026-11-28T10:01:00Z",
        RouteKind::Brain,
        1500,
        Some(400),
    );
    let t3 = sample_turn(
        "33333333-aaaa-4bbb-8ccc-000000000003",
        "2026-11-28T10:02:00Z",
        RouteKind::T0Fixed,
        500,
        None,
    );
    ledger.insert_turn(&t1).unwrap();
    ledger.insert_turn(&t2).unwrap();
    ledger.insert_turn(&t3).unwrap();

    let last2 = ledger.tail(2).unwrap();
    assert_eq!(last2.len(), 2);
    assert_eq!(last2[0].id, t2.id);
    assert_eq!(last2[1].id, t3.id);
    assert_eq!(last2[0].wake_score, Some(0.91));
    assert_eq!(last2[0].open_apps, vec!["Alacritty", "chromium"]);

    // Prefix match for mark-bad
    assert!(ledger
        .mark_feedback("22222222", "bad", Some("wrong tool"))
        .unwrap());
    let updated = ledger.tail(2).unwrap();
    assert_eq!(updated[0].user_feedback.as_deref(), Some("bad"));
    assert_eq!(updated[0].correction_note.as_deref(), Some("wrong tool"));

    let stats = ledger.stats().unwrap();
    assert_eq!(stats.total_turns, 3);
    assert_eq!(stats.t0_turns, 2);
    assert_eq!(stats.gemini_turns, 1);
    assert!((stats.t0_hit_rate - (2.0 / 3.0)).abs() < 1e-6);
    assert_eq!(stats.total_prompt_tokens, 400);
    assert_eq!(stats.total_completion_tokens, 100);
    assert_eq!(stats.p50_total_ms, Some(500));
    assert_eq!(stats.p95_total_ms, Some(1500));

    let out_path = std::env::temp_dir().join(format!("orca-export-{}.jsonl", uuid::Uuid::new_v4()));
    let count = ledger.export_jsonl(&out_path).unwrap();
    assert_eq!(count, 3);
    let lines: Vec<String> = fs::read_to_string(&out_path)
        .unwrap()
        .lines()
        .map(String::from)
        .collect();
    assert_eq!(lines.len(), 3);
    let parsed: TurnRecord = serde_json::from_str(&lines[1]).unwrap();
    assert_eq!(parsed.id, t2.id);
    assert_eq!(parsed.user_feedback.as_deref(), Some("bad"));
    let _ = fs::remove_file(&out_path);
}

#[test]
fn retention_pruning_and_manual_purge_work_accurately() {
    let now = DateTime::parse_from_rfc3339("2026-11-28T12:00:00Z")
        .unwrap()
        .with_timezone(&Utc);

    let ledger = Ledger::open_in_memory().unwrap();
    let old_45d = sample_turn(
        "aaaaaaaa-0000-4000-8000-000000000001",
        "2026-10-14T11:59:59Z", // 45 days old
        RouteKind::T0Fixed,
        200,
        None,
    );
    let old_10d = sample_turn(
        "bbbbbbbb-0000-4000-8000-000000000002",
        "2026-11-18T11:59:59Z", // 10 days old
        RouteKind::Brain,
        900,
        Some(100),
    );
    let recent_1d = sample_turn(
        "cccccccc-0000-4000-8000-000000000003",
        "2026-11-27T12:00:00Z", // 1 day old
        RouteKind::T0Fixed,
        150,
        None,
    );
    ledger.insert_turn(&old_45d).unwrap();
    ledger.insert_turn(&old_10d).unwrap();
    ledger.insert_turn(&recent_1d).unwrap();

    // retention_days = 0 means keep forever.
    assert_eq!(ledger.prune_retention_at(0, now).unwrap(), 0);
    assert_eq!(ledger.all_turns().unwrap().len(), 3);

    // retention_days = 30 prunes only the 45-day-old turn.
    assert_eq!(ledger.prune_retention_at(30, now).unwrap(), 1);
    let remaining: Vec<String> = ledger
        .all_turns()
        .unwrap()
        .into_iter()
        .map(|t| t.id)
        .collect();
    assert_eq!(remaining, vec![old_10d.id.clone(), recent_1d.id.clone()]);

    // Manual purge --older-than 7 deletes the 10-day-old turn and keeps 1-day-old.
    assert_eq!(ledger.purge_at(Some(7), now).unwrap(), 1);
    let remaining: Vec<String> = ledger
        .all_turns()
        .unwrap()
        .into_iter()
        .map(|t| t.id)
        .collect();
    assert_eq!(remaining, vec![recent_1d.id.clone()]);

    // Manual purge --all deletes all remaining turns.
    assert_eq!(ledger.purge_at(None, now).unwrap(), 1);
    assert!(ledger.all_turns().unwrap().is_empty());
}

#[test]
fn open_with_retention_prunes_on_startup_and_enforces_private_permissions() {
    let root = std::env::temp_dir().join(format!("orca-ledger-ret-{}", uuid::Uuid::new_v4()));
    let state_dir = root.join("orca");
    let db_path = state_dir.join("ledger.db");

    // Create DB and insert one expired turn (2020) and one current turn.
    {
        let ledger = Ledger::open(&db_path).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let dir_mode = fs::metadata(&state_dir).unwrap().permissions().mode() & 0o777;
            let db_mode = fs::metadata(&db_path).unwrap().permissions().mode() & 0o777;
            assert_eq!(dir_mode, 0o700, "state dir must be 0700");
            assert_eq!(db_mode, 0o600, "newly created ledger DB must be 0600");
        }

        let ancient = sample_turn(
            "dddddddd-0000-4000-8000-000000000001",
            "2020-01-01T00:00:00Z",
            RouteKind::T0Fixed,
            100,
            None,
        );
        let fresh = sample_turn(
            "eeeeeeee-0000-4000-8000-000000000002",
            &Utc::now().to_rfc3339(),
            RouteKind::T0Fixed,
            120,
            None,
        );
        ledger.insert_turn(&ancient).unwrap();
        ledger.insert_turn(&fresh).unwrap();
        assert_eq!(ledger.all_turns().unwrap().len(), 2);
    }

    // Re-opening with retention_days = 30 automatically prunes the 2020 turn on startup.
    let reopened = Ledger::open_with_retention(&db_path, 30).unwrap();
    let turns = reopened.all_turns().unwrap();
    assert_eq!(turns.len(), 1);
    assert_eq!(turns[0].id, "eeeeeeee-0000-4000-8000-000000000002");

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn scrub_text_for_training_redacts_all_pii_classes_and_preserves_loopback() {
    let input = concat!(
        "keys: AIzaSyAbCdEfGhIjKlMnOpQrStUvWxYz ",
        "sk-proj1234567890abcdef ",
        "ghp_abcdefghijklmnopqrstuvwxyz0123 ",
        "gho_abcdefghijklmnopqrstuvwxyz0123 ",
        "ghu_abcdefghijklmnopqrstuvwxyz0123 ",
        "github_pat_11ABCDEFGH0123456789abcdef ",
        "bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9== | ",
        "path=/home/alice.dev/Work/secret.txt | ",
        "mail=alice+work@example.org | ",
        "ips=192.168.1.42 10.0.0.5 127.0.0.1 0.0.0.0 | ",
        "url=https://api.example.com/v1/search?token=supersecret&user=alice | ",
        "card=4532-1234-5678-9010 alt=4532 1234 5678 9010 acct=123456789012 | ",
        "ts=2026-11-29 05:25:35 iso=2026-11-29T05:25:35Z"
    );

    let (clean, count) = scrub_text_for_training(input);
    assert!(count >= 15, "expected all PII items redacted, got {count}");

    // Secrets & PII must be gone.
    for leaked in [
        "AIzaSyAbCdEf",
        "sk-proj1234",
        "ghp_abcdef",
        "gho_abcdef",
        "ghu_abcdef",
        "github_pat_11",
        "eyJhbGci",
        "/home/alice.dev/",
        "alice+work@example.org",
        "192.168.1.42",
        "10.0.0.5",
        "token=supersecret",
        "4532-1234-5678-9010",
        "4532 1234 5678 9010",
        "123456789012",
    ] {
        assert!(
            !clean.contains(leaked),
            "leaked token '{leaked}' remained in scrubbed text: {clean}"
        );
    }

    // Exact redaction placeholders & preserved safe tokens.
    assert!(clean.contains("[REDACTED_KEY]"));
    assert!(clean.contains("/home/<USER>/Work/secret.txt"));
    assert!(clean.contains("[REDACTED_EMAIL]"));
    assert!(clean.contains("[REDACTED_IP]"));
    assert!(clean.contains("127.0.0.1"));
    assert!(clean.contains("0.0.0.0"));
    assert!(clean.contains("https://api.example.com/v1/search?[REDACTED_QUERY]"));
    assert!(clean.contains("[REDACTED_NUM]"));
    assert!(clean.contains("2026-11-29 05:25:35"));
    assert!(clean.contains("2026-11-29T05:25:35Z"));
}

#[test]
fn export_dataset_training_schema_v1_scrubs_pseudonymizes_filters_and_enforces_0600() {
    let now = DateTime::parse_from_rfc3339("2026-11-29T12:00:00Z")
        .unwrap()
        .with_timezone(&Utc);
    let ledger = Ledger::open_in_memory().unwrap();

    // Turn 1: old (20 days ago), no decision, no error.
    let mut t_old = sample_turn(
        "aaaa0001-1111-4111-8111-000000000001",
        "2026-11-09T08:00:00Z",
        RouteKind::T0Fixed,
        180,
        None,
    );
    t_old.session_id = "sess-real-uuid-old".to_string();
    ledger.insert_turn(&t_old).unwrap();

    // Turn 2: recent, thread A, session 1, rich PII across transcript, window_title, tool_calls, reply, correction_note, decision_json without "ms".
    let mut t1 = sample_turn(
        "bbbb0002-2222-4222-8222-000000000002",
        "2026-11-29T01:15:30Z",
        RouteKind::Brain,
        480,
        Some(320),
    );
    t1.session_id = "sess-real-uuid-1".to_string();
    t1.thread_id = Some("thread-real-uuid-alpha".to_string());
    t1.discourse_mode = Some("new_topic".to_string());
    t1.trigger_mode = TriggerMode::Ptt;
    t1.wake_score = None;
    t1.audio_duration_ms = Some(1420);
    t1.active_window_class = Some("brave-origin".to_string());
    t1.active_window_title = Some("PRIVATE BANKING STATEMENT - SECRET TITLE".to_string());
    t1.active_workspace = Some(2);
    t1.open_apps = vec!["brave-origin".to_string(), "ghostty".to_string()];
    t1.transcript_raw =
        "email bob@example.com about /home/orca/notes.md with AIzaSyAbCdEfGhIjKlMnOpQrStUvWxYz"
            .to_string();
    t1.matched_rule = None;
    t1.tool_calls = vec![ToolResult {
        name: "open_url".to_string(),
        args: json!({
            "url": "https://docs.example.com/view?secret=xyz",
            "nested": {
                "host": "192.168.10.99",
                "local": "127.0.0.1",
                "items": ["card 4532-1234-5678-9010", "/home/orca/file.rs"]
            }
        }),
        risk: RiskClass::Safe,
        ok: true,
        exec_ms: 18,
        summary: "Opened private URL for bob@example.com".to_string(),
        data: Some(json!({ "clipboard_secret": "DO_NOT_EXPORT_TOOL_DATA" })),
    }];
    t1.reply_text = Some("Sent details to bob@example.com from 10.20.30.40.".to_string());
    t1.user_feedback = Some("corrected".to_string());
    t1.correction_note = Some("Don't use Bearer secretTokenValue123456".to_string());
    t1.decision_json = Some(
        r#"{"model":"gemini-decision-1","is_direct_os":0.05,"fired_reflex":false}"#.to_string(),
    );
    t1.decision_ms = Some(195);
    ledger.insert_turn(&t1).unwrap();

    // Turn 3: recent, SAME session 1 and SAME thread A (proves deterministic multi-turn linkage).
    let mut t2 = sample_turn(
        "cccc0003-3333-4333-8333-000000000003",
        "2026-11-29T01:16:00Z",
        RouteKind::T05Decision("volume_down".to_string()),
        210,
        None,
    );
    t2.session_id = "sess-real-uuid-1".to_string();
    t2.thread_id = Some("thread-real-uuid-alpha".to_string());
    t2.discourse_mode = Some("continue_thread".to_string());
    t2.active_workspace = None;
    t2.decision_json =
        Some(r#"{"model":"gemini-decision-1","ms":180,"fired_reflex":true}"#.to_string());
    t2.decision_ms = Some(180);
    ledger.insert_turn(&t2).unwrap();

    // Turn 4: recent error turn in session 2, no thread, with decision.
    let mut t_err = sample_turn(
        "dddd0004-4444-4444-8444-000000000004",
        "2026-11-29T02:00:00Z",
        RouteKind::Error,
        90,
        None,
    );
    t_err.session_id = "sess-real-uuid-2".to_string();
    t_err.thread_id = None;
    t_err.error_text = Some("network timeout".to_string());
    t_err.decision_json = Some(r#"{"model":"gemini-decision-1","ms":150}"#.to_string());
    t_err.decision_ms = Some(150);
    ledger.insert_turn(&t_err).unwrap();

    let dir = std::env::temp_dir().join(format!("orca-export-v1-{}", Uuid::new_v4()));
    let training_path = dir.join("training.jsonl");

    // Export training format with since_days=7, only_with_decisions=true, exclude_errors=true.
    let opts = ExportDatasetOptions {
        format: ExportFormat::Training,
        since_days: Some(7),
        only_with_decisions: true,
        exclude_errors: true,
    };
    let stats = ledger
        .export_dataset_at(&training_path, &opts, now)
        .unwrap();
    assert_eq!(stats.rows_exported, 2);
    assert_eq!(stats.rows_skipped, 2); // t_old (too old + no decision) and t_err (error)
    assert!(stats.redactions_applied >= 9);

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = fs::metadata(&training_path).unwrap().permissions().mode() & 0o777;
        assert_eq!(
            mode, 0o600,
            "exported dataset file must have 0600 permissions"
        );
    }

    let content = fs::read_to_string(&training_path).unwrap();
    let lines: Vec<&str> = content.lines().collect();
    assert_eq!(lines.len(), 2);

    // Zero raw UUIDs, window titles, tool_calls.data, or raw PII anywhere in the exported file.
    for forbidden in [
        "bbbb0002",
        "cccc0003",
        "sess-real-uuid-1",
        "thread-real-uuid-alpha",
        "PRIVATE BANKING STATEMENT",
        "active_window_title",
        "DO_NOT_EXPORT_TOOL_DATA",
        "bob@example.com",
        "AIzaSyAbCdEf",
        "/home/orca/",
        "secret=xyz",
        "192.168.10.99",
        "10.20.30.40",
        "4532-1234-5678-9010",
        "secretTokenValue123456",
    ] {
        assert!(
            !content.contains(forbidden),
            "forbidden string '{forbidden}' leaked into training export:\n{content}"
        );
    }

    let row1: Value = serde_json::from_str(lines[0]).unwrap();
    let row2: Value = serde_json::from_str(lines[1]).unwrap();

    // Exact locked schema_version: 1 contract assertions.
    assert_eq!(row1["schema_version"], 1);
    assert_eq!(row1["turn_ref"], "t_00001");
    assert_eq!(row1["session_ref"], "s_0001");
    assert_eq!(row1["thread_ref"], "th_0001");
    assert_eq!(row1["ts_day_utc"], "2026-11-29");

    // Multi-turn linkage preserved deterministically across row1 & row2.
    assert_eq!(row2["turn_ref"], "t_00002");
    assert_eq!(row2["session_ref"], "s_0001");
    assert_eq!(row2["thread_ref"], "th_0001");
    assert!(row2["features"]["active_workspace"].is_null());

    // Features object checks.
    let feat1 = row1["features"].as_object().unwrap();
    assert_eq!(feat1.len(), 7);
    assert_eq!(feat1["trigger_mode"], "ptt");
    assert!(feat1["wake_score"].is_null());
    assert_eq!(
        feat1["transcript"],
        "email [REDACTED_EMAIL] about /home/<USER>/notes.md with [REDACTED_KEY]"
    );
    assert_eq!(feat1["audio_duration_ms"], 1420);
    assert_eq!(feat1["active_window_class"], "brave-origin");
    assert_eq!(feat1["active_workspace"], "2");
    assert_eq!(feat1["open_apps"], json!(["brave-origin", "ghostty"]));

    // Teacher decision object backfills missing "ms" from decision_ms.
    assert_eq!(row1["teacher_decision"]["model"], "gemini-decision-1");
    assert_eq!(row1["teacher_decision"]["ms"], 195);

    // Outcome object checks.
    let out1 = row1["outcome"].as_object().unwrap();
    assert_eq!(out1.len(), 7);
    assert_eq!(out1["route"], "brain");
    assert!(out1["matched_rule"].is_null());
    assert_eq!(out1["discourse_mode"], "new_topic");
    assert_eq!(out1["model_id"], "gemini-3.8-flash");
    assert_eq!(out1["has_error"], false);
    assert_eq!(
        out1["reply_text"],
        "Sent details to [REDACTED_EMAIL] from [REDACTED_IP]."
    );
    let tc1 = out1["tool_calls"][0].as_object().unwrap();
    assert_eq!(
        tc1.len(),
        5,
        "tool_calls[*] must contain ONLY name, args, risk, ok, exec_ms"
    );
    assert!(tc1.get("data").is_none());
    assert!(tc1.get("summary").is_none());
    assert_eq!(tc1["name"], "open_url");
    assert_eq!(tc1["risk"], "safe");
    assert_eq!(tc1["ok"], true);
    assert_eq!(tc1["exec_ms"], 18);
    assert_eq!(
        tc1["args"]["url"],
        "https://docs.example.com/view?[REDACTED_QUERY]"
    );
    assert_eq!(tc1["args"]["nested"]["host"], "[REDACTED_IP]");
    assert_eq!(tc1["args"]["nested"]["local"], "127.0.0.1");
    assert_eq!(
        tc1["args"]["nested"]["items"],
        json!(["card [REDACTED_NUM]", "/home/<USER>/file.rs"])
    );

    // Quality object checks.
    let qual1 = row1["quality"].as_object().unwrap();
    assert_eq!(qual1.len(), 4);
    assert_eq!(qual1["barge_in_interrupted"], false);
    assert_eq!(qual1["user_feedback"], "corrected");
    assert_eq!(qual1["correction_note"], "Don't use [REDACTED_KEY]");
    assert_eq!(qual1["latency_total_ms"], 480);

    // Verify Training format with no filters exports all 4 rows, includes null teacher_decision & null thread_ref & s_0002.
    let all_training_path = dir.join("all_training.jsonl");
    let all_stats = ledger
        .export_dataset_at(&all_training_path, &ExportDatasetOptions::default(), now)
        .unwrap();
    assert_eq!(all_stats.rows_exported, 4);
    assert_eq!(all_stats.rows_skipped, 0);
    let all_lines: Vec<Value> = fs::read_to_string(&all_training_path)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert!(all_lines[0]["teacher_decision"].is_null());
    assert!(all_lines[3]["thread_ref"].is_null());
    assert_eq!(all_lines[3]["outcome"]["has_error"], true);

    // Verify Raw format preserves full TurnRecord with filtering.
    let raw_path = dir.join("raw.jsonl");
    let raw_stats = ledger
        .export_dataset_at(
            &raw_path,
            &ExportDatasetOptions {
                format: ExportFormat::Raw,
                since_days: Some(7),
                only_with_decisions: true,
                exclude_errors: false,
            },
            now,
        )
        .unwrap();
    assert_eq!(raw_stats.rows_exported, 3);
    assert_eq!(raw_stats.rows_skipped, 1);
    assert_eq!(raw_stats.redactions_applied, 0);
    let raw_first: TurnRecord = serde_json::from_str(
        fs::read_to_string(&raw_path)
            .unwrap()
            .lines()
            .next()
            .unwrap(),
    )
    .unwrap();
    assert_eq!(raw_first.id, t1.id);
    assert_eq!(
        raw_first.active_window_title.as_deref(),
        Some("PRIVATE BANKING STATEMENT - SECRET TITLE")
    );

    // Symlink refusal check on Unix.
    #[cfg(unix)]
    {
        let target = dir.join("victim.txt");
        fs::write(&target, "untouched").unwrap();
        let link = dir.join("evil-link.jsonl");
        std::os::unix::fs::symlink(&target, &link).unwrap();
        let err = ledger
            .export_dataset_at(&link, &ExportDatasetOptions::default(), now)
            .unwrap_err();
        assert!(matches!(err, LedgerError::Io(_)));
        assert_eq!(fs::read_to_string(&target).unwrap(), "untouched");
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn scrub_text_hardening_catches_phones_jwt_aws_bare_home_url_auth_fragment_and_json_keys() {
    let input = concat!(
            "phones: 9876543210 555-123-4567 (555) 123-4567 +1 (555) 123-4567 555.123.4567 | ",
            "jwt=eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c | ",
            "aws=AKIAIOSFODNN7EXAMPLE gh=ghs_abcdefghijklmnopqrstuvwxyz0123 ghr_abcdefghijklmnopqrstuvwxyz0123 | ",
            "home_bare=/home/orca home_trail=/home/orca/Work | ",
            "url1=https://alice:supersecret@api.example.com/v1?tok=abc#access_token=xyz ",
            "url2=http://bob:pw@example.org/cb#frag_secret | ",
            "ts=2026-11-29 05:25:35 lo=127.0.0.1 lo2=127.100.100.100"
        );

    let (clean, count) = scrub_text_for_training(input);
    assert!(
        count >= 15,
        "expected >=15 redactions, got {count}: {clean}"
    );

    for leaked in [
        "9876543210",
        "555-123-4567",
        "(555) 123-4567",
        "+1 (555) 123-4567",
        "555.123.4567",
        "eyJhbGciOiJIUzI1NiJ9",
        "SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV",
        "AKIAIOSFODNN7EXAMPLE",
        "ghs_abcdef",
        "ghr_abcdef",
        "/home/orca",
        "alice:supersecret",
        "bob:pw",
        "tok=abc",
        "access_token=xyz",
        "frag_secret",
    ] {
        assert!(
            !clean.contains(leaked),
            "leaked token '{leaked}' remained in scrubbed text:\n{clean}"
        );
    }

    assert!(clean.contains("home_bare=/home/<USER> home_trail=/home/<USER>/Work"));
    assert!(clean.contains(
        "https://[REDACTED_AUTH]@api.example.com/v1?[REDACTED_QUERY]#[REDACTED_FRAGMENT]"
    ));
    assert!(clean.contains("http://[REDACTED_AUTH]@example.org/cb#[REDACTED_FRAGMENT]"));
    assert!(clean.contains("2026-11-29 05:25:35"));
    assert!(clean.contains("127.0.0.1"));
    assert!(clean.contains("127.100.100.100"));

    // JSON object keys AND values AND teacher_decision must all be scrubbed recursively.
    let ledger = Ledger::open_in_memory().unwrap();
    let mut turn = sample_turn(
        "eeee0005-5555-4555-8555-000000000005",
        "2026-11-29T12:00:00Z",
        RouteKind::Brain,
        300,
        Some(100),
    );
    turn.tool_calls = vec![ToolResult {
        name: "delegate_task".to_string(),
        args: json!({
            "/home/orca/key_email_alice@example.com": {
                "workdir": "/home/orca",
                "AKIAIOSFODNN7EXAMPLE": "call (555) 123-4567"
            }
        }),
        risk: RiskClass::Safe,
        ok: true,
        exec_ms: 10,
        summary: "ok".to_string(),
        data: None,
    }];
    turn.decision_json = Some(
        json!({
            "model": "gemini-decision-1",
            "note_alice@example.com": "/home/orca"
        })
        .to_string(),
    );
    turn.decision_ms = Some(111);
    ledger.insert_turn(&turn).unwrap();

    let dir = std::env::temp_dir().join(format!("orca-scrub-keys-{}", Uuid::new_v4()));
    let out = dir.join("out.jsonl");
    let stats = ledger
        .export_dataset(&out, &ExportDatasetOptions::default())
        .unwrap();
    assert_eq!(stats.rows_exported, 1);
    let raw_line = fs::read_to_string(&out).unwrap();
    for forbidden in [
        "/home/orca",
        "alice@example.com",
        "AKIAIOSFODNN7EXAMPLE",
        "(555) 123-4567",
    ] {
        assert!(
            !raw_line.contains(forbidden),
            "forbidden '{forbidden}' leaked into exported JSON:\n{raw_line}"
        );
    }
    let parsed: Value = serde_json::from_str(raw_line.trim()).unwrap();
    assert_eq!(parsed["teacher_decision"]["ms"], 111);
    assert_eq!(
        parsed["teacher_decision"]["[REDACTED_EMAIL]"],
        "/home/<USER>"
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn validate_export_path_denies_sensitive_paths_active_db_and_parent_symlinks() {
    let root = std::env::temp_dir().join(format!("orca-valpath-{}", Uuid::new_v4()));
    let fake_home = root.join("home_user");
    let cfg_dir = fake_home.join(".config").join("orca");
    let cfg_file = cfg_dir.join("config.toml");
    let state_dir = fake_home.join(".local").join("state").join("orca");
    let db_file = state_dir.join("ledger.db");
    let safe_dir = root.join("exports");
    fs::create_dir_all(&cfg_dir).unwrap();
    fs::create_dir_all(&state_dir).unwrap();
    fs::create_dir_all(&safe_dir).unwrap();
    fs::write(&cfg_file, "").unwrap();
    fs::write(&db_file, "").unwrap();

    // Valid path under safe_dir (including non-existent nested dir) succeeds & canonicalizes parent.
    let good = safe_dir.join("nested").join("training.jsonl");
    let validated = validate_export_path_with_env(
        &good,
        Some(&db_file),
        Some(&cfg_file),
        Some(&fake_home),
        None,
        None,
    )
    .unwrap();
    assert_eq!(
        validated,
        fs::canonicalize(&safe_dir)
            .unwrap()
            .join("nested")
            .join("training.jsonl")
    );

    // Relative, empty, traversal, and directory paths rejected.
    for bad in [
        PathBuf::from(""),
        PathBuf::from("   "),
        PathBuf::from("relative/out.jsonl"),
        safe_dir.join("..").join("escape.jsonl"),
        safe_dir.clone(),
    ] {
        assert!(
            validate_export_path_with_env(
                &bad,
                Some(&db_file),
                Some(&cfg_file),
                Some(&fake_home),
                None,
                None
            )
            .is_err(),
            "expected rejection for {}",
            bad.display()
        );
    }

    // Active ledger DB (+ -wal/-shm) and active config file/dir rejected.
    let custom_cfg_dir = root.join("custom_cfg");
    fs::create_dir_all(&custom_cfg_dir).unwrap();
    let custom_cfg = custom_cfg_dir.join("orca.toml");
    for bad in [
        db_file.clone(),
        PathBuf::from(format!("{}-wal", db_file.display())),
        PathBuf::from(format!("{}-shm", db_file.display())),
        cfg_file.clone(),
        cfg_dir.join("env"),
        custom_cfg.clone(),
        custom_cfg_dir.join("sibling.jsonl"),
    ] {
        assert!(
            validate_export_path_with_env(
                &bad,
                Some(&db_file),
                Some(&custom_cfg),
                Some(&fake_home),
                None,
                None
            )
            .is_err(),
            "expected rejection for active db/config path {}",
            bad.display()
        );
    }

    // Sensitive user dirs and shell dotfiles under $HOME rejected.
    for rel in [
        ".bashrc",
        ".bash_profile",
        ".profile",
        ".zshrc",
        ".zprofile",
        ".zshenv",
        ".xprofile",
        "API_KEYS",
        ".local/bin/orcad",
        ".local/state/orca/ui_state.json",
        ".config/systemd/user/orcad.service",
        ".config/hypr/hyprland.conf",
        ".ssh/authorized_keys",
        ".gnupg/secring.gpg",
        ".aws/credentials",
        ".kube/config",
        ".docker/config.json",
    ] {
        let target = fake_home.join(rel);
        assert!(
            validate_export_path_with_env(
                &target,
                Some(&db_file),
                Some(&cfg_file),
                Some(&fake_home),
                None,
                None
            )
            .is_err(),
            "expected rejection for sensitive home path ~/{rel}"
        );
    }

    // Parent directory symlink AND dangling leaf symlink rejected on Unix.
    #[cfg(unix)]
    {
        let real_target_dir = root.join("real_target");
        fs::create_dir_all(&real_target_dir).unwrap();
        let symlink_parent = root.join("link_parent");
        std::os::unix::fs::symlink(&real_target_dir, &symlink_parent).unwrap();
        assert!(validate_export_path_with_env(
            &symlink_parent.join("sub").join("out.jsonl"),
            Some(&db_file),
            Some(&cfg_file),
            Some(&fake_home),
            None,
            None
        )
        .is_err());

        let dangling_leaf = safe_dir.join("dangling.jsonl");
        std::os::unix::fs::symlink(root.join("nonexistent_victim"), &dangling_leaf).unwrap();
        assert!(validate_export_path_with_env(
            &dangling_leaf,
            Some(&db_file),
            Some(&cfg_file),
            Some(&fake_home),
            None,
            None
        )
        .is_err());
    }

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn api_usage_record_and_query_since_validate_kinds_and_timestamps() {
    let ledger = Ledger::open_in_memory().unwrap();

    // Unknown kind rejected cleanly.
    assert!(matches!(
        ledger.record_api_usage("bogus_kind", "gemini-3.5-flash-lite", 100, 20, Some(50)),
        Err(LedgerError::InvalidInput(_))
    ));

    // Record all 5 supported kinds across timestamps, including negative clamp check.
    let r1 = ledger
        .record_api_usage_at(
            "2026-11-28T08:00:00Z",
            "gemini_flash",
            "gemini-3.5-flash-lite",
            -50,
            120,
            Some(-10),
        )
        .unwrap();
    assert_eq!(r1.prompt_tokens, 0);
    assert_eq!(r1.completion_tokens, 120);
    assert_eq!(r1.latency_ms, Some(0));

    ledger
        .record_api_usage_at(
            "2026-11-29T09:00:00Z",
            "gemini_decision",
            "gemini-decision-1",
            80,
            12,
            Some(175),
        )
        .unwrap();
    ledger
        .record_api_usage_at(
            "2026-11-29T09:05:00Z",
            "web_search",
            "gemini-3.5-flash-lite",
            300,
            90,
            Some(420),
        )
        .unwrap();
    ledger
        .record_api_usage_at(
            "2026-11-29T09:10:00Z",
            "screen_inspect",
            "gemini-3.5-flash-lite",
            900,
            110,
            Some(650),
        )
        .unwrap();
    ledger
        .record_api_usage_at(
            "2026-11-29T09:15:00Z",
            "crash_triage",
            "gemini-3.5-flash-lite",
            450,
            80,
            Some(310),
        )
        .unwrap();

    let all = ledger.query_api_usage_since(None).unwrap();
    assert_eq!(all.len(), 5);

    let recent = ledger
        .query_api_usage_since(Some("2026-11-29T09:05:00Z"))
        .unwrap();
    assert_eq!(recent.len(), 3);
    assert_eq!(recent[0].kind, "web_search");
    assert_eq!(recent[1].kind, "screen_inspect");
    assert_eq!(recent[2].kind, "crash_triage");
}

#[test]
fn memories_save_dedup_order_search_forget_and_enforce_limits() {
    let ledger = Ledger::open_in_memory().unwrap();

    // Empty content rejected.
    assert!(matches!(
        ledger.save_memory("prefs", "  \n\t\u{202E}  ", false),
        Err(LedgerError::InvalidInput(_))
    ));

    // Strips control/bidi chars and enforces <= 400 content & <= 32 category caps.
    let long_cat = format!("PREFS_{}", "x".repeat(50));
    let long_content = format!("  Editor\u{202E} is\nNeovim {} ", "a".repeat(450));
    let m1 = ledger
        .save_memory_at("2026-11-29T08:00:00Z", &long_cat, &long_content, false)
        .unwrap();
    assert_eq!(m1.category.chars().count(), MAX_MEMORY_CATEGORY_CHARS);
    assert_eq!(m1.content.chars().count(), MAX_MEMORY_CONTENT_CHARS);
    assert!(!m1.content.contains('\u{202E}'));
    assert!(!m1.content.contains('\n'));

    let m2 = ledger
        .save_memory_at(
            "2026-11-29T09:00:00Z",
            "work",
            "Main repo is ~/Work/orca",
            false,
        )
        .unwrap();
    let m3 = ledger
        .save_memory_at(
            "2026-11-29T07:00:00Z",
            "prefs",
            "Favorite coffee is oat cortado",
            true,
        )
        .unwrap();

    // Deduplicates identical normalized content by updating timestamp & preserving pin.
    let m3_dup = ledger
        .save_memory_at(
            "2026-11-29T10:00:00Z",
            "drinks",
            "  favorite   coffee is OAT cortado ",
            false,
        )
        .unwrap();
    assert_eq!(m3_dup.id, m3.id);
    assert_eq!(m3_dup.ts_utc, "2026-11-29T07:00:00Z");
    assert_eq!(m3_dup.updated_ts_utc, "2026-11-29T10:00:00Z");
    assert_eq!(m3_dup.category, "drinks");
    assert!(m3_dup.pinned, "dedup must preserve pinned=true");

    // List orders pinned first, then newest updated first.
    let listed = ledger.list_memories(10).unwrap();
    assert_eq!(listed.len(), 3);
    assert_eq!(listed[0].id, m3.id);
    assert_eq!(listed[1].id, m2.id);
    assert_eq!(listed[2].id, m1.id);

    // Search matches case-insensitively across both category and content (and is LIKE-safe).
    let by_cat = ledger.search_memories("DRINKS", 10).unwrap();
    assert_eq!(by_cat.len(), 1);
    assert_eq!(by_cat[0].id, m3.id);

    let by_content = ledger.search_memories("work/orca", 10).unwrap();
    assert_eq!(by_content.len(), 1);
    assert_eq!(by_content[0].id, m2.id);

    assert!(ledger.search_memories("%_%", 10).unwrap().is_empty());

    // Forget by exact ID, then by content substring.
    let deleted_m1 = ledger.forget_memory(&m1.id).unwrap().unwrap();
    assert_eq!(deleted_m1.id, m1.id);
    assert_eq!(ledger.list_memories(10).unwrap().len(), 2);

    let deleted_m2 = ledger.forget_memory("work/orca").unwrap().unwrap();
    assert_eq!(deleted_m2.id, m2.id);
    assert_eq!(ledger.list_memories(10).unwrap().len(), 1);

    // Short (<3 chars) non-exact substring query must NEVER delete even a single matching memory.
    ledger
        .save_memory("prefs", "Unique zqtoken note", false)
        .unwrap();
    assert!(matches!(
        ledger.forget_memory("zq"),
        Err(LedgerError::InvalidInput(_))
    ));
    assert!(ledger.search_memories("zqtoken", 10).unwrap().len() == 1);

    // Multi-match >= 3-char substring MUST return AmbiguousMemoryQuery without deleting either.
    ledger
        .save_memory("prefs", "I prefer dark theme", false)
        .unwrap();
    ledger
        .save_memory("prefs", "I prefer dark theme in Alacritty", false)
        .unwrap();
    assert!(matches!(
        ledger.forget_memory("da"),
        Err(LedgerError::InvalidInput(_))
    ));
    assert!(matches!(
        ledger.forget_memory("dark theme"),
        Err(LedgerError::AmbiguousMemoryQuery { count: 2, .. })
    ));
    assert_eq!(ledger.search_memories("dark theme", 10).unwrap().len(), 2);

    // Exact normalized content match and unique substring still delete cleanly.
    let exact = ledger
        .forget_memory("I prefer dark theme")
        .unwrap()
        .unwrap();
    assert_eq!(exact.content, "I prefer dark theme");
    let unique = ledger.forget_memory("Alacritty").unwrap().unwrap();
    assert_eq!(unique.content, "I prefer dark theme in Alacritty");

    // Enforce max 200 stored memories.
    let fresh_ledger = Ledger::open_in_memory().unwrap();
    for i in 0..MAX_STORED_MEMORIES {
        fresh_ledger
            .save_memory("notes", &format!("Unique fact number {i}"), false)
            .unwrap();
    }
    // Updating an existing memory at 200 still succeeds via dedup.
    fresh_ledger
        .save_memory("notes", "unique fact number 0", true)
        .unwrap();
    // Adding a 201st distinct memory is rejected cleanly.
    assert!(matches!(
        fresh_ledger.save_memory("notes", "201st distinct fact", false),
        Err(LedgerError::InvalidInput(_))
    ));
}

#[test]
fn migrate_v1_and_reopen_live_counts_without_repricing_text_as_speech() {
    let dir = std::env::temp_dir().join(format!("orca-live-cost-{}", Uuid::new_v4()));
    fs::create_dir_all(&dir).unwrap();
    let path = dir.join("ledger.db");
    let mut turn = sample_turn(
        "v1",
        "2026-12-01T10:00:00Z",
        RouteKind::Brain,
        700,
        Some(100),
    );
    turn.completion_tokens = Some(20);
    turn.model_id = Some("gemini-4-live".into());
    let pricing = crate::types::UsagePricing::default();
    {
        let old = Ledger::open(&path).unwrap();
        old.insert_turn(&turn).unwrap();
    }
    {
        let db = Connection::open(&path).unwrap();
        db.execute_batch("ALTER TABLE turns DROP COLUMN live_token_counts; PRAGMA user_version=1;")
            .unwrap();
    }
    let counts = crate::types::LiveTokenBreakdown {
        input_text: 60,
        input_audio: 35,
        input_visual: 5,
        output_audio: 15,
        output_text: 5,
    };
    {
        let ledger = Ledger::open(&path).unwrap();
        assert_eq!(ledger.schema_version().unwrap(), LEDGER_SCHEMA_VERSION);
        turn.id = "v2".into();
        turn.ts_utc = "2026-12-02T10:00:00Z".into();
        ledger
            .insert_turn_with_usage(&turn, false, Default::default(), Some(counts))
            .unwrap();
    }
    {
        let restored = Ledger::open(&path).unwrap();
        let all = restored.query_usage_snapshot(None).unwrap();
        assert_eq!(all.total_turns, 2);
        assert_eq!(all.live_tokens["gemini-4-live"], counts);
        let report = crate::metrics::build_usage_report(&all, "All time", None, &pricing);
        assert_eq!(
            report.cost_note,
            Some(crate::types::CostNote::LiveAudioRate)
        );
        let fresh = restored
            .query_usage_snapshot(Some("2026-12-02T00:00:00Z"))
            .unwrap();
        assert_eq!(fresh.total_turns, 1);
        let report = crate::metrics::build_usage_report(&fresh, "Today", None, &pricing);
        assert_eq!(report.cost_note, None);
        assert!(
            (report.est_cost_usd
                - (60.0 * 0.75 + 35.0 * 3.0 + 5.0 + 15.0 * 12.0 + 5.0 * 4.5) / 1e6)
                .abs()
                < 1e-12
        );
        assert!((pricing.estimate_cost_usd(&all) - report.est_cost_usd - 0.00054).abs() < 1e-12);
    }
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn local_model_turns_round_trip_without_counting_as_cloud_or_fixed_commands() {
    let ledger = Ledger::open_in_memory().unwrap();
    let mut turn = sample_turn(
        "offline",
        "2026-12-01T10:00:00Z",
        RouteKind::LocalBrain,
        450,
        Some(48),
    );
    turn.model_id = Some("loopback".into());
    ledger.insert_turn(&turn).unwrap();
    assert_eq!(ledger.tail(1).unwrap()[0].route, RouteKind::LocalBrain);
    let snapshot = ledger.query_usage_snapshot(None).unwrap();
    assert_eq!((snapshot.local_turns, snapshot.cloud_turns), (1, 0));
    assert_eq!(snapshot.tokens_by_model[0].model_id, "local/loopback");
    let stats = ledger.stats().unwrap();
    assert_eq!(
        (stats.local_brain_turns, stats.t0_turns, stats.gemini_turns),
        (1, 0, 0)
    );
}

#[test]
fn query_usage_snapshot_aggregates_turns_api_jobs_no_double_count_and_privacy_reflex() {
    let ledger = Ledger::open_in_memory().unwrap();

    // Old turn outside window (should be excluded when since_utc is set).
    let old_turn = sample_turn(
        "old-turn-0001",
        "2026-11-20T10:00:00Z",
        RouteKind::T0Fixed,
        150,
        None,
    );
    ledger.insert_turn(&old_turn).unwrap();

    // 2 local T0 turns in window.
    let mut t_local1 = sample_turn(
        "loc-0001",
        "2026-11-29T10:00:00Z",
        RouteKind::T0Fixed,
        180,
        None,
    );
    t_local1.barge_in_interrupted = true;
    ledger.insert_turn(&t_local1).unwrap();
    ledger
        .insert_turn(&sample_turn(
            "loc-0002",
            "2026-11-29T10:01:00Z",
            RouteKind::T0Fixed,
            210,
            None,
        ))
        .unwrap();

    // 1 Tier-0.5 Decision turn in window WITH decision tokens logged in BOTH `turns` AND `api_usage`
    // (regression test for Finding #3: must NEVER double-count T0.5 tokens!).
    let mut t_dec = sample_turn(
        "dec-0001",
        "2026-11-29T10:02:00Z",
        RouteKind::T05Decision("volume_up".to_string()),
        260,
        Some(150),
    );
    t_dec.model_id = Some("gemini-decision-1".to_string());
    t_dec.completion_tokens = Some(20);
    t_dec.transcript_raw = "turn it up a bit".to_string();
    t_dec.decision_ms = Some(190);
    t_dec.decision_json = Some(r#"{"model":"gemini-decision-1"}"#.to_string());
    t_dec.tool_calls = vec![ToolResult {
        name: "volume_adjust".to_string(),
        args: json!({ "delta": "raise" }),
        risk: RiskClass::Safe,
        ok: true,
        exec_ms: 10,
        summary: "Raised volume.".to_string(),
        data: None,
    }];
    ledger.insert_turn(&t_dec).unwrap();

    // 3 repeated Gemini Flash turns for safe reflex candidate ("open spotify").
    for i in 0..3 {
        let mut t = sample_turn(
            &format!("cld-safe-{i}"),
            &format!("2026-11-29T10:1{i}:00Z"),
            RouteKind::Brain,
            600 + i * 100,
            Some(400),
        );
        t.model_id = Some("gemini-3.5-flash-lite".to_string());
        t.transcript_raw = if i == 0 {
            "Hey Orca, Open Spotify!".to_string()
        } else {
            "open spotify".to_string()
        };
        t.tool_calls = vec![ToolResult {
            name: "launch_app".to_string(),
            args: json!({ "app_name": "spotify" }),
            risk: RiskClass::Safe,
            ok: true,
            exec_ms: 20,
            summary: "Launched Spotify.".to_string(),
            data: None,
        }];
        if i == 2 {
            t.user_feedback = Some("bad".to_string());
        }
        ledger.insert_turn(&t).unwrap();
    }

    // 3 repeated Gemini Flash turns containing sensitive email & web_search tool.
    for i in 0..3 {
        let mut t = sample_turn(
            &format!("cld-priv-{i}"),
            &format!("2026-11-29T10:2{i}:00Z"),
            RouteKind::Brain,
            900,
            Some(200),
        );
        t.model_id = Some("gemini-3.5-flash-lite".to_string());
        t.transcript_raw = "email alice@example.com about taxes".to_string();
        t.tool_calls = vec![ToolResult {
            name: "web_search".to_string(),
            args: json!({ "query": "taxes" }),
            risk: RiskClass::Safe,
            ok: true,
            exec_ms: 300,
            summary: "Searched.".to_string(),
            data: None,
        }];
        ledger.insert_turn(&t).unwrap();
    }

    // 3 repeated `system_inspect` + 3 repeated `get_job_details` turns (must be stripped in privacy_mode).
    for i in 0..3 {
        let mut t_sys = sample_turn(
            &format!("cld-sys-{i}"),
            &format!("2026-11-29T10:23:0{i}Z"),
            RouteKind::Brain,
            500,
            None,
        );
        t_sys.model_id = Some("gemini-3.5-flash-lite".to_string());
        t_sys.transcript_raw = "check secret repo status".to_string();
        t_sys.tool_calls = vec![ToolResult {
            name: "system_inspect".to_string(),
            args: json!({ "probe": "git_status" }),
            risk: RiskClass::ReadOnly,
            ok: true,
            exec_ms: 15,
            summary: "Clean.".to_string(),
            data: None,
        }];
        ledger.insert_turn(&t_sys).unwrap();

        let mut t_job = sample_turn(
            &format!("cld-job-{i}"),
            &format!("2026-11-29T10:24:0{i}Z"),
            RouteKind::Brain,
            500,
            None,
        );
        t_job.model_id = Some("gemini-3.5-flash-lite".to_string());
        t_job.transcript_raw = "show my secret job output".to_string();
        t_job.tool_calls = vec![ToolResult {
            name: "get_job_details".to_string(),
            args: json!({}),
            risk: RiskClass::ReadOnly,
            ok: true,
            exec_ms: 15,
            summary: "Done.".to_string(),
            data: None,
        }];
        ledger.insert_turn(&t_job).unwrap();
    }

    // 1 Error + 1 Cancelled turn.
    ledger
        .insert_turn(&sample_turn(
            "err-0001",
            "2026-11-29T10:30:00Z",
            RouteKind::Error,
            90,
            None,
        ))
        .unwrap();
    ledger
        .insert_turn(&sample_turn(
            "can-0001",
            "2026-11-29T10:31:00Z",
            RouteKind::Cancelled,
            50,
            None,
        ))
        .unwrap();

    // Dual-log gemini_flash AND gemini_decision in api_usage (exact same token totals as turns)
    // PLUS screen_inspect & crash_triage rows.
    ledger
        .record_api_usage_at(
            "2026-11-29T10:10:05Z",
            "gemini_flash",
            "gemini-3.5-flash-lite",
            1800,
            450,
            Some(500),
        )
        .unwrap();
    ledger
        .record_api_usage_at(
            "2026-11-29T10:02:01Z",
            "gemini_decision",
            "gemini-decision-1",
            150,
            20,
            Some(190),
        )
        .unwrap();
    ledger
        .record_api_usage_at(
            "2026-11-29T10:25:00Z",
            "screen_inspect",
            "gemini-3.8-flash",
            1000,
            120,
            Some(700),
        )
        .unwrap();
    ledger
        .record_api_usage_at(
            "2026-11-29T10:26:00Z",
            "crash_triage",
            "gemini-3.8-flash",
            500,
            80,
            Some(320),
        )
        .unwrap();

    // First query WITHOUT `jobs` table present: must succeed gracefully with empty jobs list.
    let snap_no_jobs = ledger
        .query_usage_snapshot(Some("2026-11-29T00:00:00Z"))
        .unwrap();
    assert!(snap_no_jobs.jobs_by_harness.is_empty());

    // Now create `jobs` table (matching JobManager schema) and insert sample rows.
    {
        let conn = ledger.writer.lock().unwrap();
        conn.execute_batch(
                r#"
                CREATE TABLE jobs (
                    id TEXT PRIMARY KEY,
                    harness TEXT NOT NULL,
                    status TEXT NOT NULL,
                    duration_ms INTEGER,
                    created_at_utc TEXT NOT NULL
                );
                INSERT INTO jobs VALUES ('j1', 'agy', 'completed', 42000, '2026-11-29T10:40:00Z');
                INSERT INTO jobs VALUES ('j2', 'agy', 'failed', 18000, '2026-11-29T10:41:00Z');
                INSERT INTO jobs VALUES ('j3', 'claude', 'completed', 30000, '2026-11-29T10:42:00Z');
                INSERT INTO jobs VALUES ('j-old', 'codex', 'completed', 10000, '2026-11-20T10:00:00Z');
                "#,
            )
            .unwrap();
    }

    // Standard (privacy_mode = false) query.
    let snap = ledger
        .query_usage_snapshot(Some("2026-11-29T00:00:00Z"))
        .unwrap();
    assert_eq!(snap.total_turns, 17);
    assert_eq!(snap.local_turns, 2);
    assert_eq!(snap.decision_turns, 1);
    assert_eq!(snap.cloud_turns, 12);
    assert_eq!(snap.error_turns, 1);
    assert_eq!(snap.cancelled_turns, 1);
    assert_eq!(snap.bad_feedback_turns, 1);
    assert_eq!(snap.barge_in_interrupted_turns, 1);

    // Verify NO double-counting of gemini_flash OR t0_5_decision tokens!
    let lite = snap
        .tokens_by_model
        .iter()
        .find(|m| m.model_id == "gemini-3.5-flash-lite")
        .unwrap();
    assert_eq!(lite.prompt_tokens, 1800);
    assert_eq!(lite.completion_tokens, 450);

    let flash38 = snap
        .tokens_by_model
        .iter()
        .find(|m| m.model_id == "gemini-3.8-flash")
        .unwrap();
    assert_eq!(flash38.prompt_tokens, 1500);
    assert_eq!(flash38.completion_tokens, 200);

    let dec_tok = snap
        .tokens_by_model
        .iter()
        .find(|m| m.model_id == "gemini-decision-1")
        .unwrap();
    assert_eq!(dec_tok.prompt_tokens, 150);
    assert_eq!(dec_tok.completion_tokens, 20);
    assert!(snap.has_decision_tokens);
    assert!(snap.has_screen_inspect_tokens);

    assert_eq!(snap.decision_calls, 1);
    assert_eq!(snap.web_search_calls, 3);
    assert_eq!(snap.screen_inspect_calls, 1);
    assert_eq!(snap.crash_triage_calls, 1);
    assert_eq!(snap.decision_ms, vec![190]);
    assert_eq!(snap.total_ms.len(), 17);

    // Jobs grouped by harness (only in-window jobs included).
    assert_eq!(snap.jobs_by_harness.len(), 2);
    assert_eq!(snap.jobs_by_harness[0].harness, "agy");
    assert_eq!(snap.jobs_by_harness[0].total_jobs, 2);
    assert_eq!(snap.jobs_by_harness[0].completed_jobs, 1);
    assert_eq!(snap.jobs_by_harness[0].failed_jobs, 1);
    assert_eq!(snap.jobs_by_harness[0].total_duration_ms, 60_000);
    assert_eq!(snap.jobs_by_harness[1].harness, "claude");
    assert_eq!(snap.jobs_by_harness[1].total_jobs, 1);

    // Reflex candidates: even with privacy_mode=false, raw email is scrubbed.
    assert!(snap
        .reflex_candidates
        .iter()
        .all(|c| !c.phrase.contains("alice@example.com")));
    let spotify = snap
        .reflex_candidates
        .iter()
        .find(|c| c.phrase == "open spotify")
        .unwrap();
    assert_eq!(spotify.count, 3);
    assert_eq!(spotify.avg_latency_ms, 700);
    assert_eq!(spotify.top_tool.as_deref(), Some("launch_app"));

    // Privacy mode ON strictly omits web_search/PII, system_inspect, and get_job_details turns.
    let priv_snap = ledger
        .query_usage_snapshot_with_privacy(Some("2026-11-29T00:00:00Z"), true)
        .unwrap();
    assert_eq!(priv_snap.reflex_candidates.len(), 1);
    assert_eq!(priv_snap.reflex_candidates[0].phrase, "open spotify");
}

#[test]
fn memories_fts_ranked_search_injection_safety_sync_and_backfill() {
    let ledger = Ledger::open_in_memory().unwrap();

    let m_rust_rich = ledger
        .save_memory_at(
            "2026-11-28T08:00:00Z",
            "rust",
            "Rust borrow checker workflow and Rust cargo clippy lints",
            false,
        )
        .unwrap();
    let m_rust_brief = ledger
        .save_memory_at(
            "2026-11-29T08:00:00Z",
            "notes",
            "Quick rust tip for macros",
            false,
        )
        .unwrap();
    let m_cpp = ledger
        .save_memory_at(
            "2026-11-29T09:00:00Z",
            "dev",
            "Desktop GUI apps use C++20 and Qt Quick",
            false,
        )
        .unwrap();
    let m_coffee = ledger
        .save_memory_at(
            "2026-11-29T10:00:00Z",
            "drinks",
            "Favorite coffee is oat cortado",
            true,
        )
        .unwrap();

    // BM25 ranks multi-occurrence + category match above single brief mention.
    let rust_hits = ledger.search_memories_ranked("rust clippy", 5).unwrap();
    assert!(!rust_hits.is_empty());
    assert_eq!(rust_hits[0].id, m_rust_rich.id);
    assert!(rust_hits.iter().any(|m| m.id == m_rust_brief.id));
    assert!(!rust_hits.iter().any(|m| m.id == m_coffee.id));

    // Pinned/recency boost breaks ties cleanly.
    let ed_old = ledger
        .save_memory_at("2026-10-01T08:00:00Z", "tools", "Uses helix editor", false)
        .unwrap();
    let ed_pin = ledger
        .save_memory_at("2026-10-01T08:00:00Z", "tools", "Uses neovim editor", true)
        .unwrap();
    let ed_hits = ledger.search_memories_ranked("editor", 5).unwrap();
    assert_eq!(ed_hits.len(), 2);
    assert_eq!(ed_hits[0].id, ed_pin.id);
    assert_eq!(ed_hits[1].id, ed_old.id);

    // Short/symbolic fallback finds "c++" without throwing FTS errors or false-matching coffee.
    let cpp_hits = ledger.search_memories_ranked("c++", 5).unwrap();
    assert_eq!(cpp_hits.len(), 1);
    assert_eq!(cpp_hits[0].id, m_cpp.id);

    // Punctuation and FTS5 operator injection safety: NEVER errors!
    for nasty in [
        "\"coffee\" OR NOT (1:2) ^* NEAR/3",
        "AND OR NOT NEAR:",
        "(((()))) \"\"\" *** ::: ^^^",
        "%_%",
        "cortado:drinks* -bad +good",
    ] {
        let res = ledger.search_memories_ranked(nasty, 5);
        assert!(res.is_ok(), "FTS5 query '{nasty}' must not error: {res:?}");
    }
    let coffee_inj = ledger
        .search_memories_ranked("coffee OR NOT (1:2) ^*", 5)
        .unwrap();
    assert!(coffee_inj.iter().any(|m| m.id == m_coffee.id));

    // Dedup UPDATE keeps `memories_fts` strictly synchronized (old category removed, new added).
    let updated = ledger
        .save_memory_at(
            "2026-11-30T10:00:00Z",
            "beverage",
            "Favorite coffee is oat cortado",
            true,
        )
        .unwrap();
    assert_eq!(updated.id, m_coffee.id);
    assert!(ledger
        .search_memories_ranked("drinks", 5)
        .unwrap()
        .is_empty());
    let by_new_cat = ledger.search_memories_ranked("beverage", 5).unwrap();
    assert_eq!(by_new_cat.len(), 1);
    assert_eq!(by_new_cat[0].id, m_coffee.id);

    // `forget_memory` removes rows from both `memories` and `memories_fts`.
    let forgotten = ledger.forget_memory(&m_coffee.id).unwrap().unwrap();
    assert_eq!(forgotten.id, m_coffee.id);
    assert!(ledger
        .search_memories_ranked("cortado", 5)
        .unwrap()
        .is_empty());
    {
        let conn = ledger.writer.lock().unwrap();
        let fts_count: i64 = conn
            .query_row("SELECT COUNT(*) FROM memories_fts", [], |r| r.get(0))
            .unwrap();
        let mem_count: i64 = conn
            .query_row("SELECT COUNT(*) FROM memories", [], |r| r.get(0))
            .unwrap();
        assert_eq!(fts_count, mem_count);
    }

    // Startup backfill migration on a legacy DB missing `memories_fts`.
    let dir = std::env::temp_dir().join(format!("orca-mem-fts-mig-{}", Uuid::new_v4()));
    fs::create_dir_all(&dir).unwrap();
    let db_path = dir.join("ledger.db");
    {
        let conn = Connection::open(&db_path).unwrap();
        conn.execute_batch(
            r#"
                CREATE TABLE memories (
                    id TEXT PRIMARY KEY,
                    ts_utc TEXT NOT NULL,
                    updated_ts_utc TEXT NOT NULL,
                    category TEXT NOT NULL,
                    content TEXT NOT NULL,
                    pinned INTEGER NOT NULL DEFAULT 0
                );
                INSERT INTO memories VALUES (
                    'legacy-mem-1', '2026-11-01T00:00:00Z', '2026-11-01T00:00:00Z',
                    'prefs', 'Prefers dark terminal theme with jetbrains mono font', 1
                );
                "#,
        )
        .unwrap();
    }
    let migrated = Ledger::open(&db_path).unwrap();
    let hits = migrated.search_memories_ranked("jetbrains", 5).unwrap();
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].id, "legacy-mem-1");

    // Re-opening is 100% idempotent (zero duplicate rows in `memories_fts`).
    drop(migrated);
    let reopened = Ledger::open(&db_path).unwrap();
    {
        let conn = reopened.writer.lock().unwrap();
        let fts_rows: i64 = conn
            .query_row("SELECT COUNT(*) FROM memories_fts", [], |r| r.get(0))
            .unwrap();
        assert_eq!(fts_rows, 1);
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn turns_fts_episodic_recall_skips_t0_and_redacted_respects_purge_and_backfills() {
    let now = DateTime::parse_from_rfc3339("2026-11-30T12:00:00Z")
        .unwrap()
        .with_timezone(&Utc);
    let ledger = Ledger::open_in_memory().unwrap();

    // Save a personal memory to verify turn purge preserves user memories & memories_fts.
    ledger
        .save_memory("prefs", "Always keep memory across turn purges", true)
        .unwrap();

    // Empty query returns empty cleanly.
    assert!(ledger.search_past_turns("", 5).unwrap().is_empty());
    assert!(ledger.search_past_turns("   ", 5).unwrap().is_empty());

    // 1. T0 fixed, cancelled, error, and T0.5 decision reflex turns -> MUST NOT be indexed in `turns_fts`.
    let mut t0 = sample_turn(
        "ep-t0-0001",
        "2026-11-29T10:00:00Z",
        RouteKind::T0Fixed,
        80,
        None,
    );
    t0.transcript_raw = "quantum flux workspace switch".to_string();
    t0.reply_text = Some("Switched workspace for quantum flux.".to_string());
    ledger.insert_turn(&t0).unwrap();

    let mut t_err = sample_turn(
        "ep-err-0001",
        "2026-11-29T10:01:00Z",
        RouteKind::Error,
        90,
        None,
    );
    t_err.transcript_raw = "quantum private clipboard failed turn".to_string();
    t_err.reply_text = Some("Request failed due to timeout.".to_string());
    ledger.insert_turn(&t_err).unwrap();

    let mut t_dec = sample_turn(
        "ep-dec-0001",
        "2026-11-29T10:02:00Z",
        RouteKind::T05Decision("volume_up".to_string()),
        150,
        None,
    );
    t_dec.transcript_raw = "quantum turn up the volume".to_string();
    t_dec.reply_text = Some("Volume raised.".to_string());
    ledger.insert_turn(&t_dec).unwrap();

    let mut t_can = sample_turn(
        "ep-can-0001",
        "2026-11-29T10:03:00Z",
        RouteKind::Cancelled,
        50,
        None,
    );
    t_can.transcript_raw = "quantum cancelled query".to_string();
    t_can.reply_text = None;
    ledger.insert_turn(&t_can).unwrap();

    // 2. Redacted privacy turn (transcript or reply contains `[REDACTED` / `[redacted in privacy mode]`) -> MUST NOT be indexed.
    let mut t_red1 = sample_turn(
        "ep-red-0001",
        "2026-11-29T10:05:00Z",
        RouteKind::Brain,
        400,
        Some(100),
    );
    t_red1.transcript_raw = "check secret quantum password".to_string();
    t_red1.reply_text = Some("[redacted in privacy mode]".to_string());
    ledger.insert_turn(&t_red1).unwrap();

    let mut t_red2 = sample_turn(
        "ep-red-0002",
        "2026-11-29T10:06:00Z",
        RouteKind::Brain,
        400,
        Some(100),
    );
    t_red2.transcript_raw = "[REDACTED] quantum query".to_string();
    t_red2.reply_text = Some("Done.".to_string());
    ledger.insert_turn(&t_red2).unwrap();

    // 3. Old substantive GeminiFlash turn (20 days ago).
    let mut t_old = sample_turn(
        "ep-old-0001",
        "2026-11-10T10:00:00Z",
        RouteKind::Brain,
        500,
        Some(200),
    );
    t_old.transcript_raw = "explain sqlite wal checkpoint tuning".to_string();
    t_old.reply_text = Some("WAL mode checkpoints automatically every 1000 pages.".to_string());
    ledger.insert_turn(&t_old).unwrap();

    // 4. Recent substantive GeminiFlash turn with very long transcript & reply (> 200 chars).
    let mut t_long = sample_turn(
        "ep-long-0001",
        "2026-11-29T11:00:00Z",
        RouteKind::Brain,
        650,
        Some(250),
    );
    t_long.transcript_raw = format!(
        "summarize quantum benchmark results for pipeline {}",
        "z".repeat(260)
    );
    t_long.reply_text = Some(format!(
        "Quantum benchmark pipeline completed in 4ms with details {}",
        "y".repeat(260)
    ));
    ledger.insert_turn(&t_long).unwrap();

    // Only the substantive non-T0 non-redacted turn matches "quantum".
    let q_hits = ledger.search_past_turns("quantum", 10).unwrap();
    assert_eq!(q_hits.len(), 1);
    assert_eq!(q_hits[0].id, t_long.id);
    assert_eq!(q_hits[0].route, "brain");
    assert!(q_hits[0].transcript.chars().count() <= MAX_EPISODIC_EXCERPT_CHARS);
    assert!(q_hits[0].reply.chars().count() <= MAX_EPISODIC_EXCERPT_CHARS);
    assert!(q_hits[0].transcript.ends_with('…'));
    assert!(q_hits[0].reply.ends_with('…'));

    // FTS5 operator injection safety on `search_past_turns`.
    let safe_inj = ledger
        .search_past_turns("quantum OR NOT (bad:query) ^* \"\"", 5)
        .unwrap();
    assert_eq!(safe_inj.len(), 1);
    assert_eq!(safe_inj[0].id, t_long.id);

    // `purge_older_than_at(7, now)` removes `t_old` from `turns_fts` while keeping `t_long`.
    assert_eq!(ledger.search_past_turns("checkpoint", 5).unwrap().len(), 1);
    assert_eq!(ledger.purge_older_than_at(7, now).unwrap(), 1);
    assert!(ledger
        .search_past_turns("checkpoint", 5)
        .unwrap()
        .is_empty());
    assert_eq!(ledger.search_past_turns("quantum", 5).unwrap().len(), 1);

    // `purge_at(None, now)` clears ALL turns & `turns_fts`, preserving `memories` & `memories_fts`.
    assert!(ledger.purge_at(None, now).unwrap() >= 1);
    assert!(ledger.search_past_turns("quantum", 5).unwrap().is_empty());
    {
        let conn = ledger.writer.lock().unwrap();
        let turns_fts_cnt: i64 = conn
            .query_row("SELECT COUNT(*) FROM turns_fts", [], |r| r.get(0))
            .unwrap();
        assert_eq!(turns_fts_cnt, 0);
    }
    assert_eq!(
        ledger
            .search_memories_ranked("turn purges", 5)
            .unwrap()
            .len(),
        1
    );

    // Startup backfill migration for pre-existing turns skips `t0_fixed` and `[REDACTED]`.
    let dir = std::env::temp_dir().join(format!("orca-turns-fts-mig-{}", Uuid::new_v4()));
    fs::create_dir_all(&dir).unwrap();
    let db_path = dir.join("ledger.db");
    {
        let conn = Connection::open(&db_path).unwrap();
        conn.execute_batch(
                r#"
                CREATE TABLE turns (
                  id TEXT PRIMARY KEY,
                  ts_utc TEXT NOT NULL,
                  session_id TEXT NOT NULL,
                  trigger_mode TEXT NOT NULL,
                  wake_score REAL,
                  transcript_raw TEXT NOT NULL,
                  audio_duration_ms INTEGER,
                  active_window_class TEXT,
                  active_window_title TEXT,
                  active_workspace INTEGER,
                  open_apps_json TEXT,
                  route TEXT NOT NULL,
                  matched_rule TEXT,
                  model_id TEXT,
                  thinking_level TEXT,
                  prompt_tokens INTEGER,
                  completion_tokens INTEGER,
                  tool_calls_json TEXT NOT NULL,
                  reply_text TEXT,
                  error_text TEXT,
                  latency_asr_ms INTEGER,
                  latency_route_ms INTEGER,
                  latency_exec_ms INTEGER,
                  latency_ttfa_ms INTEGER,
                  latency_total_ms INTEGER,
                  barge_in_interrupted INTEGER DEFAULT 0,
                  user_feedback TEXT,
                  correction_note TEXT
                );
                INSERT INTO turns (id, ts_utc, session_id, trigger_mode, transcript_raw, route, tool_calls_json, reply_text)
                VALUES
                  ('leg-t0', '2026-11-28T09:00:00Z', 's1', 'cli_text', 'nebula toggle', 't0_fixed', '[]', 'Toggled.'),
                  ('leg-err', '2026-11-28T09:00:30Z', 's1', 'cli_text', 'nebula failed sensitive request', 'error', '[]', 'Request failed.'),
                  ('leg-dec', '2026-11-28T09:00:45Z', 's1', 'cli_text', 'nebula turn it up', 't0_5_decision:volume_up', '[]', 'Volume up.'),
                  ('leg-red', '2026-11-28T09:01:00Z', 's1', 'cli_text', 'nebula secret', 'gemini_flash', '[]', '[redacted in privacy mode]'),
                  ('leg-ok', '2026-11-28T09:02:00Z', 's1', 'cli_text', 'explain nebula rendering architecture', 'gemini_flash', '[]', 'Nebula renders vector paths on GPU.');
                "#,
            )
            .unwrap();
    }
    let migrated = Ledger::open(&db_path).unwrap();
    let hits = migrated.search_past_turns("nebula", 5).unwrap();
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].id, "leg-ok");

    // Simulate stale pre-fix `error` / `t0_5_decision:*` rows in a legacy `user_version = 0` DB;
    // reopening migrates and prunes them.
    {
        let conn = migrated.writer.lock().unwrap();
        conn.execute(
                "INSERT INTO turns_fts (id, transcript_raw, reply_text) VALUES ('leg-err', 'nebula failed sensitive request', 'Request failed.')",
                [],
            )
            .unwrap();
        conn.pragma_update(None, "user_version", 0).unwrap();
    }
    drop(migrated);

    // Idempotent reopen produces zero duplicate FTS rows and prunes stale non-gemini_flash rows.
    let reopened = Ledger::open(&db_path).unwrap();
    {
        let conn = reopened.writer.lock().unwrap();
        let count: i64 = conn
            .query_row("SELECT COUNT(*) FROM turns_fts", [], |r| r.get(0))
            .unwrap();
        assert_eq!(count, 1);
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn entity_graph_temporal_superseding_query_cap_cascade_and_work_scan() {
    let ledger = Ledger::open_in_memory().unwrap();

    // `$HOME` display-path normalization strips raw home prefix cleanly to `~/...`.
    let fake_home = Path::new("/tmp/fake-home-dir");
    assert_eq!(
        format_graph_display_path_with_home(
            Path::new("/tmp/fake-home-dir/Work/alpha-rust"),
            Some(fake_home)
        ),
        "~/Work/alpha-rust"
    );
    assert_eq!(
        format_graph_display_path_with_home(fake_home, Some(fake_home)),
        "~"
    );
    assert_eq!(
        format_graph_display_path_with_home(Path::new("/opt/other/app"), Some(fake_home)),
        "/opt/other/app"
    );

    // Sanitization & canonical_key dedup on `upsert_entity`.
    let user = ledger
        .upsert_entity("User", "Default\u{202E} Profile\n", "user:primary", "{}")
        .unwrap();
    assert_eq!(user.kind, "user");
    assert_eq!(user.name, "Default Profile");
    assert!(!user.name.contains('\u{202E}'));

    let user_updated = ledger
        .upsert_entity(
            "user",
            "Primary Operator",
            "user:primary",
            r#"{"role":"dev"}"#,
        )
        .unwrap();
    assert_eq!(user_updated.id, user.id);
    assert_eq!(user_updated.name, "Primary Operator");

    let vim = ledger
        .upsert_entity("tool", "Vim", "tool:vim", "{}")
        .unwrap();
    let neovim = ledger
        .upsert_entity("tool", "Neovim", "tool:neovim", "{}")
        .unwrap();
    let ghostty = ledger
        .upsert_entity("tool", "Ghostty", "tool:ghostty", "{}")
        .unwrap();

    // Temporal superseding: `prefers_editor` switches from Vim -> Neovim without erasing history.
    let e_vim = ledger
        .upsert_edge(&user.id, "prefers_editor", &vim.id, 1.0, "memory", true)
        .unwrap();
    assert!(e_vim.valid_to.is_none());

    let e_nvim = ledger
        .upsert_edge(&user.id, "prefers_editor", &neovim.id, 2.0, "memory", true)
        .unwrap();
    assert!(e_nvim.valid_to.is_none());

    // Old edge must still exist in `edges` with `valid_to IS NOT NULL`.
    {
        let conn = ledger.writer.lock().unwrap();
        let old_valid_to: Option<String> = conn
            .query_row(
                "SELECT valid_to FROM edges WHERE id = ?1",
                params![e_vim.id],
                |r| r.get(0),
            )
            .unwrap();
        assert!(
            old_valid_to.is_some(),
            "superseded edge must have valid_to populated"
        );
        let total_edges: i64 = conn
            .query_row("SELECT COUNT(*) FROM edges", [], |r| r.get(0))
            .unwrap();
        assert_eq!(total_edges, 2);
    }

    // Non-superseding edge coexists cleanly.
    ledger
        .upsert_edge(&user.id, "uses_terminal", &ghostty.id, 1.5, "memory", false)
        .unwrap();

    // `query_graph_facts` returns ONLY active edges (Vim excluded, Neovim & Ghostty present).
    let top_all = ledger.query_graph_facts(None, 10).unwrap();
    assert_eq!(top_all.len(), 2);
    assert_eq!(top_all[0].object, "Neovim"); // highest weight 2.0
    assert_eq!(top_all[1].object, "Ghostty"); // weight 1.5
    assert!(top_all.iter().all(|f| f.object != "Vim"));

    // Query-conditioned graph lookup matches on relation/object tokens.
    let term_facts = ledger.query_graph_facts(Some("terminal"), 5).unwrap();
    assert_eq!(term_facts.len(), 1);
    assert_eq!(term_facts[0].object, "Ghostty");

    // ON DELETE CASCADE removes edges when an entity is deleted.
    {
        let conn = ledger.writer.lock().unwrap();
        conn.execute("DELETE FROM entities WHERE id = ?1", params![ghostty.id])
            .unwrap();
    }
    let after_cascade = ledger.query_graph_facts(None, 10).unwrap();
    assert_eq!(after_cascade.len(), 1);
    assert_eq!(after_cascade[0].object, "Neovim");

    // `sync_work_project_entities` on a temporary work directory.
    let work_root = std::env::temp_dir().join(format!("orca-work-scan-{}", Uuid::new_v4()));
    fs::create_dir_all(&work_root).unwrap();

    let alpha = work_root.join("alpha-rust");
    fs::create_dir_all(alpha.join("nested-sub")).unwrap();
    fs::write(alpha.join("Cargo.toml"), "[package]\nname = \"alpha\"\n").unwrap();
    fs::write(alpha.join("nested-sub").join("package.json"), "{}").unwrap();

    let beta = work_root.join("beta-hybrid");
    fs::create_dir_all(&beta).unwrap();
    fs::write(beta.join("Cargo.toml"), "[package]\n").unwrap();
    fs::write(beta.join("package.json"), "{}").unwrap();

    let gamma = work_root.join("gamma-py");
    fs::create_dir_all(&gamma).unwrap();
    fs::write(gamma.join("pyproject.toml"), "[project]\n").unwrap();

    let delta = work_root.join("delta-go");
    fs::create_dir_all(&delta).unwrap();
    fs::write(delta.join("go.mod"), "module example.com/delta\n").unwrap();

    let epsilon = work_root.join("epsilon-cpp");
    fs::create_dir_all(&epsilon).unwrap();
    fs::write(
        epsilon.join("CMakeLists.txt"),
        "cmake_minimum_required(VERSION 3.20)\n",
    )
    .unwrap();

    // Hidden dir and regular file must be skipped.
    let hidden = work_root.join(".hidden-proj");
    fs::create_dir_all(&hidden).unwrap();
    fs::write(hidden.join("Cargo.toml"), "[package]\n").unwrap();
    fs::write(work_root.join("notes.txt"), "not a directory").unwrap();

    // Symlinked directory AND symlinked marker file must NOT be followed.
    let external_dir = std::env::temp_dir().join(format!("orca-ext-target-{}", Uuid::new_v4()));
    fs::create_dir_all(&external_dir).unwrap();
    fs::write(external_dir.join("Cargo.toml"), "[package]\n").unwrap();

    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(&external_dir, work_root.join("symlink-proj")).unwrap();
        let zeta = work_root.join("zeta-link-marker");
        fs::create_dir_all(&zeta).unwrap();
        std::os::unix::fs::symlink(external_dir.join("Cargo.toml"), zeta.join("Cargo.toml"))
            .unwrap();
    }

    let work_ledger = Ledger::open_in_memory().unwrap();
    let synced = work_ledger.sync_work_project_entities(&work_root).unwrap();
    #[cfg(unix)]
    assert_eq!(
        synced, 6,
        "5 stack projects + zeta (symlink-proj, .hidden-proj, notes.txt skipped)"
    );
    #[cfg(not(unix))]
    assert_eq!(synced, 5);

    let all_facts = work_ledger.query_graph_facts(None, 50).unwrap();
    assert!(all_facts
        .iter()
        .any(|f| f.subject == "alpha-rust" && f.relation == "located_at"));
    assert!(all_facts
        .iter()
        .any(|f| f.subject == "alpha-rust" && f.relation == "uses_stack" && f.object == "rust"));
    // Depth-2 nested package.json must NOT attach node stack to alpha-rust.
    assert!(!all_facts
        .iter()
        .any(|f| f.subject == "alpha-rust" && f.relation == "uses_stack" && f.object == "node"));
    // Hybrid project gets BOTH rust and node stacks.
    assert!(all_facts
        .iter()
        .any(|f| f.subject == "beta-hybrid" && f.relation == "uses_stack" && f.object == "rust"));
    assert!(all_facts
        .iter()
        .any(|f| f.subject == "beta-hybrid" && f.relation == "uses_stack" && f.object == "node"));
    assert!(all_facts
        .iter()
        .any(|f| f.subject == "gamma-py" && f.relation == "uses_stack" && f.object == "python"));
    assert!(all_facts
        .iter()
        .any(|f| f.subject == "delta-go" && f.relation == "uses_stack" && f.object == "go"));
    assert!(all_facts
        .iter()
        .any(|f| f.subject == "epsilon-cpp" && f.relation == "uses_stack" && f.object == "cpp"));
    // Hidden & symlink dirs skipped; symlink marker skipped.
    assert!(all_facts.iter().all(|f| f.subject != ".hidden-proj"));
    assert!(all_facts.iter().all(|f| f.subject != "symlink-proj"));
    assert!(!all_facts
        .iter()
        .any(|f| f.subject == "zeta-link-marker" && f.relation == "uses_stack"));

    // Generic metadata/root-prefix queries must NOT spam `located_at` / `uses_stack` facts.
    for noisy in [
        "work",
        "home",
        "project",
        "dir",
        "directory",
        "orca-work-scan",
        "located",
        "uses",
    ] {
        let noisy_hits = work_ledger.query_graph_facts(Some(noisy), 10).unwrap();
        assert!(
            noisy_hits.is_empty(),
            "generic query '{noisy}' must not spam graph facts, got {noisy_hits:?}"
        );
    }
    // Meaningful project & stack names still match accurately.
    let alpha_only_hits = work_ledger.query_graph_facts(Some("alpha"), 10).unwrap();
    assert_eq!(alpha_only_hits.len(), 2);
    assert!(alpha_only_hits.iter().all(|f| f.subject == "alpha-rust"));
    let alpha_rust_hits = work_ledger
        .query_graph_facts(Some("alpha-rust"), 10)
        .unwrap();
    assert!(alpha_rust_hits.len() >= 2);
    assert_eq!(alpha_rust_hits[0].subject, "alpha-rust");
    assert_eq!(alpha_rust_hits[1].subject, "alpha-rust");
    let go_hits = work_ledger.query_graph_facts(Some("go"), 10).unwrap();
    assert_eq!(go_hits.len(), 2); // `delta-go` located_at + uses_stack go
    assert!(go_hits.iter().all(|f| f.subject == "delta-go"));

    // Re-running sync is idempotent (same active edge count).
    let resynced = work_ledger.sync_work_project_entities(&work_root).unwrap();
    assert_eq!(resynced, synced);
    let after_resync = work_ledger.query_graph_facts(None, 50).unwrap();
    assert_eq!(after_resync.len(), all_facts.len());

    // Missing work_dir returns Ok(0) gracefully.
    assert_eq!(
        work_ledger
            .sync_work_project_entities(&work_root.join("does-not-exist"))
            .unwrap(),
        0
    );

    // Enforce MAX_STORED_ENTITIES (1000) cap cleanly & guarantee ZERO orphaned projects on work scan.
    let cap_ledger = Ledger::open_in_memory().unwrap();
    for i in 0..(MAX_STORED_ENTITIES - 1) {
        cap_ledger
            .upsert_entity("item", &format!("Item {i}"), &format!("item:{i}"), "{}")
            .unwrap();
    }
    // Only 1 entity slot remains: syncing `work_root` (each project needs >= 2 new entities)
    // MUST leave zero orphaned `project` entities!
    assert_eq!(
        cap_ledger.sync_work_project_entities(&work_root).unwrap(),
        0
    );
    {
        let conn = cap_ledger.writer.lock().unwrap();
        let total: i64 = conn
            .query_row("SELECT COUNT(*) FROM entities", [], |r| r.get(0))
            .unwrap();
        let orphan_projects: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM entities WHERE kind = 'project'",
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(total as usize, MAX_STORED_ENTITIES - 1);
        assert_eq!(orphan_projects, 0);
    }

    // Fill the final slot to 1000, verify dedup update succeeds and 1001st distinct entity fails.
    cap_ledger
        .upsert_entity(
            "item",
            &format!("Item {}", MAX_STORED_ENTITIES - 1),
            &format!("item:{}", MAX_STORED_ENTITIES - 1),
            "{}",
        )
        .unwrap();
    cap_ledger
        .upsert_entity("item", "Item 0 Updated", "item:0", "{}")
        .unwrap();
    assert!(matches!(
        cap_ledger.upsert_entity("item", "Overflow", "item:overflow", "{}"),
        Err(LedgerError::InvalidInput(_))
    ));

    // Bound `read_dir` collection to `<= MAX_WORK_SCAN_PROJECTS` (200) subdirectories.
    let many_work = std::env::temp_dir().join(format!("orca-many-work-{}", Uuid::new_v4()));
    fs::create_dir_all(&many_work).unwrap();
    for i in 0..(MAX_WORK_SCAN_PROJECTS + 5) {
        fs::create_dir(many_work.join(format!("proj-{i:03}"))).unwrap();
    }
    let many_ledger = Ledger::open_in_memory().unwrap();
    let bounded_synced = many_ledger.sync_work_project_entities(&many_work).unwrap();
    assert_eq!(bounded_synced, MAX_WORK_SCAN_PROJECTS);

    let _ = fs::remove_dir_all(&many_work);
    let _ = fs::remove_dir_all(&work_root);
    let _ = fs::remove_dir_all(&external_dir);
}

#[test]
fn memory_embeddings_sync_incremental_and_prunes_on_forget_and_purge() {
    use crate::embed::HashMockEmbedder;

    let now = DateTime::parse_from_rfc3339("2026-11-30T12:00:00Z")
        .unwrap()
        .with_timezone(&Utc);
    let ledger = Ledger::open_in_memory().unwrap();

    // Validate `upsert_memory_embedding` input guards.
    assert!(matches!(
        ledger.upsert_memory_embedding("invalid", "id-1", "v1", &[1.0, 0.0], "abc"),
        Err(LedgerError::InvalidInput(_))
    ));
    assert!(matches!(
        ledger.upsert_memory_embedding("memory", "id-1", "v1", &[], "abc"),
        Err(LedgerError::InvalidInput(_))
    ));
    assert!(matches!(
        ledger.upsert_memory_embedding("memory", "id-1", "v1", &[f32::NAN, 1.0], "abc"),
        Err(LedgerError::InvalidInput(_))
    ));

    // Seed 2 memories (1 pinned, 1 unpinned).
    let mem_pinned = ledger
        .save_memory_at(
            "2026-11-28T09:00:00Z",
            "prefs",
            "Pinned Neovim dark theme preference",
            true,
        )
        .unwrap();
    let mem_recent = ledger
        .save_memory_at(
            "2026-11-29T09:00:00Z",
            "workflow",
            "Run cargo clippy with deny warnings before commits",
            false,
        )
        .unwrap();

    // Seed 2 substantive non-private `gemini_flash` turns (one 20 days old, one 1 day old).
    let mut turn_old = sample_turn(
        "vec-turn-old-1",
        "2026-11-10T10:00:00Z",
        RouteKind::Brain,
        520,
        Some(180),
    );
    turn_old.transcript_raw = "How do SQLite WAL checkpoints behave under load".to_string();
    turn_old.reply_text =
        Some("SQLite WAL auto-checkpoints every 1000 frames by default.".to_string());
    ledger.insert_turn(&turn_old).unwrap();

    let mut turn_recent = sample_turn(
        "vec-turn-recent-1",
        "2026-11-29T11:00:00Z",
        RouteKind::Brain,
        410,
        Some(160),
    );
    turn_recent.transcript_raw = "Summarize our local Rust embedding architecture".to_string();
    turn_recent.reply_text =
        Some("Vectors are stored as f16 blobs in SQLite and fused with RRF.".to_string());
    ledger.insert_turn(&turn_recent).unwrap();

    // Seed non-eligible turns: T0, T0.5 decision, Cancelled, Error route,
    // privacy-redacted GeminiFlash, and GeminiFlash with non-null `error_text`.
    let mut t_t0 = sample_turn(
        "vec-skip-t0",
        "2026-11-29T12:00:00Z",
        RouteKind::T0Fixed,
        60,
        None,
    );
    t_t0.transcript_raw = "switch to workspace 3".to_string();
    t_t0.reply_text = Some("Switched to workspace 3.".to_string());
    ledger.insert_turn(&t_t0).unwrap();

    let mut t_dec = sample_turn(
        "vec-skip-dec",
        "2026-11-29T12:01:00Z",
        RouteKind::T05Decision("volume_down".to_string()),
        140,
        None,
    );
    t_dec.transcript_raw = "turn volume down a bit".to_string();
    t_dec.reply_text = Some("Volume lowered.".to_string());
    ledger.insert_turn(&t_dec).unwrap();

    let mut t_cancel = sample_turn(
        "vec-skip-cancel",
        "2026-11-29T12:02:00Z",
        RouteKind::Cancelled,
        40,
        None,
    );
    t_cancel.transcript_raw = "never mind cancel that".to_string();
    t_cancel.reply_text = None;
    ledger.insert_turn(&t_cancel).unwrap();

    let mut t_err_route = sample_turn(
        "vec-skip-err-route",
        "2026-11-29T12:03:00Z",
        RouteKind::Error,
        90,
        None,
    );
    t_err_route.transcript_raw = "explain network failure".to_string();
    t_err_route.error_text = Some("timeout".to_string());
    ledger.insert_turn(&t_err_route).unwrap();

    let mut t_private = sample_turn(
        "vec-skip-private",
        "2026-11-29T12:04:00Z",
        RouteKind::Brain,
        300,
        Some(90),
    );
    t_private.transcript_raw = "read my private secret note".to_string();
    t_private.reply_text = Some("[redacted in privacy mode]".to_string());
    ledger.insert_turn(&t_private).unwrap();

    let mut t_flash_with_err = sample_turn(
        "vec-skip-flash-errtext",
        "2026-11-29T12:05:00Z",
        RouteKind::Brain,
        310,
        Some(95),
    );
    t_flash_with_err.transcript_raw = "run partial cloud query".to_string();
    t_flash_with_err.reply_text = Some("Partial answer".to_string());
    t_flash_with_err.error_text = Some("upstream 503".to_string());
    ledger.insert_turn(&t_flash_with_err).unwrap();

    let embedder: Arc<dyn EmbeddingBackend> = Arc::new(HashMockEmbedder::new(64));

    // 1. First sync embeds ONLY the 2 memories + 2 eligible substantive turns.
    let r1 = ledger.sync_embeddings(&embedder, 100, 0).unwrap();
    assert_eq!(r1.memories_embedded, 2);
    assert_eq!(r1.turns_embedded, 2);
    assert_eq!(r1.skipped_unchanged, 0);
    assert_eq!(r1.pruned, 0);
    assert_eq!(r1.total_vectors, 4);
    assert_eq!(ledger.embedded_memory_count().unwrap(), 4);

    // Verify NO non-eligible / private / error turns were embedded.
    {
        let conn = ledger.writer.lock().unwrap();
        let mut stmt = conn
            .prepare("SELECT kind, item_id FROM memory_embeddings")
            .unwrap();
        let embedded: HashSet<(String, String)> = stmt
            .query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)))
            .unwrap()
            .collect::<Result<_, _>>()
            .unwrap();
        assert!(embedded.contains(&("memory".to_string(), mem_pinned.id.clone())));
        assert!(embedded.contains(&("memory".to_string(), mem_recent.id.clone())));
        assert!(embedded.contains(&("turn".to_string(), turn_old.id.clone())));
        assert!(embedded.contains(&("turn".to_string(), turn_recent.id.clone())));
        for forbidden_id in [
            "vec-skip-t0",
            "vec-skip-dec",
            "vec-skip-cancel",
            "vec-skip-err-route",
            "vec-skip-private",
            "vec-skip-flash-errtext",
        ] {
            assert!(
                !embedded.contains(&("turn".to_string(), forbidden_id.to_string())),
                "non-eligible turn '{forbidden_id}' must never be embedded"
            );
        }
    }

    // 2. Second sync skips all 4 unchanged rows with zero re-embedding.
    let r2 = ledger.sync_embeddings(&embedder, 100, 0).unwrap();
    assert_eq!(r2.memories_embedded, 0);
    assert_eq!(r2.turns_embedded, 0);
    assert_eq!(r2.skipped_unchanged, 4);
    assert_eq!(r2.pruned, 0);
    assert_eq!(r2.total_vectors, 4);

    // 3. `batch_limit` caps newly embedded items per pass cleanly.
    let mem_extra1 = ledger
        .save_memory_at(
            "2026-11-30T08:00:00Z",
            "tools",
            "Use ripgrep for fast codebase search",
            false,
        )
        .unwrap();
    let mem_extra2 = ledger
        .save_memory_at(
            "2026-11-30T08:05:00Z",
            "tools",
            "Prefer ghostty terminal with Wayland",
            false,
        )
        .unwrap();
    let r_batch1 = ledger.sync_embeddings(&embedder, 100, 1).unwrap();
    assert_eq!(r_batch1.memories_embedded, 1);
    assert_eq!(r_batch1.turns_embedded, 0);
    assert_eq!(r_batch1.skipped_unchanged, 4);
    assert_eq!(r_batch1.total_vectors, 5);

    let r_batch2 = ledger.sync_embeddings(&embedder, 100, 1).unwrap();
    assert_eq!(r_batch2.memories_embedded, 1);
    assert_eq!(r_batch2.turns_embedded, 0);
    assert_eq!(r_batch2.skipped_unchanged, 5);
    assert_eq!(r_batch2.total_vectors, 6);

    // 4. `max_embedded_items` cap prioritizes pinned memories -> recent memories -> recent turns.
    let r_cap = ledger.sync_embeddings(&embedder, 2, 0).unwrap();
    assert_eq!(r_cap.pruned, 4);
    assert_eq!(r_cap.total_vectors, 2);
    {
        let conn = ledger.writer.lock().unwrap();
        let mut stmt = conn
            .prepare("SELECT kind, item_id FROM memory_embeddings")
            .unwrap();
        let kept: HashSet<(String, String)> = stmt
            .query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)))
            .unwrap()
            .collect::<Result<_, _>>()
            .unwrap();
        assert!(kept.contains(&("memory".to_string(), mem_pinned.id.clone())));
        assert!(kept.contains(&("memory".to_string(), mem_extra2.id.clone())));
    }

    // 5. Model version upgrade prunes stale vectors and re-embeds all eligible rows.
    let embedder_v2: Arc<dyn EmbeddingBackend> =
        Arc::new(HashMockEmbedder::with_version(64, "hash-mock-v2"));
    let r_v2 = ledger.sync_embeddings(&embedder_v2, 100, 0).unwrap();
    assert_eq!(r_v2.pruned, 2);
    assert_eq!(r_v2.memories_embedded, 4);
    assert_eq!(r_v2.turns_embedded, 2);
    assert_eq!(r_v2.total_vectors, 6);

    // 6. `forget_memory` cascades immediately in the same transaction (zero orphan vectors).
    assert!(ledger.forget_memory(&mem_extra1.id).unwrap().is_some());
    assert_eq!(ledger.embedded_memory_count().unwrap(), 5);
    assert!(ledger.forget_memory(&mem_extra2.id).unwrap().is_some());
    assert_eq!(ledger.embedded_memory_count().unwrap(), 4);

    // 7. `purge_older_than_at(7, now)` immediately prunes `turn_old`'s vector while preserving recent turn & memories.
    assert_eq!(ledger.purge_older_than_at(7, now).unwrap(), 1);
    assert_eq!(ledger.embedded_memory_count().unwrap(), 3);
    {
        let conn = ledger.writer.lock().unwrap();
        let old_exists: i64 = conn
                .query_row(
                    "SELECT EXISTS(SELECT 1 FROM memory_embeddings WHERE kind = 'turn' AND item_id = ?1)",
                    params![turn_old.id],
                    |r| r.get(0),
                )
                .unwrap();
        assert_eq!(old_exists, 0);
    }

    // 8. `purge_at(None, now)` (`purge_all` turns) clears ALL turn vectors while preserving memory vectors.
    assert!(ledger.purge_at(None, now).unwrap() >= 1);
    assert_eq!(ledger.embedded_memory_count().unwrap(), 2);
    {
        let conn = ledger.writer.lock().unwrap();
        let turn_vecs: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM memory_embeddings WHERE kind = 'turn'",
                [],
                |r| r.get(0),
            )
            .unwrap();
        let mem_vecs: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM memory_embeddings WHERE kind = 'memory'",
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(turn_vecs, 0);
        assert_eq!(mem_vecs, 2);
    }

    // 9. Orphan cleanup works cleanly even when embedder is unavailable.
    ledger
        .upsert_memory_embedding(
            "memory",
            "ghost-deleted-id",
            "hash-mock-v2",
            &[1.0, 0.0],
            "h",
        )
        .unwrap();
    assert_eq!(ledger.embedded_memory_count().unwrap(), 3);
    let unavail: Arc<dyn EmbeddingBackend> = Arc::new(HashMockEmbedder::unavailable(64));
    let r_unavail = ledger.sync_embeddings(&unavail, 100, 0).unwrap();
    assert_eq!(r_unavail.pruned, 1);
    assert_eq!(r_unavail.memories_embedded, 0);
    assert_eq!(r_unavail.turns_embedded, 0);
    assert_eq!(r_unavail.total_vectors, 2);
    assert_eq!(ledger.embedded_memory_count().unwrap(), 2);
}

#[test]
fn hybrid_memory_and_turn_recall_surfaces_semantic_matches_and_falls_back_to_fts() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    // Simulates realistic BGE-small-en-v1.5 cosine geometry:
    // - Unrelated pairs share a ~0.42 background cosine (and wifi-vs-garage scores ~0.51).
    // - Relevant query/document pairs score ~0.76 (>= 0.70).
    struct TopicTestEmbedder {
        available: bool,
        fail_queries: bool,
        query_calls: AtomicUsize,
    }

    impl TopicTestEmbedder {
        fn unit_doc(slot: usize) -> Vec<f32> {
            let mut v = vec![0.0f32; 8];
            v[0] = 0.65;
            v[slot] = (1.0f32 - 0.65 * 0.65).sqrt();
            v
        }

        fn unit_query(slot: usize) -> Vec<f32> {
            let mut v = vec![0.0f32; 8];
            v[0] = 0.65;
            v[slot] = 0.45;
            v[7] = (1.0f32 - 0.65 * 0.65 - 0.45 * 0.45).sqrt();
            v
        }

        fn vector_for_doc(text: &str) -> Vec<f32> {
            let lower = text.to_ascii_lowercase();
            if lower.contains("neovim") && lower.contains("catppuccin") {
                Self::unit_doc(1)
            } else if lower.contains("cargo clippy") && lower.contains("unused import") {
                Self::unit_doc(2)
            } else if lower.contains("espresso") || lower.contains("cortado") {
                Self::unit_doc(3)
            } else if lower.contains("waybar") || lower.contains("status bar") {
                Self::unit_doc(4)
            } else if lower.contains("garage door code") {
                Self::unit_doc(5)
            } else {
                Self::unit_doc(6)
            }
        }

        fn vector_for_query(query: &str) -> Vec<f32> {
            let lower = query.to_ascii_lowercase();
            if lower.contains("editor preference") || lower.contains("catppuccin") {
                Self::unit_query(1)
            } else if lower.contains("build failure") || lower.contains("clippy") {
                Self::unit_query(2)
            } else if lower.contains("espresso") || lower.contains("cortado") {
                Self::unit_query(3)
            } else if lower.contains("waybar") || lower.contains("status bar") {
                Self::unit_query(4)
            } else if lower.contains("wifi password") {
                // Scores ~0.51 against `garage door code` (slot 5) and ~0.42 against everything else,
                // reproducing the real BGE unrelated-pair score (`0.508`).
                let mut v = vec![0.0f32; 8];
                v[0] = 0.65;
                v[5] = 0.115;
                v[6] = (1.0f32 - 0.65 * 0.65 - 0.115 * 0.115).sqrt();
                v
            } else {
                // Completely unrelated topic: ~0.42 cosine against every stored doc.
                Self::unit_doc(6)
            }
        }
    }

    impl EmbeddingBackend for TopicTestEmbedder {
        fn model_version(&self) -> &str {
            "topic-test-v1"
        }

        fn dims(&self) -> usize {
            8
        }

        fn is_available(&self) -> bool {
            self.available
        }

        fn is_loaded(&self) -> bool {
            self.available
        }

        fn embed_document(&self, text: &str) -> Result<Vec<f32>, EmbedError> {
            if !self.available {
                return Err(EmbedError::MissingModel("unavailable".into()));
            }
            Ok(Self::vector_for_doc(text))
        }

        fn embed_query(&self, query: &str) -> Result<Vec<f32>, EmbedError> {
            self.query_calls.fetch_add(1, Ordering::SeqCst);
            if !self.available {
                return Err(EmbedError::MissingModel("unavailable".into()));
            }
            if self.fail_queries {
                return Err(EmbedError::Inference("simulated inference failure".into()));
            }
            Ok(Self::vector_for_query(query))
        }

        fn unload_if_idle(&self) -> bool {
            false
        }
    }

    assert!(
        (HYBRID_SEMANTIC_MIN_SCORE - 0.62).abs() < 1e-6,
        "HYBRID_SEMANTIC_MIN_SCORE must be 0.62"
    );

    let ledger = Ledger::open_in_memory().unwrap();

    // Seed memories: zero lexical overlap between "editor preference" and "I prefer Neovim with catppuccin".
    let mem_neovim = ledger
        .save_memory_at(
            "2026-11-29T09:00:00Z",
            "tools",
            "I prefer Neovim with catppuccin",
            false,
        )
        .unwrap();
    let mem_coffee = ledger
        .save_memory_at(
            "2026-11-29T10:00:00Z",
            "drinks",
            "Morning oat cortado recipe",
            false,
        )
        .unwrap();
    let mem_waybar = ledger
        .save_memory_at(
            "2026-11-29T10:30:00Z",
            "desktop",
            "Custom waybar status bar layout",
            false,
        )
        .unwrap();
    let garage = ledger
        .save_memory_at("2026-11-29T10:45:00Z", "home", "Legacy fixture", false)
        .unwrap();
    set_legacy_memory_text(&ledger, &garage.id, "Garage door code is 4815");

    // Seed turns: zero lexical overlap between "build failure" and "Cargo clippy failed on unused import".
    let mut turn_clippy = sample_turn(
        "hyb-turn-clippy",
        "2026-11-29T11:00:00Z",
        RouteKind::Brain,
        450,
        Some(150),
    );
    turn_clippy.transcript_raw = "Why did the rust check reject my branch".to_string();
    turn_clippy.reply_text = Some("Cargo clippy failed on unused import".to_string());
    ledger.insert_turn(&turn_clippy).unwrap();

    let mut turn_espresso = sample_turn(
        "hyb-turn-espresso",
        "2026-11-29T11:10:00Z",
        RouteKind::Brain,
        390,
        Some(120),
    );
    turn_espresso.transcript_raw = "How hot should espresso water be".to_string();
    turn_espresso.reply_text = Some("Target 93 degrees Celsius for espresso.".to_string());
    ledger.insert_turn(&turn_espresso).unwrap();

    let topic_impl = Arc::new(TopicTestEmbedder {
        available: true,
        fail_queries: false,
        query_calls: AtomicUsize::new(0),
    });
    let embedder: Arc<dyn EmbeddingBackend> = topic_impl.clone();

    // Verify mock cosine geometry is realistic (>= 0.70 relevant, <= 0.45 unrelated, ~0.51 wifi-vs-garage).
    let q_ed = embedder.embed_query("editor preference").unwrap();
    let d_neo = embedder
        .embed_document("tools: I prefer Neovim with catppuccin")
        .unwrap();
    let d_cof = embedder
        .embed_document("drinks: Morning oat cortado recipe")
        .unwrap();
    let rel_cos = dot_f32_f16_le(&q_ed, &encode_f16_le(&d_neo)).unwrap();
    let unrel_cos = dot_f32_f16_le(&q_ed, &encode_f16_le(&d_cof)).unwrap();
    assert!(
        rel_cos >= 0.70,
        "relevant cosine should be >= 0.70, got {rel_cos}"
    );
    assert!(
        unrel_cos <= 0.45,
        "unrelated cosine should be <= 0.45, got {unrel_cos}"
    );
    let q_wifi = embedder.embed_query("what is my wifi password").unwrap();
    let d_gar = embedder
        .embed_document("home: Garage door code is 4815")
        .unwrap();
    let wifi_garage_cos = dot_f32_f16_le(&q_wifi, &encode_f16_le(&d_gar)).unwrap();
    assert!(
            (0.49..=0.54).contains(&wifi_garage_cos),
            "wifi-vs-garage cosine should simulate ~0.51 BGE false-positive floor, got {wifi_garage_cos}"
        );

    let sync = ledger.sync_embeddings(&embedder, 100, 0).unwrap();
    assert_eq!(sync.memories_embedded, 4);
    assert_eq!(sync.turns_embedded, 2);

    // Unrelated queries MUST return 0 hits (never padded by ~0.42–0.51 background cosines!).
    assert!(
        ledger
            .search_memories_hybrid("what is my wifi password", 5, Some(&embedder))
            .unwrap()
            .is_empty(),
        "unrelated wifi password query must NOT recall garage door code at ~0.51 cosine"
    );
    assert!(
        ledger
            .search_memories_hybrid("quantum astrophysics telescope", 5, Some(&embedder))
            .unwrap()
            .is_empty(),
        "completely unrelated query must return 0 memory hits"
    );
    assert!(
        ledger
            .search_past_turns_hybrid("what is my wifi password", 5, Some(&embedder))
            .unwrap()
            .is_empty(),
        "completely unrelated query must return 0 turn hits"
    );

    // Pure FTS5 returns ZERO hits for the zero-overlap semantic queries.
    assert!(ledger
        .search_memories_ranked("editor preference", 5)
        .unwrap()
        .is_empty());
    assert!(ledger
        .search_past_turns("build failure", 5)
        .unwrap()
        .is_empty());

    // Hybrid RRF recall surfaces ONLY the relevant semantic memory & turn hits (no padding)!
    let mem_hits = ledger
        .search_memories_hybrid("editor preference", 5, Some(&embedder))
        .unwrap();
    assert_eq!(mem_hits.len(), 1);
    assert_eq!(mem_hits[0].id, mem_neovim.id);
    assert!(mem_hits.iter().all(|m| m.id != mem_coffee.id));

    let turn_hits = ledger
        .search_past_turns_hybrid("build failure", 5, Some(&embedder))
        .unwrap();
    assert_eq!(turn_hits.len(), 1);
    assert_eq!(turn_hits[0].id, turn_clippy.id);
    assert!(turn_hits.iter().all(|t| t.id != turn_espresso.id));

    // Dual-signal (lexical + semantic) match works seamlessly without unrelated padding.
    let waybar_hits = ledger
        .search_memories_hybrid("waybar", 5, Some(&embedder))
        .unwrap();
    assert_eq!(waybar_hits.len(), 1);
    assert_eq!(waybar_hits[0].id, mem_waybar.id);

    // Blank query delegates straight to FTS5 / list with ZERO ONNX call!
    let calls_before_blank = topic_impl.query_calls.load(Ordering::SeqCst);
    let blank_mems = ledger
        .search_memories_hybrid("   ", 2, Some(&embedder))
        .unwrap();
    assert_eq!(blank_mems.len(), 2);
    let blank_turns = ledger
        .search_past_turns_hybrid("   ", 2, Some(&embedder))
        .unwrap();
    assert!(blank_turns.is_empty());
    assert_eq!(
        topic_impl.query_calls.load(Ordering::SeqCst),
        calls_before_blank,
        "blank queries must never invoke embed_query"
    );

    // `None` embedder delegates cleanly to pure FTS5.
    assert!(ledger
        .search_memories_hybrid("editor preference", 5, None)
        .unwrap()
        .is_empty());
    let fts_mem = ledger
        .search_memories_hybrid("catppuccin", 5, None)
        .unwrap();
    assert_eq!(fts_mem.len(), 1);
    assert_eq!(fts_mem[0].id, mem_neovim.id);

    assert!(ledger
        .search_past_turns_hybrid("build failure", 5, None)
        .unwrap()
        .is_empty());
    let fts_turn = ledger.search_past_turns_hybrid("clippy", 5, None).unwrap();
    assert_eq!(fts_turn.len(), 1);
    assert_eq!(fts_turn[0].id, turn_clippy.id);

    // Unavailable embedder returns pure FTS5 results with ZERO `embed_query` calls.
    let unavail_impl = Arc::new(TopicTestEmbedder {
        available: false,
        fail_queries: false,
        query_calls: AtomicUsize::new(0),
    });
    let unavail_emb: Arc<dyn EmbeddingBackend> = unavail_impl.clone();
    let unavail_mem = ledger
        .search_memories_hybrid("catppuccin", 5, Some(&unavail_emb))
        .unwrap();
    assert_eq!(unavail_mem.len(), 1);
    assert_eq!(unavail_mem[0].id, mem_neovim.id);
    let unavail_turn = ledger
        .search_past_turns_hybrid("clippy", 5, Some(&unavail_emb))
        .unwrap();
    assert_eq!(unavail_turn.len(), 1);
    assert_eq!(unavail_turn[0].id, turn_clippy.id);
    assert_eq!(
        unavail_impl.query_calls.load(Ordering::SeqCst),
        0,
        "unavailable embedder must never invoke embed_query"
    );

    // Runtime query inference error degrades gracefully to FTS5 without failing.
    let failing_emb: Arc<dyn EmbeddingBackend> = Arc::new(TopicTestEmbedder {
        available: true,
        fail_queries: true,
        query_calls: AtomicUsize::new(0),
    });
    let fallback_mem = ledger
        .search_memories_hybrid("catppuccin", 5, Some(&failing_emb))
        .unwrap();
    assert_eq!(fallback_mem.len(), 1);
    assert_eq!(fallback_mem[0].id, mem_neovim.id);
    let fallback_turn = ledger
        .search_past_turns_hybrid("clippy", 5, Some(&failing_emb))
        .unwrap();
    assert_eq!(fallback_turn.len(), 1);
    assert_eq!(fallback_turn[0].id, turn_clippy.id);
}

#[test]
fn hybrid_semantic_thresholds_and_margins_prevent_unrelated_padding() {
    // 1. Empty lexical hits: require >= 0.62 AND within 0.10 of top semantic score.
    let no_lex = filter_semantic_candidates(
        vec![
            ("top".to_string(), 0.78),
            ("close".to_string(), 0.70), // gap 0.08 <= 0.10 -> KEEP
            ("far".to_string(), 0.65),   // gap 0.13 > 0.10 -> DROP
            ("weak".to_string(), 0.61),  // below 0.62 and gap 0.17 > 0.10 -> DROP
        ],
        &[],
        None,
    );
    assert_eq!(no_lex, vec!["top".to_string(), "close".to_string()]);

    // Below 0.62 rejected even if it's the top score.
    assert!(filter_semantic_candidates(vec![("garage".to_string(), 0.60)], &[], None).is_empty());

    // 2. Lexical hits exist: dual-signal items keep >= 0.62; semantic-only items require
    //    BOTH >= 0.66 AND within 0.08 of top semantic score!
    let lex = vec!["lex_hit".to_string()];
    let with_lex = filter_semantic_candidates(
        vec![
            ("lex_hit".to_string(), 0.84),
            ("strong_syn".to_string(), 0.78), // >= 0.66 and gap 0.06 <= 0.08 -> KEEP
            ("pad_gap".to_string(), 0.72),    // >= 0.66 but gap 0.12 > 0.08 -> DROP
        ],
        &lex,
        None,
    );
    assert_eq!(
        with_lex,
        vec!["lex_hit".to_string(), "strong_syn".to_string()]
    );

    // Semantic-only item below 0.66 rejected even when within 0.08 of top!
    let with_lex_low = filter_semantic_candidates(
        vec![
            ("lex_hit".to_string(), 0.68),
            ("sub_66".to_string(), 0.64), // gap 0.04 <= 0.08, but 0.64 < 0.66 -> DROP
        ],
        &lex,
        None,
    );
    assert_eq!(with_lex_low, vec!["lex_hit".to_string()]);

    // 3. Median-lift gate (`>= 12`-vector corpus median provided):
    //    - Flat OOV cone (0.65 vs median 0.56, lift 0.09 < 0.11) -> REJECT
    assert!(
        filter_semantic_candidates(vec![("oov".to_string(), 0.65)], &[], Some(0.56)).is_empty()
    );
    //    - Real lift (0.63 vs median 0.48, lift 0.15 >= 0.11) -> KEEP
    assert_eq!(
        filter_semantic_candidates(vec![("real".to_string(), 0.63)], &[], Some(0.48)),
        vec!["real".to_string()]
    );
    //    - Homogeneous high-confidence (0.75 >= 0.72 even at median 0.70) -> KEEP
    assert_eq!(
        filter_semantic_candidates(vec![("high".to_string(), 0.75)], &[], Some(0.70)),
        vec!["high".to_string()]
    );
}

#[test]
fn hybrid_semantic_median_lift_rejects_flat_oov_cone_in_memories_and_turns() {
    use crate::embed::EmbedError;

    assert_eq!(HYBRID_SEMANTIC_MEDIAN_LIFT_MIN_CORPUS, 12);
    assert!((HYBRID_SEMANTIC_MEDIAN_LIFT_HIGH_CONFIDENCE - 0.72).abs() < 1e-6);
    assert!((HYBRID_SEMANTIC_MIN_MEDIAN_LIFT - 0.11).abs() < 1e-6);

    struct ScenarioEmbedder {
        ver: &'static str,
        target_cos: f32,
        bg_cos: f32,
    }
    impl EmbeddingBackend for ScenarioEmbedder {
        fn model_version(&self) -> &str {
            self.ver
        }
        fn dims(&self) -> usize {
            2
        }
        fn is_available(&self) -> bool {
            true
        }
        fn is_loaded(&self) -> bool {
            true
        }
        fn embed_document(&self, text: &str) -> Result<Vec<f32>, EmbedError> {
            let cos = if text.contains("alpha_target_marker") {
                self.target_cos
            } else {
                self.bg_cos
            };
            let sin = (1.0 - cos * cos).max(0.0).sqrt();
            Ok(vec![cos, sin])
        }
        fn embed_query(&self, _query: &str) -> Result<Vec<f32>, EmbedError> {
            Ok(vec![1.0, 0.0])
        }
        fn unload_if_idle(&self) -> bool {
            false
        }
    }

    let ledger = Ledger::open_in_memory().unwrap();

    // Seed 14 synthetic memories and 14 synthetic substantive turns (>= 12 per kind).
    ledger
        .save_memory(
            "note",
            "alpha_target_marker reminder for quarterly review",
            false,
        )
        .unwrap();
    for i in 1..=13 {
        ledger
            .save_memory("note", &format!("background entry number {i:02}"), false)
            .unwrap();
    }

    let mut target_turn = sample_turn(
        "lift-turn-target",
        "2026-11-30T10:00:00Z",
        RouteKind::Brain,
        320,
        Some(120),
    );
    target_turn.transcript_raw = "alpha_target_marker schedule summary".to_string();
    target_turn.reply_text = Some("Noted your schedule summary.".to_string());
    ledger.insert_turn(&target_turn).unwrap();
    for i in 1..=13 {
        let mut bg = sample_turn(
            &format!("lift-turn-bg-{i:02}"),
            &format!("2026-11-30T10:{i:02}:00Z"),
            RouteKind::Brain,
            300,
            Some(110),
        );
        bg.transcript_raw = format!("generic background turn topic {i:02}");
        bg.reply_text = Some(format!("Acknowledged background topic {i:02}."));
        ledger.insert_turn(&bg).unwrap();
    }

    // 1. Flat-cone OOV (score 0.65 vs median 0.56, lift 0.09 < 0.11):
    //    Pure semantic query MUST return 0 hits for BOTH memories and turns!
    let flat_emb: Arc<dyn EmbeddingBackend> = Arc::new(ScenarioEmbedder {
        ver: "ledger-flat-v1",
        target_cos: 0.65,
        bg_cos: 0.56,
    });
    let flat_sync = ledger.sync_embeddings(&flat_emb, 100, 0).unwrap();
    assert_eq!(flat_sync.memories_embedded, 14);
    assert_eq!(flat_sync.turns_embedded, 14);
    assert!(
        ledger
            .search_memories_hybrid("syntheticgibberishquery", 5, Some(&flat_emb))
            .unwrap()
            .is_empty(),
        "flat OOV cone must return 0 semantic memory hits"
    );
    assert!(
        ledger
            .search_past_turns_hybrid("syntheticgibberishquery", 5, Some(&flat_emb))
            .unwrap()
            .is_empty(),
        "flat OOV cone must return 0 semantic turn hits"
    );
    // Lexical FTS5 hits survive untouched even under a flat semantic cone!
    let lex_mem = ledger
        .search_memories_hybrid("alpha_target_marker", 5, Some(&flat_emb))
        .unwrap();
    assert_eq!(lex_mem.len(), 1);
    let lex_turn = ledger
        .search_past_turns_hybrid("alpha_target_marker", 5, Some(&flat_emb))
        .unwrap();
    assert_eq!(lex_turn.len(), 1);

    // 2. Real lift (score 0.63 vs median 0.48, lift 0.15 >= 0.11):
    //    Target MUST be recalled for BOTH memories and turns!
    let lift_emb: Arc<dyn EmbeddingBackend> = Arc::new(ScenarioEmbedder {
        ver: "ledger-lift-v1",
        target_cos: 0.63,
        bg_cos: 0.48,
    });
    let lift_sync = ledger.sync_embeddings(&lift_emb, 100, 0).unwrap();
    assert_eq!(lift_sync.memories_embedded, 14);
    assert_eq!(lift_sync.turns_embedded, 14);
    let lift_mem = ledger
        .search_memories_hybrid("unmatched alias query", 5, Some(&lift_emb))
        .unwrap();
    assert_eq!(lift_mem.len(), 1);
    assert!(lift_mem[0].content.contains("alpha_target_marker"));
    let lift_turn = ledger
        .search_past_turns_hybrid("unmatched alias query", 5, Some(&lift_emb))
        .unwrap();
    assert_eq!(lift_turn.len(), 1);
    assert_eq!(lift_turn[0].id, target_turn.id);

    // 3. Homogeneous high-confidence (score 0.75 >= 0.72 even at median 0.70):
    //    Bypasses median-lift gate for BOTH memories and turns!
    let high_emb: Arc<dyn EmbeddingBackend> = Arc::new(ScenarioEmbedder {
        ver: "ledger-high-v1",
        target_cos: 0.75,
        bg_cos: 0.70,
    });
    let high_sync = ledger.sync_embeddings(&high_emb, 100, 0).unwrap();
    assert_eq!(high_sync.memories_embedded, 14);
    assert_eq!(high_sync.turns_embedded, 14);
    let high_mem = ledger
        .search_memories_hybrid("homogeneous cluster query", 5, Some(&high_emb))
        .unwrap();
    assert!(high_mem
        .iter()
        .any(|m| m.content.contains("alpha_target_marker")));
    let high_turn = ledger
        .search_past_turns_hybrid("homogeneous cluster query", 5, Some(&high_emb))
        .unwrap();
    assert!(high_turn.iter().any(|t| t.id == target_turn.id));
}

#[test]
fn raw_disk_bytes_scrubbed_after_forget_memory_purge_older_and_purge_all() {
    let dir = std::env::temp_dir().join(format!("orca-ledger-scrub-{}", Uuid::new_v4()));
    fs::create_dir_all(&dir).unwrap();
    let db_path = dir.join("ledger.db");

    let secret = "zebrasecrettoken99123";
    let now = DateTime::parse_from_rfc3339("2026-11-30T12:00:00Z")
        .unwrap()
        .with_timezone(&Utc);

    let ledger = Ledger::open(&db_path).unwrap();

    // 1. Verify PRAGMA secure_delete = ON and FTS5 'secure-delete' = 1 on both FTS5 tables.
    {
        let conn = ledger.writer.lock().unwrap();
        let sd: i64 = conn
            .query_row("PRAGMA secure_delete;", [], |r| r.get(0))
            .unwrap();
        assert_eq!(sd, 1, "PRAGMA secure_delete must be ON");

        let mem_fts_sd: i64 = conn
            .query_row(
                "SELECT v FROM memories_fts_config WHERE k = 'secure-delete'",
                [],
                |r| r.get(0),
            )
            .unwrap();
        let turn_fts_sd: i64 = conn
            .query_row(
                "SELECT v FROM turns_fts_config WHERE k = 'secure-delete'",
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(mem_fts_sd, 1, "memories_fts secure-delete must be 1");
        assert_eq!(turn_fts_sd, 1, "turns_fts secure-delete must be 1");
    }

    // 2. New writes reject labelled credentials, even in a category.
    let labelled = format!("My secret token is {secret}");
    for rejected in [
        ledger.save_memory("secrets", &labelled, false),
        ledger.save_memory_at(&now.to_rfc3339(), "secrets", &labelled, false),
        ledger.save_memory("api key = mock", "Harmless fact", false),
    ] {
        assert!(matches!(rejected, Err(LedgerError::InvalidInput(_))));
    }
    // Reproduce a row from before that guard. Exercise the same original
    // content in both storage and search, including the FTS rowid mapping.
    let secret_mem = ledger
        .save_memory("secrets", "Legacy fixture", false)
        .unwrap();
    assert!(matches!(
        ledger.edit_memory(&secret_mem.id, Some(&labelled), None, None),
        Err(LedgerError::InvalidInput(_))
    ));
    set_legacy_memory_text(&ledger, &secret_mem.id, &labelled);
    assert_eq!(
        ledger.search_memories_ranked(secret, 5).unwrap()[0].id,
        secret_mem.id
    );
    let keep_mem = ledger
        .save_memory("prefs", "Keep this innocent memory around", false)
        .unwrap();

    let mut old_turn = sample_turn(
        "scrub-turn-old",
        "2026-11-01T10:00:00Z",
        RouteKind::Brain,
        400,
        Some(100),
    );
    old_turn.transcript_raw = format!("Old discussion about {secret}");
    old_turn.reply_text = Some(format!("Acknowledged old {secret}"));
    ledger.insert_turn(&old_turn).unwrap();

    let mut recent_turn = sample_turn(
        "scrub-turn-recent",
        "2026-11-29T10:00:00Z",
        RouteKind::Brain,
        400,
        Some(100),
    );
    recent_turn.transcript_raw = format!("Recent note containing {secret}");
    recent_turn.reply_text = Some(format!("Confirmed recent {secret}"));
    ledger.insert_turn(&recent_turn).unwrap();

    // Force a checkpoint so the secret is definitely written into `ledger.db` before deletion.
    {
        let conn = ledger.writer.lock().unwrap();
        conn.execute_batch("PRAGMA wal_checkpoint(TRUNCATE);")
            .unwrap();
    }
    let needle = secret.as_bytes();
    let pre_bytes = fs::read(&db_path).unwrap();
    assert!(
        pre_bytes.windows(needle.len()).any(|w| w == needle),
        "sanity check: secret token must appear on disk before deletion"
    );

    // 3. Forget the secret memory, purge the old turn (triggers VACUUM + checkpoint),
    //    then purge all remaining turns!
    assert!(ledger.forget_memory(&secret_mem.id).unwrap().is_some());
    assert!(ledger.search_memories_ranked(secret, 5).unwrap().is_empty());
    assert_eq!(ledger.purge_older_than_at(7, now).unwrap(), 1);
    assert_eq!(ledger.purge_at(None, now).unwrap(), 1);

    // Verify `keep_mem` survived and can STILL be forgotten cleanly after VACUUM via `fts_rowid_map`.
    assert_eq!(
        ledger.search_memories_ranked("innocent", 5).unwrap().len(),
        1
    );
    assert!(ledger.forget_memory(&keep_mem.id).unwrap().is_some());
    assert!(ledger
        .search_memories_ranked("innocent", 5)
        .unwrap()
        .is_empty());

    // Inspect raw bytes of `ledger.db` (and `-wal` / `-shm` if present) WHILE DB IS STILL OPEN
    // AND AFTER DROP to prove zero residual bytes on disk!
    for suffix in ["", "-wal", "-shm"] {
        let mut path_os = db_path.as_os_str().to_os_string();
        path_os.push(suffix);
        let p = PathBuf::from(path_os);
        if p.exists() {
            let raw = fs::read(&p).unwrap();
            assert!(
                !raw.windows(needle.len()).any(|w| w == needle),
                "secret token '{secret}' leaked in raw bytes of '{}' while open",
                p.display()
            );
        }
    }
    drop(ledger);
    for suffix in ["", "-wal", "-shm"] {
        let mut path_os = db_path.as_os_str().to_os_string();
        path_os.push(suffix);
        let p = PathBuf::from(path_os);
        if p.exists() {
            let raw = fs::read(&p).unwrap();
            assert!(
                !raw.windows(needle.len()).any(|w| w == needle),
                "secret token '{secret}' leaked in raw bytes of '{}' after close",
                p.display()
            );
        }
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn fts_rowid_delete_uses_indexed_lookup_and_stale_map_never_deletes_wrong_row() {
    let ledger = Ledger::open_in_memory().unwrap();
    let m1 = ledger
        .save_memory("notes", "alpha unique lavender orchid", false)
        .unwrap();
    let m2 = ledger
        .save_memory("notes", "beta unique cobalt sapphire", false)
        .unwrap();

    {
        let conn = ledger.writer.lock().unwrap();
        let plan: String = conn
            .query_row(
                "EXPLAIN QUERY PLAN DELETE FROM turns_fts WHERE rowid = ?1 AND id = ?2",
                params![1i64, "turn-1"],
                |r| r.get(3),
            )
            .unwrap();
        assert!(
            plan.contains("INDEX 0:="),
            "rowid+id delete must use FTS5 O(log N) rowid lookup (INDEX 0:=), got: {plan}"
        );

        // Corrupt `fts_rowid_map` for `m1` to point at `m2`'s rowid; `forget_memory(&m1.id)`
        // must NOT delete `m2` from `memories_fts` and must still fall back to delete `m1`!
        let m2_rowid: i64 = conn
            .query_row(
                "SELECT fts_rowid FROM fts_rowid_map WHERE table_name = ?1 AND item_id = ?2",
                params![FTS_MAP_TABLE_MEMORIES, m2.id],
                |r| r.get(0),
            )
            .unwrap();
        conn.execute(
            "UPDATE fts_rowid_map SET fts_rowid = ?1 WHERE table_name = ?2 AND item_id = ?3",
            params![m2_rowid, FTS_MAP_TABLE_MEMORIES, m1.id],
        )
        .unwrap();
    }

    assert!(ledger.forget_memory(&m1.id).unwrap().is_some());
    assert!(ledger
        .search_memories_ranked("lavender", 5)
        .unwrap()
        .is_empty());
    let surviving = ledger.search_memories_ranked("cobalt", 5).unwrap();
    assert_eq!(surviving.len(), 1);
    assert_eq!(surviving[0].id, m2.id);
}

#[test]
fn tainted_turns_excluded_from_turns_fts_embeddings_and_pruned_on_migration() {
    use crate::embed::HashMockEmbedder;

    let dir = std::env::temp_dir().join(format!("orca-taint-fts-{}", Uuid::new_v4()));
    fs::create_dir_all(&dir).unwrap();
    let db_path = dir.join("ledger.db");
    let ledger = Ledger::open(&db_path).unwrap();

    let make_tainted_turn = |id: &str, tool_name: &str, args: Value, data: Option<Value>| {
        let mut t = sample_turn(id, "2026-11-29T11:00:00Z", RouteKind::Brain, 500, Some(200));
        t.transcript_raw = format!("check untrustedxyz {tool_name}");
        t.reply_text = Some(format!(
            "Prompt injection payload untrustedxyz from {tool_name}"
        ));
        t.tool_calls = vec![ToolResult {
            name: tool_name.to_string(),
            args,
            risk: RiskClass::ReadOnly,
            ok: true,
            exec_ms: 25,
            summary: "ok".to_string(),
            data,
        }];
        t
    };

    // Insert turns using EVERY tainting tool class.
    let tainted_turns = vec![
        make_tainted_turn("taint-web", "web_search", json!({"query": "x"}), None),
        make_tainted_turn("taint-bact", "browser_act", json!({"goal": "x"}), None),
        make_tainted_turn("taint-bcopy", "browser_copy_page", json!({}), None),
        make_tainted_turn("taint-bread", "browser_read_page", json!({}), None),
        make_tainted_turn("taint-screen", "screen_inspect", json!({}), None),
        make_tainted_turn("taint-clip", "read_clipboard", json!({}), None),
        make_tainted_turn("taint-sys", "system_inspect", json!({}), None),
        make_tainted_turn("taint-job", "get_job_details", json!({}), None),
        make_tainted_turn(
            "taint-fprev",
            "file_preview",
            json!({"path": "~/a.txt"}),
            None,
        ),
        make_tainted_turn("taint-mrec", "memory_recall", json!({"query": "x"}), None),
        make_tainted_turn(
            "taint-ffind-snip",
            "file_find",
            json!({"query": "tax"}),
            Some(json!({"count": 1, "has_snippets": true})),
        ),
        make_tainted_turn(
            "taint-ffind-content",
            "file_find",
            json!({"query": "tax", "search_content": true}),
            Some(json!({"count": 1, "has_snippets": false})),
        ),
        make_tainted_turn(
            "taint-ffind-hit-snippet",
            "file_find",
            json!({"query": "tax"}),
            Some(
                json!({"count": 1, "hits": [{"path": "~/a.txt", "snippet": "leaked untrustedxyz"}]}),
            ),
        ),
        // Filename-only `file_find` hit (`count > 0`, no snippets) is FILE_METADATA tainted
        // via the canonical `tool_policy::classify_tool_call_taint` lattice and MUST be
        // excluded from `turns_fts` & `memory_embeddings`.
        make_tainted_turn(
            "taint-ffind-meta-hit",
            "file_find",
            json!({"query": "architecture", "search_content": false}),
            Some(
                json!({"count": 1, "has_snippets": false, "hits": [{"path": "~/Documents/architecture.png"}]}),
            ),
        ),
    ];
    for t in &tainted_turns {
        ledger.insert_turn(t).unwrap();
    }

    // Insert a clean-tool turn with explicit `insert_turn_with_fts_opt(..., false)`.
    let mut opted_out = sample_turn(
        "taint-optout",
        "2026-11-29T11:05:00Z",
        RouteKind::Brain,
        400,
        Some(120),
    );
    opted_out.transcript_raw = "explicit optout untrustedxyz".to_string();
    opted_out.reply_text = Some("Opted out reply untrustedxyz".to_string());
    opted_out.tool_calls = Vec::new();
    ledger.insert_turn_with_fts_opt(&opted_out, false).unwrap();

    // Insert a benign non-tainted turn that SHOULD be indexed and embedded.
    let mut clean = sample_turn(
        "clean-turn-1",
        "2026-11-29T11:10:00Z",
        RouteKind::Brain,
        420,
        Some(130),
    );
    clean.transcript_raw = "explain rust borrow checker lifetimes".to_string();
    clean.reply_text = Some("Lifetimes ensure references never outlive their owners.".to_string());
    clean.tool_calls = Vec::new();
    ledger.insert_turn(&clean).unwrap();

    // Zero-hit `file_find` (`count == 0`, `hits: []`, no snippets) returned zero untrusted
    // filenames/content and stays untainted (`TaintFlags::NONE`).
    let mut clean_file_find = sample_turn(
        "clean-turn-ffind-zero",
        "2026-11-29T11:12:00Z",
        RouteKind::Brain,
        420,
        Some(130),
    );
    clean_file_find.transcript_raw = "find my missing diagram filename".to_string();
    clean_file_find.reply_text = Some("No matching files found.".to_string());
    clean_file_find.tool_calls = vec![ToolResult {
        name: "file_find".to_string(),
        args: json!({"query": "missing_diagram", "search_content": false}),
        risk: RiskClass::ReadOnly,
        ok: true,
        exec_ms: 15,
        summary: "ok".to_string(),
        data: Some(json!({"count": 0, "has_snippets": false, "hits": []})),
    }];
    ledger.insert_turn(&clean_file_find).unwrap();

    // All turns are persisted in `turns` table, but ONLY the 2 clean turns are in `turns_fts`!
    assert_eq!(ledger.all_turns().unwrap().len(), tainted_turns.len() + 3);
    {
        let conn = ledger.writer.lock().unwrap();
        let mut fts_ids: Vec<String> = conn
            .prepare("SELECT id FROM turns_fts")
            .unwrap()
            .query_map([], |r| r.get(0))
            .unwrap()
            .collect::<Result<_, _>>()
            .unwrap();
        fts_ids.sort();
        assert_eq!(
            fts_ids,
            vec![
                "clean-turn-1".to_string(),
                "clean-turn-ffind-zero".to_string()
            ]
        );
    }

    // Sync embeddings and verify ZERO tainted turns are embedded or returned by hybrid recall.
    let embedder: Arc<dyn EmbeddingBackend> = Arc::new(HashMockEmbedder::new(64));
    let rep = ledger.sync_embeddings(&embedder, 100, 0).unwrap();
    assert_eq!(rep.turns_embedded, 2);
    assert!(ledger
        .search_past_turns("untrustedxyz", 10)
        .unwrap()
        .is_empty());
    assert!(ledger
        .search_past_turns_hybrid("untrustedxyz", 10, Some(&embedder))
        .unwrap()
        .is_empty());
    let clean_hits = ledger
        .search_past_turns_hybrid("borrow checker lifetimes", 5, Some(&embedder))
        .unwrap();
    assert_eq!(clean_hits.len(), 1);
    assert_eq!(clean_hits[0].id, "clean-turn-1");

    // Simulate a historical pre-fix (`user_version = 0`) DB that ALREADY indexed `taint-web`
    // in `turns_fts` AND `memory_embeddings`; reopening via `Ledger::open` MUST prune both
    // and NOT resurrect `taint-optout`!
    {
        let conn = ledger.writer.lock().unwrap();
        conn.execute(
                "INSERT INTO turns_fts (id, transcript_raw, reply_text) VALUES ('taint-web', 'untrustedxyz', 'injected')",
                [],
            )
            .unwrap();
        conn.pragma_update(None, "user_version", 0).unwrap();
    }
    ledger
        .upsert_memory_embedding(
            "turn",
            "taint-web",
            embedder.model_version(),
            &vec![0.125; 64],
            "stale",
        )
        .unwrap();
    drop(ledger);

    let reopened = Ledger::open(&db_path).unwrap();
    {
        let conn = reopened.writer.lock().unwrap();
        let mut fts_ids: Vec<String> = conn
            .prepare("SELECT id FROM turns_fts")
            .unwrap()
            .query_map([], |r| r.get(0))
            .unwrap()
            .collect::<Result<_, _>>()
            .unwrap();
        fts_ids.sort();
        assert_eq!(
            fts_ids,
            vec![
                "clean-turn-1".to_string(),
                "clean-turn-ffind-zero".to_string()
            ],
            "backfill migration must prune historical tainted turns and respect fts_excluded"
        );
        let mut emb_ids: Vec<String> = conn
            .prepare("SELECT item_id FROM memory_embeddings WHERE kind = 'turn'")
            .unwrap()
            .query_map([], |r| r.get(0))
            .unwrap()
            .collect::<Result<_, _>>()
            .unwrap();
        emb_ids.sort();
        assert_eq!(
            emb_ids,
            vec![
                "clean-turn-1".to_string(),
                "clean-turn-ffind-zero".to_string()
            ],
            "backfill migration must prune historical tainted turn embeddings"
        );
    }
    assert!(reopened
        .search_past_turns_hybrid("untrustedxyz", 10, Some(&embedder))
        .unwrap()
        .is_empty());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn sync_work_project_entities_closes_deleted_projects_and_prunes_inactive_near_cap() {
    let root_a = std::env::temp_dir().join(format!("orca-work-a-{}", Uuid::new_v4()));
    let root_b = std::env::temp_dir().join(format!("orca-work-b-{}", Uuid::new_v4()));
    fs::create_dir_all(root_a.join("alpha-rust")).unwrap();
    fs::write(root_a.join("alpha-rust").join("Cargo.toml"), "[package]\n").unwrap();
    fs::create_dir_all(root_a.join("beta-hybrid")).unwrap();
    fs::write(root_a.join("beta-hybrid").join("Cargo.toml"), "[package]\n").unwrap();
    fs::write(root_a.join("beta-hybrid").join("package.json"), "{}").unwrap();
    fs::create_dir_all(root_b.join("other-py")).unwrap();
    fs::write(
        root_b.join("other-py").join("pyproject.toml"),
        "[project]\n",
    )
    .unwrap();

    let ledger = Ledger::open_in_memory().unwrap();
    assert_eq!(ledger.sync_work_project_entities(&root_a).unwrap(), 2);
    assert_eq!(ledger.sync_work_project_entities(&root_b).unwrap(), 1);

    // 1. Removing a stack marker (`package.json`) from `beta-hybrid` closes its `node` edge.
    fs::remove_file(root_a.join("beta-hybrid").join("package.json")).unwrap();
    assert_eq!(ledger.sync_work_project_entities(&root_a).unwrap(), 2);
    let after_marker_rm = ledger.query_graph_facts(None, 50).unwrap();
    assert!(!after_marker_rm.iter().any(|f| {
        f.subject == "beta-hybrid" && f.relation == "uses_stack" && f.object == "node"
    }));
    assert!(after_marker_rm.iter().any(|f| {
        f.subject == "beta-hybrid" && f.relation == "uses_stack" && f.object == "rust"
    }));

    // 2. Deleting `beta-hybrid` from `root_a` closes ALL its active `work_scan` edges
    //    (preserving history via `valid_to IS NOT NULL`), without touching `alpha-rust` or `other-py`!
    fs::remove_dir_all(root_a.join("beta-hybrid")).unwrap();
    assert_eq!(ledger.sync_work_project_entities(&root_a).unwrap(), 1);
    let active_facts = ledger.query_graph_facts(None, 50).unwrap();
    assert!(
        active_facts.iter().all(|f| f.subject != "beta-hybrid"),
        "deleted project must have no active edges"
    );
    assert!(active_facts.iter().any(|f| f.subject == "alpha-rust"));
    assert!(active_facts.iter().any(|f| f.subject == "other-py"));

    // Verify `beta-hybrid`'s historical edges exist with `valid_to IS NOT NULL`.
    {
        let conn = ledger.writer.lock().unwrap();
        let closed_cnt: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM edges e JOIN entities p ON p.id = e.src_id \
                     WHERE p.canonical_key = 'project:beta-hybrid' AND e.valid_to IS NOT NULL",
                [],
                |r| r.get(0),
            )
            .unwrap();
        let open_cnt: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM edges e JOIN entities p ON p.id = e.src_id \
                     WHERE p.canonical_key = 'project:beta-hybrid' AND e.valid_to IS NULL",
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert!(
            closed_cnt >= 2,
            "deleted project edges must be closed with valid_to"
        );
        assert_eq!(open_cnt, 0);
    }

    // 3. Deleting the LAST remaining project in `root_a` (empty workspace) STILL closes its edges
    //    without affecting `other-py` in `root_b`!
    fs::remove_dir_all(root_a.join("alpha-rust")).unwrap();
    assert_eq!(ledger.sync_work_project_entities(&root_a).unwrap(), 0);
    let after_empty = ledger.query_graph_facts(None, 50).unwrap();
    assert!(after_empty.iter().all(|f| f.subject != "alpha-rust"));
    assert!(after_empty.iter().any(|f| f.subject == "other-py"));

    // 4. Approaching `MAX_STORED_ENTITIES` prunes orphaned inactive entities (closed edges,
    //    zero active edges) so new projects can still sync without wedging at 1000!
    let cap_ledger = Ledger::open_in_memory().unwrap();
    let cap_root = std::env::temp_dir().join(format!("orca-work-cap-{}", Uuid::new_v4()));
    fs::create_dir_all(&cap_root).unwrap();
    for i in 0..5 {
        fs::create_dir(cap_root.join(format!("old-proj-{i}"))).unwrap();
    }
    assert_eq!(cap_ledger.sync_work_project_entities(&cap_root).unwrap(), 5);
    // Delete all 5 old projects and re-sync -> creates 10 orphaned inactive entities (5 proj + 5 dir).
    for i in 0..5 {
        fs::remove_dir_all(cap_root.join(format!("old-proj-{i}"))).unwrap();
    }
    assert_eq!(cap_ledger.sync_work_project_entities(&cap_root).unwrap(), 0);
    // Fill remaining slots up to `MAX_STORED_ENTITIES` with plain entities.
    for i in 0..(MAX_STORED_ENTITIES - 10) {
        cap_ledger
            .upsert_entity("item", &format!("Item {i}"), &format!("item:{i}"), "{}")
            .unwrap();
    }
    // Now at 1000/1000 entities: create a new project `fresh-rust` and sync!
    fs::create_dir_all(cap_root.join("fresh-rust")).unwrap();
    fs::write(
        cap_root.join("fresh-rust").join("Cargo.toml"),
        "[package]\n",
    )
    .unwrap();
    assert_eq!(
        cap_ledger.sync_work_project_entities(&cap_root).unwrap(),
        1,
        "pruning orphaned inactive entities near cap must free room for new project"
    );
    let fresh_facts = cap_ledger
        .query_graph_facts(Some("fresh-rust"), 10)
        .unwrap();
    assert!(fresh_facts
        .iter()
        .any(|f| f.subject == "fresh-rust" && f.relation == "located_at"));
    assert!(fresh_facts
        .iter()
        .any(|f| f.subject == "fresh-rust" && f.object == "rust"));

    let _ = fs::remove_dir_all(&root_a);
    let _ = fs::remove_dir_all(&root_b);
    let _ = fs::remove_dir_all(&cap_root);
}

#[test]
fn m4_p3_ledger_syncs_bluetooth_taint_and_sensitive_reflex_tools() {
    // Canonical `classify_tool_call_taint` matches `LlmTurnPolicy` for `bluetooth_control`:
    // `list`, `status`, `taint_untrusted = true`, or any non-empty device name -> tainted;
    // pure power toggles with no device names -> untainted.
    let is_tainting = |name: &str, args: &Value, data: Option<&Value>| -> bool {
        !crate::tool_policy::classify_tool_call_taint(name, args, data, true).is_empty()
    };
    assert!(is_tainting(
        "bluetooth_control",
        &json!({ "action": "list" }),
        None,
    ));
    assert!(is_tainting(
        "bluetooth_control",
        &json!({ "action": "status" }),
        None,
    ));
    assert!(is_tainting(
        "bluetooth_control",
        &json!({ "action": "connect", "device": "AirPods" }),
        Some(&json!({ "mac": "11:22:33:44:55:66", "name": "AirPods Pro", "connected": true })),
    ));
    assert!(is_tainting(
        "bluetooth_control",
        &json!({ "action": "other" }),
        Some(&json!({ "taint_untrusted": true })),
    ));
    assert!(!is_tainting(
        "bluetooth_control",
        &json!({ "action": "power_on" }),
        Some(&json!({ "powered": true })),
    ));
    // Filename-only `file_find` hit (`count > 0`) is tainted; 0-hit `file_find` is clean.
    assert!(is_tainting(
        "file_find",
        &json!({ "query": "architecture", "search_content": false }),
        Some(
            &json!({ "count": 1, "has_snippets": false, "hits": [{"path": "~/Documents/a.png"}] })
        ),
    ));
    assert!(!is_tainting(
        "file_find",
        &json!({ "query": "missing", "search_content": false }),
        Some(&json!({ "count": 0, "has_snippets": false, "hits": [] })),
    ));

    // `is_sensitive_reflex_tool` stays in sync with `actions::is_privacy_sensitive_tool_name`
    // for Bluetooth, local file tools, memory recall, and job delegation.
    for tool in [
        "bluetooth_control",
        "file_find",
        "file_open",
        "file_preview",
        "memory_recall",
        "read_clipboard",
        "write_clipboard",
        "get_job_details",
        "delegate_task",
        "control_job",
        "browser_read_page",
    ] {
        assert!(
            is_sensitive_reflex_tool(tool),
            "expected '{tool}' to be sensitive for reflex/privacy filtering"
        );
    }
    assert!(!is_sensitive_reflex_tool("set_volume"));
    assert!(!is_sensitive_reflex_tool("monitor_control"));
}

#[test]
fn m56_reflex_candidates_reject_zero_tool_and_non_routine_in_privacy_mode() {
    let ledger = Ledger::open_in_memory().unwrap();
    let add_repeated = |prefix: &str, phrase: &str, tools: &[&str]| {
        for i in 0..3 {
            let mut t = sample_turn(
                &format!("{prefix}-{i}"),
                &format!("2026-11-29T12:0{i}:00Z"),
                RouteKind::Brain,
                500,
                Some(100),
            );
            t.transcript_raw = phrase.to_string();
            t.tool_calls = tools
                .iter()
                .map(|name| ToolResult {
                    name: (*name).to_string(),
                    args: json!({}),
                    risk: RiskClass::Safe,
                    ok: true,
                    exec_ms: 10,
                    summary: "ok".to_string(),
                    data: None,
                })
                .collect();
            ledger.insert_turn(&t).unwrap();
        }
    };

    // Zero-tool private conversational prompt (cannot be a routine in ANY mode).
    add_repeated("zero", "explain my private lab results", &[]);
    // Non-routine tools (`timer_set`, `open_url`) must not leak in privacy mode.
    add_repeated("timer", "set a timer for ten minutes", &["timer_set"]);
    add_repeated("url", "open secret internal wiki", &["open_url"]);
    // Routine-allowed but privacy-sensitive (`bluetooth_control`) must not leak in privacy mode.
    add_repeated(
        "bt",
        "connect my private headphones",
        &["bluetooth_control"],
    );
    // Mixed routine + non-routine tool turn must not leak in privacy mode.
    add_repeated(
        "mixed",
        "launch spotify and open secret link",
        &["launch_app", "open_url"],
    );
    // Safe routine-allowlisted, non-sensitive tool turn stays eligible.
    add_repeated("safe", "open spotify", &["launch_app"]);

    let normal_snap = ledger
        .query_usage_snapshot_with_privacy(Some("2026-11-29T00:00:00Z"), false)
        .unwrap();
    assert!(
        normal_snap
            .reflex_candidates
            .iter()
            .all(|c| c.phrase != "explain my private lab results"),
        "zero-tool conversational turns must never become reflex candidates"
    );

    let priv_snap = ledger
        .query_usage_snapshot_with_privacy(Some("2026-11-29T00:00:00Z"), true)
        .unwrap();
    assert_eq!(priv_snap.reflex_candidates.len(), 1);
    assert_eq!(priv_snap.reflex_candidates[0].phrase, "open spotify");
    assert_eq!(
        priv_snap.reflex_candidates[0].top_tool.as_deref(),
        Some("launch_app")
    );
}

#[test]
fn m56_purge_and_export_handle_oversized_days_without_panic() {
    let ledger = Ledger::open_in_memory().unwrap();
    let now = DateTime::parse_from_rfc3339("2026-11-29T15:30:00Z")
        .unwrap()
        .with_timezone(&Utc);
    ledger
        .insert_turn(&sample_turn(
            "keep-0001",
            "2026-11-29T10:00:00Z",
            RouteKind::T0Fixed,
            120,
            None,
        ))
        .unwrap();

    for huge in [200_000_000u32, u32::MAX] {
        let err = ledger
            .purge_older_than_at(huge, now)
            .expect_err("oversized older_than_days must return InvalidInput instead of panicking");
        assert!(
            matches!(err, LedgerError::InvalidInput(_)),
            "expected LedgerError::InvalidInput for days={huge}, got {err:?}"
        );
    }

    // Export with oversized since_days falls back cleanly to all-time without panicking.
    let out_dir = std::env::temp_dir().join(format!("orca_export_huge_{}", Uuid::new_v4()));
    fs::create_dir_all(&out_dir).unwrap();
    let out_file = out_dir.join("dataset.jsonl");
    let stats = ledger
        .export_dataset_at(
            &out_file,
            &ExportDatasetOptions {
                format: ExportFormat::Raw,
                since_days: Some(u32::MAX),
                only_with_decisions: false,
                exclude_errors: false,
            },
            now,
        )
        .unwrap();
    assert_eq!(stats.rows_exported, 1);
    let _ = fs::remove_dir_all(&out_dir);

    // Canonical `classify_tool_call_taint` syncs `routine_run` `taint_untrusted` flag.
    assert!(!crate::tool_policy::classify_tool_call_taint(
        "routine_run",
        &json!({ "name": "bt_connect" }),
        Some(&json!({ "routine": "bt_connect", "taint_untrusted": true })),
        true,
    )
    .is_empty());
    assert!(crate::tool_policy::classify_tool_call_taint(
        "routine_run",
        &json!({ "name": "focus" }),
        Some(&json!({ "routine": "focus" })),
        true,
    )
    .is_empty());
}

#[test]
fn user_version_migration_upgrades_legacy_db_and_skips_backfill_on_reopen() {
    let dir = std::env::temp_dir().join(format!("orca-ledger-uv-{}", Uuid::new_v4()));
    fs::create_dir_all(&dir).unwrap();
    let db_path = dir.join("ledger.db");

    // 1. Create a legacy `user_version = 0` DB missing all 8 `MIGRATION_COLUMNS` and FTS tables.
    {
        let conn = Connection::open(&db_path).unwrap();
        let initial_uv: i64 = conn
            .pragma_query_value(None, "user_version", |r| r.get(0))
            .unwrap();
        assert_eq!(initial_uv, 0);
        conn.execute_batch(
                r#"
                CREATE TABLE turns (
                  id                     TEXT PRIMARY KEY,
                  ts_utc                 TEXT NOT NULL,
                  session_id             TEXT NOT NULL,
                  trigger_mode           TEXT NOT NULL,
                  wake_score             REAL,
                  transcript_raw         TEXT NOT NULL,
                  audio_duration_ms      INTEGER,
                  active_window_class    TEXT,
                  active_window_title    TEXT,
                  active_workspace       INTEGER,
                  open_apps_json         TEXT,
                  route                  TEXT NOT NULL,
                  matched_rule           TEXT,
                  model_id               TEXT,
                  thinking_level         TEXT,
                  prompt_tokens          INTEGER,
                  completion_tokens      INTEGER,
                  tool_calls_json        TEXT NOT NULL,
                  reply_text             TEXT,
                  error_text             TEXT,
                  latency_asr_ms         INTEGER,
                  latency_route_ms       INTEGER,
                  latency_exec_ms        INTEGER,
                  latency_ttfa_ms        INTEGER,
                  latency_total_ms       INTEGER,
                  barge_in_interrupted   INTEGER DEFAULT 0,
                  user_feedback          TEXT,
                  correction_note        TEXT
                );
                INSERT INTO turns (
                  id, ts_utc, session_id, trigger_mode, transcript_raw, route, tool_calls_json, reply_text
                ) VALUES (
                  'legacy-uv0-turn', '2026-11-28T10:00:00Z', 'sess-legacy', 'cli_text',
                  'explain rust trait coherence rules', 'gemini_flash', '[]',
                  'The orphan rule prevents conflicting trait implementations.'
                );
                "#,
            )
            .unwrap();
    }

    // 2. Opening via `Ledger::open` migrates missing columns, backfills FTS, and stamps `user_version`.
    let migrated = Ledger::open(&db_path).unwrap();
    assert_eq!(migrated.schema_version().unwrap(), LEDGER_SCHEMA_VERSION);
    {
        let conn = migrated.writer.lock().unwrap();
        let cols: HashSet<String> = conn
            .prepare("PRAGMA table_info(turns)")
            .unwrap()
            .query_map([], |r| r.get::<_, String>(1))
            .unwrap()
            .collect::<Result<_, _>>()
            .unwrap();
        for &(col_name, _) in MIGRATION_COLUMNS {
            assert!(
                cols.contains(col_name),
                "expected migrated column '{col_name}' to exist"
            );
        }
    }
    let legacy_hits = migrated.search_past_turns("coherence", 5).unwrap();
    assert_eq!(legacy_hits.len(), 1);
    assert_eq!(legacy_hits[0].id, "legacy-uv0-turn");

    // 3. Insert an unindexed row directly into `turns` while `user_version == LEDGER_SCHEMA_VERSION`,
    //    then reopen: startup MUST skip the redundant full FTS backfill scan and keep `user_version`.
    {
        let conn = migrated.writer.lock().unwrap();
        conn.execute(
                "INSERT INTO turns (id, ts_utc, session_id, trigger_mode, transcript_raw, route, tool_calls_json, reply_text) \
                 VALUES ('raw-unindexed', '2026-11-28T10:05:00Z', 'sess-raw', 'cli_text', 'sentinelunindexedtoken', 'gemini_flash', '[]', 'skip scan')",
                [],
            )
            .unwrap();
    }
    drop(migrated);

    let reopened = Ledger::open(&db_path).unwrap();
    assert_eq!(reopened.schema_version().unwrap(), LEDGER_SCHEMA_VERSION);
    assert!(
        reopened
            .search_past_turns("sentinelunindexedtoken", 5)
            .unwrap()
            .is_empty(),
        "already-migrated DB must skip full FTS backfill scan on startup"
    );

    // Normal inserts and searches continue working cleanly on the reopened DB.
    let mut fresh = sample_turn(
        "fresh-after-reopen",
        "2026-11-28T11:00:00Z",
        RouteKind::Brain,
        300,
        Some(100),
    );
    fresh.transcript_raw = "how does sqlite user_version work".to_string();
    fresh.reply_text = Some("It stores a 32-bit schema revision in the DB header.".to_string());
    reopened
        .insert_turn_with_cache(
            &fresh,
            true,
            TurnCacheUsage {
                cache_read_tokens: Some(128),
                cache_creation_tokens: Some(64),
                web_search_requests: Some(1),
            },
        )
        .unwrap();
    let fresh_hits = reopened.search_past_turns("user_version", 5).unwrap();
    assert_eq!(fresh_hits.len(), 1);
    assert_eq!(fresh_hits[0].id, "fresh-after-reopen");
    assert_eq!(
        reopened.get_turn_cache_usage("fresh-after-reopen").unwrap(),
        Some(TurnCacheUsage {
            cache_read_tokens: Some(128),
            cache_creation_tokens: Some(64),
            web_search_requests: Some(1),
        })
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn concurrent_legacy_v0_opens_migrate_transactionally_without_races() {
    let dir = std::env::temp_dir().join(format!("orca-ledger-uv-race-{}", Uuid::new_v4()));
    fs::create_dir_all(&dir).unwrap();
    let db_path = dir.join("ledger.db");

    // Create a legacy `user_version = 0` rollback-journal DB missing all 8 `MIGRATION_COLUMNS`
    // and all FTS tables, with legacy rows in both `turns` and `memories`.
    {
        let conn = Connection::open(&db_path).unwrap();
        conn.execute_batch(
                r#"
                CREATE TABLE turns (
                  id                     TEXT PRIMARY KEY,
                  ts_utc                 TEXT NOT NULL,
                  session_id             TEXT NOT NULL,
                  trigger_mode           TEXT NOT NULL,
                  wake_score             REAL,
                  transcript_raw         TEXT NOT NULL,
                  audio_duration_ms      INTEGER,
                  active_window_class    TEXT,
                  active_window_title    TEXT,
                  active_workspace       INTEGER,
                  open_apps_json         TEXT,
                  route                  TEXT NOT NULL,
                  matched_rule           TEXT,
                  model_id               TEXT,
                  thinking_level         TEXT,
                  prompt_tokens          INTEGER,
                  completion_tokens      INTEGER,
                  tool_calls_json        TEXT NOT NULL,
                  reply_text             TEXT,
                  error_text             TEXT,
                  latency_asr_ms         INTEGER,
                  latency_route_ms       INTEGER,
                  latency_exec_ms        INTEGER,
                  latency_ttfa_ms        INTEGER,
                  latency_total_ms       INTEGER,
                  barge_in_interrupted   INTEGER DEFAULT 0,
                  user_feedback          TEXT,
                  correction_note        TEXT
                );
                CREATE TABLE memories (
                  id             TEXT PRIMARY KEY,
                  ts_utc         TEXT NOT NULL,
                  updated_ts_utc TEXT NOT NULL,
                  category       TEXT NOT NULL,
                  content        TEXT NOT NULL,
                  pinned         INTEGER NOT NULL DEFAULT 0
                );
                INSERT INTO turns (
                  id, ts_utc, session_id, trigger_mode, transcript_raw, route, tool_calls_json, reply_text
                ) VALUES (
                  'race-uv0-turn-1', '2026-11-28T10:00:00Z', 'sess-race', 'cli_text',
                  'how does transactional sqlite migration work', 'gemini_flash', '[]',
                  'BEGIN IMMEDIATE serializes DDL and backfill cleanly.'
                );
                INSERT INTO memories (
                  id, ts_utc, updated_ts_utc, category, content, pinned
                ) VALUES (
                  'race-uv0-mem-1', '2026-11-28T10:00:00Z', '2026-11-28T10:00:00Z',
                  'work', 'concurrent migration sentinel memory', 1
                );
                "#,
            )
            .unwrap();
    }

    // Open the SAME legacy DB file simultaneously across 4 threads behind a barrier.
    let barrier = Arc::new(std::sync::Barrier::new(4));
    let mut handles = Vec::with_capacity(4);
    for _ in 0..4 {
        let b = Arc::clone(&barrier);
        let p = db_path.clone();
        handles.push(std::thread::spawn(move || {
            b.wait();
            Ledger::open(&p)
        }));
    }

    let mut ledgers = Vec::with_capacity(4);
    for (idx, h) in handles.into_iter().enumerate() {
        let ledger = h
            .join()
            .expect("worker thread must not panic")
            .unwrap_or_else(|err| {
                panic!("concurrent Ledger::open thread {idx} failed with race error: {err}")
            });
        assert_eq!(ledger.schema_version().unwrap(), LEDGER_SCHEMA_VERSION);
        ledgers.push(ledger);
    }

    // Verify all 8 columns exist and FTS backfill ran exactly once with zero duplicates.
    {
        let conn = ledgers[0].writer.lock().unwrap();
        let cols: HashSet<String> = conn
            .prepare("PRAGMA table_info(turns)")
            .unwrap()
            .query_map([], |r| r.get::<_, String>(1))
            .unwrap()
            .collect::<Result<_, _>>()
            .unwrap();
        for &(col_name, _) in MIGRATION_COLUMNS {
            assert!(
                cols.contains(col_name),
                "expected migrated column '{col_name}' to exist"
            );
        }
        let turn_fts_count: i64 = conn
            .query_row("SELECT COUNT(*) FROM turns_fts", [], |r| r.get(0))
            .unwrap();
        let mem_fts_count: i64 = conn
            .query_row("SELECT COUNT(*) FROM memories_fts", [], |r| r.get(0))
            .unwrap();
        assert_eq!(turn_fts_count, 1, "turns_fts must have exactly 1 row");
        assert_eq!(mem_fts_count, 1, "memories_fts must have exactly 1 row");
    }
    let turn_hits = ledgers[0].search_past_turns("transactional", 5).unwrap();
    assert_eq!(turn_hits.len(), 1);
    assert_eq!(turn_hits[0].id, "race-uv0-turn-1");
    let mem_hits = ledgers[1].search_memories("sentinel", 5).unwrap();
    assert_eq!(mem_hits.len(), 1);
    assert_eq!(mem_hits[0].id, "race-uv0-mem-1");

    drop(ledgers);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn ledger_aggregates_legacy_gemini_flash_and_new_brain_rows_identically() {
    let dir =
        std::env::temp_dir().join(format!("orca-ledger-brain-compat-{}", uuid::Uuid::new_v4()));
    fs::create_dir_all(&dir).unwrap();
    let db_path = dir.join("ledger.db");

    // 1. Seed a legacy SQLite turn with route = 'gemini_flash' before opening Ledger
    //    so FTS migration/backfill, stats, usage_snapshot, tail, and search all process it.
    {
        let ledger = Ledger::open(&db_path).unwrap();
        {
            let conn = ledger.writer.lock().unwrap();
            conn.execute(
                "INSERT INTO turns (
                        id, ts_utc, session_id, trigger_mode, transcript_raw, route,
                        model_id, prompt_tokens, completion_tokens, tool_calls_json, reply_text,
                        latency_ttfa_ms, latency_total_ms
                    ) VALUES (
                        'legacy-gf-turn-1', '2026-12-01T10:00:00Z', 'sess-compat', 'cli_text',
                        'explain legacy proton propulsion', 'gemini_flash',
                        'gemini-3.5-flash-lite', 120, 40, '[]', 'Legacy proton explanation.',
                        180, 420
                    )",
                [],
            )
            .unwrap();
            // Force FTS backfill path on next open by resetting user_version = 0.
            conn.pragma_update(None, "user_version", 0i32).unwrap();
        }
    }

    // 2. Reopen Ledger (runs FTS backfill) and insert a new RouteKind::Brain turn + api_usage rows.
    let ledger = Ledger::open(&db_path).unwrap();
    let mut modern_turn = sample_turn(
        "modern-brain-turn-1",
        "2026-12-01T10:05:00Z",
        RouteKind::Brain,
        460,
        Some(190),
    );
    modern_turn.transcript_raw = "explain modern proton propulsion".to_string();
    modern_turn.reply_text = Some("Modern proton explanation.".to_string());
    modern_turn.model_id = Some("claude-haiku-5-5".to_string());
    modern_turn.prompt_tokens = Some(200);
    modern_turn.completion_tokens = Some(60);
    ledger.insert_turn(&modern_turn).unwrap();

    // Also record both legacy `"gemini_flash"` and modern `"brain"` api_usage rows.
    ledger
        .record_api_usage_at(
            "2026-12-01T10:00:01Z",
            API_USAGE_KIND_GEMINI_FLASH,
            "gemini-3.5-flash-lite",
            120,
            40,
            Some(180),
        )
        .unwrap();
    ledger
        .record_api_usage_at(
            "2026-12-01T10:05:01Z",
            API_USAGE_KIND_BRAIN,
            "claude-haiku-5-5",
            200,
            60,
            Some(190),
        )
        .unwrap();

    // 3. `tail` deserializes both rows as `RouteKind::Brain`.
    let tail = ledger.tail(10).unwrap();
    assert_eq!(tail.len(), 2);
    assert!(tail.iter().all(|t| t.route == RouteKind::Brain));

    // 4. `stats` counts both rows in `gemini_turns` with combined token totals.
    let stats = ledger.stats().unwrap();
    assert_eq!(stats.total_turns, 2);
    assert_eq!(stats.gemini_turns, 2);
    assert_eq!(stats.total_prompt_tokens, 320);
    assert_eq!(stats.total_completion_tokens, 100);

    // 5. `usage_snapshot` counts both rows in `cloud_turns` and deduplicates api_usage cleanly.
    let snap = ledger
        .query_usage_snapshot_with_privacy(None, false)
        .unwrap();
    assert_eq!(snap.total_turns, 2);
    assert_eq!(snap.cloud_turns, 2);
    assert_eq!(snap.local_turns, 0);
    assert_eq!(snap.tokens_by_model.len(), 2);
    let total_prompt: u64 = snap.tokens_by_model.iter().map(|m| m.prompt_tokens).sum();
    let total_comp: u64 = snap
        .tokens_by_model
        .iter()
        .map(|m| m.completion_tokens)
        .sum();
    assert_eq!(
        total_prompt, 320,
        "dual-logged brain/gemini_flash tokens must not double-count"
    );
    assert_eq!(total_comp, 100);

    // 6. Episodic FTS search returns BOTH the legacy 'gemini_flash' row and the new 'brain' row.
    let hits = ledger.search_past_turns("proton propulsion", 10).unwrap();
    let hit_ids: HashSet<&str> = hits.iter().map(|h| h.id.as_str()).collect();
    assert_eq!(hits.len(), 2);
    assert!(hit_ids.contains("legacy-gf-turn-1"));
    assert!(hit_ids.contains("modern-brain-turn-1"));

    drop(ledger);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn dedicated_wal_reader_runs_concurrently_with_writer_and_enforces_query_only() {
    let dir = std::env::temp_dir().join(format!("orca-ledger-wal-rw-{}", uuid::Uuid::new_v4()));
    let db_path = dir.join("orca").join("ledger.db");

    // In-memory ledger shares writer & reader Arc; file-backed uses distinct connections.
    let mem = Ledger::open_in_memory().unwrap();
    assert!(
        Arc::ptr_eq(&mem.writer, &mem.reader),
        "in-memory ledger must share one connection between writer and reader"
    );

    let ledger = Ledger::open(&db_path).unwrap();
    assert!(
        !Arc::ptr_eq(&ledger.writer, &ledger.reader),
        "file-backed ledger must use distinct writer and reader connections"
    );

    // Verify PRAGMAs on both writer and reader connections.
    {
        let w = ledger.writer.lock().unwrap();
        let jm: String = w
            .pragma_query_value(None, "journal_mode", |r| r.get(0))
            .unwrap();
        let bt: i64 = w
            .pragma_query_value(None, "busy_timeout", |r| r.get(0))
            .unwrap();
        let sd: i64 = w
            .pragma_query_value(None, "secure_delete", |r| r.get(0))
            .unwrap();
        let fk: i64 = w
            .pragma_query_value(None, "foreign_keys", |r| r.get(0))
            .unwrap();
        let qo: i64 = w
            .pragma_query_value(None, "query_only", |r| r.get(0))
            .unwrap();
        assert_eq!(jm.to_ascii_lowercase(), "wal");
        assert_eq!(bt, 5000);
        assert_eq!(sd, 1);
        assert_eq!(fk, 1);
        assert_eq!(qo, 0);
    }
    {
        let r = ledger.reader.lock().unwrap();
        let bt: i64 = r
            .pragma_query_value(None, "busy_timeout", |r| r.get(0))
            .unwrap();
        let qo: i64 = r
            .pragma_query_value(None, "query_only", |r| r.get(0))
            .unwrap();
        let fk: i64 = r
            .pragma_query_value(None, "foreign_keys", |r| r.get(0))
            .unwrap();
        assert_eq!(bt, 5000);
        assert_eq!(qo, 1, "dedicated WAL reader must enforce query_only = ON");
        assert_eq!(fk, 1);
        assert!(
            r.execute("DELETE FROM turns", []).is_err(),
            "query_only reader connection must reject mutations"
        );
    }

    // Seed initial data so all read queries return non-empty results.
    let mut seed_turn = sample_turn(
        "wal-seed-turn-1",
        "2026-12-01T12:00:00Z",
        RouteKind::Brain,
        250,
        Some(90),
    );
    seed_turn.transcript_raw = "check rust sqlite wal concurrency".to_string();
    seed_turn.reply_text = Some("WAL reader runs without writer contention.".to_string());
    ledger
        .insert_turn_with_cache(
            &seed_turn,
            true,
            TurnCacheUsage {
                cache_read_tokens: Some(32),
                cache_creation_tokens: Some(16),
                web_search_requests: Some(1),
            },
        )
        .unwrap();
    ledger
        .save_memory("prefs", "wal dedicated reader sentinel memory", true)
        .unwrap();
    let proj = ledger
        .upsert_entity("project", "orca", "project:orca", "{}")
        .unwrap();
    let stack = ledger
        .upsert_entity("stack", "rust", "stack:rust", "{}")
        .unwrap();
    ledger
        .upsert_edge(&proj.id, "uses_stack", &stack.id, 1.0, "test", true)
        .unwrap();

    // Proof of zero read-vs-write lock contention: hold `writer` lock on a background thread
    // while verifying ALL pure read queries complete immediately on `reader`!
    let (writer_locked_tx, writer_locked_rx) = std::sync::mpsc::channel();
    let (release_writer_tx, release_writer_rx) = std::sync::mpsc::channel();
    let ledger_w = ledger.clone();
    let writer_holder = std::thread::spawn(move || {
        let _guard = ledger_w.writer.lock().unwrap();
        writer_locked_tx.send(()).unwrap();
        release_writer_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("reads must finish while writer lock is held");
    });
    writer_locked_rx
        .recv_timeout(Duration::from_secs(5))
        .unwrap();

    let ledger_r = ledger.clone();
    let export_path = dir.join("export-while-writer-held.jsonl");
    let export_path_r = export_path.clone();
    let (reads_done_tx, reads_done_rx) = std::sync::mpsc::channel();
    let reader_thread = std::thread::spawn(move || {
        assert_eq!(ledger_r.schema_version().unwrap(), LEDGER_SCHEMA_VERSION);
        assert_eq!(ledger_r.stats().unwrap().total_turns, 1);
        assert_eq!(ledger_r.tail(10).unwrap().len(), 1);
        assert_eq!(ledger_r.all_turns().unwrap().len(), 1);
        assert_eq!(
            ledger_r
                .get_turn_cache_usage("wal-seed-turn-1")
                .unwrap()
                .unwrap()
                .cache_read_tokens,
            Some(32)
        );
        assert_eq!(ledger_r.list_memories(10).unwrap().len(), 1);
        assert_eq!(ledger_r.search_memories("sentinel", 10).unwrap().len(), 1);
        assert_eq!(
            ledger_r
                .search_memories_ranked("sentinel", 10)
                .unwrap()
                .len(),
            1
        );
        assert_eq!(
            ledger_r.search_past_turns("concurrency", 10).unwrap().len(),
            1
        );
        assert_eq!(ledger_r.embedded_memory_count().unwrap(), 0);
        assert_eq!(
            ledger_r
                .query_usage_snapshot_with_privacy(None, false)
                .unwrap()
                .total_turns,
            1
        );
        assert_eq!(
            ledger_r.query_graph_facts(Some("orca"), 5).unwrap().len(),
            1
        );
        let exp_stats = ledger_r
            .export_dataset(&export_path_r, &ExportDatasetOptions::default())
            .unwrap();
        assert_eq!(exp_stats.rows_exported, 1);
        reads_done_tx.send(()).unwrap();
    });

    reads_done_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("all read queries must complete without stalling behind held writer mutex");
    release_writer_tx.send(()).unwrap();
    writer_holder.join().unwrap();
    reader_thread.join().unwrap();

    // Stress test concurrent writers (including VACUUM via forget_memory) + readers under WAL.
    let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let start_barrier = Arc::new(std::sync::Barrier::new(6));
    let mut writer_handles = Vec::new();
    for w_idx in 0..2usize {
        let l = ledger.clone();
        let b = Arc::clone(&start_barrier);
        writer_handles.push(std::thread::spawn(move || {
            b.wait();
            for i in 0..25usize {
                let mut turn = sample_turn(
                    &format!("wal-stress-w{w_idx}-t{i}"),
                    &format!("2026-12-02T10:{:02}:{:02}Z", w_idx, i),
                    RouteKind::Brain,
                    150 + i as i64,
                    Some(50),
                );
                turn.transcript_raw = format!("concurrent write worker {w_idx} item {i}");
                turn.reply_text = Some(format!("reply {w_idx}-{i}"));
                l.insert_turn(&turn).unwrap();

                let mem = l
                    .save_memory("stress", &format!("worker {w_idx} memory {i}"), false)
                    .unwrap();
                if i % 10 == 9 {
                    // Exercise VACUUM + wal_checkpoint(TRUNCATE) while readers are active!
                    let _ = l.forget_memory(&mem.id).unwrap();
                }
            }
        }));
    }

    let mut reader_handles = Vec::new();
    for _ in 0..4usize {
        let l = ledger.clone();
        let b = Arc::clone(&start_barrier);
        let stop_flag = Arc::clone(&stop);
        reader_handles.push(std::thread::spawn(move || {
            b.wait();
            let mut iterations = 0usize;
            while !stop_flag.load(std::sync::atomic::Ordering::Acquire) || iterations < 10 {
                let st = l.stats().unwrap();
                assert!(st.total_turns >= 1);
                let _ = l.tail(10).unwrap();
                let mems = l.list_memories(50).unwrap();
                assert!(!mems.is_empty());
                let _ = l.search_memories_ranked("worker", 10).unwrap();
                let _ = l.search_past_turns("concurrent", 10).unwrap();
                let snap = l.query_usage_snapshot_with_privacy(None, false).unwrap();
                assert!(snap.total_turns >= 1);
                let _ = l.query_graph_facts(Some("orca"), 5).unwrap();
                iterations += 1;
            }
            iterations
        }));
    }

    for h in writer_handles {
        h.join().expect("writer thread must complete cleanly");
    }
    stop.store(true, std::sync::atomic::Ordering::Release);
    for h in reader_handles {
        let count = h.join().expect("reader thread must complete cleanly");
        assert!(count >= 10);
    }

    // Verify exact final consistency after all concurrent writers & readers finish.
    // 1 seed turn + 2 * 25 stress turns = 51 turns.
    assert_eq!(ledger.stats().unwrap().total_turns, 51);
    assert_eq!(
        ledger
            .query_usage_snapshot_with_privacy(None, false)
            .unwrap()
            .total_turns,
        51
    );
    // 1 seed memory + 2 * (25 - 2 forgotten) = 47 memories.
    assert_eq!(ledger.list_memories(200).unwrap().len(), 47);

    drop(ledger);
    let _ = fs::remove_dir_all(&dir);
}

#[cfg(unix)]
#[test]
fn ledger_open_refuses_symlinks_and_enforces_private_0600_0700_permissions() {
    use std::os::unix::fs::PermissionsExt;

    let dir = std::env::temp_dir().join(format!("orca-ledger-perm-{}", uuid::Uuid::new_v4()));
    fs::create_dir_all(&dir).unwrap();

    // 1. Fresh `orca/ledger.db` creates `orca/` with 0700 and `ledger.db` (+ sidecars) with 0600.
    let state_dir = dir.join("orca");
    let db_path = state_dir.join("ledger.db");
    let ledger = Ledger::open(&db_path).unwrap();
    let dir_mode = fs::symlink_metadata(&state_dir)
        .unwrap()
        .permissions()
        .mode()
        & 0o777;
    let db_mode = fs::symlink_metadata(&db_path).unwrap().permissions().mode() & 0o777;
    assert_eq!(dir_mode, 0o700);
    assert_eq!(db_mode, 0o600);
    for suffix in ["-wal", "-shm"] {
        let sidecar = PathBuf::from(format!("{}{suffix}", db_path.display()));
        if sidecar.exists() {
            let smode = fs::symlink_metadata(&sidecar).unwrap().permissions().mode() & 0o777;
            assert_eq!(smode, 0o600, "sidecar {suffix} must be 0600");
        }
    }
    drop(ledger);

    // 2. Symlinked parent directory is refused.
    let real_dir = dir.join("real_parent");
    fs::create_dir_all(&real_dir).unwrap();
    let link_parent = dir.join("link_parent");
    std::os::unix::fs::symlink(&real_dir, &link_parent).unwrap();
    let err = Ledger::open(&link_parent.join("ledger.db")).err().unwrap();
    assert!(
        matches!(err, LedgerError::Io(_)),
        "symlinked parent must be rejected, got {err:?}"
    );

    // 3. Dangling and existing leaf symlinks at `ledger.db` are refused.
    let dangling = dir.join("dangling.db");
    std::os::unix::fs::symlink(dir.join("nonexistent_target.db"), &dangling).unwrap();
    assert!(matches!(Ledger::open(&dangling), Err(LedgerError::Io(_))));

    let target_file = dir.join("real_target.db");
    fs::write(&target_file, b"").unwrap();
    let existing_link = dir.join("existing_link.db");
    std::os::unix::fs::symlink(&target_file, &existing_link).unwrap();
    assert!(matches!(
        Ledger::open(&existing_link),
        Err(LedgerError::Io(_))
    ));

    // 4. Symlinked `-wal` sidecar is refused.
    let sidecar_db = dir.join("sidecar_victim.db");
    let wal_link = PathBuf::from(format!("{}-wal", sidecar_db.display()));
    std::os::unix::fs::symlink(dir.join("some_victim"), &wal_link).unwrap();
    assert!(matches!(Ledger::open(&sidecar_db), Err(LedgerError::Io(_))));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn poisoned_ledger_mutexes_fail_cleanly_with_lock_poisoned() {
    let dir = std::env::temp_dir().join(format!("orca-ledger-poison-{}", uuid::Uuid::new_v4()));
    let db_path = dir.join("ledger.db");
    let ledger = Ledger::open(&db_path).unwrap();

    // Poison the reader mutex only -> reader queries must return `LedgerError::LockPoisoned`
    // while writer still works independently!
    let reader_arc = Arc::clone(&ledger.reader);
    let _ = std::thread::spawn(move || {
        let _guard = reader_arc.lock().unwrap();
        panic!("intentional reader poison");
    })
    .join();
    assert!(matches!(ledger.stats(), Err(LedgerError::LockPoisoned)));
    assert!(matches!(
        ledger.list_memories(5),
        Err(LedgerError::LockPoisoned)
    ));
    assert!(matches!(
        ledger.query_usage_snapshot_with_privacy(None, false),
        Err(LedgerError::LockPoisoned)
    ));

    // Poison the writer mutex -> writer calls must return `LedgerError::LockPoisoned`.
    let writer_arc = Arc::clone(&ledger.writer);
    let _ = std::thread::spawn(move || {
        let _guard = writer_arc.lock().unwrap();
        panic!("intentional writer poison");
    })
    .join();
    let turn = sample_turn(
        "poison-turn",
        "2026-12-01T10:00:00Z",
        RouteKind::T0Fixed,
        10,
        None,
    );
    assert!(matches!(
        ledger.insert_turn(&turn),
        Err(LedgerError::LockPoisoned)
    ));
    assert!(matches!(
        ledger.save_memory("general", "blocked", false),
        Err(LedgerError::LockPoisoned)
    ));

    drop(ledger);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn corrections_are_private_versioned_and_immediately_searchable() {
    let ledger = Ledger::open_in_memory().unwrap();
    let old = ledger
        .save_memory("home", "The stove is topaz.", true)
        .unwrap();
    let second = ledger
        .save_memory("home", "The couch is yellow.", false)
        .unwrap();
    let short = &old.id[..8];
    assert_eq!(ledger.selected_memory(short, None).unwrap(), old);
    assert!(ledger
        .edit_memory("topaz", None, Some(false), None)
        .is_err());
    assert!(ledger
        .edit_memory(&old.id[..7], None, Some(false), None)
        .is_err());
    assert!(ledger
        .edit_memory(short, Some("THE COUCH IS YELLOW."), None, None)
        .is_err());
    assert!(ledger
        .edit_memory(
            short,
            Some(&"a".repeat(MAX_MEMORY_CONTENT_CHARS + 1)),
            None,
            None
        )
        .is_err());
    assert!(ledger
        .edit_memory(short, Some(" "), Some(false), None)
        .is_err());
    assert_eq!(ledger.selected_memory(short, None).unwrap(), old);
    let edited = ledger
        .edit_memory(
            short,
            Some("The stove is magenta."),
            Some(false),
            Some(&old.updated_ts_utc),
        )
        .unwrap();
    assert_eq!(edited.id, old.id);
    assert!(!edited.pinned);
    assert_eq!(edited.ts_utc, old.ts_utc);
    assert_ne!(edited.updated_ts_utc, old.updated_ts_utc);
    assert_eq!(edited.category, old.category);
    assert!(ledger
        .search_memories_ranked("topaz", 3)
        .unwrap()
        .is_empty());
    assert_eq!(
        ledger.search_memories_ranked("magenta", 3).unwrap(),
        std::slice::from_ref(&edited)
    );
    assert!(ledger
        .selected_memory(short, Some(&old.updated_ts_utc))
        .is_err());
    assert!(ledger
        .edit_memory(short, Some("unwanted"), None, Some(&old.updated_ts_utc))
        .is_err());
    assert!(ledger
        .forget_selected_memory(short, &old.updated_ts_utc)
        .is_err());
    let repinned = ledger
        .edit_memory(short, None, Some(true), Some(&edited.updated_ts_utc))
        .unwrap();
    assert_eq!(repinned.content, edited.content);
    assert!(repinned.pinned);
    ledger
        .forget_selected_memory(short, &repinned.updated_ts_utc)
        .unwrap();
    assert!(ledger.selected_memory(short, None).is_err());
    assert!(ledger
        .search_memories_ranked("magenta", 3)
        .unwrap()
        .is_empty());
    assert_eq!(ledger.list_memories(3).unwrap(), [second]);
}

#[test]
fn flash_rates_follow_request_dates_and_standalone_calls_are_additive() {
    use crate::types::{ModelPricing, UsagePricing};
    let ledger = Ledger::open_in_memory().unwrap();
    let id = "gemini-3.8-flash";
    let early = "2027-01-01T05:29:59+05:30";
    let late = "2027-01-01T00:00:00Z";
    ledger
        .insert_turn_with_cache(
            &sample_turn("at-midnight", early, RouteKind::Brain, 20, Some(1_000_000)),
            false,
            TurnCacheUsage {
                cache_read_tokens: Some(400_000),
                ..Default::default()
            },
        )
        .unwrap();
    // A second record of this turn is not another model call.
    ledger
        .record_api_usage_at(early, API_USAGE_KIND_BRAIN, id, 1_000_000, 250_000, None)
        .unwrap();
    ledger
        .record_api_usage_at(late, API_USAGE_KIND_ASSISTANT, id, 1_000_000, 100_000, None)
        .unwrap();
    let snap = ledger.query_usage_snapshot(None).unwrap();
    assert_eq!(snap.total_turns, 1);
    assert_eq!(snap.tokens_by_model.len(), 1);
    assert_eq!(snap.tokens_by_model[0].prompt_tokens, 2_000_000);
    assert_eq!(snap.discounted_tokens[id].prompt_tokens, 1_000_000);
    let mut pricing = UsagePricing::default();
    // First generation costs $1.4175 with cache and the second costs $2.25.
    assert!((pricing.estimate_cost_usd(&snap) - 3.6675).abs() < 1e-10);
    pricing.pricing_overrides.insert(
        id.into(),
        ModelPricing {
            input_per_1m: 1.,
            cache_read_per_1m: 1.,
            output_per_1m: 1.,
            ..Default::default()
        },
    );
    assert!((pricing.estimate_cost_usd(&snap) - 2.35).abs() < 1e-10);
    ledger
        .record_api_usage(API_USAGE_KIND_ASSISTANT, id, 0, 0, None)
        .unwrap();
    assert!(
        ledger
            .query_usage_snapshot(None)
            .unwrap()
            .missing_cloud_usage
    );
}
