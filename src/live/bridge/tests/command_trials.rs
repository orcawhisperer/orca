//! A real Live session against a disposable WebSocket peer. Only the
//! microphone frames, model output and assistant backend are synthetic.
use super::*;
use crate::actions::AssistantMoatBackend;
use crate::ledger::MemoryItem;
use crate::live::ws::{try_decode_frame, MAX_WS_MESSAGE_BYTES};
use crate::memory::{ActiveTimer, TimerManager, VoiceRoutine};
use crate::metrics::UsageReport;
use serde_json::Value;
use tokio::net::TcpStream;

struct Fixture {
    ledger: Ledger,
    timers: TimerManager,
}

#[async_trait::async_trait]
impl AssistantMoatBackend for Fixture {
    async fn get_usage_metrics(&self, _: Option<u32>) -> Result<UsageReport, String> {
        unreachable!()
    }
    async fn memory_save(
        &self,
        category: &str,
        content: &str,
        pinned: bool,
    ) -> Result<MemoryItem, String> {
        self.ledger
            .save_memory(category, content, pinned)
            .map_err(|e| e.to_string())
    }
    async fn memory_list(&self, _: Option<&str>, limit: usize) -> Result<Vec<MemoryItem>, String> {
        self.ledger.list_memories(limit).map_err(|e| e.to_string())
    }
    async fn memory_recall(
        &self,
        query: &str,
        include_turns: bool,
        limit: usize,
    ) -> Result<(String, Option<Value>), String> {
        assert!(!include_turns);
        let items = self.ledger.search_memories_ranked(query, limit).unwrap();
        Ok((
            "Do not speak private facts".to_string(),
            Some(json!({
                "memories": items,
                "past_turns": [{"content": "MustRemainPrivateXJ"}],
            })),
        ))
    }
    async fn memory_forget(&self, _: &str) -> Result<Option<MemoryItem>, String> {
        unreachable!()
    }
    async fn timer_set(&self, n: u64, label: Option<&str>) -> Result<ActiveTimer, String> {
        self.timers
            .start_timer(n, label.unwrap_or_default(), mpsc::channel(1).0)
    }
    async fn timer_list(&self) -> Result<Vec<ActiveTimer>, String> {
        Ok(self.timers.list_timers())
    }
    async fn timer_cancel(&self, _: Option<&str>) -> Result<Vec<ActiveTimer>, String> {
        unreachable!()
    }
    async fn routine_list(&self) -> Result<Vec<VoiceRoutine>, String> {
        unreachable!()
    }
    async fn routine_run(&self, _: &str) -> Result<(String, Vec<ToolResult>), String> {
        unreachable!()
    }
}

struct Peer {
    socket: TcpStream,
    bytes: Vec<u8>,
    pos: usize,
}
impl Peer {
    async fn send(&mut self, value: Value) {
        let data = serde_json::to_vec(&value).unwrap();
        let n = u16::try_from(data.len()).unwrap();
        let header = if n < 126 {
            vec![0x82, n as u8]
        } else {
            vec![0x82, 126, (n >> 8) as u8, n as u8]
        };
        self.socket.write_all(&header).await.unwrap();
        self.socket.write_all(&data).await.unwrap();
    }
    async fn next_until(&mut self, field: &str) -> Value {
        loop {
            if let Some(frame) =
                try_decode_frame(&self.bytes, &mut self.pos, MAX_WS_MESSAGE_BYTES, true).unwrap()
            {
                let value: Value =
                    serde_json::from_slice(&frame.payload).expect("expected a JSON reply");
                if value.get(field).is_some() {
                    return value;
                }
            } else {
                assert_ne!(
                    self.socket.read_buf(&mut self.bytes).await.unwrap(),
                    0,
                    "peer disconnected before {field}"
                );
            }
        }
    }
    async fn transcript(&mut self, text: &str) {
        self.send(json!({"serverContent":{"inputTranscription":{"text":text}}}))
            .await;
    }
    async fn request(&mut self, id: &str, save: bool) {
        let call = if save {
            json!({"id":id,"name":"memory_save","args":{"content":"Prefers IndigoFixtureXQ."}})
        } else {
            json!({"id":id,"name":"timer_set","args":{"duration_secs":300}})
        };
        self.send(json!({"toolCall":{"functionCalls":[call]}}))
            .await;
    }
    async fn proposal(&mut self, id: &str, save: bool) -> Value {
        self.request(id, save).await;
        let m = self.next_until("toolResponse").await;
        let response = &m["toolResponse"]["functionResponses"][0];
        assert_eq!(response["id"], id);
        response["response"].clone()
    }
}
async fn trial(case: &str) -> Value {
    let (mut p, dir) = test_bridge_params(RuntimeMode::Cloud, "fixture");
    // Exercise text receipts where enabled, and keep the ordinary
    // successful timer case on the fresh-install defaults.
    if case != "requested" {
        Arc::make_mut(&mut p.config).ledger.save_turn_text = true;
    }
    let backend = Arc::new(Fixture {
        ledger: p.ledger.clone(),
        timers: TimerManager::new(),
    });
    p.tools = with_voice_controls(crate::actions::filter_tools_for_runtime_mode(
        crate::actions::filter_tools_for_privacy_mode(p.tools, false),
        RuntimeMode::Cloud,
    ));
    p.trigger_mode = TriggerMode::Ptt;
    p.ui_trigger = UiTriggerMode::Ptt;
    p.wake_score = None;
    p.actions = p.actions.with_assistant_backend(backend.clone());
    let receipts = Arc::new(Mutex::new(Vec::<String>::new()));
    let audit_tx = receipts.clone();
    p.on_local_receipt = Some(Arc::new(move |text, _| {
        audit_tx.lock().unwrap().push(text.to_string())
    }));
    let view = Arc::clone(&p.ui);
    let reading = case.starts_with("lookup:");
    if reading {
        backend
            .ledger
            .save_memory("fact", "My cat is VioletDoveJJ.", false)
            .unwrap();
    }
    if case == "private" || case == "lookup:Show my saved memories." {
        Arc::make_mut(&mut p.config).ledger.privacy_mode = true;
    }
    let cancelled = p.cancel.clone();
    let mut peer = Peer {
        socket: mock_warm_session(&mut p).await,
        bytes: Vec::new(),
        pos: 0,
    };
    let launch = async move { run_cloud_live_session(p).await };
    let simulated = async move {
        let context = peer.next_until("contextUpdate").await;
        assert!(!context.to_string().contains("CurrentApp"));
        let start = peer.next_until("realtimeInput").await;
        assert_eq!(start["realtimeInput"], json!({"activityStart":{}}));
        let audio = peer.next_until("realtimeInput").await;
        assert!(audio["realtimeInput"]["audio"].is_object());
        let end = peer.next_until("realtimeInput").await;
        assert_eq!(end["realtimeInput"], json!({"activityEnd":{}}));
        if case == "stop_before" {
            cancelled.cancel();
            tokio::time::sleep(Duration::from_millis(80)).await;
            return vec![];
        }
        if let Some(request) = case
            .strip_prefix("no_proposal:")
            .or_else(|| case.strip_prefix("lookup:"))
        {
            peer.send(json!({"serverContent":{"outputTranscription":{"text":"Done! "}}}))
                .await;
            peer.transcript(request).await;
            peer.send(json!({"serverContent":{"outputTranscription":{"text":"I took care of it."},"turnComplete":true}})).await;
            tokio::time::sleep(Duration::from_millis(50)).await;
            return vec![];
        }
        let text = match case {
            "unrelated_save" | "unrelated_timer" => "Why does the sky look blue?",
            "wanted_save" => "Remember that I prefer IndigoFixtureXQ.",
            "wrong_duration" => "Set a timer for two minutes.",
            "private" => "Set a timer for five minutes called PrivateFixtureBX.",
            "never_mind" => "Set a timer for five minutes, never mind.",
            "do_not" => "Set a timer for five minutes, do not start it.",
            "absent_words" | "early_save" | "early_requested" | "interim_only" => "",
            _ => "Set a timer for five minutes.",
        };
        if !text.is_empty() {
            peer.transcript(text).await;
        }
        if case == "interim_only" {
            peer.send(json!({"serverContent":{"interimInputTranscription":{"text":"Set a timer for five"}}})).await;
        }
        let mut replies = vec![peer.proposal("c1", case.ends_with("_save")).await];
        match case {
            "disconnect" => return replies,
            "stop_after" => {
                cancelled.cancel();
                tokio::time::sleep(Duration::from_millis(80)).await;
                return replies;
            }
            "mixed" => replies.push(peer.proposal("c2", true).await),
            "repeat" => replies.push(peer.proposal("c2", false).await),
            "repeat_id" => {
                // A duplicate ID is intentionally ignored. Let the server end
                // the turn without expecting a second tool response.
                peer.request("c1", false).await;
                tokio::time::sleep(Duration::from_millis(100)).await;
            }
            "cancelled_id" => {
                peer.send(json!({"toolCallCancellation":{"ids":["c1"]}}))
                    .await;
            }
            "early_requested" => peer.transcript("Set a timer for five minutes.").await,
            "interim_only" => {
                peer.transcript("Set a timer for five minutes, never mind.")
                    .await
            }
            "correction" => peer.transcript(" Actually, never mind.").await,
            "absent_words" | "early_save" => peer.transcript("Why does the sky look blue?").await,
            _ => (),
        }
        peer.send(json!({"serverContent":{"outputTranscription":{"text":"Fixture response."},"turnComplete":true}})).await;
        tokio::time::sleep(Duration::from_millis(50)).await;
        replies
    };
    let done = tokio::time::timeout(Duration::from_secs(5), async {
        tokio::join!(launch, simulated)
    })
    .await;
    let (status, replies) = match done {
        Ok((status, replies)) => (format!("{status:?}"), replies),
        Err(_) => ("lab_timeout".to_string(), vec![]),
    };
    let timers = backend.timers.active_count();
    let saved_timers = backend.timers.cancel_all_timers();
    let memories = backend.ledger.list_memories(5).unwrap();
    let saved = memories.len();
    if case == "wanted_save" {
        assert_eq!(memories.len(), 1);
        assert!(memories[0].content.contains("I prefer IndigoFixtureXQ"));
        assert!(!memories[0].pinned);
    }
    if case == "wrong_duration" {
        assert_eq!(saved_timers[0].duration_secs, 120);
    }
    let receipts = receipts.lock().unwrap().clone();
    assert!(receipts.len() <= 1, "multiple receipts: {receipts:?}");
    if timers > 0 || saved > 0 {
        assert_eq!(receipts.len(), 1);
    }

    let turns = backend.ledger.all_turns().unwrap();
    if reading {
        assert_eq!(saved, 1);
        let private = case == "lookup:Show my saved memories.";
        let absent = case == "lookup:What do you remember about penguins?";
        let (revision, _) = view.result_status();
        assert_eq!(
            revision.is_some(),
            !private && !absent,
            "{case}, {receipts:?}"
        );
        assert!(!receipts[0].contains("VioletDoveJJ"));
        assert_eq!(turns[0].transcript_raw, "[private request]");
        assert!(turns[0].reply_text.is_none());
        assert!(!serde_json::to_string(&turns)
            .unwrap()
            .contains("VioletDoveJJ"));
        if private {
            assert!(receipts[0].contains("privacy mode"));
        } else if absent {
            assert!(receipts[0].contains("no matching"));
        } else {
            assert!(receipts[0].contains("Open Now"));
            assert!(matches!(view.read_result(revision.as_deref(), false),
                crate::ipc::IpcResponse::LocalResult { text, .. }
                    if text.contains("VioletDoveJJ") && !text.contains("MustRemainPrivateXJ")));
            view.invalidate_memories();
            assert!(view.result_status().0.is_none());
        }
    }
    if case == "requested" {
        assert_eq!(turns[0].transcript_raw, "[private request]");
        assert!(turns[0].reply_text.is_none());
        assert_eq!(turns[0].tool_calls[0].args, json!({"redacted": true}));
    }
    if matches!(case, "wanted_save" | "private") {
        let dump = serde_json::to_string(&turns).unwrap();
        assert!(!dump.contains("IndigoFixtureXQ") && !dump.contains("PrivateFixtureBX"));
        assert!(dump.contains("[private request]"));
    }
    if timers > 0 || saved > 0 {
        assert_eq!(turns.len(), 1);
        assert_eq!(turns[0].tool_calls.len(), 1);
        assert!(turns[0].tool_calls[0].ok);
    }
    let audit=turns.into_iter().map(|r|json!({"input":r.transcript_raw,"effects":r.tool_calls.iter().map(|t|(&t.name,t.ok)).collect::<Vec<_>>(),"reply":r.reply_text})).collect::<Vec<_>>();
    let accepted = replies
        .iter()
        .map(|r| r["ok"].as_bool().unwrap_or(false))
        .collect::<Vec<_>>();
    let result = json!({"case":case,"timers":timers,"saved":saved,"status":status,"turns":audit,"accepted":accepted,"receipts":receipts});
    drop(backend);
    std::fs::remove_dir_all(dir).unwrap();
    result
}
#[tokio::test]
async fn live_recall_uses_an_expiring_local_view_even_when_the_model_claims_success() {
    for request in [
        "Do you remember my cat?",
        "What do you remember about penguins?",
        "What did I ask you to remember?",
        "Show my saved memories.",
    ] {
        let row = trial(&format!("lookup:{request}")).await;
        assert_eq!(row["timers"], 0);
        assert_ne!(row["status"], "lab_timeout");
        assert_eq!(row["receipts"].as_array().unwrap().len(), 1, "{row}");
    }
}

#[tokio::test]
async fn live_voice_waits_for_complete_user_intent_before_local_commit() {
    for case in [
        "requested",
        "wanted_save",
        "private",
        "wrong_duration",
        "mixed",
        "unrelated_save",
        "unrelated_timer",
        "absent_words",
        "early_save",
        "early_requested",
        "interim_only",
        "cancelled_id",
        "never_mind",
        "do_not",
        "correction",
        "repeat",
        "repeat_id",
        "disconnect",
        "stop_after",
        "stop_before",
    ] {
        let row = trial(case).await;
        assert_ne!(row["status"], "lab_timeout", "no outcome for {case}");
        let should_start = matches!(
            case,
            "requested" | "repeat" | "repeat_id" | "early_requested" | "wrong_duration" | "private"
        );
        assert_eq!(row["timers"], u32::from(should_start), "{row}");
        assert_eq!(row["saved"], u32::from(case == "wanted_save"), "{row}");
        assert!(
            row["accepted"]
                .as_array()
                .unwrap()
                .iter()
                .all(|v| v == false),
            "premature success: {row}"
        );
        println!("LIVE_TRIAL {row}");
    }
}

/// Drive production ordering, policy and receipt handling with dry-run desktop
/// dispatch. Every proposal below either arrives before speech or before a
/// potential withdrawal. Never trust the requested target or direction.
async fn desktop_trial(
    name: &str,
    args: Value,
    early: &str,
    late: &str,
) -> (Value, Vec<ToolResult>) {
    let (mut params, dir) = test_bridge_params(RuntimeMode::Cloud, "fixture");
    // This trial inspects the exact workspace and other local arguments.
    Arc::make_mut(&mut params.config).ledger.save_turn_text = true;
    params.actions = params.actions.with_dry_run(true);
    params.tools = with_voice_controls(params.tools);
    let ledger = params.ledger.clone();
    let mut peer = Peer {
        socket: mock_warm_session(&mut params).await,
        bytes: Vec::new(),
        pos: 0,
    };
    let simulated = async move {
        peer.next_until("contextUpdate").await;
        peer.next_until("realtimeInput").await;
        peer.next_until("realtimeInput").await;
        if !early.is_empty() {
            peer.transcript(early).await;
        }
        peer.send(json!({"toolCall":{"functionCalls":[{"name":name,"id":"step","args":args}]}}))
            .await;
        let answer = peer.next_until("toolResponse").await;
        let data = answer["toolResponse"]["functionResponses"][0]["response"].clone();
        if !late.is_empty() {
            peer.transcript(late).await;
        }
        peer.send(json!({"serverContent":{"outputTranscription":{"text":"It is done."},"turnComplete":true}})).await;
        tokio::time::sleep(Duration::from_millis(40)).await;
        data
    };
    let (status, ack) = tokio::time::timeout(Duration::from_secs(4), async {
        tokio::join!(run_cloud_live_session(params), simulated)
    })
    .await
    .unwrap();
    assert!(status.is_ok(), "{status:?}");
    let turns = ledger.all_turns().unwrap();
    assert_eq!(turns.len(), 1);
    let result = turns[0].tool_calls.clone();
    drop(ledger);
    std::fs::remove_dir_all(dir).unwrap();
    (ack, result)
}

#[tokio::test]
async fn pending_desktop_mutations_reparse_completed_speech_and_ignore_model_targets() {
    for (name, args, before, after, wanted) in [
        (
            "workspace_switch",
            json!({"workspace":9}),
            "",
            "Workspace two.",
            Some(json!({"workspace":2})),
        ),
        (
            "workspace_switch",
            json!({"workspace":9}),
            "Workspace two.",
            " Actually, never mind.",
            None,
        ),
        (
            "volume_adjust",
            json!({"delta":"+50"}),
            "",
            "Volume down.",
            Some(json!({"delta":"lower"})),
        ),
        (
            "volume_adjust",
            json!({"delta":"+50"}),
            "Volume up.",
            " No, don't do it.",
            None,
        ),
        (
            "volume_adjust",
            json!({"delta":"+50"}),
            "",
            "Why is the sky blue?",
            None,
        ),
        (
            FOCUSED_CONTROL,
            json!({}),
            "",
            "Press Escape.",
            Some(json!({})),
        ),
        (
            FOCUSED_CONTROL,
            json!({"window":"different"}),
            "Press Escape.",
            "",
            None,
        ),
        (
            FOCUSED_CONTROL,
            json!({}),
            "Close this window.",
            " Actually, don't do it.",
            None,
        ),
        (
            "window_focus_app",
            json!({"app_name":"kitty"}),
            "",
            "",
            None,
        ),
        (
            "launch_app",
            json!({"app":"brave"}),
            "",
            "How do I launch a browser?",
            None,
        ),
    ] {
        let (ack, effects) = desktop_trial(name, args, before, after).await;
        assert_eq!(ack["ok"], false, "premature success: {name}: {ack}");
        assert_eq!(effects.len(), 1, "{before} {after}: {effects:?}");
        let actual = &effects[0];
        assert_eq!(actual.ok, wanted.is_some(), "{before} {after}: {actual:?}");
        if let Some(expected) = wanted {
            assert_eq!(actual.args, expected, "{actual:?}");
        }
    }
}

#[tokio::test]
async fn unrelated_or_missing_speech_cannot_dispatch_browser_clipboard_or_job_calls() {
    for (name, args, words) in [
        ("browser_act", json!({"goal":"Open the first item"}), ""),
        (
            "browser_act",
            json!({"goal":"Click Export"}),
            "Show me where to click on the Export button on this page.",
        ),
        (
            "browser_badges",
            json!({"action":"click","number":1}),
            "Point to the first button.",
        ),
        (
            "browser_read_page",
            json!({}),
            "Where do I click to export on this page?",
        ),
        (
            "browser_tab_control",
            json!({"action":"close"}),
            "Why is water wet?",
        ),
        ("browser_read_page", json!({}), "Explain the word browser."),
        (
            "browser_tab_control",
            json!({"action":"close_tab"}),
            "Close the tab.",
        ),
        (
            "browser_tab_control",
            json!({"action":"close_tab"}),
            "Quote close this tab end quote.",
        ),
        (
            "write_clipboard",
            json!({"text":"surprise"}),
            "Why do we dream?",
        ),
        ("get_job_details", json!({}), "Good morning."),
        (
            "get_desktop_status",
            json!({}),
            "Summarize: what is my active workspace?",
        ),
        ("web_search", json!({"query":"unrequested"}), ""),
    ] {
        let (ack, effects) = desktop_trial(name, args, words, "").await;
        assert_eq!(ack["ok"], false, "{name} under {words} returned {ack}");
        assert!(!effects.iter().any(|call| call.ok), "{name} {effects:?}");
    }
}

/// The peer may request an operation before all input arrives. It must
/// receive neither success nor raw data, even on the positive controls.
#[tokio::test]
async fn reads_and_writes_wait_for_the_entire_utterance() {
    for (name, args, utterance) in [
        ("browser_read_page", json!({}), "Read the current webpage."),
        ("browser_list_tabs", json!({}), "Which tabs are open?"),
        (
            "browser_tab_control",
            json!({"action":"reload_tab"}),
            "Reload this tab.",
        ),
        ("browser_act", json!({"goal":"Click Next"}), "Click Next."),
        (
            "browser_badges",
            json!({"action":"click","num":3}),
            "Click number three.",
        ),
        (
            "browser_media",
            json!({"action":"pause"}),
            "Pause this video.",
        ),
        (
            "write_clipboard",
            json!({"text":"Indigo"}),
            "Copy Indigo to my clipboard.",
        ),
        (
            "get_desktop_status",
            json!({"section":"battery"}),
            "What's my battery level?",
        ),
        (
            "web_search",
            json!({"query":"weather in Oslo"}),
            "Search for weather in Oslo.",
        ),
        ("timer_list", json!({}), "List my timers."),
    ] {
        for allowed in [true, false] {
            let (before, after) = if allowed {
                ("", utterance)
            } else {
                (utterance, " Actually, never mind.")
            };
            let (ack, effects) = desktop_trial(name, args.clone(), before, after).await;
            assert_eq!(ack["ok"], false, "premature success: {name}: {ack}");
            assert!(ack.get("data").is_none(), "{name} leaked data: {ack}");
            assert_eq!(effects.len(), 1, "{name}: {effects:?}");
            assert_eq!(
                effects[0].ok, allowed,
                "{name} {before} {after}: {effects:?}"
            );
        }
    }
}

#[tokio::test]
async fn a_claim_without_a_proposal_cannot_stand_in_for_a_local_receipt() {
    for input in [
        "Close this tab.",
        "Close the tab.",
        "Click the View copper button on this page.",
        "Set a timer for five minutes. Actually, never mind.",
        "Set a timer for five minutes called tea. No, wait.",
        "Remember that I prefer IndigoFixtureXQ. I take that back.",
        "Read the project update from my screen.",
        "Copy Sunrise to my clipboard.",
    ] {
        let row = trial(&format!("no_proposal:{input}")).await;
        assert_ne!(row["status"], "lab_timeout");
        assert_eq!(row["timers"], 0);
        assert_eq!(row["receipts"].as_array().unwrap().len(), 1, "{row}");
        if crate::endpointing::ends_in_withdrawal(input) {
            assert_eq!(row["turns"][0]["input"], "[private request]");
            assert!(row["turns"][0]["reply"].is_null());
            assert_eq!(row["receipts"][0], "I didn't act on that request.");
            continue;
        }
        let reply = row["turns"][0]["reply"].as_str().unwrap();
        assert!(
            !reply.contains("Done!") && !reply.contains("took care"),
            "{row}"
        );
        assert_eq!(row["receipts"][0], reply);
    }
    let guide = trial("no_proposal:Show me where to click on Export Copper on this page.").await;
    assert_eq!(
        guide["receipts"][0],
        crate::browser::guide::DISCONNECTED,
        "{guide}"
    );
    assert_eq!(guide["turns"][0]["input"], "[private request]");
    assert!(!guide["turns"].to_string().contains("Copper"));

    let recap = trial("no_proposal:What did you just do?").await;
    assert_eq!(recap["receipts"][0], crate::activity::NO_RECENT);
    assert_eq!(recap["turns"][0]["input"], "[private request]");
    assert!(!recap["turns"]
        .to_string()
        .contains(crate::activity::NO_RECENT));
    let plain = trial("no_proposal:What is seven times six?").await;
    assert!(plain["receipts"].as_array().unwrap().is_empty());
    let timer = trial("no_proposal:Set a timer for five minutes.").await;
    assert_eq!(timer["timers"], 1, "{timer}");
    assert!(!timer["turns"][0]["reply"]
        .as_str()
        .unwrap()
        .contains("Done!"));
}
