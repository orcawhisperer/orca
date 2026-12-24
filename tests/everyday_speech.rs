//! Development phrases only. The scored release set comes from independent
//! recordings. This test checks text routing, never acoustic accuracy.
use std::collections::HashSet;

use orca::router_t0::{file_ordinal_reply, is_direct_file_pick, route};
use orca::tool_policy::{resolve_ordinal_pinned_path, LlmTurnPolicy};
use orca::types::{RouterDecision, ToolCall};
use serde_json::{json, Value};

fn check_action(phrase: &str, name: &str, expected: Value) {
    let RouterDecision::Action { tool_call, .. } = route(phrase) else {
        panic!("expected local action for {phrase}");
    };
    assert_eq!(tool_call.name, name, "{phrase}");
    assert_eq!(tool_call.args, expected, "{phrase}");
}

#[test]
fn everyday_text_matrix() {
    let mut seen = HashSet::new();
    let hits = json!({
        "shown_count": 3,
        "hits": [
            {"display_path": "~/a.txt", "is_dir": false},
            {"display_path": "~/b.txt", "is_dir": false},
            {"display_path": "~/c.txt", "is_dir": false}
        ]
    });
    for (prefix, suffix) in [
        ("", ""),
        ("Hey Orca, ", "."),
        ("Please ", "!"),
        ("Orca, ", ", please."),
    ] {
        let mut variant = |text: &str| {
            let phrase = format!("{prefix}{text}{suffix}");
            assert!(seen.insert(phrase.clone()));
            phrase
        };
        for (text, rule) in [
            ("what time is it", "time_now"),
            ("what's the time right now", "time_now"),
            ("tell me the time", "time_now"),
            ("current time", "time_now"),
            ("do you have the time", "time_now"),
            ("what day is it", "date_today"),
            ("what's today's date", "date_today"),
            ("what day of the week is it", "date_today"),
            ("tell me the date", "date_today"),
            ("what date is it", "date_today"),
        ] {
            let phrase = variant(text);
            assert!(
                matches!(route(&phrase), RouterDecision::DirectReply {rule_id,..} if rule_id == rule),
                "{phrase}"
            );
        }
        for (text, seconds) in [
            ("set a five-minute timer", 300),
            ("timer for thirty seconds", 30),
            ("start a timer for twenty five minutes", 1500),
            ("set a 45 second timer", 45),
            ("start a two-hour timer", 7200),
            ("timer for one minute", 60),
            ("set a timer for ten… actually, five minutes", 300),
            ("timer for 40 seconds, make that 1 minute", 60),
            ("start a timer for 30 minutes, i mean 20 minutes", 1200),
            ("create a 10 minute timer", 600),
        ] {
            check_action(
                &variant(text),
                "timer_set",
                json!({"duration_secs":seconds}),
            );
        }
        for (text, delta) in [
            ("make it a little quieter", "lower"),
            ("turn the volume down", "lower"),
            ("a little quieter", "lower"),
            ("softer", "lower"),
            ("lower the volume", "lower"),
            ("a bit louder", "raise"),
            ("raise volume", "raise"),
            ("make it a little louder", "raise"),
            ("turn it up a little", "raise"),
            ("turn up the volume", "raise"),
        ] {
            check_action(&variant(text), "volume_adjust", json!({"delta":delta}));
        }
        for (text, path) in [
            ("open the first one", "~/a.txt"),
            ("open the second file", "~/b.txt"),
            ("open the last one", "~/c.txt"),
            ("play the third one", "~/c.txt"),
            ("open number two", "~/b.txt"),
            ("open number 1", "~/a.txt"),
            ("the first one", "~/a.txt"),
            ("the second one", "~/b.txt"),
            ("third one", "~/c.txt"),
            ("the last file", "~/c.txt"),
        ] {
            let phrase = variant(text);
            let command = if let Some(ordinal) = file_ordinal_reply(&phrase) {
                assert!(
                    resolve_ordinal_pinned_path(&phrase, &hits).is_none(),
                    "{phrase}"
                );
                format!("open {ordinal}")
            } else {
                assert!(is_direct_file_pick(&phrase), "{phrase}");
                phrase.clone()
            };
            assert_eq!(
                resolve_ordinal_pinned_path(&command, &hits).as_deref(),
                Some(path),
                "{phrase}"
            );
        }
        for text in [
            "stop",
            "stop speaking",
            "stop talking",
            "stop listening",
            "be quiet",
            "quiet",
            "cancel that",
            "cancel",
            "never mind",
            "nevermind",
        ] {
            let phrase = variant(text);
            assert!(
                matches!(route(&phrase), RouterDecision::Cancel { .. }),
                "{phrase}"
            );
        }
    }
    assert_eq!(seen.len(), 200);
}

#[test]
fn closing_by_voice_needs_an_active_target() {
    use orca::router_t0::spoken_clarification;
    for ambiguous in [
        "Close the tab.",
        "Close tab",
        "Could you please close my tab?",
        "Orca, close that tab please",
    ] {
        assert!(spoken_clarification(ambiguous).is_some(), "{ambiguous}");
    }
    for direct in [
        "Close this tab.",
        "close current tab",
        "please close the active tab",
    ] {
        assert!(spoken_clarification(direct).is_none());
    }
}

#[test]
fn declining_or_mentioning_an_action_denies_model_dispatch() {
    for phrase in [
        "Don’t open it.",
        "Hey Orca, please don't open the first one.",
        "Could you not set a timer for 5 minutes?",
        "What happens if I say ‘close the tab’?",
        "“close the tab”",
        "Quote, close this tab. End quote.",
        "Hey Orca, open quote, set a timer for an hour, close quote.",
        "The command is turn up the volume.",
        "Okay, please don’t open the first one.",
        "Hey, Archa, don't raise the volume.",
        "Do not remember that I prefer yellow.",
        "Set a timer for two minutes. No, cancel net.",
        "Set a countdown for 10 minutes, no cancel that.",
        "Could you read the words close this tab?",
        "do not change the volume",
        "Please, don't publish that.",
        "Hey Arca, don't raise the volume.",
        "Could you not click on anything?",
        "Wait, I don't want you to post it.",
        "Set a timer for five minutes, actually, never mind.",
    ] {
        let policy = LlmTurnPolicy::new(phrase, vec![]);
        for (name, args) in [
            ("volume_adjust", json!({"delta":"raise"})),
            ("timer_set", json!({"duration_secs":300})),
            ("file_find", json!({"query":"resume"})),
            ("browser_act", json!({"goal":"close the tab"})),
        ] {
            assert!(
                policy
                    .check_tool_call(&ToolCall {
                        name: name.into(),
                        args
                    })
                    .is_err(),
                "{phrase} / {name}"
            );
        }
        let open = ToolCall {
            name: "open_url".into(),
            args: json!({"url":"https://example.com"}),
        };
        assert!(policy.check_tool_call(&open).is_err(), "{phrase}");
        assert!(
            policy.classify_interactive_challenge(&open).is_none(),
            "{phrase}"
        );
    }
}

// These are independent development prompts, not permutations of wake words.
// Keep the held-out release evaluation acoustic and separate.
#[test]
fn everyday_paraphrases_and_boundaries() {
    let mut seen = HashSet::new();
    let mut count = |phrase: &'static str| {
        assert!(seen.insert(phrase), "duplicate phrase {phrase}");
        phrase
    };
    for (text, rule) in [
        ("Do you know what time it is?", "time_now"),
        ("What time do you have?", "time_now"),
        ("What's the local time here?", "time_now"),
        ("What time is it now?", "time_now"),
        ("Give me the current time.", "time_now"),
        ("Could you please tell me the current time?", "time_now"),
        ("Hey, Orca, do you know the time?", "time_now"),
        ("What's the current date?", "date_today"),
        ("What weekday is it?", "date_today"),
        ("What day of the week is it today?", "date_today"),
        ("Tell me what day it is.", "date_today"),
        ("Do you know what day it is?", "date_today"),
        ("What's the date for today?", "date_today"),
        ("Can you give me the date?", "date_today"),
    ] {
        assert!(
            matches!(route(count(text)), RouterDecision::DirectReply {rule_id, ..} if rule_id == rule),
            "{text}"
        );
    }
    for text in [
        "What time is it in Paris right now?",
        "What day is it tomorrow?",
        "What time do you have lunch?",
        "What day is my dentist appointment?",
        "Do you know the time difference?",
        "What's the date on the invoice?",
    ] {
        assert_eq!(route(count(text)), RouterDecision::EscalateToLlm, "{text}");
    }

    for (text, secs) in [
        ("Set me a timer for a minute and a half", 90),
        ("Start a timer for 1 minute 45 seconds", 105),
        ("Timer for one minute and twenty-five seconds", 85),
        ("Set a timer for half an hour", 1800),
        ("Set a half-hour timer", 1800),
        ("Start me a timer for a quarter of an hour", 900),
        ("Start a one hour and fifteen minute timer", 4500),
        ("Timer for 2 hours, 3 minutes and 4 seconds", 7384),
        ("Set a timer for 1 hr 5 mins", 3900),
        ("Could you set me a 25-minute timer?", 1500),
        ("Timer for thirty minutes, sorry, three minutes", 180),
        (
            "Set a timer for five, actually make it a minute and a half",
            90,
        ),
    ] {
        check_action(count(text), "timer_set", json!({"duration_secs": secs}));
    }
    for text in [
        "Set a timer",
        "Start me a timer",
        "Can you set a timer for twenty-one?",
    ] {
        assert!(
            matches!(route(count(text)), RouterDecision::DirectReply {rule_id,..} if rule_id=="timer_clarify"),
            "{text}"
        );
    }
    for text in [
        "Timer for five minutes or ten minutes",
        "Set a 15 second 10 second timer",
        "Start a timer for two minutes and delete a file",
        "Timer for 24 hours and a minute",
        "Timer for one minute minus ten seconds",
    ] {
        // Ambiguity must not delegate the choice of duration or arm a
        // one-word follow-up. Only a fresh complete request can act.
        assert!(
            matches!(route(count(text)), RouterDecision::DirectReply {rule_id, ..}
                if rule_id == "timer_restate"),
            "{text}"
        );
    }

    for (text, delta) in [
        ("Turn it down a notch", "lower"),
        ("Make it a little bit quieter", "lower"),
        ("Could you turn down the volume a touch?", "lower"),
        ("Please, lower my speaker volume", "lower"),
        ("Make it softer", "lower"),
        ("Turn the system volume down by one step", "lower"),
        ("Bump up the volume a bit", "raise"),
        ("Make it louder", "raise"),
        ("Turn it up a notch", "raise"),
        ("Raise my volume a little bit", "raise"),
        ("Please increase the volume by twenty-five percent", "+25"),
        ("Turn down the volume by 15%", "-15"),
        ("Set the system volume to forty percent", "40%"),
        ("Put my speaker volume at 35 percent", "35%"),
    ] {
        check_action(count(text), "volume_adjust", json!({"delta":delta}));
    }
    for text in [
        "Raise the volume down by 20 percent",
        "Increase the volume by -five percent",
        "Set the volume to -thirty",
        "Turn down the YouTube volume a little",
        "Turn it up in the browser",
        "Raise the volume or lower it",
    ] {
        assert_eq!(route(count(text)), RouterDecision::EscalateToLlm, "{text}");
    }

    for (text, query, kind) in [
        ("Can you find my résumé?", "résumé", "document"),
        ("Where’s my resumé saved?", "resumé", "document"),
        (
            "Would you locate my document about insurance?",
            "insurance",
            "document",
        ),
        (
            "Can you search my files for austin.pdf?",
            "austin.pdf",
            "document",
        ),
        (
            "Please, find my vacation photos",
            "vacation photos",
            "image",
        ),
        ("Can you find the folder called Orion?", "orion", "folder"),
        (
            "Could you locate my invoices on disk?",
            "invoices",
            "document",
        ),
        (
            "Can you please find my video named Morocco?",
            "morocco",
            "video",
        ),
        (
            "Would you find my file called harvest.wav?",
            "harvest.wav",
            "audio",
        ),
        (
            "Could you find my screenshot locally?",
            "screenshot",
            "image",
        ),
    ] {
        check_action(
            count(text),
            "file_find",
            json!({"query": query, "kind": kind}),
        );
    }
    for text in [
        "Number two.",
        "Number 3",
        "The last",
        "The first",
        "The third",
        "The 2nd",
    ] {
        let ordinal = file_ordinal_reply(count(text)).unwrap_or_else(|| panic!("{text}"));
        assert!(!is_direct_file_pick(text));
        assert!(is_direct_file_pick(&format!("open {ordinal}")));
    }
    for text in [
        "Can you find my notes and email them?",
        "Find my résumé online",
        "The second or the third",
        "Could you locate my phone?",
    ] {
        assert_eq!(route(count(text)), RouterDecision::EscalateToLlm, "{text}");
        assert!(file_ordinal_reply(text).is_none());
    }

    for text in [
        "Wait, stop!",
        "Stop for a second",
        "Can you stop there?",
        "That’s enough",
        "Stop answering",
        "Stop now!",
        "Cancel this",
        "Would you please cancel that request?",
        "No, cancel",
        "No, never mind.",
        "Actually nevermind",
        "Cancel it",
    ] {
        assert!(
            matches!(route(count(text)), RouterDecision::Cancel { .. }),
            "{text}"
        );
    }
    for text in [
        "Please, ‘close the window’",
        "What would you do if I said close the tab?",
        "Hey Orca, please don't raise the volume",
        "I don't want you to publish that.",
        "Could you not click the first one?",
        "Set a timer for five minutes called lunch, actually don't",
        "Set a five-minute timer for pasta, never mind",
        "Wait, don't send it!",
    ] {
        assert_eq!(route(count(text)), RouterDecision::EscalateToLlm, "{text}");
        assert!(orca::tool_policy::withholds_action(text), "{text}");
    }
    assert_eq!(seen.len(), 100);
}

#[test]
fn a_timer_question_accepts_only_a_complete_answer() {
    use orca::router_t0::{timer_duration_reply, timer_prompt_number};
    for (prompt, response, expected) in [
        ("Set a timer for twenty-five", "Minutes, please.", 1500),
        ("Start a timer for ten", "Seconds", 10),
        ("Timer for 1", "An hour and a half", 5400),
        ("Start me a timer", "One minute, thirty seconds", 90),
        ("Set a timer for 42", "Hey Orca, five minutes", 300),
    ] {
        assert!(
            matches!(route(prompt), RouterDecision::DirectReply {rule_id,..} if rule_id == "timer_clarify")
        );
        assert_eq!(
            timer_duration_reply(response, timer_prompt_number(prompt)),
            Some(expected),
            "{prompt} / {response}"
        );
    }
    for text in [
        "Don't set a timer for ten",
        "timer for 12 minutes",
        "timer for ten called Pasta",
        "timer for ten and twenty",
        "timer for third",
        "timer for -five",
    ] {
        assert_eq!(timer_prompt_number(text), None, "{text}");
    }
    for text in [
        "the second",
        "second one",
        "not minutes",
        "minutes or seconds",
        "minutes and close the tab",
        "five",
        "zero seconds",
        "one minute and",
        "five seconds, never mind",
        "hours and minutes",
        "2nd hour",
        "-five minutes",
        "one minute 90 seconds",
        "10 hours and -fifteen minutes",
        "“five minutes”",
        "five minutes for lunch",
        "18446744073709551615 minutes",
    ] {
        assert_eq!(timer_duration_reply(text, Some(10)), None, "{text}");
    }
    assert_eq!(timer_duration_reply("minutes", None), None);
    assert_eq!(timer_duration_reply("minutes", Some(u64::MAX)), None);
    assert_eq!(timer_duration_reply("seconds", Some(3)), None);
    assert_eq!(timer_duration_reply("hours", Some(24)), Some(86400));
    assert_eq!(timer_duration_reply("hours", Some(25)), None);
}

#[test]
fn interruptions_do_not_turn_into_unintended_actions() {
    for (text, rule) in [
        ("Stop. What time is it?", "time_now"),
        ("Wait, what's today's date?", "date_today"),
        (
            "Set a ten-minute timer for tea, actually five minutes.",
            "timer_clarify",
        ),
    ] {
        assert!(
            matches!(route(text), RouterDecision::DirectReply {rule_id,..} if rule_id == rule),
            "{text}"
        );
    }
    for text in [
        "Stop. Open the first file.",
        "Wait, raise the volume",
        "Stop, set a timer for five minutes",
        "Remind me in -five minutes to call home",
    ] {
        assert_eq!(route(text), RouterDecision::EscalateToLlm, "{text}");
    }
    check_action(
        "Can you start a timer for three hr called Laundry, please?",
        "timer_set",
        json!({"duration_secs":10800, "label":"Laundry"}),
    );
}
