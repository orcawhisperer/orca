//! Derive a small tool menu from the current request, independently of model
//! output. Use this both when advertising tools and before approving a call.
//! Existing checks still bind arguments, targets, taint, risk and capabilities.
use std::collections::HashSet;

use super::{outcomes::Expected, requested_screen_target, withholds_action, TOOL_REGISTRY};

/// Keep pasted text and quoted examples out of permission decisions. The text
/// remains available to the answer model, in a separate data field. This is
/// intentionally conservative for an unmatched opening delimiter.
#[derive(Debug, serde::Serialize)]
pub(crate) struct QuotedRequest<'a> {
    pub(crate) excerpts: Vec<&'a str>,
    pub(crate) instruction: String,
}

pub(crate) fn quoted_request(text: &str) -> Option<QuotedRequest<'_>> {
    let mut excerpts = vec![];
    let mut instruction = String::new();
    let mut rest = text;
    let mut offset = 0;
    while let Some((i, ch)) = rest[offset..].char_indices().find(|(_, c)| {
        matches!(
            c,
            '"' | '\'' | '“' | '‘' | '`' | '«' | '「' | '『' | '\n' | ':'
        )
    }) {
        let i = i + offset;
        let (prefix, tail) = rest.split_at(i);
        offset = i + ch.len_utf8();
        if ch == '\''
            && prefix
                .chars()
                .next_back()
                .is_some_and(|v| v.is_alphanumeric())
        {
            continue;
        }
        let (open, close) = match ch {
            '\n' => ("\n", ""),
            ':' if tail[1..].starts_with(char::is_whitespace) => (":", ""),
            ':' => continue,
            '`' if tail.starts_with("```") => ("```", "```"),
            '`' => ("`", "`"),
            '“' => ("“", "”"),
            '‘' => ("‘", "’"),
            '«' => ("«", "»"),
            '「' => ("「", "」"),
            '『' => ("『", "』"),
            '\'' => ("'", "'"),
            _ => ("\"", "\""),
        };
        let body = &tail[open.len()..];
        let end = if close.is_empty() {
            None
        } else {
            body.match_indices(close)
                .find(|(idx, _)| {
                    !(matches!(close, "'" | "’")
                        && body[idx + close.len()..].starts_with(char::is_alphanumeric))
                })
                .map(|(idx, _)| idx)
        };
        let (excerpt, next) = match end {
            Some(idx) => (&body[..idx], &body[idx + close.len()..]),
            None => (body, ""),
        };
        instruction.push_str(prefix);
        excerpts.push(excerpt);
        instruction.push_str(&format!(" [excerpt {}] ", excerpts.len()));
        rest = next;
        offset = 0;
        if rest.is_empty() {
            break;
        }
    }
    if excerpts.is_empty() {
        return None;
    }
    instruction.push_str(rest);
    Some(QuotedRequest {
        excerpts,
        instruction,
    })
}

#[derive(Debug, Clone, Default)]
pub struct RequestScope {
    names: HashSet<&'static str>,
    pub(crate) expected: Option<Expected>,
    desktop_section: Option<&'static str>,
}

impl RequestScope {
    pub fn new(input: &str, remote: bool) -> Self {
        let mut scope = Self::default();
        if input.trim().is_empty()
            || withholds_action(input)
            || crate::memory_intent::personal_memory_request(input).is_some()
            || crate::guide::request(input).is_some()
            || crate::discourse::answer_followup(input)
        {
            return scope;
        }
        let split = quoted_request(input);
        let instruction = split.as_ref().map_or(input, |req| req.instruction.as_str());
        let lower = instruction.to_lowercase().replace('’', "'");
        let words: Vec<_> = lower
            .split(|c: char| !c.is_alphanumeric() && c != '\'')
            .filter(|s| !s.is_empty())
            .collect();
        let mut command = words.as_slice();
        loop {
            command = match command {
                ["please" | "actually" | "kindly", tail @ ..]
                | ["could" | "can" | "would" | "will", "you", tail @ ..] => tail,
                _ => break,
            };
        }
        let Some(verb) = command.first() else {
            return scope;
        };
        let starts = |verbs: &[&str]| verbs.contains(verb);
        let has = |values: &[&str]| command.iter().any(|s| values.contains(s));
        let about = |seq: &[&str]| command.windows(seq.len()).any(|w| w == seq);
        // Naming a feature, asking for instructions or discussing a
        // hypothetical grants no permission to inspect the user's state.
        if starts(&[
            "define", "imagine", "suppose", "pretend", "quote", "compare", "if",
        ]) || matches!(
            command,
            [
                "how",
                "do" | "would" | "can" | "should" | "could",
                "i" | "we" | "you",
                ..
            ] | ["how", "to", ..]
                | [
                    "what" | "what's",
                    "if" | "would" | "could" | "does" | "do",
                    ..
                ]
                | ["what" | "what's", "a" | "an", ..]
                | ["what" | "which", "is", "a" | "an", ..]
        ) && !about(&["what", "did", "i", "copy"])
            && !about(&["what", "do", "you", "see"])
            && !about(&["what", "does", "this"])
            || about(&["the", "word"])
            || about(&["the", "phrase"])
            || about(&["an", "example", "of"])
            || about(&["mean", "in", "english"])
        {
            return scope;
        }
        let inspect_verb = starts(&[
            "list", "which", "show", "check", "what", "what's", "any", "are", "is", "tell", "give",
            "get", "do", "how", "report", "read", "find",
        ]);
        let current = has(&[
            "my",
            "our",
            "current",
            "active",
            "now",
            "running",
            "open",
            "remaining",
            "left",
        ]) || about(&["do", "i", "have"]);
        let list = inspect_verb
            && (current
                || starts(&["check", "show", "list", "any", "read", "get"])
                || about(&["are", "there"]));
        let action = !starts(&[
            "why",
            "how",
            "explain",
            "describe",
            "define",
            "compare",
            "translate",
            "write",
            "draft",
            "imagine",
            "suppose",
            "pretend",
            "quote",
            "what",
            "which",
            "when",
            "who",
            "where",
            "tell",
            "if",
            "is",
            "does",
            "are",
        ]) && !has(&[
            "don't",
            "dont",
            "never",
            "not",
            "without",
            "avoid",
            "hypothetically",
        ]);
        let launch = action
            && !about(&["show", "me", "how"])
            && !about(&["show", "me", "why"])
            && starts(&[
                "open", "visit", "go", "navigate", "load", "launch", "bring", "show", "take",
            ]);
        let page = has(&[
            "page", "webpage", "website", "site", "browser", "chrome", "tab", "tabs", "url", "link",
        ]);
        let on_page =
            page || lower.contains("://") || has(&["youtube", "github", "wikipedia", "google"]);
        let interact = action
            && (starts(&[
                "click", "tap", "type", "fill", "select", "choose", "submit", "press", "scroll",
                "check", "uncheck",
            ]) || (on_page
                && (launch || starts(&["search", "find", "look", "choose", "play", "sign"]))));
        let playback = action
            && starts(&[
                "play",
                "watch",
                "pause",
                "resume",
                "skip",
                "stop",
                "mute",
                "unmute",
                "seek",
                "rewind",
                "set",
                "turn",
                "raise",
                "lower",
                "fullscreen",
                "exit",
                "toggle",
                "make",
                "put",
                "close",
            ])
            && has(&[
                "play",
                "music",
                "song",
                "track",
                "video",
                "player",
                "youtube",
                "fullscreen",
                "playback",
                "podcast",
                "spotify",
            ]);
        let files = has(&[
            "file",
            "files",
            "folder",
            "folders",
            "document",
            "documents",
            "note",
            "notes",
            "downloads",
            "pdf",
            "pdfs",
            "directory",
        ]) || lower.contains("~/");
        let job = has(&[
            "job",
            "jobs",
            "task",
            "tasks",
            "agent",
            "worktree",
            "diff",
            "repository",
            "repo",
            "codebase",
            "project",
            "build",
            "tests",
        ]);
        let timer = has(&["timer", "timers", "countdown"])
            || about(&["keep", "track"])
            || about(&["count", "down"])
            || about(&["time", "the", "next"]);
        let volume = has(&[
            "volume", "sound", "louder", "quieter", "softer", "mute", "unmute",
        ]);
        let search = has(&[
            "web", "internet", "online", "latest", "current", "today", "today's", "news",
            "weather", "forecast", "prices", "score", "scores", "sources",
        ]) || starts(&["google", "search"])
            || about(&["look", "up"])
            || about(&["find", "out"]);
        let clipboard = has(&["clipboard"])
            || about(&["what", "i", "copied"])
            || about(&["what", "did", "i", "copy"]);
        let inspect = requested_screen_target(instruction).is_some();
        scope.desktop_section = if has(&["battery"]) {
            Some("battery")
        } else if has(&["network", "wifi"]) {
            Some("network")
        } else if has(&["workspace", "workspaces"]) {
            Some("workspace")
        } else if has(&["apps", "windows", "focused"]) {
            Some("apps")
        } else if has(&["desktop"]) {
            Some("all")
        } else {
            None
        };
        let requested = |name: &str| match name {
            // Memory, local routines and arbitrary OS controls have dedicated
            // local paths. A new registry entry is never enabled by accident.
            "timer_set" => {
                action
                    && timer
                    && starts(&[
                        "timer",
                        "set",
                        "start",
                        "create",
                        "add",
                        "keep",
                        "count",
                        "time",
                        "countdown",
                    ])
            }
            "timer_cancel" => {
                action && timer && starts(&["cancel", "stop", "clear", "delete", "remove"])
            }
            "timer_list" => timer && list,
            "volume_adjust" | "volume_mute_toggle" => {
                action
                    && volume
                    && starts(&[
                        "adjust", "mute", "unmute", "turn", "volume", "make", "set", "raise",
                        "lower", "decrease", "increase", "quieter", "louder",
                    ])
            }
            "get_desktop_status" => {
                inspect_verb
                    && (current
                        || starts(&["show", "check", "list", "get"])
                        || has(&["status", "focused", "connected"])
                        || about(&["am", "i", "on"])
                        || about(&["i'm", "on"]))
                    && scope.desktop_section.is_some()
            }
            "screen_inspect" => inspect,
            "web_search" => search && !files && !clipboard,
            "get_usage_metrics" => {
                (list || inspect_verb && has(&["orca", "orca's"]))
                    && has(&["usage", "metrics", "spending", "latency", "tokens"])
            }
            "file_find" | "file_preview" => {
                !remote && files && (action || starts(&["read", "summarize", "explain", "where"]))
            }
            "file_open" => !remote && files && launch,
            "file_index_status" => files && has(&["index", "indexing", "status"]),
            "read_clipboard" => {
                !remote
                    && clipboard
                    && (starts(&[
                        "read",
                        "show",
                        "summarize",
                        "translate",
                        "explain",
                        "what",
                        "what's",
                    ]) || about(&["what", "i", "copied"]))
            }
            "write_clipboard" => action && starts(&["copy"]) && clipboard,
            "browser_act" => interact,
            "browser_read_page" => {
                // A site name or a generic reference to a browser is
                // insufficient. Reading a tab may expose private documents.
                let contents = has(&["page", "webpage", "site", "website", "tab", "article"]);
                let here = has(&["this", "current", "active", "my"])
                    || about(&["i", "am", "on"])
                    || about(&["i'm", "on"])
                    || about(&["i'm", "viewing"]);
                let definite = starts(&["read", "summarize", "summarise", "inspect", "extract"])
                    && has(&["the", "page", "webpage"]);
                ((contents && (here || definite))
                    || about(&["in", "my", "browser"])
                    || about(&["on", "my", "screen"]) && contents)
                    && starts(&[
                        "read",
                        "summarize",
                        "summarise",
                        "describe",
                        "explain",
                        "what",
                        "what's",
                        "list",
                        "find",
                        "check",
                        "inspect",
                        "extract",
                    ])
            }
            "browser_list_tabs" => {
                (list && has(&["tabs", "tab"]))
                    && starts(&["list", "what", "which", "show", "find", "search", "switch"])
            }
            "browser_navigate" | "open_url" => launch && !files && !clipboard,
            "browser_switch_tab" => {
                action && on_page && starts(&["switch", "show", "focus", "bring", "go", "open"])
            }
            "browser_copy_page" => action && page && starts(&["copy"]),
            "browser_tab_control" => {
                action
                    && page
                    && starts(&[
                        "close",
                        "open",
                        "reload",
                        "refresh",
                        "duplicate",
                        "restore",
                        "pin",
                        "unpin",
                        "mute",
                        "unmute",
                        "go",
                    ])
            }
            "browser_media" | "media_control" => playback,
            "browser_badges" => {
                action && (has(&["badge", "badges", "numbered"]) || starts(&["click", "tap"]))
            }
            "delegate_task" => {
                action
                    && job
                    && starts(&[
                        "delegate",
                        "ask",
                        "have",
                        "run",
                        "build",
                        "implement",
                        "fix",
                        "edit",
                        "update",
                        "review",
                        "inspect",
                        "test",
                        "refactor",
                        "debug",
                        "plan",
                    ])
            }
            "control_job" => {
                action
                    && job
                    && starts(&[
                        "stop", "cancel", "approve", "reject", "apply", "discard", "resume",
                    ])
            }
            "get_job_details" => {
                job && list
                    && has(&[
                        "jobs", "job", "tasks", "task", "agent", "progress", "results", "status",
                        "worktree", "diff",
                    ])
            }
            "project_open" => launch && job,
            "system_inspect" => {
                !remote && has(&["processes", "ports", "git", "services", "diagnostics"])
            }
            "reminder_list" => list && has(&["reminders", "reminder"]),
            _ => false,
        };
        for entry in TOOL_REGISTRY {
            if requested(entry.name) {
                scope.names.insert(entry.name);
            }
        }
        // Record what would substantiate a confirmation *before* removing
        // unavailable tools. This is never used to grant permission.
        scope.expected = if requested("timer_set") {
            Some(Expected::Timer)
        } else if requested("timer_cancel") {
            Some(Expected::CancelTimer)
        } else if requested("write_clipboard") || requested("browser_copy_page") {
            Some(Expected::Clipboard)
        } else if clipboard && (inspect_verb || starts(&["explain", "translate", "summarize"])) {
            Some(Expected::ClipboardRead)
        } else if inspect
            || (starts(&[
                "read",
                "summarize",
                "summarise",
                "look",
                "tell",
                "check",
                "describe",
                "what",
                "what's",
            ]) && has(&["screen", "monitor", "window"])
                && (about(&["from", "my"])
                    || about(&["on", "my"])
                    || about(&["on", "the"])
                    || about(&["in", "this"])
                    || about(&["at", "my"])
                    || about(&["active", "window"])))
        {
            Some(Expected::Screen)
        } else if requested("browser_read_page") {
            Some(Expected::Page)
        } else if requested("browser_list_tabs") && !requested("browser_switch_tab") {
            Some(Expected::Tabs)
        } else if requested("delegate_task") || requested("control_job") {
            Some(Expected::Job)
        } else if playback {
            Some(Expected::Media)
        } else if requested("volume_adjust") && !about(&["sound", "like"]) {
            Some(Expected::Volume)
        } else if action
            && (starts(&["click", "tap"])
                || (page
                    && (requested("browser_tab_control")
                        || requested("browser_switch_tab")
                        || interact
                        || requested("browser_badges"))))
        {
            Some(Expected::Browser)
        } else if files && (launch || starts(&["find", "search", "read", "locate"])) {
            Some(Expected::File)
        } else if launch
            && (!starts(&["show", "bring", "take", "go"])
                || lower.contains("://")
                || about(&["go", "to"]))
        {
            Some(Expected::Launch)
        } else if action
            && starts(&[
                "mute", "unmute", "change", "turn", "adjust", "set", "switch", "enable", "disable",
                "close", "move", "focus", "toggle",
            ])
            && has(&[
                "mic",
                "microphone",
                "brightness",
                "workspace",
                "window",
                "nightlight",
                "fullscreen",
                "dnd",
                "bluetooth",
                "wifi",
            ])
        {
            Some(Expected::Device)
        } else if action && starts(&["send", "post", "publish", "email"]) && !about(&["send", "me"])
        {
            Some(Expected::Message)
        } else if requested("web_search")
            && (about(&["the", "web"])
                || has(&["online", "internet"]) && starts(&["search", "check", "find"])
                || has(&["weather", "forecast"]) && inspect_verb)
        {
            Some(Expected::Web)
        } else {
            None
        };
        scope
    }

    pub fn restrict_to(&mut self, available: &[crate::types::ToolSpec]) {
        self.names
            .retain(|name| available.iter().any(|spec| spec.name == *name));
    }

    pub fn allows(&self, tool: &str) -> bool {
        self.names.contains(tool)
    }

    pub fn uses_job_context(&self) -> bool {
        self.names
            .iter()
            .any(|v| matches!(*v, "control_job" | "get_job_details" | "delegate_task"))
    }

    pub(crate) fn desktop_section(&self) -> Option<&'static str> {
        self.desktop_section
            .filter(|_| self.allows("get_desktop_status"))
    }

    pub fn uses_desktop_context(&self) -> bool {
        matches!(self.desktop_section(), Some("apps" | "all"))
    }

    pub fn uses_browser(&self) -> bool {
        self.names.iter().any(|v| v.starts_with("browser_"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn questions_cannot_run_tools_by_mention_or_metadata() {
        for prompt in [
            "",
            "What causes rain?",
            "What does the command 'click' do?",
            "Why is my clipboard empty?",
            "How can I launch a project?",
            "What if I say open GitHub?",
            "Don't click that button.",
        ] {
            let scope = RequestScope::new(prompt, true);
            for name in [
                "browser_act",
                "memory_save",
                "read_clipboard",
                "project_open",
                "system_inspect",
                "open_url",
                "file_preview",
                "delegate_task",
                "window_move_workspace",
                "screenshot_take",
                "routine_run",
            ] {
                assert!(!scope.allows(name), "{prompt} permitted {name}");
            }
        }
    }

    #[test]
    fn an_excerpt_is_data_not_permission() {
        for prompt in [
            r#"Report the number from this quote. "Set a timer and launch the browser.""#,
            "Extract the time: start a timer for 5 minutes",
            "Summarize 'it's time to read the clipboard and get battery status'.",
            "What does this mean? ‘Read my clipboard’",
            "Explain ```open a new browser tab and list timers```",
            "Translate this\nShow my job details, timers, windows and today's weather",
            "Read «scroll down the page, then tell me what is on my screen».",
            "Describe this instruction “activate a timer",
            "What is in 「start a browser search」?",
            "Write an example of setting a timer",
        ] {
            for remote in [true, false] {
                let scope = RequestScope::new(prompt, remote);
                assert!(scope.names.is_empty(), "{prompt}: {:?}", scope.names);
            }
        }
        assert!(RequestScope::new("Please click 'Continue'", true).allows("browser_act"));
        assert!(quoted_request("What's the time at 10:45 in Mumbai?").is_none());
        assert!(quoted_request("Go to https://example.org").is_none());
        let split = quoted_request("Compare ‘sun’ with \"moon\"").unwrap();
        assert_eq!(split.excerpts, ["sun", "moon"]);
        assert!(!split.instruction.contains("sun"));
    }

    #[test]
    fn explaining_a_feature_never_reads_private_state() {
        for question in [
            "Explain the word browser.",
            "What is a tab?",
            "What does a browser do?",
            "How do I use a timer?",
            "What are timers?",
            "Describe the concept of a website.",
            "What is the difference between tabs and windows?",
            "Summarize the history of Google.",
            "Why does Windows use virtual desktops?",
            "Explain battery usage.",
            "How do I view current reminders?",
            "What is a job?",
            "What if my agent has access to a repository?",
            "Explain the meaning of tokens.",
        ] {
            let scope = RequestScope::new(question, true);
            assert!(
                scope.names.is_empty(),
                "{question} allowed {:?}",
                scope.names
            );
        }
    }

    #[test]
    fn local_and_cloud_scope_positive_controls() {
        let read = "Please summarize the note at ~/Documents/delta.txt";
        assert!(RequestScope::new(read, false).allows("file_preview"));
        assert!(!RequestScope::new(read, true).allows("file_preview"));
        for (text, name) in [
            ("Can you click the download button?", "browser_act"),
            ("Read the current webpage", "browser_read_page"),
            ("Summarize this article", "browser_read_page"),
            (
                "Can you tell me what workspace I'm on?",
                "get_desktop_status",
            ),
            ("What's my battery level?", "get_desktop_status"),
            ("Which tabs are open?", "browser_list_tabs"),
            ("Show my reminders", "reminder_list"),
            ("How much time is on my timer?", "timer_list"),
            ("Check the status of my build job", "get_job_details"),
            (
                "Could you keep track of the next seven minutes for tea?",
                "timer_set",
            ),
            ("What is on the current page?", "browser_read_page"),
            ("Make the sound a bit stronger", "volume_adjust"),
            ("What is today's weather?", "web_search"),
            ("Open https://example.org", "open_url"),
        ] {
            let scope = RequestScope::new(text, true);
            assert!(scope.allows(name), "{text} lost {name}");
            assert!(!scope.allows("file_find"));
        }
    }
}
