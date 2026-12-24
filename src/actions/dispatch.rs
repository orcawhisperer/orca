//! Top-level `ActionExecutor` dispatch, dry-run handling, and privacy-mode ledger redaction.

use std::sync::Arc;
use std::time::Instant;

use serde_json::{json, Value};
use tokio_util::sync::CancellationToken;
use tracing::warn;

use crate::brain::BrainProvider;
use crate::os_tools::{
    exec_audio_device, exec_bluetooth_control, exec_monitor_control, exec_omarchy_utility,
    exec_reminder_list, exec_reminder_set, exec_system_inspect, exec_system_suspend,
    exec_window_arrange, exec_write_clipboard,
};
use crate::tool_policy::{
    is_risk_allowed_for_origin, lookup_tool, tool_risk, ActionError, InteractivePolicyChallenge,
    LlmTurnPolicy, ToolBackend, ToolRegistryEntry,
};
use crate::types::{GeminiConfig, RiskClass, RuntimeMode, ToolCall, ToolOrigin, ToolResult};

use super::browser_exec::{exec_browser_tool, BrowserExecContext};
use super::desktop::{
    exec_brightness_adjust, exec_close_video_player, exec_dnd_toggle, exec_get_desktop_status,
    exec_launch_app, exec_media_control, exec_mute, exec_nightlight_toggle, exec_open_url,
    exec_read_clipboard, exec_screenshot_take, exec_system_lock, exec_theme_set,
    exec_volume_adjust, exec_window_close_active, exec_window_focus_app,
    exec_window_move_workspace, exec_window_press_escape, exec_window_toggle_fullscreen,
    exec_workspace_layout_toggle, exec_workspace_switch,
};
use super::moat_exec::{
    exec_assistant_moat_tool, exec_file_tool, exec_job_tool, exec_screen_inspect_tool,
    exec_web_search_tool,
};
use super::{ActionExecutor, UrlApprovalRequest};

#[derive(Debug, Clone, Copy)]
pub(super) struct DesktopStatusPrivacy {
    pub(super) send_window_title: bool,
    pub(super) send_open_apps: bool,
    pub(super) wrap_untrusted_title: bool,
}

struct DesktopExecCtx<'a> {
    focus: Option<&'a crate::context::FocusTarget>,
    output_sink: Option<&'a str>,
    browser: Option<&'a dyn super::BrowserToolBackend>,
    jobs: Option<&'a crate::types::JobsConfig>,
    privacy_mode: bool,
    screen_inspect_privacy_mode: bool,
    runtime_mode: RuntimeMode,
    gemini_cfg: Option<&'a GeminiConfig>,
    brain_provider: Option<&'a dyn BrainProvider>,
    ctx_privacy: DesktopStatusPrivacy,
}

impl ActionExecutor {
    /// Executes a single `ToolCall` with `ToolOrigin::T0Exact` origin.
    pub async fn execute(&self, call: &ToolCall) -> ToolResult {
        self.execute_with_origin(call, ToolOrigin::T0Exact).await
    }

    /// Executes a `ToolCall` enforcing runtime `RiskClass` safety policy for `origin`.
    ///
    /// When `origin == ToolOrigin::Llm`, tools classified as `ReversibleWarn` (e.g.
    /// `window_close_active`) or `ExplicitOnly` (e.g. `system_lock`) are hard-rejected
    /// with `ok: false` and logged without spawning any command.
    pub async fn execute_with_origin(&self, call: &ToolCall, origin: ToolOrigin) -> ToolResult {
        self.execute_with_policy(call, origin, None).await
    }

    /// Executes a `ToolCall` enforcing both `RiskClass` origin policy and optional per-turn
    /// `LlmTurnPolicy` (clipboard taint, job-output taint, edit-intent check, and `open_url` host validation).
    pub async fn execute_with_policy(
        &self,
        call: &ToolCall,
        origin: ToolOrigin,
        llm_policy: Option<&LlmTurnPolicy>,
    ) -> ToolResult {
        let cancel = CancellationToken::new();
        self.execute_with_policy_cancellable(call, origin, llm_policy, &cancel)
            .await
    }

    /// Executes a `ToolCall` enforcing both `RiskClass` origin policy and optional per-turn
    /// `LlmTurnPolicy`, threading `cancel` into long-running provider-backed tools such as
    /// `screen_inspect` and `web_search`.
    pub async fn execute_with_policy_cancellable(
        &self,
        call: &ToolCall,
        origin: ToolOrigin,
        llm_policy: Option<&LlmTurnPolicy>,
        cancel: &CancellationToken,
    ) -> ToolResult {
        let Some(entry) = lookup_tool(&call.name) else {
            warn!(
                tool = %call.name,
                origin = %origin,
                "Blocked unknown tool call (not in TOOL_REGISTRY)"
            );
            return ToolResult {
                name: call.name.clone(),
                args: call.args.clone(),
                risk: RiskClass::ExplicitOnly,
                ok: false,
                exec_ms: 0,
                summary: format!("Policy denied: unknown tool '{}' is blocked.", call.name),
                data: None,
            };
        };
        let risk = entry.risk;
        let cancelled = || ToolResult {
            name: call.name.clone(),
            args: call.args.clone(),
            risk,
            ok: false,
            exec_ms: 0,
            summary: "Cancelled.".into(),
            data: None,
        };
        if cancel.is_cancelled() {
            return cancelled();
        }

        if !is_risk_allowed_for_origin(risk, origin) {
            warn!(
                tool = %call.name,
                risk = %risk,
                origin = %origin,
                "Denied tool call by RiskClass safety policy"
            );
            return ToolResult {
                name: call.name.clone(),
                args: call.args.clone(),
                risk,
                ok: false,
                exec_ms: 0,
                summary: format!(
                    "Policy denied: tool '{}' ({}) cannot be invoked by the LLM; use an exact Tier-0 voice command.",
                    call.name, risk
                ),
                data: None,
            };
        }

        if origin == ToolOrigin::Llm && call.name.starts_with("memory_") {
            return ToolResult {
                name: call.name.clone(),
                args: json!({"redacted":true}),
                risk,
                ok: false,
                exec_ms: 0,
                data: None,
                summary: if self.memory_privacy_mode {
                    "Personal memory is unavailable to models in privacy mode."
                } else {
                    "Personal memory is managed directly by the user. No change was made."
                }
                .into(),
            };
        }

        let bound;
        let call = match llm_policy.filter(|p| origin == ToolOrigin::Llm && p.is_request_scoped()) {
            Some(policy) => {
                bound = match super::intent::bind(call, policy) {
                    Ok(value) => value,
                    Err(reason) => {
                        return ToolResult {
                            name: call.name.clone(),
                            args: json!({"redacted":true}),
                            risk,
                            ok: false,
                            exec_ms: 0,
                            summary: reason.to_string(),
                            data: Some(json!({"refused":"intent"})),
                        }
                    }
                };
                &bound
            }
            None => call,
        };
        let mut post_read_approved_tab_id: Option<i64> = None;
        let mut approved_browser_step = false;
        if origin == ToolOrigin::Llm {
            if let Some(policy) = llm_policy {
                if let Err(reason) = policy.check_tool_call(call) {
                    let interactive = self.url_approver.as_deref().and_then(|approver| {
                        policy
                            .classify_interactive_challenge(call)
                            .map(|challenge| (approver, challenge))
                    });
                    let Some((approver, challenge)) = interactive else {
                        return ToolResult {
                            name: call.name.clone(),
                            args: call.args.clone(),
                            risk,
                            ok: false,
                            exec_ms: 0,
                            summary: reason,
                            data: None,
                        };
                    };

                    let approval_req = match &challenge {
                        InteractivePolicyChallenge::UnmentionedUrlHost {
                            tool_name,
                            url,
                            host,
                            registrable_domain,
                            goal,
                        } => UrlApprovalRequest::UnmentionedUrl {
                            tool_name: tool_name.clone(),
                            url: url.clone(),
                            host: host.clone(),
                            registrable_domain: registrable_domain.clone(),
                            goal: goal.clone(),
                        },
                        InteractivePolicyChallenge::PostReadSameOriginBrowserAct {
                            origin: page_origin,
                            domain,
                            goal,
                            tab_id,
                        } => UrlApprovalRequest::PostReadBrowserAct {
                            origin: page_origin.clone(),
                            domain: domain.clone(),
                            goal: goal.clone(),
                            tab_id: *tab_id,
                        },
                        InteractivePolicyChallenge::PostContentSameOriginBadgeClick {
                            origin: page_origin,
                            domain,
                            badge_num,
                            tab_id,
                        } => UrlApprovalRequest::PostReadBrowserBadgeClick {
                            origin: page_origin.clone(),
                            domain: domain.clone(),
                            badge_num: *badge_num,
                            tab_id: *tab_id,
                        },
                    };

                    match approver.request_url_approval(approval_req, cancel).await {
                        Ok(true) => match challenge {
                            InteractivePolicyChallenge::UnmentionedUrlHost {
                                registrable_domain,
                                ..
                            } => {
                                policy.record_approved_url_host(&registrable_domain);
                                if let Err(recheck_reason) = policy.check_tool_call(call) {
                                    return ToolResult {
                                        name: call.name.clone(),
                                        args: call.args.clone(),
                                        risk,
                                        ok: false,
                                        exec_ms: 0,
                                        summary: recheck_reason,
                                        data: None,
                                    };
                                }
                            }
                            InteractivePolicyChallenge::PostReadSameOriginBrowserAct {
                                tab_id,
                                ..
                            }
                            | InteractivePolicyChallenge::PostContentSameOriginBadgeClick {
                                tab_id,
                                ..
                            } => {
                                if policy.classify_interactive_challenge(call).is_none() {
                                    return ToolResult {
                                        name: call.name.clone(),
                                        args: call.args.clone(),
                                        risk,
                                        ok: false,
                                        exec_ms: 0,
                                        summary: reason,
                                        data: None,
                                    };
                                }
                                policy.record_post_content_browser_approval();
                                approved_browser_step = true;
                                post_read_approved_tab_id = tab_id;
                            }
                        },
                        Ok(false) => {
                            let denied_summary = if cancel.is_cancelled() {
                                "Action cancelled before approval.".to_string()
                            } else {
                                match &challenge {
                                    InteractivePolicyChallenge::UnmentionedUrlHost {
                                        host, ..
                                    } => format!(
                                        "Policy denied: opening {host} was not approved by the user."
                                    ),
                                    InteractivePolicyChallenge::PostReadSameOriginBrowserAct {
                                        domain,
                                        ..
                                    } => format!(
                                        "Policy denied: browser action on {domain} was not approved by the user."
                                    ),
                                    InteractivePolicyChallenge::PostContentSameOriginBadgeClick {
                                        domain,
                                        badge_num,
                                        ..
                                    } => format!(
                                        "Policy denied: clicking badge #{badge_num} on {domain} was not approved by the user."
                                    ),
                                }
                            };
                            return ToolResult {
                                name: call.name.clone(),
                                args: call.args.clone(),
                                risk,
                                ok: false,
                                exec_ms: 0,
                                summary: denied_summary,
                                data: None,
                            };
                        }
                        Err(err) => {
                            warn!(
                                tool = %call.name,
                                error = %err,
                                "Interactive browser/URL approval request failed; failing closed"
                            );
                            return ToolResult {
                                name: call.name.clone(),
                                args: call.args.clone(),
                                risk,
                                ok: false,
                                exec_ms: 0,
                                summary: format!(
                                    "Policy denied: approval request unavailable ({err})."
                                ),
                                data: None,
                            };
                        }
                    }
                }
            }
        }

        // Approval can arrive after Escape, a new request or a mode switch.
        if cancel.is_cancelled() {
            return cancelled();
        }
        // A fresh, exact approval is itself one new authorization. Never
        // infer permission from a remembered host or an earlier approval.
        if origin == ToolOrigin::Llm
            && !approved_browser_step
            && (!self.dry_run || llm_policy.is_some_and(LlmTurnPolicy::is_request_scoped))
        {
            if let Err(reason) = super::intent::claim(call, llm_policy) {
                return ToolResult {
                    name: call.name.clone(),
                    args: json!({"redacted":true}),
                    risk,
                    ok: false,
                    exec_ms: 0,
                    summary: reason.to_string(),
                    data: Some(
                        json!({"refused":if reason==super::intent::DUPLICATE {"duplicate"}else{"intent"}}),
                    ),
                };
            }
        }
        // The policy may be checked more than once by planners. Consume the
        // single image allowance only at dispatch, including parallel calls.
        if call.name == "screen_inspect"
            && origin == ToolOrigin::Llm
            && !self.screen_inspect_privacy_mode
            && self.current_runtime_mode() != RuntimeMode::Local
            && (!llm_policy.is_some_and(LlmTurnPolicy::begin_screen_capture)
                || self.focus.is_none())
        {
            return ToolResult {
                name: call.name.clone(),
                args: call.args.clone(),
                risk,
                ok: false,
                exec_ms: 0,
                summary: "Screen capture requires a fresh request and a verified target.".into(),
                data: None,
            };
        }
        // Even when a model pins the result of a read, "this tab" must
        // still be the one that was active when input began. Only direct,
        // user-selected destinations are independent of that focus.
        let targeted_browser =
            entry.backend == ToolBackend::Browser || call.name == "close_video_player";
        let independent = match call.name.as_str() {
            "browser_list_tabs" | "browser_switch_tab" => true,
            "browser_act" => call.args["new_tab"] == true,
            "browser_media" => call.args["tab_query"]
                .as_str()
                .is_some_and(|s| !s.trim().is_empty()),
            _ => false,
        };
        if !self.dry_run && entry.backend == ToolBackend::Browser && !independent {
            if let Some(focus) = &self.focus {
                if !focus.browser_current().await {
                    return ToolResult {
                        name: call.name.clone(),
                        args: call.args.clone(),
                        risk,
                        ok: false,
                        exec_ms: 0,
                        summary: crate::context::BROWSER_CHANGED.into(),
                        data: None,
                    };
                }
            }
        }
        let scoped_browser = self
            .browser_backend
            .as_ref()
            .filter(|_| targeted_browser)
            .and_then(|backend| {
                backend.for_input(
                    if independent {
                        None
                    } else {
                        self.input_started_ms()
                    },
                    cancel,
                )
            });
        let browser = scoped_browser
            .as_deref()
            .or(self.browser_backend.as_deref());
        let res = if self.dry_run {
            execute_tool_dry_run(call, entry)
        } else {
            match entry.backend {
                ToolBackend::Job => {
                    exec_job_tool(
                        call,
                        entry,
                        self.job_backend.as_deref(),
                        self.jobs_cfg.as_ref(),
                        origin,
                        llm_policy,
                    )
                    .await
                }
                ToolBackend::Browser => {
                    exec_browser_tool(
                        call,
                        entry,
                        browser,
                        BrowserExecContext {
                            origin,
                            llm_policy,
                            post_read_approved_tab_id,
                        },
                    )
                    .await
                }
                ToolBackend::AssistantMoat => {
                    exec_assistant_moat_tool(
                        call,
                        entry,
                        self.assistant_backend.as_deref(),
                        self.memory_privacy_mode,
                        origin,
                    )
                    .await
                }
                ToolBackend::File => {
                    exec_file_tool(call, entry, self.file_backend.as_deref()).await
                }
                ToolBackend::Desktop => {
                    let ctx_privacy = match origin {
                        ToolOrigin::T0Exact => DesktopStatusPrivacy {
                            send_window_title: true,
                            send_open_apps: true,
                            wrap_untrusted_title: false,
                        },
                        ToolOrigin::Llm => DesktopStatusPrivacy {
                            send_window_title: !self.privacy_mode && self.send_window_title,
                            send_open_apps: !self.privacy_mode && self.send_open_apps,
                            wrap_untrusted_title: true,
                        },
                    };

                    // Clone the current `Arc<dyn BrainProvider>` out of the `RwLock` BEFORE `.await`.
                    let active_brain = self
                        .brain_provider
                        .as_ref()
                        .map(|lock| Arc::clone(&*lock.read().unwrap_or_else(|e| e.into_inner())));

                    let exec_ctx = DesktopExecCtx {
                        focus: self.focus.as_ref(),
                        output_sink: self.output_sink.as_deref(),
                        browser,
                        jobs: self.jobs_cfg.as_ref(),
                        privacy_mode: self.privacy_mode,
                        screen_inspect_privacy_mode: self.screen_inspect_privacy_mode,
                        runtime_mode: self.current_runtime_mode(),
                        gemini_cfg: self.gemini_cfg.as_ref(),
                        brain_provider: active_brain.as_deref(),
                        ctx_privacy,
                    };
                    Box::pin(execute_tool_internal(call, &exec_ctx, cancel)).await
                }
            }
        };

        if origin == ToolOrigin::Llm {
            if let Some(policy) = llm_policy {
                policy.observe_tool_result(call, &res);
            }
        }
        res
    }
}

fn execute_tool_dry_run(call: &ToolCall, entry: &'static ToolRegistryEntry) -> ToolResult {
    match entry.validate_dry_run(&call.args) {
        Ok(summary) => ToolResult {
            name: call.name.clone(),
            args: call.args.clone(),
            risk: entry.risk,
            ok: true,
            exec_ms: 0,
            summary,
            data: None,
        },
        Err(err) => ToolResult {
            name: call.name.clone(),
            args: call.args.clone(),
            risk: entry.risk,
            ok: false,
            exec_ms: 0,
            summary: err.to_string(),
            data: None,
        },
    }
}

/// Convenience helper to execute a `ToolCall` with `privacy_mode = false`.
pub async fn execute_tool(call: &ToolCall) -> ToolResult {
    execute_tool_with_privacy(call, false).await
}

/// Executes a `ToolCall` honoring `privacy_mode` (redacts sensitive grounding payloads like clipboard reads).
pub async fn execute_tool_with_privacy(call: &ToolCall, privacy_mode: bool) -> ToolResult {
    let cancel = CancellationToken::new();
    let exec_ctx = DesktopExecCtx {
        focus: None,
        output_sink: None,
        browser: None,
        jobs: None,
        privacy_mode,
        screen_inspect_privacy_mode: privacy_mode,
        runtime_mode: RuntimeMode::Hybrid,
        gemini_cfg: None,
        brain_provider: None,
        ctx_privacy: DesktopStatusPrivacy {
            send_window_title: true,
            send_open_apps: true,
            wrap_untrusted_title: false,
        },
    };
    execute_tool_internal(call, &exec_ctx, &cancel).await
}

async fn execute_tool_internal(
    call: &ToolCall,
    ctx: &DesktopExecCtx<'_>,
    cancel: &CancellationToken,
) -> ToolResult {
    let start = Instant::now();
    let Some(entry) = lookup_tool(&call.name).filter(|e| e.backend == ToolBackend::Desktop) else {
        return ToolResult {
            name: call.name.clone(),
            args: call.args.clone(),
            risk: tool_risk(&call.name).unwrap_or(RiskClass::ExplicitOnly),
            ok: false,
            exec_ms: 0,
            summary: ActionError::UnknownTool(call.name.clone()).to_string(),
            data: None,
        };
    };
    let risk = entry.risk;
    if let Err(err) = (entry.validate)(&call.args) {
        return ToolResult {
            name: call.name.clone(),
            args: call.args.clone(),
            risk,
            ok: false,
            exec_ms: 0,
            summary: err.to_string(),
            data: None,
        };
    }

    if matches!(
        entry.name,
        "close_video_player" | "screen_inspect" | "screenshot_take"
    ) {
        if let Some(focus) = ctx.focus {
            if !focus.current().await {
                return ToolResult {
                    name: call.name.clone(),
                    args: call.args.clone(),
                    risk,
                    ok: false,
                    exec_ms: start.elapsed().as_millis() as i64,
                    summary: crate::context::FOCUS_CHANGED.into(),
                    data: None,
                };
            }
        }
    }
    if cancel.is_cancelled() {
        return ToolResult {
            name: call.name.clone(),
            args: call.args.clone(),
            risk,
            ok: false,
            exec_ms: start.elapsed().as_millis() as i64,
            summary: "Cancelled.".into(),
            data: None,
        };
    }

    let outcome = match entry.name {
        "workspace_switch" => exec_workspace_switch(&call.args, cancel).await,
        "window_move_workspace" => exec_window_move_workspace(&call.args, ctx.focus, cancel).await,
        "window_focus_app" => exec_window_focus_app(&call.args, cancel).await,
        "window_close_active" => exec_window_close_active(ctx.focus, cancel).await,
        "window_press_escape" => exec_window_press_escape(ctx.focus, cancel).await,
        "close_video_player" => {
            let focused = crate::context::read_desktop_context().await;
            let class = focused.active_window_class.as_deref().unwrap_or_default();
            let youtube = call
                .args
                .get("youtube")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            if cancel.is_cancelled() {
                Err("Cancelled.".into())
            } else if crate::router_t0::is_bridged_browser_window_class(class) {
                super::browser_exec::close_focused_video(ctx.browser, youtube).await
            } else if youtube || call.args["tab"] == true {
                Err("Bring the video tab to the front first.".into())
            } else {
                exec_close_video_player(ctx.focus, cancel).await
            }
        }
        "window_toggle_fullscreen" => {
            exec_window_toggle_fullscreen(&call.args, ctx.focus, cancel).await
        }
        "workspace_layout_toggle" => exec_workspace_layout_toggle(ctx.focus, cancel).await,
        "volume_adjust" => exec_volume_adjust(&call.args, ctx.output_sink, cancel).await,
        "volume_mute_toggle" => exec_mute(&call.args, false, cancel).await,
        "mic_mute_toggle" => exec_mute(&call.args, true, cancel).await,
        "brightness_adjust" => exec_brightness_adjust(&call.args, ctx.focus, cancel).await,
        "media_control" => exec_media_control(&call.args, cancel).await,
        "nightlight_toggle" => exec_nightlight_toggle(&call.args, cancel).await,
        "dnd_toggle" => exec_dnd_toggle(&call.args, cancel).await,
        "theme_set" => exec_theme_set(&call.args, cancel).await,
        "reminder_set" => exec_reminder_set(&call.args, cancel).await,
        "reminder_list" => exec_reminder_list().await,
        "screenshot_take" => exec_screenshot_take(&call.args).await,
        "launch_app" => exec_launch_app(&call.args).await,
        "project_open" => super::desktop::exec_project_open(&call.args, ctx.jobs).await,
        "open_url" => exec_open_url(&call.args).await,
        "system_lock" => exec_system_lock(cancel).await,
        "get_desktop_status" => exec_get_desktop_status(&call.args, ctx.ctx_privacy).await,
        "read_clipboard" => exec_read_clipboard(ctx.privacy_mode).await,
        "monitor_control" => exec_monitor_control(&call.args).await,
        "window_arrange" => exec_window_arrange(&call.args).await,
        "audio_device" => exec_audio_device(&call.args).await,
        "bluetooth_control" => exec_bluetooth_control(&call.args).await,
        "omarchy_utility" => exec_omarchy_utility(&call.args).await,
        "system_suspend" => exec_system_suspend().await,
        "write_clipboard" => exec_write_clipboard(&call.args).await,
        "system_inspect" => exec_system_inspect(&call.args).await,
        "screen_inspect" => {
            Box::pin(exec_screen_inspect_tool(
                &call.args,
                ctx.brain_provider,
                ctx.gemini_cfg,
                ctx.screen_inspect_privacy_mode,
                ctx.runtime_mode,
                cancel,
                ctx.focus,
            ))
            .await
        }
        "web_search" => {
            exec_web_search_tool(
                &call.args,
                ctx.brain_provider,
                ctx.gemini_cfg,
                ctx.runtime_mode,
                cancel,
            )
            .await
        }
        other => Err(format!("unknown tool '{other}'")),
    };

    let exec_ms = start.elapsed().as_millis().min(i64::MAX as u128) as i64;
    match outcome {
        Ok((summary, data)) => ToolResult {
            name: call.name.clone(),
            args: call.args.clone(),
            risk,
            ok: true,
            exec_ms,
            summary,
            data,
        },
        Err(err) => ToolResult {
            name: call.name.clone(),
            args: call.args.clone(),
            risk,
            ok: false,
            exec_ms,
            summary: err,
            data: None,
        },
    }
}

/// Returns a copy of `ToolResult` safe for long-term ledger persistence when privacy mode is enabled.
pub fn redact_tool_result_for_ledger(result: &ToolResult) -> ToolResult {
    match result.name.as_str() {
        "read_clipboard" => redact_read_clipboard(result),
        "write_clipboard" => redact_write_clipboard(result),
        "get_job_details" => redact_get_job_details(result),
        "bluetooth_control" => redact_bluetooth_control(result),
        "browser_read_page"
        | "browser_list_tabs"
        | "browser_navigate"
        | "browser_act"
        | "browser_badges"
        | "browser_copy_page"
        | "browser_switch_tab"
        | "browser_media"
        | "browser_tab_control" => redact_browser_tool_result(result),
        "system_inspect" => redact_system_inspect(result),
        "screen_inspect" => redact_screen_inspect(result),
        "web_search" => redact_web_search(result),
        "memory_list" | "memory_recall" | "memory_save" | "memory_forget" => {
            redact_memory_tool_result(result)
        }
        // Note: `file_index_status` exposes strictly aggregate counts & progress (zero filenames)
        // and is intentionally safe without redaction under `privacy_mode`.
        "file_find" | "file_open" | "file_preview" => redact_file_tool_result(result),
        "reminder_set" => ToolResult {
            args: json!({"redacted": true}),
            summary: if result.ok {
                "Reminder scheduled."
            } else {
                "Reminder unconfirmed."
            }
            .into(),
            data: None,
            ..result.clone()
        },
        "routine_run" => redact_routine_run_result(result),
        _ => result.clone(),
    }
}

fn redact_read_clipboard(result: &ToolResult) -> ToolResult {
    let mut redacted = result.clone();
    if redacted.ok {
        let bytes = redacted
            .data
            .as_ref()
            .and_then(|d| d.get("bytes"))
            .and_then(Value::as_u64)
            .unwrap_or(0);
        redacted.summary = format!("Read clipboard ({bytes} bytes; redacted in privacy mode).");
        redacted.data = Some(json!({
            "bytes": bytes,
            "redacted": true
        }));
    }
    redacted
}

fn redact_write_clipboard(result: &ToolResult) -> ToolResult {
    let mut redacted = result.clone();
    let bytes = redacted
        .data
        .as_ref()
        .and_then(|d| d.get("bytes"))
        .and_then(Value::as_u64)
        .unwrap_or(0);
    redacted.args = json!({ "redacted": true });
    if redacted.ok {
        redacted.summary = format!("Copied {bytes} bytes to clipboard (redacted in privacy mode).");
        redacted.data = Some(json!({
            "copied": true,
            "bytes": bytes,
            "redacted": true
        }));
    }
    redacted
}

fn redact_get_job_details(result: &ToolResult) -> ToolResult {
    let mut redacted = result.clone();
    if redacted.ok {
        let job_id = redacted
            .data
            .as_ref()
            .and_then(|d| d.get("job_id"))
            .cloned()
            .unwrap_or(Value::Null);
        let status = redacted
            .data
            .as_ref()
            .and_then(|d| d.get("status"))
            .cloned()
            .unwrap_or(Value::Null);
        redacted.summary = "Job details redacted in privacy mode.".to_string();
        redacted.data = Some(json!({
            "job_id": job_id,
            "status": status,
            "redacted": true
        }));
    } else {
        redacted.summary = "Job details unavailable (redacted in privacy mode).".to_string();
        redacted.data = Some(json!({
            "redacted": true
        }));
    }
    redacted
}

fn redact_bluetooth_control(result: &ToolResult) -> ToolResult {
    let mut redacted = result.clone();
    let action = redacted
        .args
        .get("action")
        .and_then(Value::as_str)
        .unwrap_or("bluetooth")
        .to_string();
    redacted.args = json!({ "action": action, "redacted": true });
    if redacted.ok {
        redacted.summary = format!("Bluetooth action ({action}; redacted in privacy mode).");
    } else {
        redacted.summary = format!("Bluetooth action failed ({action}; redacted in privacy mode).");
    }
    redacted.data = Some(json!({
        "action": action,
        "redacted": true
    }));
    redacted
}

fn redact_browser_tool_result(result: &ToolResult) -> ToolResult {
    let mut redacted = result.clone();
    match result.name.as_str() {
        "browser_read_page" => {
            if redacted.ok {
                let origin = redacted
                    .data
                    .as_ref()
                    .and_then(|d| d.get("origin"))
                    .cloned()
                    .unwrap_or(Value::Null);
                redacted.summary = "Read browser page (redacted in privacy mode).".to_string();
                redacted.data = Some(json!({ "origin": origin, "redacted": true }));
            }
        }
        "browser_list_tabs" => {
            if redacted.ok {
                let count = redacted
                    .data
                    .as_ref()
                    .and_then(|d| d.get("count"))
                    .and_then(Value::as_u64)
                    .unwrap_or(0);
                redacted.summary =
                    format!("Listed {count} browser tabs (redacted in privacy mode).");
                redacted.data = Some(json!({ "count": count, "redacted": true }));
            }
        }
        "browser_navigate" => {
            if redacted.ok {
                let origin = redacted
                    .data
                    .as_ref()
                    .and_then(|d| d.get("origin"))
                    .cloned()
                    .unwrap_or(Value::Null);
                redacted.summary = "Navigated browser tab (redacted in privacy mode).".to_string();
                redacted.data = Some(json!({ "origin": origin, "redacted": true }));
            }
        }
        "browser_act" => {
            if redacted.data.is_some() {
                let status = redacted
                    .data
                    .as_ref()
                    .and_then(|d| d.get("status"))
                    .and_then(Value::as_str)
                    .unwrap_or(if redacted.ok { "done" } else { "error" })
                    .to_string();
                let steps = redacted
                    .data
                    .as_ref()
                    .and_then(|d| d.get("steps"))
                    .and_then(Value::as_u64)
                    .unwrap_or(0);
                redacted.summary = format!(
                    "Browser action finished (status: {status}, steps: {steps}; redacted in privacy mode)."
                );
                redacted.data = Some(json!({
                    "status": status,
                    "steps": steps,
                    "redacted": true
                }));
            }
        }
        "browser_badges" => {
            if redacted.ok {
                redacted.summary =
                    "Executed browser badge action (redacted in privacy mode).".to_string();
                redacted.data = Some(json!({ "redacted": true }));
            }
        }
        "browser_copy_page" => {
            if redacted.ok {
                let char_count = redacted
                    .data
                    .as_ref()
                    .and_then(|d| d.get("char_count"))
                    .and_then(Value::as_u64)
                    .unwrap_or(0);
                redacted.summary = format!(
                    "Copied browser page ({char_count} characters; redacted in privacy mode)."
                );
                redacted.data = Some(json!({
                    "copied": true,
                    "char_count": char_count,
                    "redacted": true
                }));
            }
        }
        "browser_switch_tab" => {
            if redacted.ok {
                redacted.summary = "Switched browser tab (redacted in privacy mode).".to_string();
                redacted.data = Some(json!({ "redacted": true }));
            }
        }
        "browser_media" => {
            if redacted.ok {
                let action = redacted
                    .data
                    .as_ref()
                    .and_then(|d| d.get("action"))
                    .and_then(Value::as_str)
                    .unwrap_or("control")
                    .to_string();
                redacted.summary =
                    format!("Controlled browser media ({action}; redacted in privacy mode).");
                redacted.data = Some(json!({ "action": action, "redacted": true }));
            }
        }
        "browser_tab_control" => {
            let action = redacted
                .data
                .as_ref()
                .and_then(|d| d.get("action"))
                .and_then(Value::as_str)
                .or_else(|| redacted.args.get("action").and_then(Value::as_str))
                .unwrap_or("tab_control")
                .to_string();
            redacted.args = json!({ "action": action, "redacted": true });
            if redacted.ok {
                redacted.summary =
                    format!("Executed browser tab control ({action}; redacted in privacy mode).");
            } else {
                redacted.summary =
                    format!("Browser tab control failed ({action}; redacted in privacy mode).");
            }
            redacted.data = Some(json!({ "action": action, "redacted": true }));
        }
        _ => {}
    }
    redacted
}

fn redact_system_inspect(result: &ToolResult) -> ToolResult {
    let mut redacted = result.clone();
    let probe = redacted
        .data
        .as_ref()
        .and_then(|d| d.get("probe"))
        .and_then(Value::as_str)
        .or_else(|| redacted.args.get("probe").and_then(Value::as_str))
        .unwrap_or("inspect")
        .to_string();
    redacted.args = json!({ "probe": probe, "redacted": true });
    if redacted.ok {
        redacted.summary = format!("Ran system inspection ({probe}; redacted in privacy mode).");
    } else {
        redacted.summary = format!("System inspection failed ({probe}; redacted in privacy mode).");
    }
    redacted.data = Some(json!({
        "probe": probe,
        "redacted": true
    }));
    redacted
}

fn redact_screen_inspect(result: &ToolResult) -> ToolResult {
    let mut redacted = result.clone();
    let target = redacted
        .data
        .as_ref()
        .and_then(|d| d.get("target"))
        .and_then(Value::as_str)
        .or_else(|| redacted.args.get("target").and_then(Value::as_str))
        .unwrap_or("screen")
        .to_string();
    redacted.args = json!({ "target": target, "redacted": true });
    if redacted.ok {
        redacted.summary = format!("Inspected {target} screen content (redacted in privacy mode).");
    }
    redacted.data = Some(json!({
        "target": target,
        "redacted": true
    }));
    redacted
}

fn redact_web_search(result: &ToolResult) -> ToolResult {
    let mut redacted = result.clone();
    redacted.args = json!({ "redacted": true });
    redacted.summary = if redacted.ok {
        "Completed web search (redacted in privacy mode).".to_string()
    } else {
        "Web search failed (redacted in privacy mode).".to_string()
    };
    redacted.data = Some(json!({ "redacted": true }));
    redacted
}

fn redact_memory_tool_result(result: &ToolResult) -> ToolResult {
    let mut redacted = result.clone();
    redacted.args = json!({ "redacted": true });
    redacted.summary = match result.name.as_str() {
        "memory_list" => {
            if redacted.ok {
                let count = redacted
                    .data
                    .as_ref()
                    .and_then(|d| d.get("count"))
                    .and_then(Value::as_u64)
                    .unwrap_or(0);
                format!("Listed {count} personal memories (redacted in privacy mode).")
            } else {
                "Personal memory listing unavailable (redacted in privacy mode).".to_string()
            }
        }
        "memory_recall" => {
            if redacted.ok {
                "Recalled personal memory context (redacted in privacy mode).".to_string()
            } else {
                "Personal memory recall unavailable (redacted in privacy mode).".to_string()
            }
        }
        "memory_save" => {
            if redacted.ok {
                "Saved personal memory (redacted in privacy mode).".to_string()
            } else {
                "Failed to save personal memory (redacted in privacy mode).".to_string()
            }
        }
        _ => {
            if redacted.ok {
                "Forgot personal memory (redacted in privacy mode).".to_string()
            } else {
                "Failed to forget personal memory (redacted in privacy mode).".to_string()
            }
        }
    };
    redacted.data = Some(json!({ "redacted": true }));
    redacted
}

fn redact_file_tool_result(result: &ToolResult) -> ToolResult {
    let mut redacted = result.clone();
    redacted.args = json!({ "redacted": true });
    redacted.summary = match result.name.as_str() {
        "file_find" => {
            if redacted.ok {
                let count = redacted
                    .data
                    .as_ref()
                    .and_then(|d| d.get("count"))
                    .and_then(Value::as_u64)
                    .unwrap_or(0);
                format!("Searched local files ({count} matches; redacted in privacy mode).")
            } else {
                "Local file search failed (redacted in privacy mode).".to_string()
            }
        }
        "file_open" => {
            if redacted.ok {
                "Opened local file (redacted in privacy mode).".to_string()
            } else {
                "Failed to open local file (redacted in privacy mode).".to_string()
            }
        }
        _ => {
            if redacted.ok {
                "Previewed local file (redacted in privacy mode).".to_string()
            } else {
                "Failed to preview local file (redacted in privacy mode).".to_string()
            }
        }
    };
    redacted.data = Some(json!({ "redacted": true }));
    redacted
}

fn redact_routine_run_result(result: &ToolResult) -> ToolResult {
    let taint_untrusted = result
        .data
        .as_ref()
        .and_then(|d| d.get("taint_untrusted"))
        .and_then(Value::as_bool)
        == Some(true);
    let is_redacted = result
        .data
        .as_ref()
        .and_then(|d| d.get("redacted"))
        .and_then(Value::as_bool)
        == Some(true);
    if !(is_redacted || taint_untrusted) {
        return result.clone();
    }

    let mut redacted = result.clone();
    let routine = redacted
        .data
        .as_ref()
        .and_then(|d| d.get("routine"))
        .and_then(Value::as_str)
        .map(str::to_string);
    let steps_run = redacted
        .data
        .as_ref()
        .and_then(|d| d.get("steps_run"))
        .and_then(Value::as_u64);
    let all_ok = redacted
        .data
        .as_ref()
        .and_then(|d| d.get("all_ok"))
        .and_then(Value::as_bool)
        .unwrap_or(redacted.ok);
    redacted.summary = if all_ok {
        "Ran voice routine (sensitive step details redacted in privacy mode).".to_string()
    } else {
        "Ran voice routine, but a step failed (details redacted in privacy mode).".to_string()
    };
    let mut data = json!({ "all_ok": all_ok, "redacted": true });
    if let Some(obj) = data.as_object_mut() {
        if let Some(r) = routine {
            obj.insert("routine".to_string(), json!(r));
        }
        if let Some(n) = steps_run {
            obj.insert("steps_run".to_string(), json!(n));
        }
        if taint_untrusted {
            obj.insert("taint_untrusted".to_string(), json!(true));
        }
    }
    redacted.data = Some(data);
    redacted
}
