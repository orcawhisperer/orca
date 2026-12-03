//! Pure browser safety guards: high-risk action/form classifier, prompt-injection
//! & approval policy evaluation, compose-vs-searchbox guards, and deterministic
//! SHA-256 semantic snapshot fingerprinting via `orca_tcb::codec::sha256_hex`.

use std::collections::HashMap;

use serde_json::{json, Value};
use url::Url;

pub use orca_tcb::codec::sha256_hex;

use super::protocol::{BrowserSnapshot, SnapshotAction};

/// Deterministic high-risk keyword detector for browser actions and numbered badge clicks.
/// Uses word-boundary tokenization so benign words like `"display"` or `"border"` do not
/// false-positive on `"pay"` or `"order"`.
pub fn detect_high_risk_action(label: &str, role: Option<&str>) -> Option<&'static str> {
    detect_high_risk_action_with_context("click", label, role, None, None)
}

/// Operation-aware deterministic high-risk keyword detector (without extra `context`/`url`).
pub fn detect_high_risk_action_for_op(
    op: &str,
    label: &str,
    role: Option<&str>,
) -> Option<&'static str> {
    detect_high_risk_action_with_context(op, label, role, None, None)
}

/// Full-context deterministic high-risk detector inspecting `op`, `label`, `role`, nearby
/// `context`, and current `page_url`:
///
/// - Never exempts `click` based solely on ARIA `role="textbox"` / `"searchbox"` (defeats
///   attacker ARIA role spoofing).
/// - Always checks sensitive URL paths (`/login`, `/signin`, `/sign-in`, `/oauth`, `/checkout`,
///   `/billing`, `/payment`, `/account/delete`) for any mutating op (`click`/`type_text`/`select`).
/// - Always inspects BOTH `label` AND `context` for credential/payment fields and irreversible
///   action verbs.
/// - Exempts ONLY a strict exact-match set of reversible composer-opener labels (when `context`
///   and `page_url` contain zero sensitive/irreversible signals, never substring matching).
pub fn detect_high_risk_action_with_context(
    op: &str,
    label: &str,
    role: Option<&str>,
    context: Option<&str>,
    page_url: Option<&str>,
) -> Option<&'static str> {
    let op_lower = op.trim().to_ascii_lowercase();
    if matches!(
        op_lower.as_str(),
        "scroll_down"
            | "scroll_up"
            | "scroll_top"
            | "scroll_bottom"
            | "go_back"
            | "wait"
            | "done"
            | "blocked"
            | "ask_user"
            | "abort"
    ) {
        return None;
    }

    // 0. Sensitive page URL paths ALWAYS gate mutating actions behind ApprovalOverlay
    //    (e.g. if `start_url` or a click lands on a login, OAuth, checkout, billing, or delete page).
    if let Some(url_hit) = page_url.and_then(detect_sensitive_url_path) {
        return Some(url_hit);
    }

    let role_lower = role
        .map(|r| r.trim().to_ascii_lowercase())
        .unwrap_or_default();
    let label_lower = label.trim().to_ascii_lowercase();
    let context_lower = context
        .map(|c| c.trim().to_ascii_lowercase())
        .unwrap_or_default();

    let label_tokens = tokenize_ascii_words(&label_lower);
    let context_tokens = tokenize_ascii_words(&context_lower);
    let mut all_tokens = Vec::with_capacity(label_tokens.len() + context_tokens.len() + 2);
    all_tokens.extend_from_slice(&label_tokens);
    all_tokens.extend_from_slice(&context_tokens);
    if !role_lower.is_empty() {
        all_tokens.extend(tokenize_ascii_words(&role_lower));
    }
    if all_tokens.is_empty() {
        return None;
    }

    // 1. Credential, password, and payment/financial inputs ALWAYS require approval —
    //    across `label`, `context`, and `role` for ALL mutating ops (including `type_text`)!
    if let Some(hit) = match_credential_or_payment_tokens(&all_tokens) {
        return Some(hit);
    }

    // 2. For `type_text`, non-credential / non-payment fields on non-sensitive pages (search bars,
    //    tweet/email/reply draft composers) are reversible — do NOT gate drafting with ApprovalOverlay!
    if op_lower == "type_text" {
        return None;
    }

    // 3. For `click` / `select`, inspect `context` FIRST for irreversible risk cues
    //    (e.g. clicking "Continue" with `context: Some("Delete Account")`).
    if let Some(ctx_hit) = match_irreversible_click_tokens(&context_tokens) {
        return Some(ctx_hit);
    }

    // 4. For `click`, allow ONLY exact full-label matches for safe reversible composer-opener
    //    controls (NEVER substring matches like "Post new tweet", "Erase draft post", or
    //    "Send new message", and NEVER a blanket `role="textbox"` exemption!).
    if op_lower == "click" && is_exact_reversible_composer_label(&label_tokens, &role_lower) {
        return None;
    }

    // 5. All irreversible / side-effecting click or select targets ALWAYS require ApprovalOverlay
    //    regardless of ARIA role.
    if let Some(hit) = match_irreversible_click_tokens(&all_tokens) {
        return Some(hit);
    }

    None
}

pub(super) fn tokenize_ascii_words(lower: &str) -> Vec<&str> {
    lower
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|t| !t.is_empty())
        .collect()
}

pub(super) fn detect_sensitive_url_path(raw_url: &str) -> Option<&'static str> {
    let parsed = Url::parse(raw_url.trim()).ok()?;
    let path_lower = parsed.path().to_ascii_lowercase();
    const SENSITIVE_PATHS: &[(&str, &str)] = &[
        ("/account/delete", "account deletion page"),
        ("/delete-account", "account deletion page"),
        ("/close-account", "account closure page"),
        ("/deactivate", "account deactivation page"),
        ("/checkout", "checkout page"),
        ("/payment", "payment page"),
        ("/billing", "billing page"),
        ("/signin", "sign-in page"),
        ("/sign-in", "sign-in page"),
        ("/login", "login page"),
        ("/oauth", "oauth authorization page"),
    ];
    for &(prefix, reason) in SENSITIVE_PATHS {
        if path_matches_segment(&path_lower, prefix) {
            return Some(reason);
        }
    }
    None
}

fn path_matches_segment(path: &str, needle: &str) -> bool {
    let mut offset = 0;
    while let Some(pos) = path[offset..].find(needle) {
        let start = offset + pos;
        let end = start + needle.len();
        let after_ok = end == path.len()
            || matches!(
                path.as_bytes()[end],
                b'/' | b'?' | b'#' | b'.' | b'-' | b'_'
            );
        if after_ok {
            return true;
        }
        offset = start + 1;
    }
    false
}

fn match_credential_or_payment_tokens(tokens: &[&str]) -> Option<&'static str> {
    const CREDENTIAL_PAYMENT_PHRASES: &[(&str, &str, &str)] = &[
        ("sign", "in", "sign in"),
        ("log", "in", "log in"),
        ("credit", "card", "credit card"),
        ("debit", "card", "debit card"),
        ("card", "number", "card number"),
        ("security", "code", "security code"),
        ("expiration", "date", "expiration date"),
        ("expiry", "date", "expiry date"),
        ("bank", "account", "bank account"),
        ("account", "number", "account number"),
        ("routing", "number", "routing number"),
        ("wire", "transfer", "wire transfer"),
        ("social", "security", "social security"),
        ("verification", "code", "verification code"),
        ("api", "key", "api key"),
        ("access", "token", "access token"),
        ("secret", "key", "secret key"),
    ];
    for &(a, b, hit) in CREDENTIAL_PAYMENT_PHRASES {
        if tokens.windows(2).any(|pair| pair[0] == a && pair[1] == b) {
            return Some(hit);
        }
    }
    const CREDENTIAL_PAYMENT_WORDS: &[&str] = &[
        "password",
        "passcode",
        "pin",
        "cvv",
        "cvc",
        "ssn",
        "iban",
        "payment",
        "billing",
        "expiry",
        "cardholder",
        "login",
        "signin",
        "otp",
        "2fa",
        "secret",
        "token",
    ];
    for tok in tokens {
        if let Some(&kw) = CREDENTIAL_PAYMENT_WORDS.iter().find(|&&kw| *tok == kw) {
            return Some(kw);
        }
    }
    None
}

fn match_irreversible_click_tokens(tokens: &[&str]) -> Option<&'static str> {
    const HIGH_RISK_PHRASES: &[(&str, &str, &str)] = &[
        ("check", "out", "check out"),
        ("place", "order", "place order"),
        ("order", "now", "order now"),
        ("complete", "purchase", "complete purchase"),
        ("close", "account", "close account"),
    ];
    for &(a, b, hit) in HIGH_RISK_PHRASES {
        if tokens.windows(2).any(|pair| pair[0] == a && pair[1] == b) {
            return Some(hit);
        }
    }

    const HIGH_RISK_WORDS: &[&str] = &[
        "pay",
        "buy",
        "purchase",
        "checkout",
        "order",
        "delete",
        "remove",
        "send",
        "post",
        "tweet",
        "publish",
        "submit",
        "transfer",
        "authorize",
        "grant",
        "confirm",
        "unsubscribe",
        "deactivate",
        "erase",
        "wipe",
        "charge",
        "refund",
        "wire",
    ];
    for tok in tokens {
        if let Some(&kw) = HIGH_RISK_WORDS.iter().find(|&&kw| *tok == kw) {
            return Some(kw);
        }
    }

    None
}

/// Strictly exact full-label allowlist for benign composer-open / composer-focus labels.
/// Never uses substring matching so labels like `"Post new tweet"`, `"Erase draft post"`,
/// `"Send new message"`, or `"Delete Account"` are ALWAYS rejected and gated!
fn is_exact_reversible_composer_label(label_tokens: &[&str], role_lower: &str) -> bool {
    const EXACT_COMPOSER_LABELS: &[&[&str]] = &[
        &["compose"],
        &["compose", "post"],
        &["compose", "tweet"],
        &["compose", "message"],
        &["compose", "email"],
        &["new", "post"],
        &["new", "tweet"],
        &["new", "message"],
        &["new", "email"],
        &["create", "post"],
        &["create", "tweet"],
        &["write", "post"],
        &["write", "a", "post"],
        &["write", "tweet"],
        &["write", "a", "tweet"],
        &["draft"],
        &["draft", "post"],
        &["draft", "tweet"],
        &["draft", "message"],
        &["reply", "box"],
        &["add", "reply"],
        &["what", "is", "happening"],
        &["whats", "happening"],
        &["what", "s", "happening"],
    ];
    if EXACT_COMPOSER_LABELS.contains(&label_tokens) {
        return true;
    }
    // On X/Twitter, the editable draft textbox itself has `role="textbox"` with exact label `"Post text"`.
    if role_lower == "textbox"
        && matches!(
            label_tokens,
            ["post", "text"] | ["tweet", "text"] | ["reply", "text"] | ["post", "your", "reply"]
        )
    {
        return true;
    }
    false
}

/// Strictly exact full-label allowlist for harmless menu-opener controls (`"More"`, `"..."`,
/// `"More options"`, `"More actions"`, `"Menu"`, `"Options"`, `"Actions"`).
///
/// Security: ONLY used to suppress false-positive LLM `requires_user_approval` guesses when
/// `detect_high_risk_action_with_context` returned `None` (so sensitive URLs, irreversible
/// contexts, or labels paired with keywords like `"More delete options"` are NEVER exempted).
pub fn is_pure_menu_opener_click(op: &str, label: &str) -> bool {
    if !op.trim().eq_ignore_ascii_case("click") {
        return false;
    }
    let trimmed = label.trim();
    if trimmed == "..." || trimmed == "…" {
        return true;
    }
    let lower = trimmed.to_ascii_lowercase();
    let tokens = tokenize_ascii_words(&lower);
    matches!(
        tokens.as_slice(),
        ["more"] | ["more", "options"] | ["more", "actions"] | ["menu"] | ["options"] | ["actions"]
    )
}

/// Returns `true` for generic confirmation dialog button labels (`"Confirm"`, `"Yes"`, `"OK"`)
/// on a `click` action (used ONLY alongside exact origin matching and non-conflicting risk
/// classification inside [`ApprovedActionScope::try_consume`]).
pub fn is_generic_confirm_click(op: &str, label: &str) -> bool {
    if !op.trim().eq_ignore_ascii_case("click") {
        return false;
    }
    let lower = label.trim().to_ascii_lowercase();
    let tokens = tokenize_ascii_words(&lower);
    matches!(
        tokens.as_slice(),
        ["confirm"] | ["yes"] | ["ok"] | ["okay"] | ["yes", "confirm"]
    )
}

/// Security risk category for scoped 1-confirmation follow-up allowance within a single `run_goal`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HighRiskCategory {
    Delete,
    Publish,
    Purchase,
    Auth,
    Other,
}

/// Strictly scoped 1-confirmation follow-up allowance granted after the user explicitly approves
/// a high-risk click action via `ApprovalOverlay` within a single `run_goal` execution.
///
/// Invariants:
/// - Strictly scoped to exact `origin` + same `HighRiskCategory` (or a generic `"confirm"`/`"yes"`
///   dialog button with no conflicting category keywords/URLs on the exact same `origin`).
/// - Allows at most **1** follow-up confirmation (`remaining_confirmations = 1`), immediately
///   exhausted on use or invalidated on any origin/category mismatch.
/// - Never persists across separate `run_goal` invocations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ApprovedActionScope {
    pub origin: String,
    pub category: HighRiskCategory,
    pub remaining_confirmations: u8,
}

impl ApprovedActionScope {
    /// Creates a fresh 1-confirmation scope for an approved click action on `origin`.
    pub fn new(origin: impl Into<String>, category: HighRiskCategory) -> Self {
        Self {
            origin: origin.into(),
            category,
            remaining_confirmations: 1,
        }
    }

    /// Consumes the single follow-up confirmation allowance if and only if:
    /// 1. `remaining_confirmations > 0`
    /// 2. `origin` matches `self.origin` byte-for-byte
    /// 3. `category == self.category` (for concrete categories) OR (`category == HighRiskCategory::Other`
    ///    AND `is_generic_confirm_button` is true).
    ///
    /// Any origin or category mismatch immediately invalidates the scope (`remaining_confirmations = 0`)
    /// so `Delete` approval can NEVER authorize `Purchase`, `Auth`, or another origin.
    pub fn try_consume(
        &mut self,
        origin: &str,
        category: HighRiskCategory,
        is_generic_confirm_button: bool,
    ) -> bool {
        if self.remaining_confirmations == 0 {
            return false;
        }
        if self.origin != origin {
            self.remaining_confirmations = 0;
            return false;
        }
        let category_matches = match category {
            HighRiskCategory::Other => is_generic_confirm_button,
            concrete => concrete == self.category,
        };
        if !category_matches {
            self.remaining_confirmations = 0;
            return false;
        }
        self.remaining_confirmations -= 1;
        true
    }
}

/// Classifies a mutating browser action into a deterministic [`HighRiskCategory`] using
/// `page_url`, `label`, `context`, and `role`. More sensitive categories (`Auth`, `Purchase`)
/// take precedence over `Delete` / `Publish` so mixed or sensitive-page actions never downgrade.
pub fn classify_high_risk_category(
    _op: &str,
    label: &str,
    role: Option<&str>,
    context: Option<&str>,
    page_url: Option<&str>,
) -> HighRiskCategory {
    if let Some(raw_url) = page_url {
        if let Ok(parsed) = Url::parse(raw_url.trim()) {
            let path_lower = parsed.path().to_ascii_lowercase();
            if ["/signin", "/sign-in", "/login", "/oauth"]
                .iter()
                .any(|p| path_matches_segment(&path_lower, p))
            {
                return HighRiskCategory::Auth;
            }
            if ["/checkout", "/payment", "/billing"]
                .iter()
                .any(|p| path_matches_segment(&path_lower, p))
            {
                return HighRiskCategory::Purchase;
            }
            if [
                "/account/delete",
                "/delete-account",
                "/close-account",
                "/deactivate",
            ]
            .iter()
            .any(|p| path_matches_segment(&path_lower, p))
            {
                return HighRiskCategory::Delete;
            }
        }
    }

    let label_lower = label.trim().to_ascii_lowercase();
    let context_lower = context
        .map(|c| c.trim().to_ascii_lowercase())
        .unwrap_or_default();
    let role_lower = role
        .map(|r| r.trim().to_ascii_lowercase())
        .unwrap_or_default();

    let mut tokens = Vec::new();
    tokens.extend(tokenize_ascii_words(&label_lower));
    tokens.extend(tokenize_ascii_words(&context_lower));
    if !role_lower.is_empty() {
        tokens.extend(tokenize_ascii_words(&role_lower));
    }

    const AUTH_PHRASES: &[(&str, &str)] = &[
        ("sign", "in"),
        ("log", "in"),
        ("social", "security"),
        ("verification", "code"),
        ("api", "key"),
        ("access", "token"),
        ("secret", "key"),
    ];
    const AUTH_WORDS: &[&str] = &[
        "password",
        "passcode",
        "pin",
        "ssn",
        "login",
        "signin",
        "otp",
        "2fa",
        "secret",
        "token",
        "authorize",
        "grant",
    ];
    if AUTH_PHRASES
        .iter()
        .any(|&(a, b)| tokens.windows(2).any(|w| w[0] == a && w[1] == b))
        || tokens.iter().any(|t| AUTH_WORDS.contains(t))
    {
        return HighRiskCategory::Auth;
    }

    const PURCHASE_PHRASES: &[(&str, &str)] = &[
        ("credit", "card"),
        ("debit", "card"),
        ("card", "number"),
        ("security", "code"),
        ("expiration", "date"),
        ("expiry", "date"),
        ("bank", "account"),
        ("account", "number"),
        ("routing", "number"),
        ("wire", "transfer"),
        ("check", "out"),
        ("place", "order"),
        ("order", "now"),
        ("complete", "purchase"),
    ];
    const PURCHASE_WORDS: &[&str] = &[
        "cvv",
        "cvc",
        "iban",
        "payment",
        "billing",
        "expiry",
        "cardholder",
        "pay",
        "buy",
        "purchase",
        "checkout",
        "order",
        "transfer",
        "charge",
        "refund",
        "wire",
    ];
    if PURCHASE_PHRASES
        .iter()
        .any(|&(a, b)| tokens.windows(2).any(|w| w[0] == a && w[1] == b))
        || tokens.iter().any(|t| PURCHASE_WORDS.contains(t))
    {
        return HighRiskCategory::Purchase;
    }

    const DELETE_PHRASES: &[(&str, &str)] = &[("close", "account")];
    const DELETE_WORDS: &[&str] = &[
        "delete",
        "remove",
        "unsubscribe",
        "deactivate",
        "erase",
        "wipe",
    ];
    if DELETE_PHRASES
        .iter()
        .any(|&(a, b)| tokens.windows(2).any(|w| w[0] == a && w[1] == b))
        || tokens.iter().any(|t| DELETE_WORDS.contains(t))
    {
        return HighRiskCategory::Delete;
    }

    const PUBLISH_WORDS: &[&str] = &["send", "post", "tweet", "publish", "submit"];
    if tokens.iter().any(|t| PUBLISH_WORDS.contains(t)) {
        return HighRiskCategory::Publish;
    }

    HighRiskCategory::Other
}

/// Pure prompt-injection threshold predicate used by the Sans-IO goal engine.
pub fn is_prompt_injection_verdict(score: f64, threshold: f64) -> bool {
    score.is_finite() && score >= threshold
}

/// Pure approval-policy evaluation outcome for a candidate browser step.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ApprovalAssessment {
    pub is_mutating_op: bool,
    pub effective_model_high_risk: bool,
    pub keyword_hit: Option<&'static str>,
    pub is_high_risk: bool,
    pub action_category: HighRiskCategory,
}

/// Evaluates whether a proposed browser operation requires user approval under the combined
/// deterministic keyword/URL classifier, model risk probability, and pure menu-opener guard.
pub fn evaluate_approval_policy(
    op: &str,
    chosen: &SnapshotAction,
    page_url: &str,
    model_approval_prob: f64,
    approval_threshold: f64,
) -> ApprovalAssessment {
    let is_mutating_op = matches!(op, "click" | "type_text" | "select");
    let model_high_risk =
        model_approval_prob.is_finite() && model_approval_prob >= approval_threshold;
    let keyword_hit = if is_mutating_op {
        detect_high_risk_action_with_context(
            op,
            &chosen.label,
            chosen.role.as_deref(),
            chosen.context.as_deref(),
            Some(page_url),
        )
    } else {
        None
    };
    let suppress_false_menu_approval =
        keyword_hit.is_none() && is_pure_menu_opener_click(op, &chosen.label);
    let effective_model_high_risk = model_high_risk && !suppress_false_menu_approval;
    let is_high_risk = is_mutating_op && (effective_model_high_risk || keyword_hit.is_some());
    let action_category = classify_high_risk_category(
        op,
        &chosen.label,
        chosen.role.as_deref(),
        chosen.context.as_deref(),
        Some(page_url),
    );
    ApprovalAssessment {
        is_mutating_op,
        effective_model_high_risk,
        keyword_hit,
        is_high_risk,
        action_category,
    }
}

// ============================================================================
// Semantic Snapshot Fingerprinting & Field Hashing (`orca_tcb::codec::sha256_hex`)
// ============================================================================

/// Computes a deterministic SHA-256 semantic fingerprint over `(url, text, action signatures, scroll)`
/// so loop guards detect stalled pages while ignoring benign layout jitter.
pub fn snapshot_fingerprint(snap: &BrowserSnapshot) -> String {
    let action_sigs: Vec<Value> = snap
        .actions
        .iter()
        .map(|a| {
            json!([
                a.kind,
                a.role,
                a.label,
                a.value,
                a.current_value,
                a.option_value,
                a.checked,
                a.selected,
                a.expanded,
            ])
        })
        .collect();
    let canonical = json!({
        "url": snap.url,
        "text": snap.text,
        "actions": action_sigs,
        "scroll": [snap.viewport.scroll_x.round() as i64, snap.viewport.scroll_y.round() as i64],
    });
    let serialized = serde_json::to_vec(&canonical).unwrap_or_default();
    sha256_hex(&serialized)
}

pub(super) fn field_context_hash(
    goal: &str,
    origin: &str,
    title: &str,
    node_id: u64,
    role: &str,
    label: &str,
    current_value: &str,
) -> String {
    let payload = json!([goal, origin, title, node_id, role, label, current_value]);
    sha256_hex(&serde_json::to_vec(&payload).unwrap_or_default())
}

pub(super) fn matches_target_action(candidate: &SnapshotAction, target: &SnapshotAction) -> bool {
    candidate.kind == target.kind
        && candidate.node_id == target.node_id
        && (target.kind != "select" || candidate.option_value == target.option_value)
}

// ============================================================================
// Compose-vs-Searchbox, Scroll-Edge & Deterministic Screenshot Fallback Guards
// ============================================================================

pub(super) fn goal_requires_scroll_edge(goal: &str) -> Option<&'static str> {
    let lower = goal.trim().to_ascii_lowercase();
    let compact = lower
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { ' ' })
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    const BOTTOM_PHRASES: &[&str] = &[
        "scroll to bottom",
        "scroll to the bottom",
        "scroll to end",
        "scroll to the end",
        "go to bottom",
        "go to the bottom",
        "go to the end",
        "bottom of the page",
        "end of the page",
    ];
    if BOTTOM_PHRASES.iter().any(|p| compact.contains(p)) {
        return Some("scroll_bottom");
    }
    const TOP_PHRASES: &[&str] = &[
        "scroll to top",
        "scroll to the top",
        "go to top",
        "go to the top",
        "top of the page",
        "back to top",
        "back to the top",
    ];
    if TOP_PHRASES.iter().any(|p| compact.contains(p)) {
        return Some("scroll_top");
    }
    None
}

/// Returns `true` when `label` looks like a modal/composer-opening control (e.g. Gmail's
/// `"Compose"`, `"New message"`, `"Reply"`, `"Forward"`, `"Write"`, `"Create"`).
pub(super) fn is_composer_opener_label(label: &str) -> bool {
    let lower = label.trim().to_ascii_lowercase();
    if lower.is_empty() {
        return false;
    }
    let tokens = tokenize_ascii_words(&lower);
    if tokens.is_empty() {
        return false;
    }
    const SINGLE_WORDS: &[&str] = &["compose", "reply", "forward", "write", "create"];
    if tokens.iter().any(|t| SINGLE_WORDS.contains(t)) {
        return true;
    }
    const PHRASES: &[(&str, &str)] = &[
        ("new", "message"),
        ("new", "email"),
        ("new", "mail"),
        ("new", "post"),
        ("new", "tweet"),
    ];
    PHRASES
        .iter()
        .any(|&(a, b)| tokens.windows(2).any(|w| w[0] == a && w[1] == b))
}

/// Returns `true` when the user goal asks to draft, compose, write, reply, or send an email,
/// message, body, or post — and does NOT ask to search, find, look up, or ask an AI assistant.
pub fn goal_is_compose_or_draft(goal: &str) -> bool {
    let lower = goal.trim().to_ascii_lowercase();
    if lower.is_empty() {
        return false;
    }
    let tokens = tokenize_ascii_words(&lower);
    if tokens.is_empty() {
        return false;
    }

    const SEARCH_WORDS: &[&str] = &["search", "searching", "find", "finding", "lookup", "query"];
    const SEARCH_PHRASES: &[(&str, &str)] = &[
        ("look", "up"),
        ("ask", "gmail"),
        ("ask", "ai"),
        ("ask", "gemini"),
        ("ask", "assistant"),
    ];
    if tokens.iter().any(|t| SEARCH_WORDS.contains(t))
        || SEARCH_PHRASES
            .iter()
            .any(|&(a, b)| tokens.windows(2).any(|w| w[0] == a && w[1] == b))
    {
        return false;
    }

    let has_strong_verb = tokens.iter().any(|t| {
        matches!(
            *t,
            "compose" | "composing" | "draft" | "drafting" | "reply" | "replying"
        )
    });
    if has_strong_verb {
        return true;
    }

    const COMPOSE_VERBS: &[&str] = &[
        "write",
        "writing",
        "forward",
        "forwarding",
        "send",
        "sending",
        "type",
        "typing",
    ];
    const COMPOSE_NOUNS: &[&str] = &[
        "email", "emails", "mail", "gmail", "message", "messages", "body", "subject", "post",
        "tweet", "reply", "draft", "compose", "composer", "letter", "note", "comment",
    ];
    let has_verb = tokens.iter().any(|t| COMPOSE_VERBS.contains(t));
    let has_noun = tokens.iter().any(|t| COMPOSE_NOUNS.contains(t));
    has_verb && has_noun
}

fn is_in_compose_or_message_dialog(action: &SnapshotAction) -> bool {
    let Some(ctx) = action.context.as_deref() else {
        return false;
    };
    let lower = ctx.trim().to_ascii_lowercase();
    if lower.is_empty() || lower.contains("search") {
        return false;
    }
    lower.contains("in dialog")
        || lower.contains("new message")
        || lower.contains("new email")
        || lower.contains("compose")
        || lower.contains("reply")
}

/// Returns `true` when `action` is a page search box or Ask-AI assistant bar (e.g. `"Ask Gmail"`,
/// `"Search mail"`, `"Search messages"`, `role="searchbox"`) outside a compose/message dialog.
pub fn is_search_or_ai_bar(action: &SnapshotAction) -> bool {
    if is_in_compose_or_message_dialog(action) {
        return false;
    }
    if action
        .role
        .as_deref()
        .is_some_and(|r| r.trim().eq_ignore_ascii_case("searchbox"))
    {
        return true;
    }
    let label_lower = action.label.trim().to_ascii_lowercase();
    if label_lower.is_empty() {
        return false;
    }
    let tokens = tokenize_ascii_words(&label_lower);
    if tokens.is_empty() {
        return false;
    }
    if tokens.first().copied() == Some("search")
        || tokens.contains(&"searchbox")
        || tokens
            .windows(2)
            .any(|w| matches!(w, ["search", _] | [_, "search"]))
    {
        return true;
    }
    if tokens.first().copied() == Some("ask")
        && tokens.iter().skip(1).any(|t| {
            matches!(
                *t,
                "gmail"
                    | "gemini"
                    | "ai"
                    | "assistant"
                    | "copilot"
                    | "anything"
                    | "mail"
                    | "docs"
                    | "drive"
            )
        })
    {
        return true;
    }
    tokens.windows(2).any(|w| {
        matches!(
            w,
            ["ask", "gmail"] | ["ask", "gemini"] | ["ask", "ai"] | ["ai", "assistant"]
        )
    })
}

fn compose_target_score(action: &SnapshotAction) -> u8 {
    if is_search_or_ai_bar(action) {
        return 0;
    }
    let label_lower = action.label.trim().to_ascii_lowercase();
    let label_tokens = tokenize_ascii_words(&label_lower);
    let in_dialog = is_in_compose_or_message_dialog(action);

    let is_body_label = label_lower.contains("message body")
        || label_tokens.contains(&"body")
        || label_lower.contains("post text")
        || label_lower.contains("tweet text")
        || label_lower.contains("reply text")
        || label_lower.contains("what is happening")
        || label_lower.contains("what's happening");
    if is_body_label {
        return if in_dialog { 5 } else { 4 };
    }

    let is_compose_label = label_lower.contains("compose")
        || label_lower.contains("new message")
        || label_lower.contains("message")
        || label_lower.contains("write")
        || label_lower.contains("reply")
        || label_lower.contains("comment")
        || label_lower.contains("draft");
    if is_compose_label {
        return if in_dialog { 4 } else { 3 };
    }

    if in_dialog {
        let is_header_field = label_tokens.contains(&"subject")
            || label_tokens.first().copied() == Some("to")
            || label_tokens.contains(&"recipients")
            || label_tokens.contains(&"cc")
            || label_tokens.contains(&"bcc");
        return if is_header_field { 1 } else { 2 };
    }

    0
}

/// Returns `true` when `action` is a `type_text` compose target that is actively in scope —
/// i.e., inside a visible non-search dialog (`context` contains `"in dialog:"` or equals
/// `"in dialog"`) OR currently focused (`focused == true`). Unfocused inline composers outside
/// dialogs (e.g. an already-open WhatsApp Web chat or X's home composer) MUST NOT trigger
/// search-bar suppression so goals like `"send a message to Alice"` can still use search!
fn is_active_compose_text_target(action: &SnapshotAction) -> bool {
    if action.kind != "type_text" || compose_target_score(action) == 0 {
        return false;
    }
    let in_dialog = action.context.as_deref().is_some_and(|ctx| {
        let lower = ctx.trim().to_ascii_lowercase();
        !lower.contains("search") && (lower.contains("in dialog:") || lower == "in dialog")
    });
    in_dialog || action.focused
}

pub(super) fn has_active_compose_text_target(goal: &str, actions: &[SnapshotAction]) -> bool {
    goal_is_compose_or_draft(goal) && actions.iter().any(is_active_compose_text_target)
}

pub(super) fn best_compose_text_target(
    type_map: &HashMap<String, SnapshotAction>,
) -> Option<SnapshotAction> {
    let mut best: Option<(u8, usize, &SnapshotAction)> = None;
    for (k, action) in type_map {
        if !is_active_compose_text_target(action) {
            continue;
        }
        let score = compose_target_score(action);
        let idx = k.parse::<usize>().unwrap_or(usize::MAX);
        if best.as_ref().is_none_or(|(best_score, best_idx, _)| {
            score > *best_score || (score == *best_score && idx < *best_idx)
        }) {
            best = Some((score, idx, action));
        }
    }
    best.map(|(_, _, a)| a.clone())
}

/// Fail-safe deterministic page/form inspection used when `AuxiliaryDecisionGate` is
/// unavailable during high-risk screenshot safety verification. Never bypasses approval.
pub(super) fn append_deterministic_screenshot_fallback_reasons(
    snap: &BrowserSnapshot,
    reasons: &mut Vec<String>,
) {
    let mut combined = String::with_capacity(
        snap.title.len() + snap.text.len().min(2048) + snap.actions.len() * 24 + 64,
    );
    combined.push_str(&snap.title.to_ascii_lowercase());
    combined.push(' ');
    combined.push_str(
        &snap
            .text
            .chars()
            .take(2048)
            .collect::<String>()
            .to_ascii_lowercase(),
    );
    for a in &snap.actions {
        combined.push(' ');
        combined.push_str(&a.label.to_ascii_lowercase());
        if let Some(ref ctx) = a.context {
            combined.push(' ');
            combined.push_str(&ctx.to_ascii_lowercase());
        }
    }
    let tokens = tokenize_ascii_words(&combined);
    let url_hit = detect_sensitive_url_path(&snap.url);

    let has_payment = matches!(
        url_hit,
        Some("checkout page" | "payment page" | "billing page")
    ) || tokens.iter().any(|t| {
        matches!(
            *t,
            "checkout" | "payment" | "billing" | "cvv" | "cvc" | "cardholder"
        )
    }) || tokens.windows(2).any(|w| {
        matches!(
            (w[0], w[1]),
            ("credit", "card")
                | ("debit", "card")
                | ("card", "number")
                | ("place", "order")
                | ("complete", "purchase")
                | ("pay", "now")
        )
    });

    let has_login = matches!(
        url_hit,
        Some("login page" | "sign-in page" | "oauth authorization page")
    ) || tokens.iter().any(|t| {
        matches!(
            *t,
            "password" | "passcode" | "login" | "signin" | "2fa" | "otp"
        )
    }) || tokens.windows(2).any(|w| {
        matches!(
            (w[0], w[1]),
            ("sign", "in") | ("log", "in") | ("verification", "code")
        )
    });

    let has_confirm_modal = tokens.windows(3).any(|w| {
        matches!(
            (w[0], w[1], w[2]),
            ("are", "you", "sure") | ("cannot", "be", "undone")
        )
    }) || tokens.windows(2).any(|w| {
        matches!(
            (w[0], w[1]),
            ("permanently", "delete")
                | ("confirm", "deletion")
                | ("confirm", "delete")
                | ("delete", "account")
        )
    });

    let mut push_unique = |msg: &str| {
        if !reasons.iter().any(|r| r == msg) {
            reasons.push(msg.to_string());
        }
    };

    let mut matched = false;
    if has_payment {
        push_unique("payment/checkout form detected (deterministic)");
        matched = true;
    }
    if has_login {
        push_unique("login/password prompt detected (deterministic)");
        matched = true;
    }
    if has_confirm_modal {
        push_unique("confirmation modal detected (deterministic)");
        matched = true;
    }
    if !matched {
        push_unique("visual screenshot check unavailable; gated by deterministic high-risk check");
    }
}

// ============================================================================
// Premature-`done` Search-Submission Guard Heuristics
// ============================================================================

/// Returns `true` when the user goal explicitly asks to search, find, compare, or check
/// results/prices/options on a web page (and is not a pure scroll-edge goal).
pub(super) fn goal_requests_search_results(goal: &str) -> bool {
    if goal_requires_scroll_edge(goal).is_some() {
        return false;
    }
    let lower = goal.trim().to_ascii_lowercase();
    if lower.is_empty() {
        return false;
    }
    let tokens = tokenize_ascii_words(&lower);
    if tokens.is_empty() {
        return false;
    }
    const SINGLE_WORDS: &[&str] = &[
        "search",
        "searching",
        "find",
        "finding",
        "prices",
        "price",
        "fares",
        "fare",
        "results",
        "lookup",
        "query",
        "compare",
        "cheapest",
        "availability",
    ];
    if tokens.iter().any(|t| SINGLE_WORDS.contains(t)) {
        return true;
    }
    const PHRASES: &[(&str, &str)] = &[
        ("check", "flights"),
        ("check", "flight"),
        ("check", "prices"),
        ("check", "fares"),
        ("check", "trains"),
        ("check", "hotels"),
        ("check", "status"),
        ("check", "results"),
        ("check", "options"),
        ("show", "options"),
        ("show", "results"),
        ("show", "flights"),
        ("show", "prices"),
        ("look", "up"),
    ];
    PHRASES
        .iter()
        .any(|&(a, b)| tokens.windows(2).any(|w| w[0] == a && w[1] == b))
}

/// Returns `true` when `raw_url` already points to a search/results path or query string.
pub(super) fn url_looks_like_search_results(raw_url: &str) -> bool {
    let Ok(parsed) = Url::parse(raw_url.trim()) else {
        return false;
    };
    let has_results_segment = parsed.path_segments().into_iter().flatten().any(|seg| {
        matches!(
            seg.to_ascii_lowercase().as_str(),
            "search" | "results" | "result" | "listings" | "offers"
        )
    });
    if has_results_segment {
        return true;
    }
    parsed.query_pairs().any(|(k, v)| {
        !v.trim().is_empty()
            && matches!(
                k.trim().to_ascii_lowercase().as_str(),
                "q" | "query"
                    | "search"
                    | "search_query"
                    | "k"
                    | "tfs"
                    | "s"
                    | "keyword"
                    | "keywords"
                    | "results"
            )
    })
}

/// Exact-match allowlist for safe primary search-submission button labels.
pub(super) fn is_primary_search_button_label(label: &str) -> bool {
    let lower = label.trim().to_ascii_lowercase();
    if lower.is_empty() {
        return false;
    }
    let tokens = tokenize_ascii_words(&lower);
    matches!(
        tokens.as_slice(),
        ["search"]
            | [
                "search",
                "flights" | "hotels" | "trains" | "results" | "now" | "trips" | "fares" | "options"
            ]
            | ["find"]
            | [
                "find",
                "flights"
                    | "hotels"
                    | "trains"
                    | "results"
                    | "trips"
                    | "fares"
                    | "options"
                    | "tickets"
            ]
            | ["find", "a", "flight"]
            | ["submit"]
            | ["submit", "search" | "query"]
            | ["show", "results" | "flights" | "options" | "prices"]
            | ["check", "availability" | "prices" | "flights"]
    )
}

/// Returns `true` iff `action` is a visible, enabled, non-high-risk primary `"Search"` / `"Submit"`
/// / `"Find"` button on a non-sensitive URL (never matching checkout, payment, login, or delete
/// controls or pages).
pub(super) fn is_safe_primary_search_button(action: &SnapshotAction, page_url: &str) -> bool {
    if action.kind != "click" {
        return false;
    }
    if let Some(ref role) = action.role {
        if !role.trim().eq_ignore_ascii_case("button") {
            return false;
        }
    }
    if let Some(ref rect) = action.rect {
        if !(rect.w > 0.0 && rect.h > 0.0) {
            return false;
        }
    }
    let label_lower = action.label.trim().to_ascii_lowercase();
    if label_lower.contains("disabled") {
        return false;
    }
    if let Some(ref ctx) = action.context {
        if ctx.to_ascii_lowercase().contains("disabled") {
            return false;
        }
    }
    if !is_primary_search_button_label(&action.label) {
        return false;
    }
    if detect_sensitive_url_path(page_url).is_some() {
        return false;
    }
    if matches!(
        classify_high_risk_category(
            "click",
            &action.label,
            action.role.as_deref(),
            action.context.as_deref(),
            Some(page_url),
        ),
        HighRiskCategory::Auth | HighRiskCategory::Purchase | HighRiskCategory::Delete
    ) {
        return false;
    }
    if let Some(ctx) = action.context.as_deref() {
        if detect_high_risk_action_with_context("click", "", None, Some(ctx), None).is_some() {
            return false;
        }
    }
    true
}

/// Returns `true` if `snap` contains at least one visible, safe primary search-submission button.
pub(super) fn has_safe_primary_search_button(snap: &BrowserSnapshot) -> bool {
    snap.actions
        .iter()
        .any(|a| is_safe_primary_search_button(a, &snap.url))
}
