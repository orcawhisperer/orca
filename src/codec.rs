//! Layer-0 pure-Rust codecs (re-exported from [`orca_tcb::codec`]) and PII scrubbing helpers:
//! - Canonical FIPS 180-4 SHA-256 ([`Sha256`], [`sha256_bytes`], [`sha256_hex`])
//! - Canonical RFC 4648 Base64 encoder ([`encode_base64`])
//! - Canonical single-line text sanitizer & bidi/ellipsis helpers ([`sanitize_single_line`])
//! - Canonical PII / credential scrubber ([`scrub_text_for_training`])
//!
//! Architectural invariant: this module is a pure Layer-0 leaf (`Ce = 0` internal crate
//! dependencies). It NEVER imports any other `crate::*` module.

use std::sync::OnceLock;

use regex::Regex;

pub use orca_tcb::codec::*;

// ============================================================================
// PII / Credential Scrubbing for Training Export & Event Triage
// ============================================================================

/// Scrubs PII and credentials from arbitrary text prior to training-dataset export or cloud
/// triage. Returns `(scrubbed_text, redactions_applied)`.
pub fn scrub_text_for_training(input: &str) -> (String, usize) {
    if input.is_empty() {
        return (String::new(), 0);
    }

    static URL_USERINFO_RE: OnceLock<Regex> = OnceLock::new();
    static URL_QUERY_RE: OnceLock<Regex> = OnceLock::new();
    static URL_FRAGMENT_RE: OnceLock<Regex> = OnceLock::new();
    static KEY_RE: OnceLock<Regex> = OnceLock::new();
    static HOME_PATH_RE: OnceLock<Regex> = OnceLock::new();
    static EMAIL_RE: OnceLock<Regex> = OnceLock::new();
    static IPV4_RE: OnceLock<Regex> = OnceLock::new();
    static NUM_RUN_RE: OnceLock<Regex> = OnceLock::new();

    let url_userinfo_re = URL_USERINFO_RE.get_or_init(|| {
        Regex::new(r#"(?P<scheme>https?://)[^\s/@"'<>)]+@"#).expect("valid URL userinfo regex")
    });
    let url_query_re = URL_QUERY_RE.get_or_init(|| {
        Regex::new(r#"(?P<base>https?://[^\s?"'<>#)]+)\?[^\s"'<>#)]+"#)
            .expect("valid URL query regex")
    });
    let url_fragment_re = URL_FRAGMENT_RE.get_or_init(|| {
        Regex::new(r#"(?P<base>https?://[^\s#"'<>)]+)#[^\s"'<>)]+"#)
            .expect("valid URL fragment regex")
    });
    let key_re = KEY_RE.get_or_init(|| {
        Regex::new(
            r"(?i:\bBearer\s+[A-Za-z0-9._~+/-]{12,}=*)|\beyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}=*|\bAKIA[0-9A-Z]{16}\b|AIza[0-9A-Za-z_-]{20,}|\bsk-[0-9A-Za-z_-]{16,}|\bgh[pousr]_[0-9A-Za-z_]{20,}|\bgithub_pat_[0-9A-Za-z_]{20,}",
        )
        .expect("valid key/token regex")
    });
    let home_path_re = HOME_PATH_RE.get_or_init(|| {
        Regex::new(r"/home/[A-Za-z0-9._-]+(?:(?P<slash>/)|\b)").expect("valid home path regex")
    });
    let email_re = EMAIL_RE.get_or_init(|| {
        Regex::new(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}").expect("valid email regex")
    });
    let ipv4_re = IPV4_RE.get_or_init(|| {
        Regex::new(r"\b(\d{1,3})\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})\b").expect("valid IPv4 regex")
    });
    let num_run_re = NUM_RUN_RE.get_or_init(|| {
        Regex::new(
            r"(?:\+\d{1,3}[ .-]?)?\(\d{2,4}\)[ .-]?\d{3,4}[ .-]?\d{4}|\b(?:\+\d{1,3}[ .-])?\d{3}\.\d{3}\.\d{4}\b|(?:\+\d{1,3}[ -]?)?(?:\d[ -]?){9,}\d",
        )
        .expect("valid digit/phone run regex")
    });

    let mut total = 0usize;

    let step1 = url_userinfo_re.replace_all(input, |caps: &regex::Captures<'_>| {
        total += 1;
        format!("{}[REDACTED_AUTH]@", &caps["scheme"])
    });

    let step2 = url_query_re.replace_all(step1.as_ref(), |caps: &regex::Captures<'_>| {
        total += 1;
        format!("{}?[REDACTED_QUERY]", &caps["base"])
    });

    let step3 = url_fragment_re.replace_all(step2.as_ref(), |caps: &regex::Captures<'_>| {
        total += 1;
        format!("{}#[REDACTED_FRAGMENT]", &caps["base"])
    });

    let step4 = key_re.replace_all(step3.as_ref(), |_caps: &regex::Captures<'_>| {
        total += 1;
        "[REDACTED_KEY]"
    });

    let step5 = home_path_re.replace_all(step4.as_ref(), |caps: &regex::Captures<'_>| {
        total += 1;
        if caps.name("slash").is_some() {
            "/home/<USER>/"
        } else {
            "/home/<USER>"
        }
    });

    let step6 = email_re.replace_all(step5.as_ref(), |_caps: &regex::Captures<'_>| {
        total += 1;
        "[REDACTED_EMAIL]"
    });

    let step7 = ipv4_re.replace_all(step6.as_ref(), |caps: &regex::Captures<'_>| {
        let octets = (
            caps[1].parse::<u8>().ok(),
            caps[2].parse::<u8>().ok(),
            caps[3].parse::<u8>().ok(),
            caps[4].parse::<u8>().ok(),
        );
        match octets {
            (Some(127), Some(_), Some(_), Some(_)) | (Some(0), Some(0), Some(0), Some(0)) => {
                caps[0].to_string()
            }
            (Some(_), Some(_), Some(_), Some(_)) => {
                total += 1;
                "[REDACTED_IP]".to_string()
            }
            _ => caps[0].to_string(),
        }
    });

    let step7_ref = step7.as_ref();
    let step8 = num_run_re.replace_all(step7_ref, |caps: &regex::Captures<'_>| {
        let m = caps.get(0).expect("full match");
        let matched = m.as_str();
        if is_iso_datetime_prefix(matched, &step7_ref[m.end()..]) || is_loopback_ipv4(matched) {
            return matched.to_string();
        }
        total += 1;
        "[REDACTED_NUM]".to_string()
    });

    (step8.into_owned(), total)
}

/// Preserves `YYYY-MM-DD HH` prefixes of `YYYY-MM-DD HH:MM:SS` timestamps from 10-digit redaction.
fn is_iso_datetime_prefix(matched: &str, trailing: &str) -> bool {
    if !trailing.starts_with(':') {
        return false;
    }
    let b = matched.as_bytes();
    b.len() == 13
        && b[4] == b'-'
        && b[7] == b'-'
        && b[10] == b' '
        && b[..4].iter().all(u8::is_ascii_digit)
        && b[5..7].iter().all(u8::is_ascii_digit)
        && b[8..10].iter().all(u8::is_ascii_digit)
        && b[11..13].iter().all(u8::is_ascii_digit)
}

fn is_loopback_ipv4(s: &str) -> bool {
    let mut parts = s.split('.');
    let Some(o1) = parts.next().and_then(|p| p.parse::<u8>().ok()) else {
        return false;
    };
    let Some(_o2) = parts.next().and_then(|p| p.parse::<u8>().ok()) else {
        return false;
    };
    let Some(_o3) = parts.next().and_then(|p| p.parse::<u8>().ok()) else {
        return false;
    };
    let Some(_o4) = parts.next().and_then(|p| p.parse::<u8>().ok()) else {
        return false;
    };
    parts.next().is_none() && o1 == 127
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scrub_text_for_training_redacts_secrets_and_preserves_loopback() {
        let (clean, n) = scrub_text_for_training(
            "contact test@example.org at 127.0.0.1 and 192.168.1.50 using /home/alice/docs",
        );
        assert!(n >= 3);
        assert!(clean.contains("[REDACTED_EMAIL]"));
        assert!(clean.contains("127.0.0.1"));
        assert!(clean.contains("[REDACTED_IP]"));
        assert!(clean.contains("/home/<USER>/docs"));
        assert!(!clean.contains("alice"));
    }
}
