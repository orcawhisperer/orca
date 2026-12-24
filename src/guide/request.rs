//! Explicit control guidance. Never send this request to an action planner.
#[derive(Debug, PartialEq)]
pub enum Guide {
    Show {
        label: String,
        role: Option<&'static str>,
        page_only: bool,
    },
    Clear,
    Clarify,
}

/// Use an explicit request. A question about an ordinary noun, file, or
/// place is not permission to inspect the browser.
pub fn request(raw: &str) -> Option<Guide> {
    let clean = crate::router_t0::strip_wake_prefix(raw)
        .trim()
        .trim_end_matches(['?', '.', '!'])
        .replace('’', "'")
        .to_lowercase();
    let mut text = clean.as_str();
    while let Some(rest) = [
        "could you ",
        "can you ",
        "would you ",
        "will you ",
        "please ",
        "please, ",
        "kindly ",
    ]
    .iter()
    .find_map(|prefix| text.strip_prefix(prefix))
    {
        text = rest.trim_start();
    }
    if matches!(
        text,
        "clear the pointer"
            | "clear pointer"
            | "hide the pointer"
            | "clear the highlight"
            | "clear highlight"
            | "hide the highlight"
    ) {
        return Some(Guide::Clear);
    }
    // Asking where to click grants no permission to operate the control.
    // "Where do I click to export?" can only match a literal Export label.
    let click = [
        "show me where to click",
        "show me where i can click",
        "where do i click",
        "where should i click",
        "where can i click",
        "where to click",
    ]
    .iter()
    .find_map(|prefix| {
        text.strip_prefix(prefix)
            .filter(|rest| rest.is_empty() || rest.starts_with(' '))
    });
    if click.is_some_and(|rest| {
        matches!(
            rest.trim(),
            "" | "here" | "on this page" | "in this window" | "now" | "next"
        )
    }) {
        return Some(Guide::Clarify);
    }
    let point = click.is_some() || text.starts_with("point to ") || text.starts_with("highlight ");
    let target = if let Some(rest) = click {
        let rest = rest.trim();
        rest.strip_prefix("to ")
            .or_else(|| rest.strip_prefix("on "))
            .unwrap_or(rest)
    } else {
        [
            "point to ",
            "highlight ",
            "where is ",
            "where's ",
            "show me where ",
            "show me ",
        ]
        .iter()
        .find_map(|p| text.strip_prefix(p))?
        .trim()
    };
    let page = [
        " on this page",
        " on the page",
        " in this tab",
        " on this website",
        " in this page",
    ]
    .iter()
    .find_map(|suffix| target.strip_suffix(suffix));
    let window = [
        " in this window",
        " in the active window",
        " in this app",
        " on my screen",
        " on this screen",
    ]
    .iter()
    .find_map(|end| target.strip_suffix(end));
    let label = page.or(window).unwrap_or(target);
    let label = label.strip_suffix(" is").unwrap_or(label);
    let label = label.strip_prefix("the ").unwrap_or(label);
    let role = [
        (" radio button", "radio"),
        (" button", "button"),
        (" link", "link"),
        (" switch", "switch"),
        (" toggle", "switch"),
        (" checkbox", "checkbox"),
        (" check box", "checkbox"),
        (" tab", "tab"),
        (" field", "textbox"),
        (" text box", "textbox"),
        (" menu item", "menuitem"),
        (" combo box", "combobox"),
    ]
    .into_iter()
    .find_map(|(end, role)| label.strip_suffix(end).map(|l| (l, role)));
    if !point && role.is_none() && page.is_none() {
        return None;
    }
    let (name, role) = role.map_or((label, None), |(n, r)| (n, Some(r)));
    let name = name.trim().trim_matches(['"', '“', '”', '\'']).trim();
    if name.is_empty()
        || name.chars().count() > 96
        || name.chars().any(char::is_control)
        || matches!(
            name,
            "it" | "this" | "that" | "here" | "button" | "the button" | "link" | "field"
        )
        || [
            " and then ",
            " then ",
            " and click ",
            " and press ",
            " and open ",
        ]
        .iter()
        .any(|w| name.contains(w))
    {
        return Some(Guide::Clarify);
    }
    Some(Guide::Show {
        label: name.into(),
        role,
        page_only: page.is_some(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn local_guide_is_explicit_and_preserves_the_label() {
        for words in [
            "Where is the Dark Mode switch?",
            "Orca, please point to the Dark Mode switch on this page.",
            "Show me where the Dark Mode switch is",
        ] {
            assert_eq!(
                request(words),
                Some(Guide::Show {
                    label: "dark mode".into(),
                    role: Some("switch"),
                    page_only: words.contains("on this page")
                })
            );
        }
        assert_eq!(
            request("Show me the “New tab” button on this page"),
            Some(Guide::Show {
                label: "new tab".into(),
                role: Some("button"),
                page_only: true
            })
        );
        for words in [
            "Where do I click to export?",
            "Show me where to click on Export",
            "Orca, please, show me where to click to Export",
        ] {
            assert_eq!(
                request(words),
                Some(Guide::Show {
                    label: "export".into(),
                    role: None,
                    page_only: false
                }),
                "{words}"
            );
        }
        assert_eq!(
            request("Where do I click on this page?"),
            Some(Guide::Clarify)
        );
        assert_eq!(request("clear the highlight"), Some(Guide::Clear));
        assert_eq!(request("point to Save and click it"), Some(Guide::Clarify));
        for phrase in [
            "Where is London?",
            "How do I point to a link?",
            "Don't point to the settings button",
            "Show me my notes",
        ] {
            assert!(request(phrase).is_none(), "{phrase}");
        }
    }
}
