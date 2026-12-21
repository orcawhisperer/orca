//! A spoken project name selects one immediate, non-symlink directory. This
//! deliberately does not rewrite normal dictation or paths for execution jobs.

pub fn valid_name(name: &str) -> bool {
    (1..=64).contains(&name.len())
        && name.starts_with(|c: char| c.is_ascii_alphanumeric())
        && name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, ' ' | '-' | '_'))
}

pub(crate) fn key(name: &str) -> String {
    name.chars()
        .filter(char::is_ascii_alphanumeric)
        .map(|c| c.to_ascii_lowercase())
        .collect()
}

pub fn open_request(input: &str) -> Option<String> {
    let text = input
        .trim()
        .trim_end_matches(['.', '!', '?'])
        .to_ascii_lowercase();
    let request = text.trim_end_matches(" please");
    let request = ["please ", "can you ", "could you "]
        .iter()
        .find_map(|p| request.strip_prefix(p))
        .unwrap_or(request);
    let request = request.strip_prefix("open ")?;
    let request = request
        .strip_prefix("my ")
        .or_else(|| request.strip_prefix("the "))
        .unwrap_or(request);
    let name = request
        .strip_prefix("project ")
        .or_else(|| request.strip_suffix(" project"))?
        .trim();
    let name = name.strip_prefix("called ").unwrap_or(name);
    // An explicit spelling is more reliable than the preceding homophone.
    for marker in [
        ", spelled ",
        " spelled ",
        ", which spells ",
        ", spelt ",
        " spelt ",
    ] {
        if let Some((_, spelling)) = name.split_once(marker) {
            let letters: Vec<_> = spelling
                .split([' ', '-', '.'])
                .filter(|part| !part.is_empty())
                .collect();
            if (2..=24).contains(&letters.len())
                && letters
                    .iter()
                    .all(|part| part.len() == 1 && part.as_bytes()[0].is_ascii_alphabetic())
            {
                return Some(letters.concat());
            }
            return None;
        }
    }
    let name = name.trim();
    if !valid_name(name)
        || name.split_whitespace().any(|w| {
            matches!(
                w,
                "and"
                    | "then"
                    | "in"
                    | "or"
                    | "with"
                    | "from"
                    | "on"
                    | "but"
                    | "without"
                    | "file"
                    | "files"
                    | "folder"
                    | "folders"
            )
        })
    {
        return None;
    }
    Some(name.to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::jobs::resolve_project_folder as resolve;
    use crate::types::JobsConfig;
    #[test]
    fn names_are_local_to_project_open_requests() {
        for (text, expected) in [
            ("Open project whale, spelled B E L", "bel"),
            ("Open my project W H A L E.", "w h a l e"),
            ("Open the vel site project", "vel site"),
            ("Can you open my project B-E-L?", "b-e-l"),
        ] {
            assert_eq!(open_request(text).as_deref(), Some(expected));
        }
        for text in [
            "Well, open Files",
            "open the project folder",
            "open project ../bad",
            "open project vel and run tests",
            "how well is my project doing",
        ] {
            assert!(open_request(text).is_none());
        }
    }

    #[test]
    fn aliases_cannot_shadow_other_projects_or_escape_roots() {
        let home = std::env::temp_dir().join(format!("orca-projects-{}", uuid::Uuid::new_v4()));
        let root = home.join("Work");
        for folder in ["vel", "vel-site", "vel-a-plus"] {
            std::fs::create_dir_all(root.join(folder)).unwrap();
        }
        std::os::unix::fs::symlink(&home, root.join("escape")).unwrap();
        let cfg = JobsConfig {
            allowed_workdirs: vec![root.clone()],
            project_aliases: ["whale", "well", "bel", "beil"]
                .into_iter()
                .map(|word| (word.to_owned(), "vel".to_owned()))
                .collect(),
            ..Default::default()
        };
        for word in ["V E L", "v-e-l", "B E L", "well", "whale", "BEIL"] {
            assert_eq!(resolve(word, &cfg, &home).unwrap(), root.join("vel"));
        }
        assert_eq!(
            resolve("vel site", &cfg, &home).unwrap(),
            root.join("vel-site")
        );
        for word in ["escape", "vel/..", "../vel", "ve", "whales", "vel;ls"] {
            assert!(resolve(word, &cfg, &home).is_err());
        }
        std::fs::create_dir(root.join("well")).unwrap();
        assert!(resolve("well", &cfg, &home).is_err());
        std::fs::remove_dir_all(home).unwrap();
    }
}
