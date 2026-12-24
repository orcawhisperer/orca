//! Installation of the published voice and text models. Custom models are
//! never silently replaced or treated as verified distribution files.

use super::ModelDownloadSpec;
use crate::fs_safe;
use ring::digest::{Context, SHA256};
use std::fs;
use std::io::{self, ErrorKind, Read};
use std::path::{Path, PathBuf};
use std::time::Duration;
use tokio::io::AsyncWriteExt;

impl ModelDownloadSpec {
    /// Verify one distribution file offline. Regular files can be read only
    /// up to the published length plus one byte, even if another process
    /// grows the file during the read.
    pub fn verify_file(&self, path: &Path) -> io::Result<()> {
        fs_safe::reject_symlink_path(path)?;
        let file = fs_safe::open_file_nofollow(path)?;
        if file.metadata()?.len() != self.bytes {
            return Err(self.mismatch());
        }
        let mut file = file.take(self.bytes.saturating_add(1));
        let mut hash = Context::new(&SHA256);
        let mut buffer = vec![0; 65536];
        loop {
            let bytes = file.read(&mut buffer)?;
            if bytes == 0 {
                break;
            }
            hash.update(&buffer[..bytes]);
        }
        if file.limit() != 1
            || hash
                .finish()
                .as_ref()
                .iter()
                .map(|byte| format!("{byte:02x}"))
                .collect::<String>()
                != self.sha256
        {
            return Err(self.mismatch());
        }
        Ok(())
    }

    fn mismatch(&self) -> io::Error {
        io::Error::new(ErrorKind::InvalidData, format!(
            "{} does not match the published size and SHA-256. Keep custom files separate. Move any existing file aside before retrying.",
            self.filename
        ))
    }

    pub(crate) async fn check_cached(&self, path: &Path) -> io::Result<bool> {
        let spec = *self;
        let path = path.to_owned();
        match tokio::task::spawn_blocking(move || spec.verify_file(&path))
            .await
            .map_err(io::Error::other)?
        {
            Ok(()) => Ok(true),
            Err(error) if error.kind() == ErrorKind::NotFound => Ok(false),
            Err(error) => Err(error),
        }
    }
}

/// A successful hard link is the commit point. This is a same-directory,
/// no-replace operation. Even concurrent installers cannot silently overwrite
/// a file that appeared between the initial check and publication.
pub(crate) fn publish(tmp: &Path, dest: &Path) -> io::Result<()> {
    fs_safe::reject_symlink_path(tmp)?;
    fs_safe::reject_symlink_path(dest)?;
    fs::hard_link(tmp, dest)
}

struct Pending(PathBuf);
impl Drop for Pending {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

pub(crate) async fn install(dir: &Path, specs: &[ModelDownloadSpec]) -> io::Result<Vec<PathBuf>> {
    fs_safe::reject_symlink_path(dir)?;
    tokio::fs::create_dir_all(dir).await?;
    fs_safe::reject_symlink_path(dir)?;
    let mut missing = Vec::new();
    let mut paths = Vec::with_capacity(specs.len());
    // Inspect ALL destinations before starting any download in the group.
    for spec in specs {
        let dest = dir.join(spec.filename);
        if !spec.check_cached(&dest).await? {
            missing.push(*spec);
        }
        paths.push(dest);
    }
    if !missing.is_empty() {
        let client = reqwest::Client::builder()
            .https_only(true)
            .timeout(Duration::from_secs(300))
            .build()
            .map_err(io::Error::other)?;
        for spec in &missing {
            fetch(&client, dir, spec, spec.url).await?;
        }
    }
    Ok(paths)
}

async fn fetch(
    client: &reqwest::Client,
    dir: &Path,
    spec: &ModelDownloadSpec,
    url: &str,
) -> io::Result<()> {
    let dest = dir.join(spec.filename);
    let transfer_error = |error: reqwest::Error| {
        io::Error::other(format!("{}: {}", spec.filename, error.without_url()))
    };
    let mut response = client
        .get(url)
        .send()
        .await
        .map_err(transfer_error)?
        .error_for_status()
        .map_err(transfer_error)?;
    if response
        .content_length()
        .is_some_and(|len| len != spec.bytes)
    {
        return Err(spec.mismatch());
    }
    let tmp = dir.join(format!(
        ".{}.{}.part",
        spec.filename,
        fs_safe::unique_nonce_hex()
    ));
    fs_safe::reject_symlink_path(&tmp)?;
    let file = fs_safe::create_new_file_0600_nofollow(&tmp)?;
    let pending = Pending(tmp);
    let mut file = tokio::fs::File::from_std(file);
    let mut left = spec.bytes;
    while let Some(chunk) = response.chunk().await.map_err(transfer_error)? {
        left = left
            .checked_sub(chunk.len() as u64)
            .ok_or_else(|| spec.mismatch())?;
        file.write_all(&chunk).await?;
    }
    if left != 0 {
        return Err(spec.mismatch());
    }
    file.flush().await?;
    file.sync_all().await?;
    drop(file);
    if !spec.check_cached(&pending.0).await? {
        return Err(spec.mismatch());
    }
    match publish(&pending.0, &dest) {
        Err(error) if error.kind() == ErrorKind::AlreadyExists => {
            // A concurrent installation is fine only for the exact same bytes.
            if !spec.check_cached(&dest).await? {
                return Err(error);
            }
        }
        result => result?,
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::AsyncReadExt;

    const FIXTURE: ModelDownloadSpec = ModelDownloadSpec {
        filename: "fixture.onnx",
        url: "https://invalid.example/fixture.onnx",
        description: "synthetic bytes",
        bytes: 3,
        sha256: "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
    };

    #[test]
    fn registries_have_exact_sizes_and_pins() {
        let mut names = std::collections::HashSet::new();
        for spec in crate::asr::asr_model_specs()
            .iter()
            .copied()
            .chain(crate::tts::tts_model_specs())
            .chain(crate::wake::wake_model_specs())
            .chain(crate::embed::embed_model_specs())
        {
            assert!(names.insert(spec.filename));
            assert!(!spec.filename.contains(['/', '\\']));
            assert!(
                spec.url.starts_with("https://")
                    && !spec.url.contains("/main/")
                    && !spec.url.contains("/master/")
            );
            assert!(spec.bytes > 0 && spec.bytes < 350 * 1024 * 1024);
            assert!(spec.sha256.len() == 64 && spec.sha256.bytes().all(|b| b.is_ascii_hexdigit()));
        }
        assert_eq!(names.len(), 13);
    }

    #[tokio::test]
    async fn verifies_cache_and_does_not_replace_an_existing_file() {
        let dir = std::env::temp_dir().join(fs_safe::unique_nonce_hex());
        fs::create_dir(&dir).unwrap();
        let dest = dir.join(FIXTURE.filename);
        let tmp = dir.join("other");
        fs::write(&tmp, b"xyz").unwrap();
        fs::write(&dest, b"abc").unwrap();
        assert_eq!(
            install(&dir, &[FIXTURE]).await.unwrap().as_slice(),
            std::slice::from_ref(&dest)
        );
        assert!(publish(&tmp, &dest).is_err());
        assert_eq!(fs::read(&dest).unwrap(), b"abc");
        for bytes in [b"abd".as_slice(), b"ab", b"abcd", b""] {
            fs::write(&dest, bytes).unwrap();
            assert_eq!(
                install(&dir, &[FIXTURE]).await.unwrap_err().kind(),
                ErrorKind::InvalidData
            );
            assert_eq!(fs::read(&dest).unwrap(), bytes);
        }
        #[cfg(unix)]
        {
            std::fs::remove_file(&dest).unwrap();
            fs::write(&tmp, b"abc").unwrap();
            std::os::unix::fs::symlink(&tmp, &dest).unwrap();
            assert!(install(&dir, &[FIXTURE]).await.is_err());
        }
        fs::remove_dir_all(dir).unwrap();
    }

    #[tokio::test]
    async fn only_a_complete_verified_response_is_published() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let server = tokio::spawn(async move {
            for body in ["abd", "ab", "abcx", "abc"] {
                let (mut stream, _) = listener.accept().await.unwrap();
                let mut request = [0; 2048];
                let _ = stream.read(&mut request).await.unwrap();
                let response = format!("HTTP/1.1 200 OK\r\nConnection: close\r\n\r\n{body}");
                stream.write_all(response.as_bytes()).await.unwrap();
            }
        });
        let dir = std::env::temp_dir().join(fs_safe::unique_nonce_hex());
        fs::create_dir(&dir).unwrap();
        let client = reqwest::Client::builder()
            .no_proxy()
            .timeout(Duration::from_secs(3))
            .build()
            .unwrap();
        for expected in [false, false, false, true] {
            assert_eq!(fetch(&client, &dir, &FIXTURE, &url).await.is_ok(), expected);
            assert_eq!(fs::read_dir(&dir).unwrap().count(), usize::from(expected));
        }
        let dest = dir.join(FIXTURE.filename);
        assert_eq!(fs::read(&dest).unwrap(), b"abc");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(
                fs::metadata(dest).unwrap().permissions().mode() & 0o777,
                0o600
            );
        }
        server.await.unwrap();
        fs::remove_dir_all(dir).unwrap();
    }
}
