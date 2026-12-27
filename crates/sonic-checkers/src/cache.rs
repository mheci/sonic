//! Content-hash result cache keyed by SHA-256 of file contents, checker version, config, and mode.

use crate::diagnostic::{Diagnostic, hex_encode, normalize_path_key};
use crate::error::CheckerError;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::RwLock;
use std::sync::atomic::{AtomicU64, Ordering};

/// Streaming SHA-256 content digest and byte length of a single workspace or config file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FileContentDigest {
    pub len: u64,
    pub sha256: [u8; 32],
}

/// Hashes a file on disk using a 64 KiB stack buffer without allocating a full-file `Vec<u8>`.
#[must_use]
pub fn hash_file_streaming(path: &Path) -> Option<FileContentDigest> {
    let mut file = File::open(path).ok()?;
    let mut hasher = Sha256::new();
    let mut len = 0u64;
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = file.read(&mut buf).ok()?;
        if n == 0 {
            break;
        }
        len = len.saturating_add(n as u64);
        hasher.update(&buf[..n]);
    }
    let sha256: [u8; 32] = hasher.finalize().into();
    Some(FileContentDigest { len, sha256 })
}

/// Cached diagnostic result entry for a single checker invocation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CachedResult {
    /// Checker ID that produced these diagnostics.
    pub checker_id: String,
    /// Process exit code recorded on cache fill.
    pub exit_code: i32,
    /// Parsed diagnostics.
    pub diagnostics: Vec<Diagnostic>,
}

/// Cache telemetry counters.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct CacheStats {
    /// Total cache lookups that hit.
    pub hits: u64,
    /// Total cache lookups that missed.
    pub misses: u64,
    /// Number of entries currently stored.
    pub entries: usize,
}

/// Thread-safe SHA-256 content-hash result cache with optional atomic JSON persistence.
#[derive(Debug, Default)]
pub struct CheckerCache {
    entries: RwLock<HashMap<String, CachedResult>>,
    hits: AtomicU64,
    misses: AtomicU64,
    disk_path: Option<PathBuf>,
}

impl CheckerCache {
    /// Creates an in-memory content-hash cache.
    #[must_use]
    pub fn in_memory() -> Self {
        Self::default()
    }

    /// Loads (or initializes) a disk-backed content-hash cache at `path`.
    pub fn load_or_create(path: impl Into<PathBuf>) -> Result<Self, CheckerError> {
        let path = path.into();
        let map = if path.exists() {
            let raw = std::fs::read_to_string(&path).map_err(|err| CheckerError::Storage {
                path: path.clone(),
                reason: err.to_string(),
            })?;
            serde_json::from_str::<HashMap<String, CachedResult>>(&raw).unwrap_or_default()
        } else {
            HashMap::new()
        };
        Ok(Self {
            entries: RwLock::new(map),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            disk_path: Some(path),
        })
    }

    /// Computes a deterministic SHA-256 cache key from checker ID, version, config file contents,
    /// CI-parity flag, and all target file contents.
    pub fn compute_key(
        checker_id: &str,
        checker_version: &str,
        ci_parity: bool,
        config_file: Option<&Path>,
        workspace_root: &Path,
        files: &[PathBuf],
    ) -> Result<String, CheckerError> {
        Self::compute_key_with_digests(
            checker_id,
            checker_version,
            ci_parity,
            config_file,
            workspace_root,
            files,
            None,
        )
    }

    /// Computes a deterministic SHA-256 cache key reusing pre-hashed file digests when provided.
    pub fn compute_key_with_digests(
        checker_id: &str,
        checker_version: &str,
        ci_parity: bool,
        config_file: Option<&Path>,
        workspace_root: &Path,
        files: &[PathBuf],
        precomputed: Option<&HashMap<PathBuf, Option<FileContentDigest>>>,
    ) -> Result<String, CheckerError> {
        let lookup_digest = |resolved: &Path| -> Option<FileContentDigest> {
            if let Some(map) = precomputed
                && let Some(found) = map.get(resolved)
            {
                return *found;
            }
            hash_file_streaming(resolved)
        };

        let mut hasher = Sha256::new();
        hasher.update(b"sonic-checker-cache-v2\0");
        hasher.update(checker_id.as_bytes());
        hasher.update(b"\0");
        hasher.update(checker_version.as_bytes());
        hasher.update(b"\0");
        hasher.update(if ci_parity {
            b"ci".as_slice()
        } else {
            b"local".as_slice()
        });
        hasher.update(b"\0");

        if let Some(cfg) = config_file {
            hasher.update(normalize_path_key(cfg).as_bytes());
            hasher.update(b"\0");
            if let Some(digest) = lookup_digest(cfg) {
                hasher.update(digest.len.to_le_bytes());
                hasher.update(digest.sha256);
            }
        }
        hasher.update(b"\0FILES\0");

        let mut sorted: Vec<&PathBuf> = files.iter().collect();
        sorted.sort();

        for file in sorted {
            let resolved = if file.is_absolute() {
                file.clone()
            } else {
                workspace_root.join(file)
            };
            let rel = resolved.strip_prefix(workspace_root).unwrap_or(&resolved);
            hasher.update(normalize_path_key(rel).as_bytes());
            hasher.update(b"\0");
            if let Some(digest) = lookup_digest(&resolved) {
                hasher.update(digest.len.to_le_bytes());
                hasher.update(digest.sha256);
            } else {
                hasher.update(b"<missing>");
            }
            hasher.update(b"\0");
        }

        Ok(hex_encode(&hasher.finalize()))
    }

    /// Looks up a cached result by SHA-256 key.
    #[must_use]
    pub fn get(&self, key: &str) -> Option<CachedResult> {
        let found = self
            .entries
            .read()
            .ok()
            .and_then(|map| map.get(key).cloned());
        if found.is_some() {
            self.hits.fetch_add(1, Ordering::Relaxed);
        } else {
            self.misses.fetch_add(1, Ordering::Relaxed);
        }
        found
    }

    /// Inserts a result into the cache.
    pub fn insert(&self, key: String, result: CachedResult) {
        if let Ok(mut map) = self.entries.write() {
            map.insert(key, result);
        }
    }

    /// Atomically flushes the cache to disk if a `disk_path` is configured.
    pub fn persist(&self) -> Result<(), CheckerError> {
        let Some(path) = &self.disk_path else {
            return Ok(());
        };
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let json = {
            let guard = self.entries.read().map_err(|_| CheckerError::Storage {
                path: path.clone(),
                reason: "cache lock poisoned".to_owned(),
            })?;
            serde_json::to_vec(&*guard)?
        };
        let tmp = path.with_extension("json.tmp");
        std::fs::write(&tmp, json)?;
        std::fs::rename(&tmp, path)?;
        Ok(())
    }

    /// Returns current hit/miss/size statistics.
    #[must_use]
    pub fn stats(&self) -> CacheStats {
        let entries = self.entries.read().map_or(0, |map| map.len());
        CacheStats {
            hits: self.hits.load(Ordering::Relaxed),
            misses: self.misses.load(Ordering::Relaxed),
            entries,
        }
    }
}
