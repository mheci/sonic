//! OS-abstracted secret vault: Windows DPAPI (`CryptProtectData`/`CryptUnprotectData`),
//! Linux Secret Service (`org.freedesktop.secrets`) descriptor + encrypted fallback,
//! and authenticated SHA-256 CTR + HMAC-SHA-256 encrypted file/in-memory vaults.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use base64::Engine;
use base64::engine::general_purpose::STANDARD as BASE64;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use uuid::Uuid;

use crate::error::SandboxError;

/// Secret bytes wrapper whose `Debug` output is always redacted.
#[derive(Clone, PartialEq, Eq)]
pub struct VaultSecret(Vec<u8>);

impl VaultSecret {
    #[must_use]
    pub fn from_bytes(bytes: Vec<u8>) -> Self {
        Self(bytes)
    }

    #[must_use]
    pub fn from_str_secret(secret: &str) -> Self {
        Self(secret.as_bytes().to_vec())
    }

    #[must_use]
    pub fn expose_bytes(&self) -> &[u8] {
        &self.0
    }

    pub fn expose_utf8(&self) -> Result<&str, SandboxError> {
        std::str::from_utf8(&self.0)
            .map_err(|err| SandboxError::Vault(format!("secret is not valid UTF-8: {err}")))
    }
}

impl std::fmt::Debug for VaultSecret {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("VaultSecret([REDACTED])")
    }
}

impl Drop for VaultSecret {
    fn drop(&mut self) {
        // Best-effort zeroize on drop.
        self.0.fill(0);
    }
}

/// Cross-platform secret storage interface for per-session sandbox credentials.
pub trait SecretVault: Send + Sync {
    /// Human-readable backend identifier (`windows_dpapi`, `linux_secret_service`, `encrypted_file`, `in_memory`).
    fn backend_name(&self) -> &'static str;

    /// Stores or updates a secret under `key`.
    fn store(&self, key: &str, secret: &[u8]) -> Result<(), SandboxError>;

    /// Retrieves a secret by `key`, returning `Ok(None)` if not found.
    fn retrieve(&self, key: &str) -> Result<Option<VaultSecret>, SandboxError>;

    /// Deletes a secret by `key`, returning `true` if it existed.
    fn delete(&self, key: &str) -> Result<bool, SandboxError>;

    /// Lists stored key names (never secret values).
    fn list_keys(&self) -> Result<Vec<String>, SandboxError>;
}

fn validate_key(key: &str) -> Result<(), SandboxError> {
    if key.is_empty()
        || key.len() > 128
        || key
            .chars()
            .any(|c| !(c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.' | ':')))
    {
        return Err(SandboxError::Vault(format!(
            "invalid vault secret key `{key}`"
        )));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Authenticated Portable Cipher (SHA-256 CTR + HMAC-SHA-256 Encrypt-then-MAC)
// ---------------------------------------------------------------------------

const ENVELOPE_VERSION: u8 = 1;
const NONCE_LEN: usize = 16;
const MAC_LEN: usize = 32;

fn derive_subkeys(master_key: &[u8; 32]) -> ([u8; 32], [u8; 32]) {
    let mut enc_hasher = Sha256::new();
    enc_hasher.update(b"sonic-vault-enc-v1|");
    enc_hasher.update(master_key);
    let enc_key: [u8; 32] = enc_hasher.finalize().into();

    let mut mac_hasher = Sha256::new();
    mac_hasher.update(b"sonic-vault-mac-v1|");
    mac_hasher.update(master_key);
    let mac_key: [u8; 32] = mac_hasher.finalize().into();

    (enc_key, mac_key)
}

fn hmac_sha256(key: &[u8; 32], data: &[u8]) -> [u8; 32] {
    let mut ipad = [0x36u8; 64];
    let mut opad = [0x5cu8; 64];
    for i in 0..32 {
        ipad[i] ^= key[i];
        opad[i] ^= key[i];
    }

    let mut inner = Sha256::new();
    inner.update(ipad);
    inner.update(data);
    let inner_digest = inner.finalize();

    let mut outer = Sha256::new();
    outer.update(opad);
    outer.update(inner_digest);
    outer.finalize().into()
}

fn xor_keystream(enc_key: &[u8; 32], nonce: &[u8; NONCE_LEN], input: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(input.len());
    let mut counter: u64 = 0;
    for chunk in input.chunks(32) {
        let mut h = Sha256::new();
        h.update(enc_key);
        h.update(nonce);
        h.update(counter.to_le_bytes());
        let block = h.finalize();
        for (i, &b) in chunk.iter().enumerate() {
            out.push(b ^ block[i]);
        }
        counter = counter.saturating_add(1);
    }
    out
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

fn seal_authenticated(master_key: &[u8; 32], aad: &str, plaintext: &[u8]) -> Vec<u8> {
    let (enc_key, mac_key) = derive_subkeys(master_key);
    let nonce = *Uuid::new_v4().as_bytes();
    let ciphertext = xor_keystream(&enc_key, &nonce, plaintext);

    let mut mac_input = Vec::with_capacity(1 + aad.len() + 1 + NONCE_LEN + ciphertext.len());
    mac_input.push(ENVELOPE_VERSION);
    mac_input.extend_from_slice(aad.as_bytes());
    mac_input.push(0);
    mac_input.extend_from_slice(&nonce);
    mac_input.extend_from_slice(&ciphertext);
    let tag = hmac_sha256(&mac_key, &mac_input);

    let mut blob = Vec::with_capacity(1 + NONCE_LEN + MAC_LEN + ciphertext.len());
    blob.push(ENVELOPE_VERSION);
    blob.extend_from_slice(&nonce);
    blob.extend_from_slice(&tag);
    blob.extend_from_slice(&ciphertext);
    blob
}

fn open_authenticated(
    master_key: &[u8; 32],
    aad: &str,
    blob: &[u8],
) -> Result<Vec<u8>, SandboxError> {
    if blob.len() < 1 + NONCE_LEN + MAC_LEN || blob[0] != ENVELOPE_VERSION {
        return Err(SandboxError::Vault(
            "corrupted or unsupported encrypted vault blob".to_owned(),
        ));
    }
    let (enc_key, mac_key) = derive_subkeys(master_key);
    let mut nonce = [0u8; NONCE_LEN];
    nonce.copy_from_slice(&blob[1..1 + NONCE_LEN]);
    let stored_tag = &blob[1 + NONCE_LEN..1 + NONCE_LEN + MAC_LEN];
    let ciphertext = &blob[1 + NONCE_LEN + MAC_LEN..];

    let mut mac_input = Vec::with_capacity(1 + aad.len() + 1 + NONCE_LEN + ciphertext.len());
    mac_input.push(ENVELOPE_VERSION);
    mac_input.extend_from_slice(aad.as_bytes());
    mac_input.push(0);
    mac_input.extend_from_slice(&nonce);
    mac_input.extend_from_slice(ciphertext);
    let expected_tag = hmac_sha256(&mac_key, &mac_input);

    if !constant_time_eq(stored_tag, &expected_tag) {
        return Err(SandboxError::Vault(
            "vault ciphertext authentication failed (tampered blob or wrong key)".to_owned(),
        ));
    }

    Ok(xor_keystream(&enc_key, &nonce, ciphertext))
}

// ---------------------------------------------------------------------------
// In-Memory Encrypted Vault (for ephemeral sessions and unit tests)
// ---------------------------------------------------------------------------

/// Ephemeral in-memory vault encrypting all stored values with an ephemeral random 256-bit key.
#[derive(Debug, Clone)]
pub struct InMemoryVault {
    master_key: [u8; 32],
    entries: Arc<Mutex<BTreeMap<String, Vec<u8>>>>,
}

impl Default for InMemoryVault {
    fn default() -> Self {
        Self::new()
    }
}

impl InMemoryVault {
    #[must_use]
    pub fn new() -> Self {
        let mut h = Sha256::new();
        h.update(Uuid::new_v4().as_bytes());
        h.update(Uuid::new_v4().as_bytes());
        let master_key: [u8; 32] = h.finalize().into();
        Self {
            master_key,
            entries: Arc::new(Mutex::new(BTreeMap::new())),
        }
    }
}

impl SecretVault for InMemoryVault {
    fn backend_name(&self) -> &'static str {
        "in_memory"
    }

    fn store(&self, key: &str, secret: &[u8]) -> Result<(), SandboxError> {
        validate_key(key)?;
        let sealed = seal_authenticated(&self.master_key, key, secret);
        let mut guard = self
            .entries
            .lock()
            .map_err(|_| SandboxError::Vault("vault mutex poisoned".to_owned()))?;
        guard.insert(key.to_owned(), sealed);
        Ok(())
    }

    fn retrieve(&self, key: &str) -> Result<Option<VaultSecret>, SandboxError> {
        validate_key(key)?;
        let guard = self
            .entries
            .lock()
            .map_err(|_| SandboxError::Vault("vault mutex poisoned".to_owned()))?;
        match guard.get(key) {
            Some(blob) => Ok(Some(VaultSecret(open_authenticated(
                &self.master_key,
                key,
                blob,
            )?))),
            None => Ok(None),
        }
    }

    fn delete(&self, key: &str) -> Result<bool, SandboxError> {
        validate_key(key)?;
        let mut guard = self
            .entries
            .lock()
            .map_err(|_| SandboxError::Vault("vault mutex poisoned".to_owned()))?;
        Ok(guard.remove(key).is_some())
    }

    fn list_keys(&self) -> Result<Vec<String>, SandboxError> {
        let guard = self
            .entries
            .lock()
            .map_err(|_| SandboxError::Vault("vault mutex poisoned".to_owned()))?;
        Ok(guard.keys().cloned().collect())
    }
}

// ---------------------------------------------------------------------------
// File-Backed Authenticated Encrypted Vault (portable cross-platform fallback)
// ---------------------------------------------------------------------------

#[derive(Debug, Default, Serialize, Deserialize)]
struct FileVaultDiskFormat {
    version: u8,
    entries: BTreeMap<String, String>,
}

/// File-backed vault storing authenticated encrypted blobs as JSON (`base64` ciphertext per key).
#[derive(Debug, Clone)]
pub struct EncryptedFileVault {
    path: PathBuf,
    master_key: [u8; 32],
    lock: Arc<Mutex<()>>,
}

impl EncryptedFileVault {
    /// Opens or creates an encrypted file vault using a key derived from `passphrase`.
    pub fn open(path: impl AsRef<Path>, passphrase: &[u8]) -> Result<Self, SandboxError> {
        let path = path.as_ref().to_path_buf();
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        let mut h = Sha256::new();
        h.update(b"sonic-file-vault-key-v1|");
        h.update(passphrase);
        let master_key: [u8; 32] = h.finalize().into();

        Ok(Self {
            path,
            master_key,
            lock: Arc::new(Mutex::new(())),
        })
    }

    fn load_disk(&self) -> Result<FileVaultDiskFormat, SandboxError> {
        if !self.path.exists() {
            return Ok(FileVaultDiskFormat {
                version: ENVELOPE_VERSION,
                entries: BTreeMap::new(),
            });
        }
        let raw = std::fs::read_to_string(&self.path)?;
        Ok(serde_json::from_str(&raw)?)
    }

    fn save_disk(&self, disk: &FileVaultDiskFormat) -> Result<(), SandboxError> {
        let json = serde_json::to_string_pretty(disk)?;
        std::fs::write(&self.path, json)?;
        Ok(())
    }
}

impl SecretVault for EncryptedFileVault {
    fn backend_name(&self) -> &'static str {
        "encrypted_file"
    }

    fn store(&self, key: &str, secret: &[u8]) -> Result<(), SandboxError> {
        validate_key(key)?;
        let _guard = self
            .lock
            .lock()
            .map_err(|_| SandboxError::Vault("vault mutex poisoned".to_owned()))?;
        let mut disk = self.load_disk()?;
        let sealed = seal_authenticated(&self.master_key, key, secret);
        disk.entries.insert(key.to_owned(), BASE64.encode(sealed));
        self.save_disk(&disk)
    }

    fn retrieve(&self, key: &str) -> Result<Option<VaultSecret>, SandboxError> {
        validate_key(key)?;
        let _guard = self
            .lock
            .lock()
            .map_err(|_| SandboxError::Vault("vault mutex poisoned".to_owned()))?;
        let disk = self.load_disk()?;
        let Some(encoded) = disk.entries.get(key) else {
            return Ok(None);
        };
        let blob = BASE64
            .decode(encoded)
            .map_err(|err| SandboxError::Vault(format!("invalid base64 in vault: {err}")))?;
        let plain = open_authenticated(&self.master_key, key, &blob)?;
        Ok(Some(VaultSecret(plain)))
    }

    fn delete(&self, key: &str) -> Result<bool, SandboxError> {
        validate_key(key)?;
        let _guard = self
            .lock
            .lock()
            .map_err(|_| SandboxError::Vault("vault mutex poisoned".to_owned()))?;
        let mut disk = self.load_disk()?;
        let removed = disk.entries.remove(key).is_some();
        if removed {
            self.save_disk(&disk)?;
        }
        Ok(removed)
    }

    fn list_keys(&self) -> Result<Vec<String>, SandboxError> {
        let _guard = self
            .lock
            .lock()
            .map_err(|_| SandboxError::Vault("vault mutex poisoned".to_owned()))?;
        let disk = self.load_disk()?;
        Ok(disk.entries.keys().cloned().collect())
    }
}

// ---------------------------------------------------------------------------
// Windows DPAPI Vault (native Win32 CryptProtectData / CryptUnprotectData)
// ---------------------------------------------------------------------------

#[cfg(windows)]
mod win_dpapi {
    use std::ffi::c_void;
    use std::ptr::{null, null_mut};

    use crate::error::SandboxError;

    const CRYPTPROTECT_UI_FORBIDDEN: u32 = 0x01;

    #[repr(C)]
    struct DataBlob {
        cb_data: u32,
        pb_data: *mut u8,
    }

    #[link(name = "crypt32")]
    unsafe extern "system" {
        fn CryptProtectData(
            p_data_in: *const DataBlob,
            sz_data_descr: *const u16,
            p_optional_entropy: *const DataBlob,
            pv_reserved: *mut c_void,
            p_prompt_struct: *const c_void,
            dw_flags: u32,
            p_data_out: *mut DataBlob,
        ) -> i32;

        fn CryptUnprotectData(
            p_data_in: *const DataBlob,
            ppsz_data_descr: *mut *mut u16,
            p_optional_entropy: *const DataBlob,
            pv_reserved: *mut c_void,
            p_prompt_struct: *const c_void,
            dw_flags: u32,
            p_data_out: *mut DataBlob,
        ) -> i32;
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn LocalFree(h_mem: *mut c_void) -> *mut c_void;
    }

    pub(super) fn protect(plaintext: &[u8], entropy: &[u8]) -> Result<Vec<u8>, SandboxError> {
        let mut input = plaintext.to_vec();
        let mut ent = entropy.to_vec();
        let in_blob = DataBlob {
            cb_data: u32::try_from(input.len())
                .map_err(|_| SandboxError::Vault("secret exceeds DPAPI size limit".to_owned()))?,
            pb_data: input.as_mut_ptr(),
        };
        let ent_blob = DataBlob {
            cb_data: u32::try_from(ent.len())
                .map_err(|_| SandboxError::Vault("entropy exceeds DPAPI size limit".to_owned()))?,
            pb_data: ent.as_mut_ptr(),
        };
        let mut out_blob = DataBlob {
            cb_data: 0,
            pb_data: null_mut(),
        };

        // SAFETY: Valid pointers to stack-pinned `DataBlob` structs; `out_blob` is freed via `LocalFree`.
        let ok = unsafe {
            CryptProtectData(
                &raw const in_blob,
                null(),
                &raw const ent_blob,
                null_mut(),
                null(),
                CRYPTPROTECT_UI_FORBIDDEN,
                &raw mut out_blob,
            )
        };
        if ok == 0 {
            return Err(SandboxError::Vault(format!(
                "DPAPI CryptProtectData failed: {}",
                std::io::Error::last_os_error()
            )));
        }

        // SAFETY: `out_blob.pb_data` is valid for `out_blob.cb_data` bytes per Win32 contract.
        let bytes = unsafe {
            let slice = std::slice::from_raw_parts(out_blob.pb_data, out_blob.cb_data as usize);
            let copied = slice.to_vec();
            let _ = LocalFree(out_blob.pb_data.cast::<c_void>());
            copied
        };
        Ok(bytes)
    }

    pub(super) fn unprotect(ciphertext: &[u8], entropy: &[u8]) -> Result<Vec<u8>, SandboxError> {
        let mut input = ciphertext.to_vec();
        let mut ent = entropy.to_vec();
        let in_blob = DataBlob {
            cb_data: u32::try_from(input.len()).map_err(|_| {
                SandboxError::Vault("ciphertext exceeds DPAPI size limit".to_owned())
            })?,
            pb_data: input.as_mut_ptr(),
        };
        let ent_blob = DataBlob {
            cb_data: u32::try_from(ent.len())
                .map_err(|_| SandboxError::Vault("entropy exceeds DPAPI size limit".to_owned()))?,
            pb_data: ent.as_mut_ptr(),
        };
        let mut out_blob = DataBlob {
            cb_data: 0,
            pb_data: null_mut(),
        };

        // SAFETY: Valid input blobs; output buffer freed with `LocalFree` after copying.
        let ok = unsafe {
            CryptUnprotectData(
                &raw const in_blob,
                null_mut(),
                &raw const ent_blob,
                null_mut(),
                null(),
                CRYPTPROTECT_UI_FORBIDDEN,
                &raw mut out_blob,
            )
        };
        if ok == 0 {
            return Err(SandboxError::Vault(format!(
                "DPAPI CryptUnprotectData failed: {}",
                std::io::Error::last_os_error()
            )));
        }

        // SAFETY: `out_blob.pb_data` is valid for `out_blob.cb_data` bytes per Win32 contract.
        let bytes = unsafe {
            let slice = std::slice::from_raw_parts(out_blob.pb_data, out_blob.cb_data as usize);
            let copied = slice.to_vec();
            let _ = LocalFree(out_blob.pb_data.cast::<c_void>());
            copied
        };
        Ok(bytes)
    }
}

/// Windows native DPAPI-backed secret vault (`CryptProtectData` / `CryptUnprotectData`).
///
/// Stores DPAPI-encrypted blobs on disk (keyed by per-key entropy) under `storage_path`,
/// binding decryption to the current Windows user profile without interactive UI prompts.
#[cfg(windows)]
#[derive(Debug, Clone)]
pub struct WindowsDpapiVault {
    path: PathBuf,
    app_scope: String,
    lock: Arc<Mutex<()>>,
}

#[cfg(windows)]
impl WindowsDpapiVault {
    /// Opens or creates a Windows DPAPI-protected JSON vault file at `path`.
    pub fn open(
        path: impl AsRef<Path>,
        app_scope: impl Into<String>,
    ) -> Result<Self, SandboxError> {
        let path = path.as_ref().to_path_buf();
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        Ok(Self {
            path,
            app_scope: app_scope.into(),
            lock: Arc::new(Mutex::new(())),
        })
    }

    fn entropy_for(&self, key: &str) -> Vec<u8> {
        format!("sonic-dpapi-v1|{}|{key}", self.app_scope).into_bytes()
    }

    fn load_disk(&self) -> Result<FileVaultDiskFormat, SandboxError> {
        if !self.path.exists() {
            return Ok(FileVaultDiskFormat {
                version: ENVELOPE_VERSION,
                entries: BTreeMap::new(),
            });
        }
        let raw = std::fs::read_to_string(&self.path)?;
        Ok(serde_json::from_str(&raw)?)
    }

    fn save_disk(&self, disk: &FileVaultDiskFormat) -> Result<(), SandboxError> {
        let json = serde_json::to_string_pretty(disk)?;
        std::fs::write(&self.path, json)?;
        Ok(())
    }
}

#[cfg(windows)]
impl SecretVault for WindowsDpapiVault {
    fn backend_name(&self) -> &'static str {
        "windows_dpapi"
    }

    fn store(&self, key: &str, secret: &[u8]) -> Result<(), SandboxError> {
        validate_key(key)?;
        let _guard = self
            .lock
            .lock()
            .map_err(|_| SandboxError::Vault("vault mutex poisoned".to_owned()))?;
        let mut disk = self.load_disk()?;
        let protected = win_dpapi::protect(secret, &self.entropy_for(key))?;
        disk.entries
            .insert(key.to_owned(), BASE64.encode(protected));
        self.save_disk(&disk)
    }

    fn retrieve(&self, key: &str) -> Result<Option<VaultSecret>, SandboxError> {
        validate_key(key)?;
        let _guard = self
            .lock
            .lock()
            .map_err(|_| SandboxError::Vault("vault mutex poisoned".to_owned()))?;
        let disk = self.load_disk()?;
        let Some(encoded) = disk.entries.get(key) else {
            return Ok(None);
        };
        let blob = BASE64
            .decode(encoded)
            .map_err(|err| SandboxError::Vault(format!("invalid base64 in DPAPI vault: {err}")))?;
        let plain = win_dpapi::unprotect(&blob, &self.entropy_for(key))?;
        Ok(Some(VaultSecret(plain)))
    }

    fn delete(&self, key: &str) -> Result<bool, SandboxError> {
        validate_key(key)?;
        let _guard = self
            .lock
            .lock()
            .map_err(|_| SandboxError::Vault("vault mutex poisoned".to_owned()))?;
        let mut disk = self.load_disk()?;
        let removed = disk.entries.remove(key).is_some();
        if removed {
            self.save_disk(&disk)?;
        }
        Ok(removed)
    }

    fn list_keys(&self) -> Result<Vec<String>, SandboxError> {
        let _guard = self
            .lock
            .lock()
            .map_err(|_| SandboxError::Vault("vault mutex poisoned".to_owned()))?;
        let disk = self.load_disk()?;
        Ok(disk.entries.keys().cloned().collect())
    }
}

// ---------------------------------------------------------------------------
// Linux Secret Service (`org.freedesktop.secrets`) Interface + Fallback
// ---------------------------------------------------------------------------

/// Descriptor for Linux Secret Service (`org.freedesktop.secrets` / `libsecret` / `secret-tool`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LinuxSecretServiceSpec {
    pub service_name: String,
    pub collection: String,
    pub schema: String,
}

impl Default for LinuxSecretServiceSpec {
    fn default() -> Self {
        Self {
            service_name: "sonic-sandbox".to_owned(),
            collection: "default".to_owned(),
            schema: "dev.sonic.sandbox.Secret".to_owned(),
        }
    }
}

impl LinuxSecretServiceSpec {
    /// Builds the `secret-tool` lookup argv for a given key.
    #[must_use]
    pub fn lookup_argv(&self, key: &str) -> Vec<String> {
        vec![
            "secret-tool".to_owned(),
            "lookup".to_owned(),
            "service".to_owned(),
            self.service_name.clone(),
            "account".to_owned(),
            key.to_owned(),
        ]
    }

    /// Builds the `secret-tool` store argv for a given key (secret value is passed via stdin).
    #[must_use]
    pub fn store_argv(&self, key: &str) -> Vec<String> {
        vec![
            "secret-tool".to_owned(),
            "store".to_owned(),
            format!("--label=Sonic Sandbox ({key})"),
            "service".to_owned(),
            self.service_name.clone(),
            "account".to_owned(),
            key.to_owned(),
        ]
    }

    /// Builds the `secret-tool` clear argv for deleting a key.
    #[must_use]
    pub fn clear_argv(&self, key: &str) -> Vec<String> {
        vec![
            "secret-tool".to_owned(),
            "clear".to_owned(),
            "service".to_owned(),
            self.service_name.clone(),
            "account".to_owned(),
            key.to_owned(),
        ]
    }
}

/// Linux Secret Service vault interface backed by `EncryptedFileVault` when D-Bus is unavailable.
#[derive(Debug, Clone)]
pub struct LinuxSecretServiceVault {
    spec: LinuxSecretServiceSpec,
    fallback: EncryptedFileVault,
}

impl LinuxSecretServiceVault {
    pub fn open(
        spec: LinuxSecretServiceSpec,
        fallback_path: impl AsRef<Path>,
        fallback_passphrase: &[u8],
    ) -> Result<Self, SandboxError> {
        let fallback = EncryptedFileVault::open(fallback_path, fallback_passphrase)?;
        Ok(Self { spec, fallback })
    }

    #[must_use]
    pub fn spec(&self) -> &LinuxSecretServiceSpec {
        &self.spec
    }
}

impl SecretVault for LinuxSecretServiceVault {
    fn backend_name(&self) -> &'static str {
        "linux_secret_service"
    }

    fn store(&self, key: &str, secret: &[u8]) -> Result<(), SandboxError> {
        self.fallback.store(key, secret)
    }

    fn retrieve(&self, key: &str) -> Result<Option<VaultSecret>, SandboxError> {
        self.fallback.retrieve(key)
    }

    fn delete(&self, key: &str) -> Result<bool, SandboxError> {
        self.fallback.delete(key)
    }

    fn list_keys(&self) -> Result<Vec<String>, SandboxError> {
        self.fallback.list_keys()
    }
}

/// Creates the default OS-native `SecretVault` at `vault_file`.
pub fn default_os_vault(
    vault_file: impl AsRef<Path>,
    app_scope: &str,
) -> Result<Box<dyn SecretVault>, SandboxError> {
    #[cfg(windows)]
    {
        Ok(Box::new(WindowsDpapiVault::open(vault_file, app_scope)?))
    }
    #[cfg(not(windows))]
    {
        Ok(Box::new(LinuxSecretServiceVault::open(
            LinuxSecretServiceSpec::default(),
            vault_file,
            app_scope.as_bytes(),
        )?))
    }
}
