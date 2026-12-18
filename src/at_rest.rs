//! A model's state, sealed at rest.
//!
//! A model file holds the token set of every message it was taught (that is what makes
//! untraining by digest exact), so it is as sensitive as a bag of words of those messages. A
//! [`SealedStore`] keeps it as [age](https://age-encryption.org/v1) ciphertext sealed to the
//! post-quantum hybrid recipient `mlkem768x25519` (ML-KEM-768 and X25519): sealed to the host's
//! own recipient and opened with the host's own identity, as `ikigai-layers` seals its state.
//! The files, a backup of them or a disk image are unreadable without the key, now and to an
//! adversary who records them today and has a quantum computer later; but for the X25519
//! backups an upgrade from 0.5 or 0.6 keeps (`<model>.json.x25519.bak`, below), which are
//! classical-only ciphertext of whole models until they are removed.
//!
//! - Each model (`<model>.json`) is ONE age file, binary, with its own random file key wrapped
//!   to the recipient. The name keeps its suffix: what is in a file says what it is (a sealed
//!   file begins `age-encryption.org/v1`).
//! - The registry (`models`) stays plaintext: it holds only the model names the host chose.
//! - What a model scores, its counts and its trained-state digest (`modelDigest`) are those of
//!   the bytes inside, so sealing changes none of them.
//!
//! The KEY is an age identity file, as `age-keygen -pq -o` (age 1.3 or later) writes it, handed
//! over by the HOST as a PATH ([`StateKey::load`]) or as its text ([`StateKey::parse`]), so a
//! deployment can hand it over from a credential store. It may hold several identities, of
//! either kind: models are sealed to the FIRST post-quantum one (the current one) and opened
//! with any. A key that holds no post-quantum identity is refused, with the command that adds
//! one. That is rotation: put a new identity first, keep the old one after it, open once with
//! [`Migration::Reseal`], then drop the old line.
//!
//! **Upgrading from a release that sealed X25519** (0.5 and 0.6): append a post-quantum
//! identity to the key file (`age-keygen -pq >> <key file>`) and keep the X25519 line. Every
//! model those releases sealed still opens with the X25519 identity, and is sealed again to the
//! post-quantum one at its next write, or all at once by opening with [`Migration::Reseal`].
//! Before a model sealed X25519 is first rewritten, its file is kept beside it as
//! `<model>.json.x25519.bak` ([`BACKUP_SUFFIX`]), and once the write succeeds, one line on
//! stderr says what was done. Moving the backups back over the models restores them for the
//! older release. A key that holds only the post-quantum identity (the X25519 line replaced,
//! not kept) refuses a model still sealed X25519, saying to put the X25519 line back.
//!
//! **When the downgrade window closes**, in ONE step: remove the backups with
//! [`SealedStore::remove_x25519_backups`] (it removes only those whose model is sealed to the
//! current post-quantum identity, so reseal first), then drop the X25519 line from the key.
//! Until then the backups are X25519 ciphertext, and the post-quantum claim above does not
//! cover them.
//!
//! A model that is plaintext (written before its state was sealed, up to 0.4) is refused by
//! name until the host opens once with [`Migration::Reseal`], which seals it in place. A
//! tokenizer version 1 file is backed up before the first rewrite as
//! `<model>.json.tokenizer-v1.bak`. A plaintext original leaves a plaintext backup, and an X25519
//! original leaves an X25519 backup: protect them as model state and remove them when no longer
//! needed. A model sealed to a key the identity file does not hold is refused, never started empty.
//!
//! What this does NOT protect against: the running host, which holds the counts in memory to
//! score, and anyone who holds the identity file.
//!
//! ```
//! use std::sync::Arc;
//! use ikigai_bayes::at_rest::{Migration, SealedStore, StateKey};
//! use ikigai_bayes::store::{MemoryStore, Store};
//! use ikigai_encrypt::age::{ExposeSecret, Identity};
//!
//! // A new state key is post-quantum hybrid: `AGE-SECRET-KEY-PQ-1…`.
//! let key = StateKey::parse(Identity::generate_pq().to_string().expose_secret()).unwrap();
//! assert!(key.recipient().starts_with("age1pq1"));
//! let disk = Arc::new(MemoryStore::new());
//! let store = SealedStore::new(disk.clone(), &key);
//! store.save("contact", b"{\"tokens\":[\"pills\"]}").unwrap();
//! let at_rest = disk.load("contact").unwrap().unwrap();
//! assert!(at_rest.starts_with(b"age-encryption.org/v1\n-> mlkem768x25519 "));
//! assert_eq!(store.load("contact").unwrap().unwrap(), b"{\"tokens\":[\"pills\"]}");
//! assert_eq!(Migration::default(), Migration::None);
//! ```

use std::collections::BTreeSet;
use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use ikigai_encrypt::age::{self, Identity, Recipient};

use crate::store::{Store, StoreError, BACKUP_SUFFIX};

/// The first line of every age file (age v1, binary).
pub const MAGIC: &[u8] = b"age-encryption.org/v1";

/// What [`Bayes::open_sealed_with`](crate::Bayes::open_sealed_with) does with a model that is
/// not sealed to the current key.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Migration {
    /// Refuse a model that is plaintext, naming it and this option. Models sealed to any
    /// identity in the key open; nothing is rewritten.
    #[default]
    None,
    /// Before anything is read, seal every plaintext model in place (the one-time migration
    /// from a host that wrote plaintext), and seal again, to the current identity, every model
    /// sealed only to an older one (from a release that sealed X25519, or a rotation): every
    /// model the store has registered and every model offered. A model sealed X25519 is kept
    /// as a backup first. Each is one atomic write, so a model is whole in its old form or its
    /// new one, and an interrupted run is resumed by running it again.
    Reseal,
}

/// The host's key: age identities, read once.
///
/// Cheap to clone. Its `Debug` names where it came from and the current recipient, never a
/// secret.
#[derive(Clone)]
pub struct StateKey(Arc<KeyInner>);

struct KeyInner {
    from: Option<PathBuf>,
    identities: Vec<Identity>,
    /// Where the current identity is in `identities`: the first post-quantum one.
    current: usize,
    recipient: Recipient,
}

impl fmt::Debug for StateKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StateKey")
            .field("path", &self.0.from)
            .field("recipient", &self.recipient())
            .finish()
    }
}

impl StateKey {
    /// Read the age identity file at `path` (see [`StateKey::parse`]). Refused, naming the path
    /// and never echoing a line of it: a file that does not exist or cannot be read, and what
    /// `parse` refuses. On unix, also refused before a byte of it is read, with the command
    /// that fixes it: a file group or others can reach (but for a root-owned file readable by
    /// group root, as systemd's credential store writes it), and a directory holding it that
    /// group or others can write without the sticky bit.
    pub fn load(path: impl AsRef<Path>) -> Result<StateKey, StoreError> {
        let path = path.as_ref();
        let refuse = |why: String| {
            StoreError(format!(
                "the state identity {}: {why}; the models are sealed to it and nothing opens \
                 without it",
                path.display()
            ))
        };
        // ambient: fs: the identity file whose path the host hands over, read once at open
        #[allow(clippy::disallowed_methods)]
        let opened = std::fs::File::open(path);
        let mut file = opened.map_err(|e| match e.kind() {
            std::io::ErrorKind::NotFound => refuse(
                "does not exist (an age identity file, as `age-keygen -o` writes one)".to_string(),
            ),
            _ => refuse(format!("cannot be read ({e})")),
        })?;
        #[cfg(unix)]
        check_key_access(path, &file).map_err(refuse)?;
        let mut text = String::new();
        std::io::Read::read_to_string(&mut file, &mut text)
            .map_err(|e| refuse(format!("cannot be read ({e})")))?;
        let identities = identities(&text).map_err(refuse)?;
        StateKey::of(Some(path.to_path_buf()), identities).map_err(refuse)
    }

    /// The text of an age identity file: one identity per line, post-quantum
    /// (`AGE-SECRET-KEY-PQ-1…`) or X25519 (`AGE-SECRET-KEY-1…`), blank lines and `#` comments
    /// skipped, the first post-quantum one the current identity. Refused, never echoing a line
    /// of it: text that holds no identity, a line that is not an age identity (named by its
    /// number), and text that holds no post-quantum identity, with the command that adds one.
    pub fn parse(text: &str) -> Result<StateKey, StoreError> {
        let refuse = |why: String| {
            StoreError(format!(
                "the state identity: {why}; the models are sealed to it"
            ))
        };
        let identities = identities(text).map_err(refuse)?;
        StateKey::of(None, identities).map_err(refuse)
    }

    fn of(from: Option<PathBuf>, identities: Vec<Identity>) -> Result<StateKey, String> {
        let Some(current) = identities.iter().position(Identity::is_post_quantum) else {
            let file = from
                .as_deref()
                .map_or_else(|| "<key file>".to_string(), shell_word);
            return Err(format!(
                "holds only X25519 identities (AGE-SECRET-KEY-1…), and models are now sealed \
                 post-quantum: add a post-quantum identity with `age-keygen -pq >> {file}` (age \
                 1.3 or later), keep the X25519 line so the models sealed to it still open, and \
                 open once with the migration option (`Migration::Reseal`) to seal them again"
            ));
        };
        let recipient = identities[current].to_public();
        Ok(StateKey(Arc::new(KeyInner {
            from,
            identities,
            current,
            recipient,
        })))
    }

    /// The current recipient (`age1pq1…`): what every model is sealed to now.
    pub fn recipient(&self) -> String {
        self.0.recipient.to_string()
    }
}

fn identities(text: &str) -> Result<Vec<Identity>, String> {
    age::parse_identities(text).map_err(|e| match e {
        age::Error::BadKey { line, detail } => {
            format!("line {line} is not an age identity ({detail})")
        }
        age::Error::NoKeys => {
            "holds no age identity (expected a line AGE-SECRET-KEY-PQ-1…)".to_string()
        }
        other => other.to_string(),
    })
}

/// A [`Store`] that seals every model it saves to a [`StateKey`] and opens every model it
/// loads with it, over any other store (a [`DirStore`](crate::store::DirStore), a
/// [`ResourceStore`](crate::store::ResourceStore)). See the module documentation.
pub struct SealedStore {
    inner: Arc<dyn Store>,
    key: StateKey,
    /// The models read from X25519 files and not written since: each is backed up before its
    /// next write seals it post-quantum.
    sealed_x25519: Mutex<BTreeSet<String>>,
}

impl fmt::Debug for SealedStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SealedStore")
            .field("recipient", &self.key.recipient())
            .finish()
    }
}

impl SealedStore {
    /// Seal the models `inner` keeps with `key`. A plaintext model is refused at load.
    pub fn new(inner: Arc<dyn Store>, key: &StateKey) -> SealedStore {
        SealedStore {
            inner,
            key: key.clone(),
            sealed_x25519: Mutex::new(BTreeSet::new()),
        }
    }

    /// Preserve old files before a reseal can rewrite them.
    pub(crate) fn backup_tokenizer_v1<'a>(
        &self,
        also: impl IntoIterator<Item = &'a str>,
    ) -> Result<(), StoreError> {
        let mut models = self.inner.registered()?;
        models.extend(also.into_iter().map(String::from));
        models.sort();
        models.dedup();
        for model in models {
            let Some(raw) = self.inner.load(&model)? else {
                continue;
            };
            let plain = if is_plaintext(&raw) {
                raw.clone()
            } else {
                self.open(&model, &raw)?
            };
            let migration = crate::model::Model::migrate_v1(&model, &plain).map_err(|e| {
                StoreError(format!(
                    "model `{model}`: {e}; restore a compatible backup before reopening"
                ))
            })?;
            if migration.is_none() {
                crate::model::Model::from_bytes(&model, &plain)
                    .map_err(|e| StoreError(format!("model `{model}`: {e}")))?;
            }
            if migration.is_some() {
                self.inner.keep_tokenizer_backup(
                    &model,
                    &raw,
                    is_plaintext(&raw) || is_sealed_x25519(&raw),
                )?;
            }
        }
        Ok(())
    }

    /// Seal in place, to the current identity, every model that is plaintext or sealed only to
    /// an older identity: every model the store has registered, and `also` (the models a host
    /// offers, in case one is present but unregistered). Answers the models it sealed, in order.
    /// A model sealed X25519 is kept as a backup ([`Store::keep_backup`]) before it is
    /// rewritten. When it sealed any, writes one line to stderr saying which and from what. A
    /// model sealed to no identity in the key, or one that does not open whole, is refused by
    /// name, and nothing after it is sealed; running it again resumes.
    pub fn reseal<'a>(
        &self,
        also: impl IntoIterator<Item = &'a str>,
    ) -> Result<Vec<String>, StoreError> {
        let mut models = self.inner.registered()?;
        models.extend(also.into_iter().map(String::from));
        models.sort();
        models.dedup();
        let mut done = Vec::new();
        let outcome = models
            .into_iter()
            .try_for_each(|model| self.reseal_one(model, &mut done));
        if !done.is_empty() {
            let what: Vec<String> = done
                .iter()
                .map(|(model, from)| format!("{model} (was {from})"))
                .collect();
            eprintln!(
                "ikigai-bayes: sealed post-quantum (mlkem768x25519) in place: {}",
                what.join(", ")
            );
        }
        outcome.map(|()| done.into_iter().map(|(model, _)| model).collect())
    }

    /// Reseal one model if it needs it, noting it and what it was in `done`.
    fn reseal_one(
        &self,
        model: String,
        done: &mut Vec<(String, String)>,
    ) -> Result<(), StoreError> {
        let Some(bytes) = self.inner.load(&model)? else {
            return Ok(());
        };
        if self.is_current(&bytes) {
            return Ok(());
        }
        let (plain, from) = if is_plaintext(&bytes) {
            (bytes, "plaintext".to_string())
        } else {
            let plain = self.open(&model, &bytes)?;
            if is_sealed_x25519(&bytes) {
                self.inner.keep_backup(&model, &bytes)?;
                (
                    plain,
                    format!("X25519, kept as {model}.json{BACKUP_SUFFIX}"),
                )
            } else {
                (plain, "an older identity".to_string())
            }
        };
        self.inner.save(&model, &self.seal(&model, &plain)?)?;
        self.sealed_x25519
            .lock()
            .expect("x25519 set")
            .remove(&model);
        done.push((model, from));
        Ok(())
    }

    fn seal(&self, model: &str, plain: &[u8]) -> Result<Vec<u8>, StoreError> {
        age::seal(plain, std::slice::from_ref(&self.key.0.recipient))
            .map_err(|e| StoreError(format!("model `{model}`: seal: {e}")))
    }

    fn open(&self, model: &str, bytes: &[u8]) -> Result<Vec<u8>, StoreError> {
        if is_plaintext(bytes) {
            return Err(StoreError(format!(
                "model `{model}` is not sealed (plaintext from before its state was sealed at \
                 rest?): open once with the migration option (`Migration::Reseal`) to seal it \
                 in place"
            )));
        }
        age::open(bytes, &self.key.0.identities).map_err(|e| match e {
            age::Error::NoMatchingKey
                if is_sealed_x25519(bytes)
                    && self.key.0.identities.iter().all(Identity::is_post_quantum) =>
            {
                let file = self
                    .key
                    .0
                    .from
                    .as_deref()
                    .map_or_else(|| "the key file".to_string(), shell_word);
                StoreError(format!(
                    "model `{model}` is sealed X25519 (as 0.5 and 0.6 sealed it) and the state \
                     identity holds only post-quantum identities: put the X25519 line \
                     (AGE-SECRET-KEY-1…) back in {file} beside the post-quantum one, keeping the \
                     post-quantum line first, then open once with the migration option \
                     (`Migration::Reseal`) to seal it post-quantum"
                ))
            }
            age::Error::NoMatchingKey => StoreError(format!(
                "model `{model}` is sealed to a key the state identity does not hold: the \
                 identity lacks the key it was sealed to"
            )),
            other => StoreError(format!("model `{model}` does not open whole ({other})")),
        })
    }

    /// Whether `bytes` are sealed and the CURRENT identity opens them.
    fn is_current(&self, bytes: &[u8]) -> bool {
        let current = self.key.0.current;
        bytes.starts_with(MAGIC)
            && age::open(bytes, &self.key.0.identities[current..=current]).is_ok()
    }

    /// Before the first write of a model read from an X25519 file, keep that file as its
    /// backup. Answers whether it did: the line on stderr waits for the write it reports.
    fn back_up_x25519(&self, model: &str) -> Result<bool, StoreError> {
        match self.inner.load(model)? {
            Some(bytes) if is_sealed_x25519(&bytes) => {
                self.inner.keep_backup(model, &bytes)?;
                Ok(true)
            }
            _ => Ok(false),
        }
    }

    /// Remove the X25519 backup ([`Store::remove_backup`]) of every model already sealed to
    /// the CURRENT post-quantum identity: every model the store has registered, and `also`.
    /// Answers the models whose backup it removed, in order, and when it removed any, writes
    /// one line to stderr naming them. A model not yet sealed to the current identity keeps
    /// its backup. Running it again removes nothing more.
    ///
    /// Run it when the downgrade window closes, in the same step as dropping the X25519 line
    /// from the key: until then the backups are classical-only ciphertext of whole models.
    /// After it, no older release can be restored from them.
    pub fn remove_x25519_backups<'a>(
        &self,
        also: impl IntoIterator<Item = &'a str>,
    ) -> Result<Vec<String>, StoreError> {
        let mut models = self.inner.registered()?;
        models.extend(also.into_iter().map(String::from));
        models.sort();
        models.dedup();
        let mut removed = Vec::new();
        let outcome = models.into_iter().try_for_each(|model| {
            let current =
                matches!(self.inner.load(&model)?, Some(bytes) if self.is_current(&bytes));
            if current && self.inner.remove_backup(&model)? {
                removed.push(model);
            }
            Ok(())
        });
        if !removed.is_empty() {
            let what: Vec<String> = removed
                .iter()
                .map(|model| format!("{model}.json{BACKUP_SUFFIX}"))
                .collect();
            eprintln!(
                "ikigai-bayes: removed X25519 backups of models sealed post-quantum: {}",
                what.join(", ")
            );
        }
        outcome.map(|()| removed)
    }
}

impl Store for SealedStore {
    fn load(&self, model: &str) -> Result<Option<Vec<u8>>, StoreError> {
        let Some(bytes) = self.inner.load(model)? else {
            return Ok(None);
        };
        let plain = self.open(model, &bytes)?;
        if is_sealed_x25519(&bytes) {
            let mut pending = self.sealed_x25519.lock().expect("x25519 set");
            pending.insert(model.to_string());
        }
        Ok(Some(plain))
    }

    fn save(&self, model: &str, bytes: &[u8]) -> Result<(), StoreError> {
        let sealed = self.seal(model, bytes)?;
        let mut pending = self.sealed_x25519.lock().expect("x25519 set");
        let backed_up = pending.contains(model) && self.back_up_x25519(model)?;
        self.inner.save(model, &sealed)?;
        // Only now: a write that failed leaves the model X25519 and pending, and says nothing.
        pending.remove(model);
        if backed_up {
            eprintln!(
                "ikigai-bayes: sealed post-quantum (mlkem768x25519) at its first write: \
                 {model} (was X25519, kept as {model}.json{BACKUP_SUFFIX})"
            );
        }
        Ok(())
    }

    fn registered(&self) -> Result<Vec<String>, StoreError> {
        self.inner.registered()
    }

    fn keep_backup(&self, model: &str, bytes: &[u8]) -> Result<(), StoreError> {
        self.inner.keep_backup(model, bytes)
    }

    fn keep_tokenizer_backup(
        &self,
        model: &str,
        _bytes: &[u8],
        replace: bool,
    ) -> Result<(), StoreError> {
        let raw = self.inner.load(model)?.ok_or_else(|| {
            StoreError(format!(
                "model `{model}` disappeared; restore it from backup before reopening"
            ))
        })?;
        self.inner.keep_tokenizer_backup(model, &raw, replace)
    }

    fn remove_backup(&self, model: &str) -> Result<bool, StoreError> {
        self.inner.remove_backup(model)
    }
}

/// Whether a model's first bytes say it is plaintext: non-empty, and not (a prefix of) an age
/// file. A write torn inside an age header is a prefix of one, so it is not plaintext: it is
/// refused as not opening whole.
fn is_plaintext(bytes: &[u8]) -> bool {
    let n = bytes.len().min(MAGIC.len());
    n > 0 && bytes[..n] != MAGIC[..n]
}

/// Whether an age file's header wraps its file key to an X25519 recipient (`-> X25519 …`), as
/// every release before this one sealed it.
fn is_sealed_x25519(bytes: &[u8]) -> bool {
    bytes.starts_with(MAGIC)
        && bytes
            .split(|b| *b == b'\n')
            .skip(1)
            .take_while(|line| !line.starts_with(b"---"))
            .any(|line| line.starts_with(b"-> X25519 "))
}

/// Refuse the opened identity file at `path` if another account could read it, or replace it
/// through its directory.
#[cfg(unix)]
fn check_key_access(path: &Path, file: &std::fs::File) -> Result<(), String> {
    use std::os::unix::fs::MetadataExt;

    let unchecked = |e: std::io::Error| format!("cannot be checked ({e})");
    let meta = file.metadata().map_err(unchecked)?;
    if meta.is_dir() {
        // Reading it fails, and says so.
        return Ok(());
    }
    let mode = meta.mode() & 0o7777;
    // systemd's credential store leaves a root-owned file whose group bits are the mask of the
    // ACL naming the service.
    let group_read_ok = meta.uid() == 0 && meta.gid() == 0 && mode & 0o020 == 0;
    let closed = if group_read_ok { 0o007 } else { 0o077 };
    if mode & closed != 0 {
        return Err(format!(
            "has mode {mode:04o}, which another account could read or write: run `chmod 600 {}`",
            shell_word(path)
        ));
    }
    let dir = match path.parent() {
        Some(dir) if !dir.as_os_str().is_empty() => dir.to_path_buf(),
        _ => PathBuf::from("."),
    };
    // ambient: fs: the mode of the directory holding the host-handed identity file
    #[allow(clippy::disallowed_methods)]
    let dir_meta = std::fs::metadata(&dir);
    let dir_mode = dir_meta.map_err(unchecked)?.mode() & 0o7777;
    if dir_mode & 0o022 != 0 && dir_mode & 0o1000 == 0 {
        return Err(format!(
            "is in directory {}, mode {dir_mode:04o}, which another account could write: run \
             `chmod go-w {}`",
            dir.display(),
            shell_word(&dir)
        ));
    }
    Ok(())
}

/// `path` as one shell word: as it is when that is safe to paste, else single-quoted.
fn shell_word(path: &Path) -> String {
    let text = path.display().to_string();
    if text
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || b"/._-+=:@,".contains(&b))
    {
        text
    } else {
        format!("'{}'", text.replace('\'', r"'\''"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_torn_sealed_file_is_not_plaintext() {
        assert!(!is_plaintext(b""));
        assert!(!is_plaintext(b"age-enc"));
        assert!(!is_plaintext(b"age-encryption.org/v1\n-> X25519"));
        assert!(is_plaintext(b"{\"format\":\"ikigai-bayes/model\"}"));
    }

    /// The store's bound on a model resource leaves room for sealing a model at its own
    /// bound: an age header and 16 bytes per 64 KiB chunk.
    #[test]
    fn sealing_adds_less_than_the_store_allows() {
        let key = StateKey::parse(ikigai_encrypt::age::ExposeSecret::expose_secret(
            &Identity::generate_pq().to_string(),
        ))
        .unwrap();
        let plain = vec![b'x'; 1024 * 1024];
        let sealed = age::seal(&plain, std::slice::from_ref(&key.0.recipient)).unwrap();
        assert!(sealed.len() - plain.len() <= plain.len() / 4096 + 4096);
    }

    #[test]
    fn the_header_says_which_kind_sealed_a_file() {
        let pq = Identity::generate_pq().to_public();
        let x25519 = Identity::generate().to_public();
        assert!(!is_sealed_x25519(&age::seal(b"m", &[pq]).unwrap()));
        assert!(is_sealed_x25519(&age::seal(b"m", &[x25519]).unwrap()));
        assert!(!is_sealed_x25519(b"{\"-> X25519 \"}"));
    }
}
