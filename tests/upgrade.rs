//! Upgrade from every older release: the new code started on the state each release tag wrote
//! (`tests/fixtures/upgrade/<tag>/`, made by `scripts/make-upgrade-fixtures.sh` from the tag
//! itself), a migration interrupted part way, and a downgrade to the published 0.6.0 followed
//! by a re-upgrade. What every release wrote opens and answers as it did; what this one writes
//! is sealed post-quantum.

mod common;

use std::path::{Path, PathBuf};
use std::sync::Arc;

use common::*;
use ikigai_bayes::at_rest::{Migration, SealedStore, StateKey};
use ikigai_bayes::store::{DirStore, Store, StoreError};
use ikigai_bayes::{Bayes, ModelConfig};
use ikigai_core::Verb;
use ikigai_encrypt::age::{ExposeSecret, Identity};

/// Every release tag, oldest first, and whether it sealed its state (X25519).
const TAGS: [(&str, bool); 8] = [
    ("v0.1.0", false),
    ("v0.2.0", false),
    ("v0.3.0", false),
    ("v0.3.1", false),
    ("v0.4.0", false),
    ("v0.5.0", true),
    ("v0.5.1", true),
    ("v0.6.0", true),
];
const MODELS: [&str; 2] = ["contact", "retired"];
const PQ_HEADER: &[u8] = b"age-encryption.org/v1\n-> mlkem768x25519 ";
const X25519_HEADER: &[u8] = b"age-encryption.org/v1\n-> X25519 ";

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/upgrade")
}

/// The X25519 identity file 0.5 and 0.6 sealed the fixtures to.
fn x25519_key() -> String {
    std::fs::read_to_string(fixtures().join("x25519.key")).unwrap()
}

/// A post-quantum identity file, as `age-keygen -pq` writes one.
fn pq_key() -> String {
    format!(
        "# created by age-keygen -pq\n{}\n",
        Identity::generate_pq().to_string().expose_secret()
    )
}

/// The upgraded key: the old X25519 file with a post-quantum identity appended
/// (`age-keygen -pq >> key`), the step the refusal of an X25519-only key names.
fn upgraded_key(pq: &str) -> StateKey {
    StateKey::parse(&format!("{}{pq}", x25519_key())).unwrap()
}

/// A scratch copy of the state `tag` wrote.
fn state_of(tag: &str) -> Scratch {
    let s = Scratch::new();
    for entry in std::fs::read_dir(fixtures().join(tag).join("state")).unwrap() {
        let path = entry.unwrap().path();
        std::fs::copy(&path, s.path().join(path.file_name().unwrap())).unwrap();
    }
    s
}

fn models() -> Vec<ModelConfig> {
    MODELS.iter().map(|m| ModelConfig::new(*m)).collect()
}

fn file(dir: &Path, name: &str) -> Vec<u8> {
    std::fs::read(dir.join(name)).unwrap()
}

fn backup(dir: &Path, model: &str) -> Option<Vec<u8>> {
    std::fs::read(dir.join(format!("{model}.json.x25519.bak"))).ok()
}

/// What the fixture generator asked, asked of `bayes`.
fn answers(bayes: &Bayes) -> String {
    let k = kernel(bayes);
    let mut out = text(&k, Verb::Source, "urn:bayes:contact:stats", &[]);
    for probe in ["pills discount on tuesday", "meeting about the invoice"] {
        out.push_str(&score(&k, "contact", probe));
        out.push('\n');
    }
    out
}

/// What 0.6.0 answered on its own state: every release before it trained to the same model
/// bytes (0.3 added the `modelDigest` line, nothing else changed).
fn expected() -> String {
    std::fs::read_to_string(fixtures().join("v0.6.0/answers.txt")).unwrap()
}

fn comparable(text: &str) -> String {
    text.lines()
        .filter(|line| {
            !line.starts_with("modelDigest ")
                && !line.starts_with("tokenizer ")
                && !line.starts_with("tokenizer migration ")
        })
        .map(|line| format!("{line}\n"))
        .collect()
}

#[test]
fn every_release_wrote_the_same_model_and_said_so() {
    let without_digest = |text: String| -> String {
        text.lines()
            .filter(|l| !l.starts_with("modelDigest"))
            .map(|l| format!("{l}\n"))
            .collect()
    };
    for (tag, _) in TAGS {
        let answered = std::fs::read_to_string(fixtures().join(tag).join("answers.txt")).unwrap();
        assert_eq!(
            without_digest(answered),
            without_digest(expected()),
            "{tag}"
        );
    }
}

#[test]
fn every_release_upgrades_by_a_reseal_to_post_quantum() {
    for (tag, sealed) in TAGS {
        let s = state_of(tag);
        let pq = pq_key();
        let before: Vec<Vec<u8>> = MODELS
            .iter()
            .map(|m| file(s.path(), &format!("{m}.json")))
            .collect();
        let bayes = Bayes::open_sealed_with(
            s.path(),
            &upgraded_key(&pq),
            Migration::Reseal,
            [ModelConfig::new("contact")],
        )
        .unwrap_or_else(|e| panic!("{tag}: {e}"));
        assert_eq!(
            comparable(&answers(&bayes)),
            comparable(&expected()),
            "{tag}"
        );
        drop(bayes);
        for (model, old) in MODELS.iter().zip(&before) {
            let now = file(s.path(), &format!("{model}.json"));
            assert!(
                now.starts_with(PQ_HEADER),
                "{tag}: {model} is sealed post-quantum"
            );
            if sealed {
                assert!(old.starts_with(X25519_HEADER), "{tag}: {model} was X25519");
                assert_eq!(
                    backup(s.path(), model).as_ref(),
                    Some(old),
                    "{tag}: {model}"
                );
            } else {
                assert!(old.starts_with(b"{"), "{tag}: {model} was plaintext");
                assert_eq!(
                    backup(s.path(), model),
                    None,
                    "{tag}: no plaintext copy is kept"
                );
            }
        }

        // Idempotent: a second run rewrites nothing.
        let after: Vec<Vec<u8>> = MODELS
            .iter()
            .map(|m| file(s.path(), &format!("{m}.json")))
            .collect();
        let store = Arc::new(DirStore::open(s.path()).unwrap());
        let again = SealedStore::new(store, &upgraded_key(&pq))
            .reseal([])
            .unwrap();
        assert_eq!(again, Vec::<String>::new(), "{tag}");
        for (model, then) in MODELS.iter().zip(&after) {
            assert_eq!(
                &file(s.path(), &format!("{model}.json")),
                then,
                "{tag}: {model}"
            );
        }

        // The post-quantum identity alone now opens every model, the unoffered one too.
        let pq_only = StateKey::parse(&pq).unwrap();
        let bayes = Bayes::open_sealed(s.path(), &pq_only, models())
            .unwrap_or_else(|e| panic!("{tag}: {e}"));
        assert_eq!(
            comparable(&answers(&bayes)),
            comparable(&expected()),
            "{tag}"
        );
    }
}

#[test]
fn an_x25519_v1_model_is_migrated_and_sealed_when_opened() {
    for (tag, sealed) in TAGS {
        if !sealed {
            continue;
        }
        let s = state_of(tag);
        let old = file(s.path(), "contact.json");
        let bayes = Bayes::open_sealed(s.path(), &upgraded_key(&pq_key()), models()).unwrap();
        assert_eq!(
            comparable(&answers(&bayes)),
            comparable(&expected()),
            "{tag}"
        );
        assert!(file(s.path(), "contact.json").starts_with(PQ_HEADER));
        assert_eq!(backup(s.path(), "contact"), Some(old.clone()));
        assert_eq!(file(s.path(), "contact.json.tokenizer-v1.bak"), old);
    }
}

#[test]
fn an_x25519_only_key_is_refused_with_the_command_that_adds_a_post_quantum_one() {
    let s = state_of("v0.6.0");
    let old = file(s.path(), "contact.json");
    let err = StateKey::parse(&x25519_key()).unwrap_err().to_string();
    assert!(err.contains("holds only X25519 identities"), "{err}");
    assert!(err.contains("`age-keygen -pq >> <key file>`"), "{err}");
    assert!(err.contains("Migration::Reseal"), "{err}");
    assert!(
        !err.contains("AGE-SECRET-KEY-1") || err.contains("(AGE-SECRET-KEY-1…)"),
        "{err}"
    );

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let keys = Scratch::new();
        std::fs::set_permissions(keys.path(), std::fs::Permissions::from_mode(0o700)).unwrap();
        let path = keys.path().join("state.key");
        std::fs::write(&path, x25519_key()).unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600)).unwrap();
        let err = StateKey::load(&path).unwrap_err().to_string();
        assert!(
            err.contains(&format!("`age-keygen -pq >> {}`", path.display())),
            "{err}"
        );

        // Following it opens the state.
        let pq = Identity::generate_pq();
        let mut text = std::fs::read_to_string(&path).unwrap();
        text.push_str(&format!("{}\n", pq.to_string().expose_secret()));
        std::fs::write(&path, text).unwrap();
        let key = StateKey::load(&path).unwrap();
        assert_eq!(key.recipient(), pq.to_public().to_string());
        let bayes = Bayes::open_sealed_with(s.path(), &key, Migration::Reseal, models()).unwrap();
        assert_eq!(comparable(&answers(&bayes)), comparable(&expected()));
    }
    #[cfg(not(unix))]
    assert_eq!(file(s.path(), "contact.json"), old);
    #[cfg(unix)]
    assert_eq!(backup(s.path(), "contact"), Some(old));
}

/// A store that fails the first write of one model: a crash between its backup and its
/// rewrite.
struct CrashOnSave {
    inner: DirStore,
    model: &'static str,
    crashed: std::sync::atomic::AtomicBool,
}

impl Store for CrashOnSave {
    fn load(&self, model: &str) -> Result<Option<Vec<u8>>, StoreError> {
        self.inner.load(model)
    }
    fn save(&self, model: &str, bytes: &[u8]) -> Result<(), StoreError> {
        if model == self.model && !self.crashed.swap(true, std::sync::atomic::Ordering::SeqCst) {
            return Err(StoreError(format!("crash before writing {model}")));
        }
        self.inner.save(model, bytes)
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
        bytes: &[u8],
        replace: bool,
    ) -> Result<(), StoreError> {
        self.inner.keep_tokenizer_backup(model, bytes, replace)
    }
}

#[test]
fn a_migration_interrupted_part_way_is_resumed_by_running_it_again() {
    let s = state_of("v0.6.0");
    let pq = pq_key();
    let old: Vec<Vec<u8>> = MODELS
        .iter()
        .map(|m| file(s.path(), &format!("{m}.json")))
        .collect();
    {
        let crashing = Arc::new(CrashOnSave {
            inner: DirStore::open(s.path()).unwrap(),
            model: "retired",
            crashed: Default::default(),
        });
        let err = SealedStore::new(crashing, &upgraded_key(&pq))
            .reseal([])
            .unwrap_err();
        assert!(err.0.contains("crash before writing retired"), "{err}");
    }
    // `contact` (first in order) is done; `retired` is whole in its old form, backed up.
    assert!(file(s.path(), "contact.json").starts_with(PQ_HEADER));
    assert_eq!(file(s.path(), "retired.json"), old[1]);
    assert_eq!(backup(s.path(), "retired").as_ref(), Some(&old[1]));

    let bayes =
        Bayes::open_sealed_with(s.path(), &upgraded_key(&pq), Migration::Reseal, models()).unwrap();
    assert_eq!(comparable(&answers(&bayes)), comparable(&expected()));
    drop(bayes);
    for (model, old) in MODELS.iter().zip(&old) {
        assert!(file(s.path(), &format!("{model}.json")).starts_with(PQ_HEADER));
        assert_eq!(backup(s.path(), model).as_ref(), Some(old), "{model}");
    }
}

#[test]
fn a_downgrade_to_0_6_and_a_re_upgrade_lose_nothing() {
    use ikigai_bayes_0_6 as old;

    let s = state_of("v0.6.0");
    let pq = pq_key();
    drop(
        Bayes::open_sealed_with(s.path(), &upgraded_key(&pq), Migration::Reseal, models()).unwrap(),
    );

    // 0.6.0 reads no post-quantum line in the key, and with its X25519 key refuses the models
    // sealed post-quantum: never started empty.
    let old_key = old::at_rest::StateKey::parse(&x25519_key()).unwrap();
    assert!(old::at_rest::StateKey::parse(&format!("{}{pq}", x25519_key())).is_err());
    let names = || MODELS.iter().map(|m| old::ModelConfig::new(*m));
    let err = old::Bayes::open_sealed(s.path(), &old_key, names())
        .unwrap_err()
        .to_string();
    assert!(err.contains("model `contact`"), "{err}");

    // The downgrade: move the backups back, as the module documentation says.
    for model in MODELS {
        std::fs::rename(
            s.path().join(format!("{model}.json.x25519.bak")),
            s.path().join(format!("{model}.json")),
        )
        .unwrap();
    }
    let downgraded = old::Bayes::open_sealed(s.path(), &old_key, names()).unwrap();
    let k = ikigai_core::Kernel::with_meta_renderer(
        Arc::new(old::space(&downgraded)),
        Arc::new(ikigai_vocab::TurtleRenderer),
    );
    text(
        &k,
        Verb::Sink,
        "urn:bayes:contact:train",
        &[("content", "learned while downgraded"), ("label", "ham")],
    );
    let stats = text(&k, Verb::Source, "urn:bayes:contact:stats", &[]);
    drop((k, downgraded));
    let written_by_0_6 = file(s.path(), "contact.json");
    assert!(written_by_0_6.starts_with(X25519_HEADER));

    // The re-upgrade: what 0.6.0 learned is kept, and backed up again before the rewrite.
    let bayes =
        Bayes::open_sealed_with(s.path(), &upgraded_key(&pq), Migration::Reseal, models()).unwrap();
    assert_eq!(
        comparable(&text(
            &kernel(&bayes),
            Verb::Source,
            "urn:bayes:contact:stats",
            &[]
        )),
        comparable(&stats)
    );
    assert!(stats.contains("messages spam 3 ham 3"), "{stats}");
    drop(bayes);
    assert!(file(s.path(), "contact.json").starts_with(PQ_HEADER));
    assert_eq!(backup(s.path(), "contact"), Some(written_by_0_6.clone()));
    assert_eq!(
        file(s.path(), "contact.json.tokenizer-v1.bak"),
        written_by_0_6
    );
}

/// Set in the child process `the_first_write_line_follows_the_write_it_reports` starts.
const STDERR_CHILD: &str = "IKIGAI_BAYES_UPGRADE_STDERR_CHILD";

/// Run only in that child: a model read from an X25519 file whose first write fails, then
/// succeeds, with a marker on stderr between the two.
#[test]
fn stderr_child() {
    if std::env::var_os(STDERR_CHILD).is_none() {
        return;
    }
    let s = state_of("v0.6.0");
    let crashing = Arc::new(CrashOnSave {
        inner: DirStore::open(s.path()).unwrap(),
        model: "contact",
        crashed: Default::default(),
    });
    let store = SealedStore::new(crashing, &upgraded_key(&pq_key()));
    let plain = store.load("contact").unwrap().unwrap();
    assert!(store.save("contact", &plain).is_err());
    eprintln!("MARK the first write failed");
    store.save("contact", &plain).unwrap();
    eprintln!("MARK the second write succeeded");
}

#[test]
fn the_first_write_line_follows_the_write_it_reports() {
    if std::env::var_os(STDERR_CHILD).is_some() {
        return;
    }
    let out = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["stderr_child", "--exact", "--nocapture", "--test-threads=1"])
        .env(STDERR_CHILD, "1")
        .output()
        .unwrap();
    let stderr = String::from_utf8(out.stderr).unwrap();
    assert!(out.status.success(), "{stderr}");
    let lines: Vec<&str> = stderr
        .lines()
        .filter(|l| l.starts_with("ikigai-bayes:") || l.starts_with("MARK"))
        .collect();
    assert_eq!(
        lines,
        [
            "MARK the first write failed",
            "ikigai-bayes: sealed post-quantum (mlkem768x25519) at its first write: contact (was \
             X25519, kept as contact.json.x25519.bak)",
            "MARK the second write succeeded",
        ],
        "{stderr}"
    );
}

#[test]
fn a_key_that_lost_its_x25519_line_says_to_put_it_back() {
    let s = state_of("v0.6.0");
    let old = file(s.path(), "contact.json");
    let pq_only = StateKey::parse(&pq_key()).unwrap();
    let err = Bayes::open_sealed(s.path(), &pq_only, models())
        .unwrap_err()
        .to_string();
    assert!(err.contains("model `contact` is sealed X25519"), "{err}");
    assert!(
        err.contains("put the X25519 line (AGE-SECRET-KEY-1…) back in the key file beside the post-quantum one"),
        "{err}"
    );
    assert!(err.contains("Migration::Reseal"), "{err}");
    assert!(!err.contains("AGE-SECRET-KEY-PQ-1"), "{err}");
    assert_eq!(file(s.path(), "contact.json"), old, "nothing is rewritten");
}

#[test]
fn x25519_backups_are_removed_only_once_their_model_is_sealed_to_the_current_identity() {
    let s = state_of("v0.6.0");
    let pq = pq_key();
    let old: Vec<Vec<u8>> = MODELS
        .iter()
        .map(|m| file(s.path(), &format!("{m}.json")))
        .collect();
    // A migration stopped part way: `contact` is sealed post-quantum, `retired` is still
    // X25519, and both are backed up.
    {
        let crashing = Arc::new(CrashOnSave {
            inner: DirStore::open(s.path()).unwrap(),
            model: "retired",
            crashed: Default::default(),
        });
        assert!(SealedStore::new(crashing, &upgraded_key(&pq))
            .reseal([])
            .is_err());
    }
    let sealed = || {
        SealedStore::new(
            Arc::new(DirStore::open(s.path()).unwrap()),
            &upgraded_key(&pq),
        )
    };

    assert_eq!(sealed().remove_x25519_backups([]).unwrap(), ["contact"]);
    assert_eq!(backup(s.path(), "contact"), None);
    assert_eq!(
        backup(s.path(), "retired").as_ref(),
        Some(&old[1]),
        "a model still X25519 keeps its backup"
    );

    // A key rotated past the identity a model is sealed to keeps that model's backup too.
    let newer = pq_key();
    let rotated = StateKey::parse(&format!("{newer}{}{pq}", x25519_key())).unwrap();
    let store = SealedStore::new(Arc::new(DirStore::open(s.path()).unwrap()), &rotated);
    assert_eq!(store.reseal([]).unwrap(), ["contact", "retired"]);
    drop(store);
    assert!(backup(s.path(), "retired").is_some());
    assert_eq!(
        SealedStore::new(Arc::new(DirStore::open(s.path()).unwrap()), &rotated)
            .remove_x25519_backups([])
            .unwrap(),
        ["retired"]
    );
    assert_eq!(backup(s.path(), "retired"), None);

    // Idempotent, and the models still open with the post-quantum identities alone.
    assert_eq!(
        SealedStore::new(Arc::new(DirStore::open(s.path()).unwrap()), &rotated)
            .remove_x25519_backups([])
            .unwrap(),
        Vec::<String>::new()
    );
    let names: Vec<String> = std::fs::read_dir(s.path())
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    assert!(
        !names.iter().any(|n| n.ends_with(".x25519.bak")),
        "{names:?}"
    );
    let pq_only = StateKey::parse(&format!("{newer}{pq}")).unwrap();
    let bayes = Bayes::open_sealed(s.path(), &pq_only, models()).unwrap();
    assert_eq!(comparable(&answers(&bayes)), comparable(&expected()));
}

#[test]
fn tokenizer_migration_recovers_after_backup_and_failed_write() {
    let s = state_of("v0.4.0");
    let original = file(s.path(), "contact.json");
    {
        let crashing = Arc::new(CrashOnSave {
            inner: DirStore::open(s.path()).unwrap(),
            model: "contact",
            crashed: Default::default(),
        });
        let error = Bayes::with_store(crashing, [ModelConfig::new("contact")])
            .unwrap_err()
            .to_string();
        assert!(error.contains("fix the store and reopen"), "{error}");
    }
    assert_eq!(file(s.path(), "contact.json"), original);
    assert_eq!(file(s.path(), "contact.json.tokenizer-v1.bak"), original);
    let bayes = Bayes::open(s.path(), [ModelConfig::new("contact")]).unwrap();
    assert_eq!(comparable(&answers(&bayes)), comparable(&expected()));
    let stats = text(
        &kernel(&bayes),
        Verb::Source,
        "urn:bayes:contact:stats",
        &[],
    );
    assert!(
        stats.contains("tokenizer migration renamed 1 dropped 2"),
        "{stats}"
    );
    drop(bayes);
    let migrated = file(s.path(), "contact.json");
    drop(Bayes::open(s.path(), [ModelConfig::new("contact")]).unwrap());
    assert_eq!(file(s.path(), "contact.json"), migrated);
    assert_eq!(file(s.path(), "contact.json.tokenizer-v1.bak"), original);
}

const TOKENIZER_STDERR_CHILD: &str = "IKIGAI_BAYES_TOKENIZER_STDERR_CHILD";

#[test]
fn tokenizer_stderr_child() {
    if std::env::var_os(TOKENIZER_STDERR_CHILD).is_none() {
        return;
    }
    let s = state_of("v0.4.0");
    let crashing = Arc::new(CrashOnSave {
        inner: DirStore::open(s.path()).unwrap(),
        model: "contact",
        crashed: Default::default(),
    });
    assert!(Bayes::with_store(crashing, [ModelConfig::new("contact")]).is_err());
    eprintln!("MARK failed");
    let bayes = Bayes::open(s.path(), [ModelConfig::new("contact")]).unwrap();
    let stats = text(
        &kernel(&bayes),
        Verb::Source,
        "urn:bayes:contact:stats",
        &[("as", "application/json")],
    );
    let stats: serde_json::Value = serde_json::from_str(&stats).unwrap();
    assert_eq!(stats["tokenizerMigration"]["renamed"], 1);
    assert_eq!(stats["tokenizerMigration"]["dropped"], 2);
    eprintln!("MARK succeeded");
    drop(bayes);
    drop(Bayes::open(s.path(), [ModelConfig::new("contact")]).unwrap());
}

#[test]
fn tokenizer_migration_line_follows_the_successful_write_only_once() {
    if std::env::var_os(TOKENIZER_STDERR_CHILD).is_some() {
        return;
    }
    let out = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "tokenizer_stderr_child",
            "--exact",
            "--nocapture",
            "--test-threads=1",
        ])
        .env(TOKENIZER_STDERR_CHILD, "1")
        .output()
        .unwrap();
    let stderr = String::from_utf8(out.stderr).unwrap();
    assert!(out.status.success(), "{stderr}");
    let lines: Vec<&str> = stderr
        .lines()
        .filter(|line| line.starts_with("ikigai-bayes:") || line.starts_with("MARK"))
        .collect();
    assert_eq!(lines, ["MARK failed", "ikigai-bayes: migrated tokenizer 1 to 2 for contact: 1 token occurrences renamed, 2 dropped", "MARK succeeded"]);
}

#[test]
fn opening_an_unknown_tokenizer_refuses_without_rewriting() {
    let s = state_of("v0.4.0");
    let path = s.path().join("contact.json");
    let old = std::fs::read_to_string(&path).unwrap();
    let unknown = old.replace("\"tokenizer\":\"1\"", "\"tokenizer\":\"3\"");
    assert_ne!(old, unknown);
    std::fs::write(&path, &unknown).unwrap();
    let error = Bayes::open(s.path(), [ModelConfig::new("contact")])
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("version 3") && error.contains("restore a compatible backup"),
        "{error}"
    );
    assert_eq!(std::fs::read_to_string(&path).unwrap(), unknown);
    assert!(!s.path().join("contact.json.tokenizer-v1.bak").exists());
}
