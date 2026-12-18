//! Writes the state one release of ikigai-bayes leaves on disk, for `tests/upgrade.rs`.
//! `scripts/make-upgrade-fixtures.sh` copies this file into an export of each release tag as
//! `tests/zz_upgrade_fixture.rs` and runs it there, with that release's own code and its own
//! `tests/common`. It is not built here.

mod common;

use common::*;
use ikigai_bayes::{Bayes, ModelConfig};
use ikigai_core::Verb;

fn models() -> [ModelConfig; 2] {
    [ModelConfig::new("contact"), ModelConfig::new("retired")]
}

#[test]
fn write_upgrade_fixture() {
    let out = std::path::PathBuf::from(std::env::var("FIXTURE_OUT").unwrap());
    let state = out.join("state");
    std::fs::create_dir_all(&state).unwrap();
    let bayes = open(&state);
    let k = kernel(&bayes);
    for (m, label) in [
        ("cheap pills discount pharmacy, purchase immediately", "spam"),
        ("lottery winnings waiting, transfer processing fee", "spam"),
        ("special offer www.example.com/path://redirect.invalid/deal", "spam"),
        ("quarterly planning meeting tuesday afternoon", "ham"),
        ("invoice attached regarding consulting engagement", "ham"),
    ] {
        train(&k, "contact", m, label);
    }
    train(&k, "retired", "an old model nobody offers any more", "ham");
    let mut answers = text(&k, Verb::Source, "urn:bayes:contact:stats", &[]);
    for probe in ["pills discount on tuesday", "meeting about the invoice"] {
        answers.push_str(&score(&k, "contact", probe));
        answers.push('\n');
    }
    std::fs::write(out.join("answers.txt"), answers).unwrap();
}

#[cfg(not(sealed))]
fn open(state: &std::path::Path) -> Bayes {
    Bayes::open(state, models()).unwrap()
}

#[cfg(sealed)]
fn open(state: &std::path::Path) -> Bayes {
    let key = std::fs::read_to_string(std::env::var("FIXTURE_KEY").unwrap()).unwrap();
    let key = ikigai_bayes::at_rest::StateKey::parse(&key).unwrap();
    Bayes::open_sealed(state, &key, models()).unwrap()
}
