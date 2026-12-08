use ikigai_bayes::tokenize::tokenize;

#[test]
fn scheme_in_path_keeps_bare_www_authority() {
    let tokens = tokenize("www.example.com/https://other.example", &[]).unwrap();
    assert!(tokens.contains("url-scheme:none"), "{tokens:?}");
    assert!(tokens.contains("url-host:www.example.com"), "{tokens:?}");
}
#[cfg(not(target_family = "wasm"))]
#[test]
fn failed_first_save_does_not_leave_model_bytes() {
    use ikigai_bayes::{
        model::Model,
        store::{DirStore, Store},
    };
    let dir = std::env::current_dir()
        .unwrap()
        .join("target")
        .join(format!("audit-store-{}", std::process::id()));
    let store = DirStore::open(&dir).unwrap();
    std::fs::create_dir(dir.join("models")).unwrap();
    let result = store.save("contact", &Model::new("contact").to_bytes());
    let exists = dir.join("contact.json").exists();
    drop(store);
    std::fs::remove_dir_all(&dir).unwrap();
    assert!(result.is_err());
    assert!(!exists);
}

#[test]
fn successful_direct_training_round_trips() {
    use ikigai_bayes::model::{Label, Model, MAX_TOKEN_BYTES};
    use ikigai_core::ContentId;
    use std::collections::BTreeSet;

    let mut model = Model::new("m");
    let tokens = BTreeSet::from(["x".repeat(MAX_TOKEN_BYTES + 1)]);
    if model
        .train(ContentId::of(b"message"), Label::Ham, &tokens)
        .is_ok()
    {
        assert!(Model::from_bytes("m", &model.to_bytes()).is_ok());
    }
}

#[test]
fn direct_training_refuses_invalid_new_tokens_without_mutation() {
    use ikigai_bayes::{
        model::{Change, Label, Model, Refusal, MAX_TOKEN_BYTES},
        tokenize::MAX_TOKENS,
    };
    use ikigai_core::ContentId;
    use std::collections::BTreeSet;

    let mut model = Model::new("m");
    let existing = ContentId::of(b"existing");
    let valid = BTreeSet::from(["x".repeat(MAX_TOKEN_BYTES)]);
    assert_eq!(model.train(existing, Label::Ham, &valid), Ok(Change::Added));
    let before = model.to_bytes();
    let digest = model.digest();
    let too_long = BTreeSet::from(["é".repeat(MAX_TOKEN_BYTES / 2 + 1)]);
    assert_eq!(
        model.train(ContentId::of(b"long"), Label::Spam, &too_long),
        Err(Refusal::TokenTooLong {
            bytes: MAX_TOKEN_BYTES + 2
        })
    );
    let too_many: BTreeSet<_> = (0..=MAX_TOKENS).map(|i| i.to_string()).collect();
    assert_eq!(
        model.train(ContentId::of(b"many"), Label::Spam, &too_many),
        Err(Refusal::TooManyMessageTokens {
            count: MAX_TOKENS + 1
        })
    );
    assert_eq!(model.to_bytes(), before);
    assert_eq!(model.digest(), digest);
    assert_eq!(model.nham(), 1);
    assert_eq!(model.nspam(), 0);
    assert_eq!(model.counts(&"x".repeat(MAX_TOKEN_BYTES)), (0, 1));
    assert_eq!(
        model.train(existing, Label::Ham, &too_long),
        Ok(Change::Unchanged)
    );
    assert_eq!(
        model.train(existing, Label::Spam, &too_many),
        Ok(Change::Moved { from: Label::Ham })
    );
    assert!(Model::from_bytes("m", &model.to_bytes()).is_ok());

    let mut boundary = Model::new("m");
    let exactly: BTreeSet<_> = (0..MAX_TOKENS).map(|i| i.to_string()).collect();
    assert_eq!(
        boundary.train(ContentId::of(b"boundary"), Label::Ham, &exactly),
        Ok(Change::Added)
    );
    assert!(Model::from_bytes("m", &boundary.to_bytes()).is_ok());
}

#[test]
fn training_keeps_the_saved_model_within_the_loader_bound() {
    use ikigai_bayes::model::{Change, Label, Labels, Model, Refusal, MAX_MODEL_BYTES};
    use ikigai_core::ContentId;

    // JSON writes each NUL as six bytes. Reusing tokens keeps all the other model
    // bounds well below their limits while the saved file grows to 64 MiB.
    let tokens = (0..512)
        .map(|i| format!("{i:03}{}", "\0".repeat(509)))
        .collect();
    let digest = |i: u32| ContentId::of(&i.to_le_bytes());
    let labels = Labels::new("junk", "wanted").unwrap();
    let base_name = "mail\"\n📨";
    let mut sample = Model::with_labels(base_name, labels.clone());
    let empty_len = sample.to_bytes().len();
    sample.train(digest(0), Label::Ham, &tokens).unwrap();
    let message_len = sample.to_bytes().len() - empty_len;
    drop(sample);

    // Pad the name to land on the limit, including the commas between entries.
    let count = (MAX_MODEL_BYTES - empty_len + 1) / (message_len + 1);
    let padding = MAX_MODEL_BYTES - (empty_len + count * (message_len + 1) - 1);
    let name = format!("{base_name}{}", "x".repeat(padding));
    let mut model = Model::with_labels(&name, labels);
    for i in 0..count as u32 {
        assert_eq!(
            model.train(digest(i), Label::Ham, &tokens),
            Ok(Change::Added)
        );
    }
    let before = model.to_bytes();
    assert_eq!(before.len(), MAX_MODEL_BYTES);
    // A loaded model must enforce the same limit as one trained from scratch.
    let mut loaded = Model::from_bytes(&name, &before).unwrap();
    let model_digest = model.digest();
    let rejected = digest(count as u32);
    let bytes = MAX_MODEL_BYTES + message_len + 1;
    let result = model.train(rejected, Label::Ham, &tokens);
    if result.is_ok() {
        let oversized = model.to_bytes();
        panic!(
            "training succeeded but the loader rejected the {}-byte model: {}",
            oversized.len(),
            Model::from_bytes(&name, &oversized).unwrap_err()
        );
    }
    let refusal = Refusal::ModelTooLarge { bytes };
    assert_eq!(result, Err(refusal.clone()));
    assert_eq!(
        loaded.train(rejected, Label::Ham, &tokens),
        Err(refusal.clone())
    );
    assert_eq!(
        refusal.to_string(),
        format!(
            "the model would be {bytes} bytes, past the bound of {MAX_MODEL_BYTES} bytes. \
             Untrain old messages or start another model."
        )
    );
    assert_eq!(model.label_of(&rejected), None);
    assert_eq!(
        model.train(digest(0), Label::Ham, &tokens),
        Ok(Change::Unchanged)
    );
    assert_eq!(
        model.train(digest(0), Label::Spam, &tokens),
        Err(Refusal::ModelTooLarge {
            bytes: MAX_MODEL_BYTES + 1
        })
    );
    assert_eq!(model.nham(), count as u64);
    assert_eq!(model.nspam(), 0);
    assert_eq!(model.counts(tokens.first().unwrap()), (0, count as u64));
    assert_eq!(model.digest(), model_digest);
    assert_eq!(model.to_bytes(), before);
    drop(model);
    drop(before);

    assert_eq!(loaded.untrain(&digest(0)), Some(Label::Ham));
    assert_eq!(
        loaded.train(rejected, Label::Spam, &tokens),
        Err(Refusal::ModelTooLarge {
            bytes: MAX_MODEL_BYTES + 1
        })
    );
    assert_eq!(
        loaded.train(rejected, Label::Ham, &tokens),
        Ok(Change::Added)
    );
    assert_eq!(loaded.to_bytes().len(), MAX_MODEL_BYTES);
}
