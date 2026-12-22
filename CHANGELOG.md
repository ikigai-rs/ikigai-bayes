# Changelog

## 0.7.0 (unreleased)

- **Tokenizer version 2** (#16): a URL's scheme is `http` or `https` only when the URL begins
  with it, so a bare `www.` URL with a `://` in its path is `url-scheme:none` and keeps its own
  host. New models are trained with version 2.
- **Fix** (ledger #4892): a model trained by any older release (tokenizer version 1) opens
  again, instead of being refused as needing a retrain, which had broken the upgrade from every
  release. A model keeps the tokenizer version it was trained with, for scoring and for
  training, and `stats` and the score's JSON report the model's own version, not the build's.
  Version 1's rules stay implemented beside version 2's (`tokenize::Version`,
  `tokenize::tokenize_with`, `Message::tokens_with`, `Model::tokenizer`). Only a version this
  build does not implement is refused, and the refusal names the versions it does.
- **Post-quantum state at rest** (ledger #4714): moved to ikigai-encrypt 0.7.0. A sealed model
  is sealed to the post-quantum hybrid recipient `mlkem768x25519` (ML-KEM-768 and X25519). The
  current identity is the first post-quantum one in the key (`AGE-SECRET-KEY-PQ-1…`, from
  `age-keygen -pq`); X25519 identities after or before it still open what they sealed.
- A key that holds no post-quantum identity is refused, with the command that adds one
  (`age-keygen -pq >> <key file>`).
- A model read from an X25519 file is sealed post-quantum at its next write, or by
  `Migration::Reseal`; its X25519 file is kept first as `<model>.json.x25519.bak`, and once
  the write succeeds, one line on stderr says so.
- A model still sealed X25519 under a key that holds only post-quantum identities is refused
  with the fix: put the X25519 line back beside the post-quantum one.
- `SealedStore::remove_x25519_backups` removes the X25519 backup of every model already sealed
  to the current post-quantum identity, with one line on stderr.
- `Store::keep_backup` (provided, refusing by default), `Store::remove_backup` (provided,
  removing nothing by default) and `store::BACKUP_SUFFIX`; `MemoryStore`, `ResourceStore` and
  `DirStore` keep and remove backups.
- Upgrade tests from every release tag (`tests/upgrade.rs`, fixtures under
  `tests/fixtures/upgrade/` made by `scripts/make-upgrade-fixtures.sh`), an interrupted
  migration, and a downgrade to 0.6.0 followed by a re-upgrade.

**Breaking (minor under 0.x):** what is persisted changes (models are sealed post-quantum,
which 0.6 cannot open), and an X25519-only key that 0.6 accepted is refused.

### Upgrade from older versions

- From 0.5 or 0.6 (X25519 state): `age-keygen -pq >> <key file>`, keeping the X25519 line,
  then open once with `Migration::Reseal` (or let each model reseal at its next write).
- When the downgrade window closes, in one step: delete the `*.x25519.bak` backups
  (`SealedStore::remove_x25519_backups`, which removes only those whose model is sealed to the
  current post-quantum identity) and drop the X25519 line from the key. Until the backups are
  deleted they are X25519 ciphertext of whole models, and the state is not all post-quantum.
- From 0.1 to 0.4 (plaintext state): create a post-quantum key (`age-keygen -pq -o <key file>`)
  and open once with `Migration::Reseal`, as before. No backup is kept of a plaintext model.
- Back to 0.6: move each `<model>.json.x25519.bak` over `<model>.json` and remove the
  post-quantum line from the key. What was learned after the upgrade is lost.

## 0.6.0 (2026-12-02)

- Moved to ikigai-core 0.5.7.
- Direct training now refuses an addition or label change that would make the
  serialized model exceed 64 MiB. The model stays unchanged, and the new
  `Refusal::ModelTooLarge` variant reports the proposed size in bytes.
