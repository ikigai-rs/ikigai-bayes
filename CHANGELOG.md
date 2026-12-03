# Changelog

## 0.7.0 (unreleased)

- **Post-quantum state at rest** (ledger #4714): moved to ikigai-encrypt 0.7.0. A sealed model
  is sealed to the post-quantum hybrid recipient `mlkem768x25519` (ML-KEM-768 and X25519). The
  current identity is the first post-quantum one in the key (`AGE-SECRET-KEY-PQ-1…`, from
  `age-keygen -pq`); X25519 identities after or before it still open what they sealed.
- A key that holds no post-quantum identity is refused, with the command that adds one
  (`age-keygen -pq >> <key file>`).
- A model read from an X25519 file is sealed post-quantum at its next write, or by
  `Migration::Reseal`; its X25519 file is kept first as `<model>.json.x25519.bak`, and one line
  on stderr says so.
- `Store::keep_backup` (provided, refusing by default) and `store::BACKUP_SUFFIX`;
  `MemoryStore`, `ResourceStore` and `DirStore` keep backups.
- Upgrade tests from every release tag (`tests/upgrade.rs`, fixtures under
  `tests/fixtures/upgrade/` made by `scripts/make-upgrade-fixtures.sh`), an interrupted
  migration, and a downgrade to 0.6.0 followed by a re-upgrade.

**Breaking (minor under 0.x):** what is persisted changes (models are sealed post-quantum,
which 0.6 cannot open), and an X25519-only key that 0.6 accepted is refused.

### Upgrade from older versions

- From 0.5 or 0.6 (X25519 state): `age-keygen -pq >> <key file>`, keeping the X25519 line,
  then open once with `Migration::Reseal` (or let each model reseal at its next write). Drop
  the X25519 line after every model is resealed.
- From 0.1 to 0.4 (plaintext state): create a post-quantum key (`age-keygen -pq -o <key file>`)
  and open once with `Migration::Reseal`, as before. No backup is kept of a plaintext model.
- Back to 0.6: move each `<model>.json.x25519.bak` over `<model>.json` and remove the
  post-quantum line from the key. What was learned after the upgrade is lost.

## 0.6.0 (unreleased)

- Moved to ikigai-core 0.5.7.
- Direct training now refuses an addition or label change that would make the
  serialized model exceed 64 MiB. The model stays unchanged, and the new
  `Refusal::ModelTooLarge` variant reports the proposed size in bytes.
