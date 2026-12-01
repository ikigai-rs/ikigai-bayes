# Changelog

## 0.6.0 (unreleased)

- Moved to ikigai-core 0.5.7.
- Direct training now refuses an addition or label change that would make the
  serialized model exceed 64 MiB. The model stays unchanged, and the new
  `Refusal::ModelTooLarge` variant reports the proposed size in bytes.
