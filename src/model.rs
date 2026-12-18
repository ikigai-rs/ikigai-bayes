//! A model: the set of messages it was taught, and the token counts derived from them.
//!
//! The PERSISTED state is the trained messages, each as its content digest, its label and its
//! token set. The counts (per token, how many spam and ham messages hold it; how many messages of
//! each label) are an index DERIVED from that set, rebuilt when a model is read. So a count can
//! never drift from the messages it counts, and untraining a message leaves the model exactly as
//! if it had never been taught it, by construction: the counts are a sum over messages, and the
//! message is gone from the sum.
//!
//! That is also why the distinct-token bound REFUSES rather than prunes: pruning a rare token
//! would make the counts something other than that sum, and then neither exact untraining nor a
//! model rebuilt from its file would hold.
//!
//! ⚠ The state is as sensitive as a bag of words of every trained message: the token set is
//! kept per message so that untraining by digest alone stays exact. Keep the state directory as
//! private as the messages.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::OnceLock;
use std::{fmt, io};

use ikigai_core::ContentId;
use serde::{Deserialize, Serialize};

use crate::classify::{fisher, robinson_with_strength, Class, Settings};
use crate::tokenize::TOKENIZER_VERSION;

/// The most messages one model may hold. Past it, training a NEW message is refused (a move or
/// a repeat is not new).
pub const MAX_MESSAGES: usize = 50_000;

/// The most distinct tokens one model may hold. Past it, training a message that brings new
/// tokens is refused: untrain old messages or start another model. A refusal, not pruning, so
/// that the counts stay an exact sum over the trained messages (see the module documentation).
pub const MAX_DISTINCT_TOKENS: usize = 250_000;

/// The largest model file read or written, in bytes. A train whose model would serialize past it
/// is refused; a file past it is refused at open.
pub const MAX_MODEL_BYTES: usize = 64 * 1024 * 1024;

/// The longest token a model file may hold, in bytes. The tokenizer never produces one near it
/// (a word is at most [`MAX_WORD`](crate::tokenize::MAX_WORD) characters and a host at most 253
/// bytes); direct training and model loading both refuse longer tokens.
pub const MAX_TOKEN_BYTES: usize = 512;

/// The `format` a model file declares.
pub const FORMAT: &str = "ikigai-bayes/model";

/// The format version this crate reads and writes.
pub const FORMAT_VERSION: u32 = 1;

/// A training label.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Label {
    /// Unwanted.
    Spam,
    /// Wanted.
    Ham,
}

impl Label {
    /// `spam` or `ham`.
    pub fn as_str(self) -> &'static str {
        match self {
            Label::Spam => "spam",
            Label::Ham => "ham",
        }
    }

    /// The other label.
    pub fn other(self) -> Label {
        match self {
            Label::Spam => Label::Ham,
            Label::Ham => Label::Spam,
        }
    }

    /// Parse `spam` or `ham`.
    pub fn parse(s: &str) -> Option<Label> {
        match s {
            "spam" => Some(Label::Spam),
            "ham" => Some(Label::Ham),
            _ => None,
        }
    }
}

/// The names for the high-score and low-score sides, respectively.
/// Internal `Label::Spam`/`Label::Ham` remain stable storage slots.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "LabelNames")]
pub struct Labels {
    high: String,
    low: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct LabelNames {
    high: String,
    low: String,
}

impl TryFrom<LabelNames> for Labels {
    type Error = String;

    fn try_from(names: LabelNames) -> Result<Self, Self::Error> {
        Self::new(names.high, names.low)
    }
}

impl Default for Labels {
    fn default() -> Self {
        Self {
            high: "spam".into(),
            low: "ham".into(),
        }
    }
}

impl Labels {
    /// Two distinct names, using lowercase letters, digits and single hyphens.
    /// `unsure` is reserved for the band between the cutoffs.
    pub fn new(high: impl Into<String>, low: impl Into<String>) -> Result<Self, String> {
        let labels = Self {
            high: high.into(),
            low: low.into(),
        };
        if [&labels.high, &labels.low]
            .iter()
            .any(|s| !crate::is_model_name(s) || s.as_str() == "unsure")
            || labels.high == labels.low
        {
            return Err("labels must be distinct lowercase names (1 to 40 characters); `unsure` and `models` are reserved".into());
        }
        Ok(labels)
    }

    /// The public name for an internal training slot.
    pub fn name(&self, label: Label) -> &str {
        match label {
            Label::Spam => &self.high,
            Label::Ham => &self.low,
        }
    }

    /// Parse one of this model's two names.
    pub fn parse(&self, text: &str) -> Option<Label> {
        if text == self.high {
            Some(Label::Spam)
        } else if text == self.low {
            Some(Label::Ham)
        } else {
            None
        }
    }

    /// The public class name, including the reserved `unsure` class.
    pub fn class(&self, class: Class) -> &str {
        match class {
            Class::Spam => &self.high,
            Class::Ham => &self.low,
            Class::Unsure => "unsure",
        }
    }

    fn is_default(&self) -> bool {
        self == &Self::default()
    }
}

/// What a train did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Change {
    /// The message was new to the model.
    Added,
    /// The message was trained with the other label and now has this one.
    Moved {
        /// The label it had.
        from: Label,
    },
    /// The message was already trained with this label: nothing changed.
    Unchanged,
}

/// Why a train was refused.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Refusal {
    /// The model holds [`MAX_MESSAGES`] messages.
    TooManyMessages,
    /// A new message has more than [`MAX_TOKENS`](crate::tokenize::MAX_TOKENS) tokens.
    TooManyMessageTokens {
        /// Number of tokens supplied.
        count: usize,
    },
    /// A new message has a token longer than [`MAX_TOKEN_BYTES`] bytes.
    TokenTooLong {
        /// Size of the token in bytes.
        bytes: usize,
    },
    /// The change would take the serialized model past [`MAX_MODEL_BYTES`].
    ModelTooLarge {
        /// Size the model would have in bytes.
        bytes: usize,
    },
    /// The message would take the model past [`MAX_DISTINCT_TOKENS`].
    TooManyTokens {
        /// Distinct tokens the model holds now.
        held: usize,
        /// Tokens the message would add.
        new: usize,
    },
}

impl fmt::Display for Refusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Refusal::TooManyMessages => write!(
                f,
                "the model holds {MAX_MESSAGES} messages, its bound: untrain old messages or \
                 start another model"
            ),
            Refusal::TooManyMessageTokens { count } => write!(
                f,
                "the message has {count} tokens, past the bound of {} (refused, not truncated)",
                crate::tokenize::MAX_TOKENS
            ),
            Refusal::TokenTooLong { bytes } => write!(
                f,
                "the message has a token of {bytes} bytes, past the bound of {MAX_TOKEN_BYTES} \
                 (refused, not truncated)"
            ),
            Refusal::ModelTooLarge { bytes } => write!(
                f,
                "the model would be {bytes} bytes, past the bound of {MAX_MODEL_BYTES} bytes. \
                 Untrain old messages or start another model."
            ),
            Refusal::TooManyTokens { held, new } => write!(
                f,
                "the model holds {held} distinct tokens and this message adds {new}, past the \
                 bound of {MAX_DISTINCT_TOKENS}: untrain old messages or start another model \
                 (refused, not pruned, so the counts stay exact)"
            ),
        }
    }
}

/// One trained message.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Trained {
    label: Label,
    tokens: Vec<String>,
    encoded_len: usize,
}

/// A model's counts for one token: spam messages, ham messages.
type Counts = (u64, u64);

/// A model.
#[derive(Debug, Clone)]
pub struct Model {
    name: String,
    labels: Labels,
    messages: BTreeMap<ContentId, Trained>,
    counts: HashMap<String, Counts>,
    nspam: u64,
    nham: u64,
    digest: OnceLock<ContentId>,
    // Size of the compact JSON with the real model name, not the digest encoding.
    encoded_len: usize,
    migration: Option<MigrationCounts>,
}

/// Token occurrences changed while upgrading a version 1 model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct MigrationCounts {
    /// Old token occurrences renamed, per message.
    pub renamed: usize,
    /// Old token occurrences discarded, per message.
    pub dropped: usize,
}

impl PartialEq for Model {
    fn eq(&self, other: &Self) -> bool {
        self.name == other.name
            && self.labels == other.labels
            && self.messages == other.messages
            && self.counts == other.counts
            && self.nspam == other.nspam
            && self.nham == other.nham
            && self.migration == other.migration
    }
}
impl Eq for Model {}

/// One clue of a score: a token and its probability.
#[derive(Debug, Clone, PartialEq)]
pub struct Clue {
    /// The token.
    pub token: String,
    /// Robinson's f(w) for it.
    pub probability: f64,
}

/// A score.
#[derive(Debug, Clone, PartialEq)]
pub struct Score {
    /// Fisher's combined score, in `[0, 1]`.
    pub score: f64,
    /// Digest of the trained state used for this score.
    pub model_digest: ContentId,
    /// The class under the model's cutoffs.
    pub class: Class,
    /// Every clue combined, strongest first (furthest from 0.5; ties by token).
    pub clues: Vec<Clue>,
}

/// The persisted shape.
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct File<S, M> {
    format: S,
    version: u32,
    model: S,
    tokenizer: S,
    #[serde(default, skip_serializing_if = "Labels::is_default")]
    labels: Labels,
    messages: M,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    migration: Option<MigrationCounts>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct FileMessage<T> {
    digest: String,
    label: Label,
    tokens: T,
}

fn serialized_len(value: &impl Serialize) -> usize {
    #[derive(Default)]
    struct CountBytes(usize);

    impl io::Write for CountBytes {
        fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
            self.0 += bytes.len();
            Ok(bytes.len())
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    let mut count = CountBytes::default();
    serde_json::to_writer(&mut count, value).expect("a model always serializes");
    count.0
}

impl Model {
    /// An empty model.
    pub fn new(name: impl Into<String>) -> Self {
        Self::with_labels(name, Labels::default())
    }

    /// An empty model with declared high-score and low-score labels.
    pub fn with_labels(name: impl Into<String>, labels: Labels) -> Self {
        let name = name.into();
        let encoded_len = serialized_len(&Self::file(&name, &labels, [(); 0]));
        Self {
            name,
            labels,
            messages: BTreeMap::new(),
            counts: HashMap::new(),
            nspam: 0,
            nham: 0,
            digest: OnceLock::new(),
            encoded_len,
            migration: None,
        }
    }

    fn file<'a, M>(name: &'a str, labels: &Labels, messages: M) -> File<&'a str, M> {
        File {
            format: FORMAT,
            version: FORMAT_VERSION,
            model: name,
            tokenizer: TOKENIZER_VERSION,
            labels: labels.clone(),
            messages,
            migration: None,
        }
    }

    /// Counts from the tokenizer migration, if this model was migrated.
    pub fn migration_counts(&self) -> Option<MigrationCounts> {
        self.migration
    }

    /// The model's declared labels.
    pub fn labels(&self) -> &Labels {
        &self.labels
    }

    /// A deterministic BLAKE3 digest of the trained state, excluding the model name.
    /// No-op training and reads leave it unchanged; exact untraining restores prior digests.
    /// The encoding is the model file with an empty model name, including tokenizer and labels.
    pub fn digest(&self) -> ContentId {
        *self
            .digest
            .get_or_init(|| ContentId::of(&self.file_bytes("")))
    }

    /// The model's name.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Spam messages trained.
    pub fn nspam(&self) -> u64 {
        self.nspam
    }

    /// Ham messages trained.
    pub fn nham(&self) -> u64 {
        self.nham
    }

    /// Distinct tokens held.
    pub fn distinct_tokens(&self) -> usize {
        self.counts.len()
    }

    /// The label a message was trained with, if it was.
    pub fn label_of(&self, digest: &ContentId) -> Option<Label> {
        self.messages.get(digest).map(|t| t.label)
    }

    /// A token's counts: (spam messages holding it, ham messages holding it).
    pub fn counts(&self, token: &str) -> (u64, u64) {
        self.counts.get(token).copied().unwrap_or((0, 0))
    }

    /// Teach the model a message. Idempotent per digest: the same message with the same label is
    /// [`Change::Unchanged`]; with the other label it MOVES ([`Change::Moved`]), which is how a
    /// correction works. Tokens supplied for an existing digest are ignored; a new message is
    /// refused if its token count or any token size exceeds the loader's bounds. An addition
    /// or move that would make the serialized model too large is refused before any change.
    pub fn train(
        &mut self,
        digest: ContentId,
        label: Label,
        tokens: &BTreeSet<String>,
    ) -> Result<Change, Refusal> {
        if let Some(previous) = self.messages.get(&digest).map(|t| t.label) {
            if previous == label {
                return Ok(Change::Unchanged);
            }
            // The stored tokens stay the same, but the JSON labels have different lengths.
            let old_label_bytes = serialized_len(&previous);
            let new_label_bytes = serialized_len(&label);
            let bytes = self.encoded_len - old_label_bytes + new_label_bytes;
            Self::check_file_size(bytes)?;
            self.digest.take();
            let mut trained = self.messages.remove(&digest).expect("present");
            self.add_counts(&trained.tokens, previous, -1);
            self.add_counts(&trained.tokens, label, 1);
            trained.label = label;
            trained.encoded_len = trained.encoded_len - old_label_bytes + new_label_bytes;
            self.messages.insert(digest, trained);
            self.encoded_len = bytes;
            return Ok(Change::Moved { from: previous });
        }
        if tokens.len() > crate::tokenize::MAX_TOKENS {
            return Err(Refusal::TooManyMessageTokens {
                count: tokens.len(),
            });
        }
        if let Some(token) = tokens.iter().find(|token| token.len() > MAX_TOKEN_BYTES) {
            return Err(Refusal::TokenTooLong { bytes: token.len() });
        }
        if self.messages.len() >= MAX_MESSAGES {
            return Err(Refusal::TooManyMessages);
        }
        let new = tokens
            .iter()
            .filter(|t| !self.counts.contains_key(*t))
            .count();
        if self.counts.len() + new > MAX_DISTINCT_TOKENS {
            return Err(Refusal::TooManyTokens {
                held: self.counts.len(),
                new,
            });
        }
        let encoded_len = serialized_len(&FileMessage {
            digest: digest.to_string(),
            label,
            tokens,
        });
        Self::check_file_size(self.size_with_added_message(encoded_len))?;
        self.insert(digest, label, tokens.iter().cloned().collect(), encoded_len);
        Ok(Change::Added)
    }

    /// Remove a trained message, leaving the model exactly as if it had never been taught it.
    /// The label it had, or `None` when it was not trained.
    pub fn untrain(&mut self, digest: &ContentId) -> Option<Label> {
        let trained = self.messages.remove(digest)?;
        self.encoded_len -= trained.encoded_len + usize::from(!self.messages.is_empty());
        self.digest.take();
        self.add_counts(&trained.tokens, trained.label, -1);
        Some(trained.label)
    }

    /// Undo a [`train`](Self::train) that returned `change` (used when persisting it failed).
    pub(crate) fn revert(&mut self, digest: ContentId, change: Change) {
        match change {
            Change::Added => {
                self.untrain(&digest);
            }
            Change::Moved { from } => {
                // A move back: the message is present under the other label, so its stored
                // tokens are used and the empty set passed here is never read.
                let moved = self.train(digest, from, &BTreeSet::new());
                debug_assert_eq!(moved, Ok(Change::Moved { from: from.other() }));
            }
            Change::Unchanged => {}
        }
    }

    /// Re-teach a message removed by [`untrain`](Self::untrain) (used when persisting it failed).
    pub(crate) fn restore(&mut self, digest: ContentId, label: Label, tokens: Vec<String>) {
        let encoded_len = serialized_len(&FileMessage {
            digest: digest.to_string(),
            label,
            tokens: &tokens,
        });
        self.insert(digest, label, tokens, encoded_len);
    }

    fn check_file_size(bytes: usize) -> Result<(), Refusal> {
        if bytes > MAX_MODEL_BYTES {
            return Err(Refusal::ModelTooLarge { bytes });
        }
        Ok(())
    }

    fn size_with_added_message(&self, message_bytes: usize) -> usize {
        // The empty file already counts both array brackets. Each later entry adds a comma.
        self.encoded_len + message_bytes + usize::from(!self.messages.is_empty())
    }

    fn insert(&mut self, digest: ContentId, label: Label, tokens: Vec<String>, encoded_len: usize) {
        self.encoded_len = self.size_with_added_message(encoded_len);
        self.digest.take();
        self.add_counts(&tokens, label, 1);
        self.messages.insert(
            digest,
            Trained {
                label,
                tokens,
                encoded_len,
            },
        );
    }

    /// The token set a trained message was taught with.
    pub(crate) fn tokens_of(&self, digest: &ContentId) -> Option<&[String]> {
        self.messages.get(digest).map(|t| t.tokens.as_slice())
    }

    fn add_counts(&mut self, tokens: &[String], label: Label, delta: i64) {
        let bump = |n: &mut u64| {
            *n = if delta > 0 {
                *n + 1
            } else {
                n.checked_sub(1).expect("a count never goes below zero")
            }
        };
        match label {
            Label::Spam => bump(&mut self.nspam),
            Label::Ham => bump(&mut self.nham),
        }
        for token in tokens {
            let entry = self.counts.entry(token.clone()).or_insert((0, 0));
            match label {
                Label::Spam => bump(&mut entry.0),
                Label::Ham => bump(&mut entry.1),
            }
            if *entry == (0, 0) {
                self.counts.remove(token);
            }
        }
    }

    /// Score a message's token set.
    pub fn score(&self, tokens: &BTreeSet<String>, settings: &Settings) -> Score {
        let mut ranked: Vec<(f64, Clue)> = tokens
            .iter()
            .filter_map(|token| {
                let (s, h) = self.counts(token);
                let (probability, strength) =
                    robinson_with_strength(s, h, self.nspam, self.nham, settings);
                (strength >= settings.minimum_prob_strength).then(|| {
                    (
                        strength,
                        Clue {
                            token: token.clone(),
                            probability,
                        },
                    )
                })
            })
            .collect();
        ranked.sort_by(|(a_strength, a), (b_strength, b)| {
            b_strength
                .total_cmp(a_strength)
                .then_with(|| a.token.cmp(&b.token))
        });
        ranked.truncate(settings.max_discriminators);
        let clues: Vec<Clue> = ranked.into_iter().map(|(_, clue)| clue).collect();
        let probabilities: Vec<f64> = clues.iter().map(|c| c.probability).collect();
        let score = fisher(&probabilities);
        Score {
            score,
            model_digest: self.digest(),
            class: settings.class_of(score),
            clues,
        }
    }

    /// The model file's bytes: deterministic (messages sorted by digest, tokens sorted).
    pub fn to_bytes(&self) -> Vec<u8> {
        let bytes = self.file_bytes(&self.name);
        debug_assert_eq!(bytes.len(), self.encoded_len);
        bytes
    }

    fn file_bytes(&self, name: &str) -> Vec<u8> {
        let messages: Vec<_> = self
            .messages
            .iter()
            .map(|(digest, t)| FileMessage {
                digest: digest.to_string(),
                label: t.label,
                tokens: t.tokens.as_slice(),
            })
            .collect();
        let mut file = Self::file(name, &self.labels, messages);
        file.migration = self.migration;
        serde_json::to_vec(&file).expect("a model always serializes")
    }

    /// Convert a version 1 file, after validating it, without touching its store.
    pub(crate) fn migrate_v1(
        name: &str,
        bytes: &[u8],
    ) -> Result<Option<(Vec<u8>, MigrationCounts)>, String> {
        if bytes.len() > MAX_MODEL_BYTES {
            return Err(format!(
                "{} bytes, past the bound of {MAX_MODEL_BYTES}",
                bytes.len()
            ));
        }
        let mut file: File<String, Vec<FileMessage<Vec<String>>>> =
            serde_json::from_slice(bytes).map_err(|e| format!("not a model: {e}"))?;
        if file.tokenizer != "1" {
            return Ok(None);
        }
        if file.migration.is_some() {
            return Err(
                "version 1 file unexpectedly holds migration counts; restore a compatible backup"
                    .into(),
            );
        }
        file.tokenizer = TOKENIZER_VERSION.to_string();
        // Validate all original tokens and bounds before the conversion can discard anything.
        let original = serde_json::to_vec(&file).map_err(|e| e.to_string())?;
        Self::from_bytes(name, &original)?;
        let mut counts = MigrationCounts {
            renamed: 0,
            dropped: 0,
        };
        for message in &mut file.messages {
            let mut affected = BTreeSet::new();
            let mut additions = BTreeSet::new();
            for token in &message.tokens {
                if let Some((prefix, scheme)) = token.split_once("url-scheme:") {
                    if scheme.starts_with("www.") {
                        affected.insert(prefix.to_string());
                        for new in crate::tokenize::url_tokens(scheme) {
                            additions.insert(format!("{prefix}{new}"));
                        }
                    }
                }
            }
            let mut tokens = BTreeSet::new();
            for token in &message.tokens {
                let wrong_scheme = token
                    .split_once("url-scheme:")
                    .is_some_and(|(_, scheme)| scheme.starts_with("www."));
                let ambiguous_host = affected.iter().any(|prefix| {
                    token.starts_with(&format!("{prefix}url-host:"))
                        || token.starts_with(&format!("{prefix}url-domain:"))
                });
                if wrong_scheme {
                    counts.renamed += 1;
                } else if ambiguous_host {
                    counts.dropped += 1;
                } else {
                    tokens.insert(token.clone());
                }
            }
            tokens.extend(additions);
            message.tokens = tokens.into_iter().collect();
        }
        file.migration = Some(counts);
        let migrated = serde_json::to_vec(&file).map_err(|e| e.to_string())?;
        Self::from_bytes(name, &migrated)?;
        Ok(Some((migrated, counts)))
    }

    /// Read a model file, refusing anything this crate would not have written: another format or
    /// version, another model's name, another tokenizer version, a malformed or repeated digest,
    /// an unsorted or oversized token set, or a file past any bound.
    pub fn from_bytes(name: &str, bytes: &[u8]) -> Result<Model, String> {
        if bytes.len() > MAX_MODEL_BYTES {
            return Err(format!(
                "{} bytes, past the bound of {MAX_MODEL_BYTES}",
                bytes.len()
            ));
        }
        let file: File<String, Vec<FileMessage<Vec<String>>>> =
            serde_json::from_slice(bytes).map_err(|e| format!("not a model: {e}"))?;
        if file.format != FORMAT || file.version != FORMAT_VERSION {
            return Err(format!(
                "format `{}` version {}, not `{FORMAT}` version {FORMAT_VERSION}",
                file.format, file.version
            ));
        }
        if file.model != name {
            return Err(format!(
                "it is model `{}`'s file, not `{name}`'s",
                file.model
            ));
        }
        if file.tokenizer != TOKENIZER_VERSION {
            return Err(format!(
                "trained with tokenizer version {}, and this build tokenizes with version \
                 {TOKENIZER_VERSION}: the same text would count under different tokens; \
                 restore a compatible backup or use a build that understands this tokenizer version",
                file.tokenizer
            ));
        }
        if file.messages.len() > MAX_MESSAGES {
            return Err(format!(
                "{} messages, past the bound of {MAX_MESSAGES}",
                file.messages.len()
            ));
        }
        let mut model = Model::with_labels(name, file.labels);
        model.migration = file.migration;
        if model.migration.is_some() {
            model.encoded_len = serialized_len(&{
                let mut empty = Self::file(name, &model.labels, [(); 0]);
                empty.migration = model.migration;
                empty
            });
        }
        for m in file.messages {
            let digest = ContentId::parse(&m.digest)
                .map_err(|e| format!("message digest `{}`: {e}", m.digest))?;
            if model.messages.contains_key(&digest) {
                return Err(format!("message {digest} appears twice"));
            }
            if m.tokens.len() > crate::tokenize::MAX_TOKENS {
                return Err(format!("message {digest} holds {} tokens", m.tokens.len()));
            }
            if m.tokens.windows(2).any(|w| w[0] >= w[1]) {
                return Err(format!(
                    "message {digest}'s tokens are not sorted and distinct"
                ));
            }
            if let Some(t) = m.tokens.iter().find(|t| t.len() > MAX_TOKEN_BYTES) {
                return Err(format!(
                    "message {digest} holds a token of {} bytes",
                    t.len()
                ));
            }
            model.restore(digest, m.label, m.tokens);
        }
        if model.counts.len() > MAX_DISTINCT_TOKENS {
            return Err(format!(
                "{} distinct tokens, past the bound of {MAX_DISTINCT_TOKENS}",
                model.counts.len()
            ));
        }
        Ok(model)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tokenize::tokenize;

    fn d(s: &str) -> ContentId {
        ContentId::of(s.as_bytes())
    }

    fn t(s: &str) -> BTreeSet<String> {
        tokenize(s, &[]).unwrap()
    }

    #[test]
    fn tokenizer_migration_merges_and_discards_ambiguous_url_tokens() {
        let mut model = Model::new("m");
        let old = [
            "url-scheme:www.example.com/path",
            "url-scheme:none",
            "url-host:redirect.invalid",
            "url-domain:redirect.invalid",
            "url-host:other.example",
            "url-domain:other.example",
            "links:2",
        ]
        .into_iter()
        .map(str::to_string)
        .collect();
        model.train(d("one"), Label::Spam, &old).unwrap();
        let mut file: serde_json::Value = serde_json::from_slice(&model.to_bytes()).unwrap();
        file["tokenizer"] = "1".into();
        let (bytes, counts) = Model::migrate_v1("m", &serde_json::to_vec(&file).unwrap())
            .unwrap()
            .unwrap();
        assert_eq!(
            counts,
            MigrationCounts {
                renamed: 1,
                dropped: 4
            }
        );
        let converted = Model::from_bytes("m", &bytes).unwrap();
        assert_eq!(converted.counts("url-scheme:none"), (1, 0));
        assert_eq!(converted.counts("url-host:www.example.com"), (1, 0));
        assert_eq!(converted.counts("url-domain:example.com"), (1, 0));
        assert_eq!(converted.counts("url-host:redirect.invalid"), (0, 0));
        assert_eq!(converted.migration_counts(), Some(counts));
        assert!(Model::migrate_v1("m", &bytes).unwrap().is_none());
    }

    #[test]
    fn unknown_tokenizer_version_remains_refused() {
        let mut file: serde_json::Value =
            serde_json::from_slice(&Model::new("m").to_bytes()).unwrap();
        file["tokenizer"] = "3".into();
        let bytes = serde_json::to_vec(&file).unwrap();
        assert!(Model::migrate_v1("m", &bytes).unwrap().is_none());
        let error = Model::from_bytes("m", &bytes).unwrap_err();
        assert!(
            error.contains("version 3") && error.contains("restore a compatible backup"),
            "{error}"
        );
    }

    #[test]
    fn training_twice_counts_once() {
        let mut m = Model::new("m");
        assert_eq!(
            m.train(d("a"), Label::Spam, &t("cheap pills")),
            Ok(Change::Added)
        );
        let once = m.clone();
        assert_eq!(
            m.train(d("a"), Label::Spam, &t("cheap pills")),
            Ok(Change::Unchanged)
        );
        assert_eq!(m, once);
        assert_eq!(m.nspam(), 1);
        assert_eq!(m.counts("cheap"), (1, 0));
    }

    #[test]
    fn training_with_the_other_label_moves() {
        let mut m = Model::new("m");
        m.train(d("a"), Label::Spam, &t("cheap pills")).unwrap();
        assert_eq!(
            m.train(d("a"), Label::Ham, &t("cheap pills")),
            Ok(Change::Moved { from: Label::Spam })
        );
        assert_eq!((m.nspam(), m.nham()), (0, 1));
        assert_eq!(m.counts("cheap"), (0, 1));
        // Equal to a model only ever taught it as ham.
        let mut only_ham = Model::new("m");
        only_ham
            .train(d("a"), Label::Ham, &t("cheap pills"))
            .unwrap();
        assert_eq!(m, only_ham);
    }

    #[test]
    fn untraining_restores_the_exact_prior_state() {
        let mut m = Model::new("m");
        m.train(d("x"), Label::Ham, &t("meeting on tuesday"))
            .unwrap();
        m.train(d("y"), Label::Spam, &t("cheap pills tuesday"))
            .unwrap();
        let before = m.clone();
        let bytes = m.to_bytes();
        m.train(d("z"), Label::Spam, &t("cheap watches now"))
            .unwrap();
        assert_ne!(m, before);
        assert_eq!(m.untrain(&d("z")), Some(Label::Spam));
        assert_eq!(m, before);
        assert_eq!(m.to_bytes(), bytes, "byte-identical, not just equal counts");
        assert_eq!(m.untrain(&d("z")), None);
    }

    #[test]
    fn a_count_that_reaches_zero_is_gone() {
        let mut m = Model::new("m");
        m.train(d("x"), Label::Spam, &t("unique words here"))
            .unwrap();
        m.untrain(&d("x"));
        assert_eq!(m.distinct_tokens(), 0);
        assert_eq!(m, Model::new("m"));
    }

    #[test]
    fn the_file_round_trips_and_rebuilds_the_counts() {
        let mut m = Model::new("contact");
        m.train(d("x"), Label::Ham, &t("meeting on tuesday"))
            .unwrap();
        m.train(d("y"), Label::Spam, &t("cheap pills")).unwrap();
        let back = Model::from_bytes("contact", &m.to_bytes()).unwrap();
        assert_eq!(back, m);
    }

    #[test]
    fn a_file_this_crate_did_not_write_is_refused() {
        let mut m = Model::new("contact");
        m.train(d("x"), Label::Ham, &t("meeting on tuesday"))
            .unwrap();
        let good = String::from_utf8(m.to_bytes()).unwrap();
        let refused = |bytes: &str| Model::from_bytes("contact", bytes.as_bytes()).unwrap_err();
        assert!(refused("{").contains("not a model"));
        assert!(Model::from_bytes("other", good.as_bytes())
            .unwrap_err()
            .contains("model `contact`'s file"));
        assert!(
            refused(&good.replace("\"tokenizer\":\"2\"", "\"tokenizer\":\"1\""))
                .contains("restore a compatible backup")
        );
        assert!(refused(&good.replace("\"version\":1", "\"version\":2")).contains("format"));
        assert!(refused(&good.replace("\"digest\":\"b3:", "\"digest\":\"md5:")).contains("digest"));
        assert!(
            refused(&good.replace("\"messages\"", "\"extra\":1,\"messages\""))
                .contains("not a model")
        );
    }

    #[test]
    fn unsorted_tokens_are_refused() {
        let file = format!(
            r#"{{"format":"{FORMAT}","version":1,"model":"m","tokenizer":"2","messages":[{{"digest":"{}","label":"spam","tokens":["b","a"]}}]}}"#,
            d("x")
        );
        assert!(Model::from_bytes("m", file.as_bytes())
            .unwrap_err()
            .contains("not sorted"));
    }

    #[test]
    fn a_repeated_digest_is_refused() {
        let msg = format!(r#"{{"digest":"{}","label":"spam","tokens":["a"]}}"#, d("x"));
        let file = format!(
            r#"{{"format":"{FORMAT}","version":1,"model":"m","tokenizer":"2","messages":[{msg},{msg}]}}"#
        );
        assert!(Model::from_bytes("m", file.as_bytes())
            .unwrap_err()
            .contains("twice"));
    }

    #[test]
    fn an_untrained_model_scores_every_message_unsure() {
        let m = Model::new("m");
        let s = m.score(&t("anything at all"), &Settings::default());
        assert_eq!(s.score, 0.5);
        assert_eq!(s.class, Class::Unsure);
        assert!(s.clues.is_empty());
    }

    #[test]
    fn clues_are_strongest_first_and_bounded() {
        let mut m = Model::new("m");
        m.train(d("s1"), Label::Spam, &t("cheap pills cheap"))
            .unwrap();
        m.train(d("s2"), Label::Spam, &t("cheap watches")).unwrap();
        m.train(d("h1"), Label::Ham, &t("meeting watches")).unwrap();
        let settings = Settings::default();
        let s = m.score(&t("cheap watches meeting unknownword"), &settings);
        let tokens: Vec<&str> = s.clues.iter().map(|c| c.token.as_str()).collect();
        // `cheap`: 2 of 2 spam, 0 of 1 ham, so f = 2.225/2.45 ≈ 0.908 (0.408 from 0.5).
        // `meeting`: 0 of 2 spam, 1 of 1 ham, so f = 0.225/1.45 ≈ 0.155 (0.345 from 0.5).
        // `watches`: 1 of 2 spam, 1 of 1 ham, p = 1/3, f ≈ 0.364 (0.136 from 0.5).
        // The coarse tokens are in every message, so their ratios match and f = 0.5: no clue.
        assert_eq!(tokens[0], "cheap", "{tokens:?}");
        for w in s.clues.windows(2) {
            assert!((w[0].probability - 0.5).abs() >= (w[1].probability - 0.5).abs());
        }
        assert!(!tokens.contains(&"unknownword"));
        let one = Settings {
            max_discriminators: 1,
            ..settings
        };
        assert_eq!(m.score(&t("cheap watches meeting"), &one).clues.len(), 1);
    }

    #[test]
    fn the_message_bound_refuses_new_messages_only() {
        let mut m = Model::new("m");
        let tokens = BTreeSet::new();
        for i in 0..MAX_MESSAGES {
            m.train(d(&i.to_string()), Label::Ham, &tokens).unwrap();
        }
        assert_eq!(
            m.train(d("new"), Label::Spam, &t("hello")),
            Err(Refusal::TooManyMessages)
        );
        // A message already trained may still move.
        assert_eq!(
            m.train(d("0"), Label::Spam, &BTreeSet::new()),
            Ok(Change::Moved { from: Label::Ham })
        );
    }

    #[test]
    fn the_token_bound_refuses_rather_than_prunes() {
        let mut m = Model::new("m");
        for i in 0..MAX_DISTINCT_TOKENS - 1 {
            m.counts.insert(format!("tok{i}"), (1, 0));
        }
        let before = m.clone();
        // Two new tokens (plus coarse ones): past the bound by at least one.
        let err = m
            .train(d("x"), Label::Spam, &t("brandnew another"))
            .unwrap_err();
        assert!(matches!(err, Refusal::TooManyTokens { .. }), "{err:?}");
        assert!(err.to_string().contains("refused, not pruned"));
        assert_eq!(m, before, "a refused train changes nothing");
    }

    #[test]
    fn equally_strong_opposing_clues_tie_by_token_at_the_limit() {
        let mut m = Model::new("m");
        m.train(d("spam"), Label::Spam, &t("zebra")).unwrap();
        m.train(d("ham"), Label::Ham, &t("apple")).unwrap();
        let settings = Settings {
            max_discriminators: 1,
            ..Settings::default()
        };
        let score = m.score(&t("apple zebra"), &settings);
        assert_eq!(score.clues[0].token, "apple");
        assert_eq!(score.class, Class::Ham);
    }
}
