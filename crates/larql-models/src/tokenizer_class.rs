//! What a declared `tokenizer_class` means for a prompt's start token.
//!
//! A checkpoint can declare *which* token is BOS without a prompt getting
//! one: that is the tokenizer class's decision, and `add_bos_token`
//! overrides it. The class travels with the tokenizer, not with the model
//! family — SmolLM2 is a Llama with GPT-2's tokenizer class — so it is
//! judged by its own name, not by the architecture registry.

/// Tokenizer classes that add no BOS of their own when `add_bos_token` is
/// undeclared, so a prompt is exactly what `tokenizer.json` encodes, its
/// post-processor included.
///
/// `GPT2Tokenizer` and `GPTNeoXTokenizer` default the flag to `False`;
/// `PreTrainedTokenizerFast` (`TokenizersBackend` since transformers 5) has
/// no such flag.
const CLASSES_ADDING_NO_BOS: [&str; 6] = [
    "GPT2Tokenizer",
    "GPT2TokenizerFast",
    "GPTNeoXTokenizer",
    "GPTNeoXTokenizerFast",
    "PreTrainedTokenizerFast",
    "TokenizersBackend",
];

/// Whether `class` is known to add no BOS by default. `false` is "no
/// judgment", not "adds one".
pub fn tokenizer_class_adds_no_bos(class: &str) -> bool {
    CLASSES_ADDING_NO_BOS.contains(&class)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_listed_classes_are_judged() {
        for class in CLASSES_ADDING_NO_BOS {
            assert!(tokenizer_class_adds_no_bos(class), "{class}");
        }
        for class in ["GemmaTokenizer", "LlamaTokenizer", "gpt2tokenizer", ""] {
            assert!(!tokenizer_class_adds_no_bos(class), "{class}");
        }
    }
}
