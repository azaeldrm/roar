use roar::{tech_words, tokens_in, HintsBuilder, HINT_BUDGET};
use serde::Deserialize;

#[derive(Deserialize)]
struct GoldenFile {
    #[serde(rename = "hintBudget")]
    hint_budget: usize,
    #[serde(rename = "buildHints")]
    build_hints: Vec<BuildHintsCase>,
    #[serde(rename = "tokensIn")]
    tokens_in: Vec<TokensInCase>,
    #[serde(rename = "techWords")]
    tech_words: Vec<TechWordsCase>,
}

#[derive(Deserialize)]
struct BuildHintsCase {
    input: BuildHintsInput,
    want: String,
}

#[derive(Deserialize, Default)]
struct BuildHintsInput {
    priority: Option<Vec<String>>,
    machines: Option<Vec<String>>,
    folder: Option<String>,
    names: Option<Vec<String>>,
    terms: Option<Vec<String>>,
    recent: Option<Vec<String>>,
    budget: Option<usize>,
}

#[derive(Deserialize)]
struct TokensInCase {
    input: String,
    want: usize,
}

#[derive(Deserialize)]
struct TechWordsCase {
    input: Vec<String>,
    want: Vec<String>,
}

fn load_golden() -> GoldenFile {
    let raw = include_str!("data/hints-golden.json");
    serde_json::from_str(raw).expect("parse hints-golden.json")
}

#[test]
fn golden_hint_budget_matches() {
    let golden = load_golden();
    assert_eq!(HINT_BUDGET, golden.hint_budget);
}

#[test]
fn golden_tokens_in_all_cases() {
    let golden = load_golden();
    assert!(!golden.tokens_in.is_empty());
    for (idx, case) in golden.tokens_in.iter().enumerate() {
        let got = tokens_in(&case.input);
        assert_eq!(
            got, case.want,
            "tokens_in mismatch at case {idx} for input {:?}",
            case.input
        );
    }
}

#[test]
fn golden_tech_words_all_cases() {
    let golden = load_golden();
    assert!(!golden.tech_words.is_empty());
    for (idx, case) in golden.tech_words.iter().enumerate() {
        let got = tech_words(&case.input);
        assert_eq!(
            got, case.want,
            "tech_words mismatch at case {idx} for input {:?}",
            case.input
        );
    }
}

#[test]
fn golden_build_hints_all_cases() {
    let golden = load_golden();
    assert!(!golden.build_hints.is_empty());
    for (idx, case) in golden.build_hints.iter().enumerate() {
        let mut b = HintsBuilder::new();
        if let Some(v) = &case.input.priority {
            b = b.priority(v.iter().cloned());
        }
        if let Some(v) = &case.input.machines {
            b = b.machines(v.iter().cloned());
        }
        if let Some(f) = &case.input.folder {
            b = b.folder(f.clone());
        }
        if let Some(v) = &case.input.names {
            b = b.names(v.iter().cloned());
        }
        if let Some(v) = &case.input.terms {
            b = b.terms(v.iter().cloned());
        }
        if let Some(v) = &case.input.recent {
            b = b.recent(v.iter().cloned());
        }
        if let Some(budget) = case.input.budget {
            b = b.budget(budget);
        }
        let got = b.build();
        assert_eq!(got, case.want, "build_hints mismatch at case {idx}");
    }
}
