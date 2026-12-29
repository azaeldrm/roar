// Token-level Aho-Corasick phrase boosting for greedy decoders.
// 1:1 port of core/engine/phrase_boost.{h,cpp} and Cohere's build_phrase_boost helper.

use std::collections::VecDeque;

use crate::text::Tokenizer;

pub const K_START: usize = 0;

#[derive(Clone, Copy)]
struct Edge {
    token: i32,
    target: usize,
    delta: f32,
}

#[derive(Default)]
struct Node {
    children: Vec<(i32, usize)>, // sorted by token
    fail: usize,
    earned: f32,
    locked: f32,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RawAcNode {
    pub fail: u32,
    pub child_off: u32,
    pub child_len: u32,
    pub earned: f32,
    pub locked: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RawAcEdge {
    pub token: i32,
    pub target: u32,
}

#[derive(Default)]
pub struct PhraseBoost {
    nodes: Vec<Node>,
    edges: Vec<Vec<Edge>>, // resolved transitions per state, sorted by token
    score: f32,
}

impl PhraseBoost {
    pub const K_START: usize = K_START;

    pub fn new() -> Self {
        Self::default()
    }

    pub fn is_empty(&self) -> bool {
        self.nodes.len() <= 1
    }

    fn find_child(&self, state: usize, token: i32) -> Option<usize> {
        let c = &self.nodes[state].children;
        c.binary_search_by_key(&token, |&(t, _)| t)
            .ok()
            .map(|idx| c[idx].1)
    }

    /// Replaces the terms. Empty ones are ignored. `score` is in logits (natural log).
    pub fn build(&mut self, terms: &[Vec<i32>], score: f32) {
        self.nodes.clear();
        self.nodes.push(Node::default());
        self.edges.clear();
        self.score = score;

        let mut terminal = vec![false];

        for term in terms {
            if term.is_empty() {
                continue;
            }
            let mut s = K_START;
            for &token in term {
                let nxt = if let Some(existing) = self.find_child(s, token) {
                    existing
                } else {
                    let id = self.nodes.len();
                    let prev = self.nodes[s].earned;
                    let earned = prev + if s == K_START { 0.0 } else { score };
                    self.nodes.push(Node {
                        earned,
                        ..Node::default()
                    });
                    terminal.push(false);
                    let pos = self.nodes[s]
                        .children
                        .binary_search_by_key(&token, |&(t, _)| t)
                        .unwrap_or_else(|i| i);
                    self.nodes[s].children.insert(pos, (token, id));
                    id
                };
                s = nxt;
            }
            terminal[s] = true;
        }

        // Compute failure links and locked bonuses in breadth-first order.
        let mut q = VecDeque::new();
        let root_children: Vec<usize> = self.nodes[K_START].children.iter().map(|&(_, c)| c).collect();
        for child in root_children {
            let cn = &mut self.nodes[child];
            cn.fail = K_START;
            cn.locked = if terminal[child] { cn.earned } else { 0.0 };
            q.push_back(child);
        }

        while let Some(u) = q.pop_front() {
            let u_fail = self.nodes[u].fail;
            let u_locked = self.nodes[u].locked;
            let n_children = self.nodes[u].children.len();
            for i in 0..n_children {
                let (token, v) = self.nodes[u].children[i];
                let mut f = u_fail;
                while f != K_START && self.find_child(f, token).is_none() {
                    f = self.nodes[f].fail;
                }
                let tgt = self.find_child(f, token);
                let vn = &mut self.nodes[v];
                vn.fail = match tgt {
                    Some(t) if t != v => t,
                    _ => K_START,
                };
                vn.locked = if terminal[v] { vn.earned } else { u_locked };
                q.push_back(v);
            }
        }

        // Resolve outgoing transitions through the failure chain once per state.
        let n_nodes = self.nodes.len();
        let mut edges = Vec::with_capacity(n_nodes);
        for s in 0..n_nodes {
            let from_earned = self.nodes[s].earned;
            let from_locked = self.nodes[s].locked;
            let mut out: Vec<Edge> = Vec::new();
            let mut f = s;
            loop {
                let extends = f == s;
                for &(token, target) in &self.nodes[f].children {
                    match out.binary_search_by_key(&token, |e| e.token) {
                        Ok(_) => continue,
                        Err(at) => {
                            let delta = self.nodes[target].earned - from_earned
                                + if extends { 0.0 } else { from_locked };
                            out.insert(
                                at,
                                Edge {
                                    token,
                                    target,
                                    delta,
                                },
                            );
                        }
                    }
                }
                if f == K_START {
                    break;
                }
                f = self.nodes[f].fail;
            }
            edges.push(out);
        }
        self.edges = edges;
    }

    pub fn next(&self, state: usize, token: i32) -> usize {
        let Some(out) = self.edges.get(state) else {
            return K_START;
        };
        match out.binary_search_by_key(&token, |e| e.token) {
            Ok(idx) => out[idx].target,
            Err(_) => K_START,
        }
    }

    /// Adjusts `logits` for `state`; `protected_token` (or `< 0`) is never changed.
    /// Does nothing when empty.
    pub fn apply(&self, state: usize, logits: &mut [f32], protected_token: i32) {
        if self.is_empty() || logits.is_empty() || state >= self.nodes.len() {
            return;
        }
        let protected = usize::try_from(protected_token).ok();
        let from = &self.nodes[state];
        let base = from.locked - from.earned;
        if base != 0.0 {
            for (t, slot) in logits.iter_mut().enumerate() {
                if Some(t) != protected {
                    *slot += base;
                }
            }
        }
        for e in &self.edges[state] {
            if let Ok(idx) = usize::try_from(e.token)
                && idx < logits.len()
                && Some(idx) != protected
            {
                logits[idx] += e.delta - base;
            }
        }
    }

    /// Exports the compact raw Aho-Corasick trie (nodes + sorted direct child edges)
    /// for in-DSP / GPU execution without the quadratic resolved-edge expansion.
    pub fn export_raw_trie(&self) -> (Vec<RawAcNode>, Vec<RawAcEdge>) {
        let mut nodes = Vec::with_capacity(self.nodes.len());
        let mut edges = Vec::new();
        for n in &self.nodes {
            let child_off = edges.len() as u32;
            for &(token, target) in &n.children {
                edges.push(RawAcEdge {
                    token,
                    target: target as u32,
                });
            }
            nodes.push(RawAcNode {
                fail: n.fail as u32,
                child_off,
                child_len: n.children.len() as u32,
                earned: n.earned,
                locked: n.locked,
            });
        }
        (nodes, edges)
    }
}

/// Encodes each term and its first-letter ASCII case-flip variant (matching Cohere's
/// `build_phrase_boost`), skipping empty encodings and encodings containing `unk`.
pub fn build_for_vocabulary(tokenizer: &Tokenizer, terms: &[String], score: f32) -> PhraseBoost {
    let unk_id = tokenizer.unk();
    let mut phrases = Vec::with_capacity(terms.len() * 2);
    for raw in terms {
        let mut bytes = raw.as_bytes().to_vec();
        for _ in 0..2 {
            if let Ok(term) = std::str::from_utf8(&bytes) {
                let ids = tokenizer.encode(term);
                let has_unk = unk_id.is_some_and(|u| ids.contains(&u));
                if !ids.is_empty() && !has_unk {
                    phrases.push(ids);
                }
            }
            if bytes.is_empty() || !bytes[0].is_ascii_alphabetic() {
                break;
            }
            bytes[0] ^= 0x20;
        }
    }
    let mut boost = PhraseBoost::new();
    boost.build(&phrases, score);
    boost
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::{GgufArray, GgufMeta, GgufValue};
    use std::collections::HashMap;

    struct MapMeta(HashMap<String, GgufValue>);
    impl GgufMeta for MapMeta {
        fn get_kv(&self, key: &str) -> Option<&GgufValue> {
            self.0.get(key)
        }
    }

    fn make_simple_sp_tokenizer() -> Tokenizer {
        let tokens = vec![
            "<unk>", "▁", "A", "a", "B", "b", "c", "d", "▁A", "▁a", "▁Ab", "▁ab", "▁ac", "cd",
        ]
        .into_iter()
        .map(String::from)
        .collect();
        let merges = vec![
            "▁ A", "▁ a", "▁A b", "▁a b", "▁a c", "c d",
        ]
        .into_iter()
        .map(String::from)
        .collect();
        let mut map = HashMap::new();
        map.insert("tokenizer.ggml.model".into(), GgufValue::String("bpe".into()));
        map.insert("tokenizer.ggml.tokens".into(), GgufValue::Array(GgufArray::String(tokens)));
        map.insert("tokenizer.ggml.merges".into(), GgufValue::Array(GgufArray::String(merges)));
        map.insert("tokenizer.ggml.unknown_token_id".into(), GgufValue::I32(0));
        map.insert("tokenizer.ggml.add_space_prefix".into(), GgufValue::Bool(true));
        Tokenizer::from_meta(&MapMeta(map)).unwrap()
    }

    #[test]
    fn empty_boost_is_noop() {
        let mut boost = PhraseBoost::new();
        assert!(boost.is_empty());
        boost.build(&[vec![]], 5.0);
        assert!(boost.is_empty());
        let mut logits = [1.0f32, 2.0, 3.0];
        boost.apply(K_START, &mut logits, 2);
        assert_eq!(logits, [1.0, 2.0, 3.0]);
        assert_eq!(boost.next(K_START, 1), K_START);
        assert_eq!(boost.next(99, 1), K_START);
    }

    #[test]
    fn single_token_term_no_bonus_or_penalty() {
        let mut boost = PhraseBoost::new();
        boost.build(&[vec![2]], 5.0);
        assert!(!boost.is_empty());
        let mut logits = [0.0f32; 5];
        boost.apply(K_START, &mut logits, 0);
        assert_eq!(logits, [0.0; 5]);
        let s1 = boost.next(K_START, 2);
        boost.apply(s1, &mut logits, 0);
        assert_eq!(logits, [0.0; 5]);
    }

    #[test]
    fn multi_token_unfinished_rolls_back_and_protects_token() {
        let mut boost = PhraseBoost::new();
        // Term: [1, 2, 3], score = 5.0
        boost.build(&[vec![1, 2, 3]], 5.0);
        let mut l0 = [0.0f32; 6];
        boost.apply(K_START, &mut l0, 5);
        assert_eq!(l0, [0.0; 6]);

        let s1 = boost.next(K_START, 1);
        assert_ne!(s1, K_START);
        let mut l1 = [0.0f32; 6];
        boost.apply(s1, &mut l1, 5);
        // earned=0, locked=0, extending to token 2 earns +5.0; token 5 protected.
        assert_eq!(l1, [0.0, 0.0, 5.0, 0.0, 0.0, 0.0]);

        let s2 = boost.next(s1, 2);
        let mut l2 = [0.0f32; 6];
        boost.apply(s2, &mut l2, 5);
        // earned=5, locked=0 => breaking pays -5.0; continuing to 3 gives delta = 10 - 5 = +5.0;
        // re-starting with token 1 goes to s1 (earned=0), delta = 0 - 5 = -5.0; token 5 untouched.
        assert_eq!(l2, [-5.0, -5.0, -5.0, 5.0, -5.0, 0.0]);

        let s3 = boost.next(s2, 3);
        let mut l3 = [0.0f32; 6];
        boost.apply(s3, &mut l3, 5);
        // terminal: earned=10, locked=10 => base=0, breaking keeps bonus!
        assert_eq!(l3, [0.0; 6]);
    }

    #[test]
    fn prefix_sharing_and_failure_link_keep_locked_bonus() {
        let mut boost = PhraseBoost::new();
        // Shorter term [1, 2] locks +5.0; longer term [1, 2, 3] continues to +10.0.
        boost.build(&[vec![1, 2], vec![1, 2, 3]], 5.0);
        let s1 = boost.next(K_START, 1);
        let s2 = boost.next(s1, 2);
        let mut l2 = [0.0f32; 5];
        boost.apply(s2, &mut l2, -1);
        // At s2: earned=5, locked=5 => breaking keeps +5 (base=0), continuing to 3 gets +5.
        assert_eq!(l2, [0.0, 0.0, 0.0, 5.0, 0.0]);

        // Now test overlapping term [2, 4] via failure link from [1, 2]:
        let mut boost2 = PhraseBoost::new();
        boost2.build(&[vec![1, 2, 3], vec![2, 4]], 5.0);
        let a1 = boost2.next(K_START, 1);
        let a2 = boost2.next(a1, 2);
        let mut m2 = [0.0f32; 5];
        boost2.apply(a2, &mut m2, 0);
        // At a2 ([1, 2]): earned=5, locked=0.
        // token 0: protected (0.0)
        // token 1: fails to s1 (earned=0) => delta = 0 - 5 = -5
        // token 2: fails to [2] (earned=0) => delta = 0 - 5 = -5
        // token 3: extends [1,2,3] (earned=10) => delta = 10 - 5 = +5
        // token 4: fails to [2,4] (earned=5) => delta = 5 - 5 = 0.0 (preserves earned 5 via overlap!)
        assert_eq!(m2, [0.0, -5.0, -5.0, 5.0, 0.0]);
        assert_eq!(boost2.next(a2, 4), boost2.next(boost2.next(K_START, 2), 4));
    }

    #[test]
    fn unfinished_extension_after_completed_prefix_rolls_back_only_unfinished() {
        let mut boost = PhraseBoost::new();
        // Terms: [1, 2] (locked=5) and [1, 2, 3, 4] (max earned=15).
        boost.build(&[vec![1, 2], vec![1, 2, 3, 4]], 5.0);
        let s1 = boost.next(K_START, 1);
        let s2 = boost.next(s1, 2);
        let s3 = boost.next(s2, 3);
        let mut l3 = [0.0f32; 6];
        boost.apply(s3, &mut l3, -1);
        // At s3: earned=10, locked=5 => breaking gives base = -5 (keeps the 5 from [1,2]);
        // extending to 4 earns 15 - 10 = +5.
        assert_eq!(l3, [-5.0, -5.0, -5.0, -5.0, 5.0, -5.0]);
    }

    #[test]
    fn build_for_vocabulary_generates_case_flip_and_skips_unk() {
        let tok = make_simple_sp_tokenizer();
        // "ab" -> ["▁ab"] (id 11), flip -> "Ab" -> ["▁Ab"] (id 10)
        // "z" -> contains <unk>, skipped.
        // "cd" -> ["▁", "cd"] (ids [1, 13]), flip -> "Cd" contains <unk> (no 'C'), so only lowercase kept!
        let boost = build_for_vocabulary(&tok, &["ab".into(), "z".into(), "cd".into()], 5.0);
        assert!(!boost.is_empty());

        // "cd" is multi-token [1, 13] so after token 1, token 13 gets +5.0.
        let s1 = boost.next(K_START, 1);
        let mut logits = [0.0f32; 14];
        boost.apply(s1, &mut logits, -1);
        assert_eq!(logits[13], 5.0);

        // Both single-token "▁ab" (11) and "▁Ab" (10) are in the trie (distinct from K_START).
        assert_ne!(boost.next(K_START, 11), K_START);
        assert_ne!(boost.next(K_START, 10), K_START);
        assert_eq!(boost.next(K_START, 0), K_START);
    }
}
