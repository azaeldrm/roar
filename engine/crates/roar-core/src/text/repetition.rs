// Loop detection and tail trimming for greedy token decoders.
// 1:1 port of core/engine/repetition.{h,cpp}.

#[derive(Clone, Copy)]
struct LoopRule {
    max_block: usize,
    copies: usize,
    min_tokens: usize,
    max_tokens: usize,
    min_copies: usize,
}

const STOP_RULE: LoopRule = LoopRule {
    max_block: 128,
    copies: 8,
    min_tokens: 64,
    max_tokens: 192,
    min_copies: 4,
};

const TRIM_RULE: LoopRule = LoopRule {
    max_block: 256,
    copies: 3,
    min_tokens: 32,
    max_tokens: 768,
    min_copies: 3,
};

const fn copies_required(rule: LoopRule, block: usize) -> usize {
    let scaled = rule.copies * block;
    let target = if scaled < rule.min_tokens {
        rule.min_tokens
    } else if scaled > rule.max_tokens {
        rule.max_tokens
    } else {
        scaled
    };
    let needed = target.div_ceil(block);
    if needed < rule.min_copies {
        rule.min_copies
    } else {
        needed
    }
}

fn find_loop_block(ids: &[i32], rule: LoopRule) -> usize {
    let n = ids.len();
    for block in 1..=rule.max_block {
        let span = block * copies_required(rule, block);
        if span > n {
            continue;
        }
        let mut is_match = true;
        for i in (n - span + block..n).rev() {
            if ids[i] != ids[i - block] {
                is_match = false;
                break;
            }
        }
        if is_match {
            return block;
        }
    }
    0
}

fn drop_repeats(ids: &mut Vec<i32>, block: usize) {
    let mut n = ids.len();
    while block > 0 && n >= 2 * block && ids[n - block..n] == ids[n - 2 * block..n - block] {
        n -= block;
    }
    ids.truncate(n);
}

/// Call after appending a token. Returns `true` when the end of `ids` is a loop:
/// `ids` is cut back to one copy, and the caller stops decoding with `DetailCode::OutputRepetition`.
/// Needs many copies, so emphatic or sung repetition survives.
pub fn stop_on_loop(ids: &mut Vec<i32>) -> bool {
    let block = find_loop_block(ids, STOP_RULE);
    if block == 0 {
        return false;
    }
    drop_repeats(ids, block);
    true
}

/// Call once when the decode budget ran out: drops a repeating tail on weaker evidence than `stop_on_loop`.
pub fn trim_loop(ids: &mut Vec<i32>) {
    let block = find_loop_block(ids, TRIM_RULE);
    if block != 0 {
        drop_repeats(ids, block);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn single_token_stop_threshold() {
        // block=1: target = clamp(8, 64, 192) = 64 => 64 copies required.
        let mut short = vec![7; 63];
        assert!(!stop_on_loop(&mut short));
        assert_eq!(short.len(), 63);

        let mut exact = vec![7; 64];
        assert!(stop_on_loop(&mut exact));
        assert_eq!(exact, vec![7]);
    }

    #[test]
    fn single_token_loop_keeps_prefix() {
        let mut ids = vec![1, 2, 3];
        ids.extend(std::iter::repeat_n(9, 70));
        assert!(stop_on_loop(&mut ids));
        assert_eq!(ids, vec![1, 2, 3, 9]);
    }

    #[test]
    fn multi_token_stop_rule_and_prefix() {
        // block=10: target = clamp(80, 64, 192) = 80 => 8 copies required.
        let pattern: Vec<i32> = (10..20).collect();
        let mut ids = vec![99];
        for _ in 0..7 {
            ids.extend_from_slice(&pattern);
        }
        assert!(!stop_on_loop(&mut ids));
        ids.extend_from_slice(&pattern);
        assert!(stop_on_loop(&mut ids));
        let mut expected = vec![99];
        expected.extend_from_slice(&pattern);
        assert_eq!(ids, expected);
    }

    #[test]
    fn large_block_respects_min_copies_and_max_tokens() {
        // block=64: target = clamp(512, 64, 192) = 192 => ceil(192/64)=3, max(4,3)=4 copies required.
        assert_eq!(copies_required(STOP_RULE, 64), 4);
        assert_eq!(copies_required(STOP_RULE, 128), 4);
        let pattern: Vec<i32> = (0..64).collect();
        let mut ids = Vec::new();
        for _ in 0..3 {
            ids.extend_from_slice(&pattern);
        }
        assert!(!stop_on_loop(&mut ids));
        ids.extend_from_slice(&pattern);
        assert!(stop_on_loop(&mut ids));
        assert_eq!(ids, pattern);
    }

    #[test]
    fn block_over_max_is_ignored_by_stop() {
        let pattern: Vec<i32> = (0..129).collect();
        let mut ids = Vec::new();
        for _ in 0..5 {
            ids.extend_from_slice(&pattern);
        }
        assert!(!stop_on_loop(&mut ids));
        // trim_loop allows up to block=256 and only needs 3 copies (target=clamp(387,32,768)=387 => 3 copies).
        trim_loop(&mut ids);
        assert_eq!(ids, pattern);
    }

    #[test]
    fn trim_loop_weaker_evidence() {
        // block=1: target = clamp(3, 32, 768) = 32 => 32 copies required.
        let mut short = vec![5; 31];
        trim_loop(&mut short);
        assert_eq!(short.len(), 31);

        let mut exact = vec![5; 32];
        trim_loop(&mut exact);
        assert_eq!(exact, vec![5]);

        // block=12: target = clamp(36, 32, 768) = 36 => 3 copies.
        let pat: Vec<i32> = (100..112).collect();
        let mut multi = vec![1, 2];
        for _ in 0..3 {
            multi.extend_from_slice(&pat);
        }
        trim_loop(&mut multi);
        let mut expected = vec![1, 2];
        expected.extend_from_slice(&pat);
        assert_eq!(multi, expected);
    }

    #[test]
    fn empty_and_non_repeating() {
        let mut empty: Vec<i32> = Vec::new();
        assert!(!stop_on_loop(&mut empty));
        trim_loop(&mut empty);
        assert!(empty.is_empty());

        let mut seq: Vec<i32> = (0..500).collect();
        assert!(!stop_on_loop(&mut seq));
        trim_loop(&mut seq);
        assert_eq!(seq.len(), 500);
    }

    #[test]
    fn stop_picks_smallest_matching_block() {
        // 64 copies of [1, 1] is also block=1 with 128 copies, so drop_repeats trims to [1].
        let mut ids = vec![1; 128];
        assert!(stop_on_loop(&mut ids));
        assert_eq!(ids, vec![1]);
    }
}
