/* SPDX-License-Identifier: MIT
 * In-DSP raw Aho-Corasick PhraseBoost trie walker & -ffinite-math-only-safe argmax.
 * Exact 1:1 port of engine/crates/roar-core/src/text/phrase_boost.rs and
 * engine/crates/roar-cpu/src/cohere/decoder.rs::pick_token.
 * Included inside roar_dsp_skel.c after roar_speech_ops.inc.
 */
#ifndef ROAR_PHRASE_BOOST_INC
#define ROAR_PHRASE_BOOST_INC

#include <stddef.h>
#include <stdint.h>
#include <string.h>

/* Monotonic unsigned order key safe under -ffinite-math-only:
 * - NaN maps to 0 (never beats any real number or -inf)
 * - -0.0f normalizes to +0.0f (ties resolve to smaller token index)
 * - -inf < finite negatives < 0 < finite positives < +inf
 */
static inline uint32_t roar_f32_order_key(float v) {
    uint32_t u = 0u;
    memcpy(&u, &v, sizeof(u));
    if ((u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu) != 0u) {
        return 0u;
    }
    if (u == 0x80000000u) {
        u = 0u;
    }
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

/* First-index-wins greedy argmax over logits[0..vocab_size). */
static ROAR_NOINLINE int32_t roar_argmax_f32(const float *logits, uint32_t vocab_size) {
    if (!logits || vocab_size == 0u) return 0;
    int32_t best_i = 0;
    uint32_t best_k = roar_f32_order_key(logits[0]);
    for (uint32_t i = 1u; i < vocab_size; i++) {
        uint32_t k = roar_f32_order_key(logits[i]);
        if (k > best_k) {
            best_k = k;
            best_i = (int32_t)i;
        }
    }
    return best_i;
}

/* First-index-wins greedy argmax skipping skip_id (if 0 <= skip_id < vocab_size). */
static ROAR_NOINLINE int32_t roar_argmax_f32_skip_eos(
    const float *logits,
    uint32_t vocab_size,
    int32_t skip_id) {
    if (!logits || vocab_size == 0u) return 0;
    int have = 0;
    int32_t best_i = 0;
    uint32_t best_k = 0u;
    for (uint32_t i = 0u; i < vocab_size; i++) {
        if ((int32_t)i == skip_id) continue;
        uint32_t k = roar_f32_order_key(logits[i]);
        if (!have || k > best_k) {
            best_k = k;
            best_i = (int32_t)i;
            have = 1;
        }
    }
    return best_i;
}

/* Optional scratch buffers (live in session slab; zero stack pressure). */
typedef struct {
    uint32_t *seen_bits;      /* [(vocab_size + 31) / 32] */
    uint32_t  seen_words;
    int32_t  *touched_tok;    /* [touched_cap] */
    float    *touched_val;    /* [touched_cap] */
    uint32_t  touched_cap;
} roar_phrase_boost_scratch_t;

/* Binary-search sorted direct children edges[off .. off + len) for token. */
static inline int32_t roar_pb_find_child(
    const RoarPhraseBoostEdgeWire *edges,
    uint32_t off,
    uint32_t len,
    int32_t token,
    uint32_t *target_out) {
    uint32_t lo = 0u;
    uint32_t hi = len;
    while (lo < hi) {
        uint32_t mid = lo + (hi - lo) / 2u;
        int32_t mt = edges[off + mid].token;
        if (mt == token) {
            *target_out = edges[off + mid].target;
            return 1;
        }
        if (mt < token) lo = mid + 1u;
        else hi = mid;
    }
    return 0;
}

/* Validate and copy a serialized PhraseBoost raw AC trie into destination buffers. */
static int32_t roar_phrase_boost_upload(
    const uint8_t *bytes,
    uint32_t bytes_len,
    RoarPhraseBoostHeaderWire *dst_hdr,
    RoarPhraseBoostNodeWire *dst_nodes,
    RoarPhraseBoostEdgeWire *dst_edges) {
    if (!bytes || !dst_hdr || !dst_nodes || !dst_edges) return -1;
    if (bytes_len < (uint32_t)sizeof(RoarPhraseBoostHeaderWire)) return -1;

    RoarPhraseBoostHeaderWire hdr;
    memcpy(&hdr, bytes, sizeof(hdr));
    if (hdr.n_nodes > ROAR_DSP_MAX_BOOST_NODES || hdr.n_edges > ROAR_DSP_MAX_BOOST_EDGES) {
        return -2;
    }
    uint64_t nodes_bytes = (uint64_t)hdr.n_nodes * sizeof(RoarPhraseBoostNodeWire);
    uint64_t edges_bytes = (uint64_t)hdr.n_edges * sizeof(RoarPhraseBoostEdgeWire);
    uint64_t need = (uint64_t)sizeof(RoarPhraseBoostHeaderWire) + nodes_bytes + edges_bytes;
    if ((uint64_t)bytes_len < need) return -3;

    const uint8_t *np = bytes + sizeof(RoarPhraseBoostHeaderWire);
    const uint8_t *ep = np + nodes_bytes;

    if (hdr.n_nodes > 0u) {
        memcpy(dst_nodes, np, (size_t)nodes_bytes);
    }
    if (hdr.n_edges > 0u) {
        memcpy(dst_edges, ep, (size_t)edges_bytes);
    }

    /* Validate node and edge indices before trusting them on the DSP. */
    for (uint32_t i = 0u; i < hdr.n_nodes; i++) {
        uint32_t f = (uint32_t)dst_nodes[i].fail;
        uint32_t co = (uint32_t)dst_nodes[i].child_off;
        uint32_t cl = (uint32_t)dst_nodes[i].child_len;
        if (f >= hdr.n_nodes) return -4;
        if (co + cl > hdr.n_edges) return -5;
        /* Verify edges are strictly sorted by token for binary search. */
        for (uint32_t j = 1u; j < cl; j++) {
            if (dst_edges[co + j].token <= dst_edges[co + j - 1u].token) return -6;
        }
    }
    for (uint32_t e = 0u; e < hdr.n_edges; e++) {
        if (dst_edges[e].target >= hdr.n_nodes) return -7;
    }

    *dst_hdr = hdr;
    return 0;
}

/* Advance raw AC trie state after choosing token `chosen`. */
static ROAR_NOINLINE uint32_t roar_phrase_boost_next(
    const RoarPhraseBoostHeaderWire *hdr,
    const RoarPhraseBoostNodeWire *nodes,
    const RoarPhraseBoostEdgeWire *edges,
    uint32_t state,
    int32_t chosen) {
    if (!hdr || !nodes || !edges || hdr->n_nodes <= 1u) return 0u;
    if (state >= hdr->n_nodes) return 0u;

    uint32_t f = state;
    uint32_t steps = 0u;
    while (steps < hdr->n_nodes) {
        steps++;
        uint32_t target = 0u;
        if (roar_pb_find_child(edges,
                               (uint32_t)nodes[f].child_off,
                               (uint32_t)nodes[f].child_len,
                               chosen,
                               &target)) {
            return (target < hdr->n_nodes) ? target : 0u;
        }
        if (f == 0u) break;
        f = (uint32_t)nodes[f].fail;
        if (f >= hdr->n_nodes) break;
    }
    return 0u;
}

/* Compute exact relative extra boost above `base = locked[s] - earned[s]`
 * without mutating `logits` when a token is queried.
 */
static inline float roar_pb_query_extra(
    const RoarPhraseBoostHeaderWire *hdr,
    const RoarPhraseBoostNodeWire *nodes,
    const RoarPhraseBoostEdgeWire *edges,
    uint32_t s,
    int32_t tok) {
    float from_locked = nodes[s].locked;
    uint32_t f = s;
    uint32_t steps = 0u;
    while (steps < hdr->n_nodes) {
        steps++;
        uint32_t target = 0u;
        if (roar_pb_find_child(edges,
                               (uint32_t)nodes[f].child_off,
                               (uint32_t)nodes[f].child_len,
                               tok,
                               &target)) {
            return nodes[target].earned - ((f == s) ? from_locked : 0.0f);
        }
        if (f == 0u) break;
        f = (uint32_t)nodes[f].fail;
        if (f >= hdr->n_nodes) break;
    }
    return 0.0f;
}

/* Exact EOS-guarded PhraseBoost token selection (matches decoder.rs::pick_token).
 * Restores any temporarily biased logits entries before returning when scratch is provided.
 */
static ROAR_NOINLINE int32_t roar_phrase_boost_pick(
    float *logits,
    uint32_t vocab_size,
    int32_t eos_id,
    const RoarPhraseBoostHeaderWire *hdr,
    const RoarPhraseBoostNodeWire *nodes,
    const RoarPhraseBoostEdgeWire *edges,
    uint32_t *state,
    roar_phrase_boost_scratch_t *scratch) {
    int32_t plain = roar_argmax_f32(logits, vocab_size);
    if (!hdr || !nodes || !edges || hdr->n_nodes <= 1u || plain == eos_id) {
        return plain;
    }

    uint32_t s = state ? *state : 0u;
    if (s >= hdr->n_nodes) s = 0u;

    /* Algebra (matches phrase_boost.rs:133-134, 174, 187):
     *   base = from.locked - from.earned
     *   extending (f == s): delta = target.earned - from.earned               => extra = target.earned - from.locked
     *   fallback  (f != s): delta = target.earned - from.earned + from.locked => extra = target.earned
     * Adding `base` uniformly to every non-EOS token leaves the argmax unchanged.
     */
    int32_t best = 0;
    uint32_t need_words = (vocab_size + 31u) / 32u;

    if (scratch && scratch->seen_bits && scratch->seen_words >= need_words &&
        scratch->touched_tok && scratch->touched_val && scratch->touched_cap > 0u) {
        /* Fast path: only touch edges along failure chain, track seen tokens via bitset,
         * and restore original logits before returning.
         */
        float from_locked = nodes[s].locked;
        uint32_t n_touched = 0u;
        uint32_t f = s;
        uint32_t steps = 0u;
        int overflow = 0;

        /* Note: seen_bits is maintained all-zero on entry and cleared on exit for touched tokens. */
        while (steps < hdr->n_nodes) {
            steps++;
            uint32_t co = (uint32_t)nodes[f].child_off;
            uint32_t cl = (uint32_t)nodes[f].child_len;
            float sub = (f == s) ? from_locked : 0.0f;

            for (uint32_t j = 0u; j < cl; j++) {
                int32_t tok = edges[co + j].token;
                if (tok < 0 || (uint32_t)tok >= vocab_size || tok == eos_id) continue;
                uint32_t ut = (uint32_t)tok;
                uint32_t wi = ut >> 5u;
                uint32_t bit = 1u << (ut & 31u);
                if (scratch->seen_bits[wi] & bit) continue;
                if (n_touched >= scratch->touched_cap) {
                    overflow = 1;
                    break;
                }
                scratch->seen_bits[wi] |= bit;
                uint32_t tgt = edges[co + j].target;
                float extra = nodes[tgt].earned - sub;
                scratch->touched_tok[n_touched] = tok;
                scratch->touched_val[n_touched] = logits[ut];
                n_touched++;
                logits[ut] += extra;
            }
            if (overflow || f == 0u) break;
            f = (uint32_t)nodes[f].fail;
            if (f >= hdr->n_nodes) break;
        }

        if (!overflow) {
            best = roar_argmax_f32_skip_eos(logits, vocab_size, eos_id);
        }

        /* Restore logits & clear only touched bitset words */
        for (uint32_t i = 0u; i < n_touched; i++) {
            uint32_t ut = (uint32_t)scratch->touched_tok[i];
            logits[ut] = scratch->touched_val[i];
            scratch->seen_bits[ut >> 5u] = 0u;
        }

        if (overflow) {
            /* Safe zero-mutation fallback if an adversarial trie overflows touched_cap */
            int have = 0;
            uint32_t best_k = 0u;
            for (uint32_t i = 0u; i < vocab_size; i++) {
                if ((int32_t)i == eos_id) continue;
                float v = logits[i] + roar_pb_query_extra(hdr, nodes, edges, s, (int32_t)i);
                uint32_t k = roar_f32_order_key(v);
                if (!have || k > best_k) {
                    best_k = k;
                    best = (int32_t)i;
                    have = 1;
                }
            }
        }
    } else {
        /* Zero-scratch fallback: query exact extra per non-EOS token without mutating logits */
        int have = 0;
        uint32_t best_k = 0u;
        for (uint32_t i = 0u; i < vocab_size; i++) {
            if ((int32_t)i == eos_id) continue;
            float v = logits[i] + roar_pb_query_extra(hdr, nodes, edges, s, (int32_t)i);
            uint32_t k = roar_f32_order_key(v);
            if (!have || k > best_k) {
                best_k = k;
                best = (int32_t)i;
                have = 1;
            }
        }
    }

    if (state) {
        *state = roar_phrase_boost_next(hdr, nodes, edges, s, best);
    }
    return best;
}

#endif /* ROAR_PHRASE_BOOST_INC */
