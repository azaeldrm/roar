// Part of rt.c.

// ---------------------------------------------------------------------------
// Integer division & modulo (Hexagon ABI names: __hexagon_*div* / __hexagon_*mod*)
// Uses __builtin_clz / __builtin_clzll (Hexagon cl0 instruction) without `/` or `%`.
// ---------------------------------------------------------------------------

static inline void rt_udivmod32(uint32_t n, uint32_t d, uint32_t *q_out, uint32_t *r_out) {
    if (d == 0) {
        if (q_out) *q_out = 0;
        if (r_out) *r_out = 0;
        return;
    }
    if (n < d) {
        if (q_out) *q_out = 0;
        if (r_out) *r_out = n;
        return;
    }
    if (d == 1) {
        if (q_out) *q_out = n;
        if (r_out) *r_out = 0;
        return;
    }
    int shift = __builtin_clz(d) - __builtin_clz(n);
    uint32_t denom = d << shift;
    uint32_t q = 0;
    uint32_t r = n;
    for (int i = shift; i >= 0; i--) {
        q <<= 1;
        if (r >= denom) {
            r -= denom;
            q |= 1u;
        }
        denom >>= 1;
    }
    if (q_out) *q_out = q;
    if (r_out) *r_out = r;
}

static inline void rt_udivmod64(uint64_t n, uint64_t d, uint64_t *q_out, uint64_t *r_out) {
    if (d == 0) {
        if (q_out) *q_out = 0;
        if (r_out) *r_out = 0;
        return;
    }
    if (n < d) {
        if (q_out) *q_out = 0;
        if (r_out) *r_out = n;
        return;
    }
    if (d == 1) {
        if (q_out) *q_out = n;
        if (r_out) *r_out = 0;
        return;
    }
    int shift = __builtin_clzll(d) - __builtin_clzll(n);
    uint64_t denom = d << shift;
    uint64_t q = 0;
    uint64_t r = n;
    for (int i = shift; i >= 0; i--) {
        q <<= 1;
        if (r >= denom) {
            r -= denom;
            q |= 1ull;
        }
        denom >>= 1;
    }
    if (q_out) *q_out = q;
    if (r_out) *r_out = r;
}

uint32_t RT_SYM(__hexagon_udivsi3)(uint32_t a, uint32_t b) {
    uint32_t q;
    rt_udivmod32(a, b, &q, NULL);
    return q;
}

uint32_t RT_SYM(__hexagon_umodsi3)(uint32_t a, uint32_t b) {
    uint32_t r;
    rt_udivmod32(a, b, NULL, &r);
    return r;
}

int32_t RT_SYM(__hexagon_divsi3)(int32_t a, int32_t b) {
    uint32_t ua = a < 0 ? (0u - (uint32_t)a) : (uint32_t)a;
    uint32_t ub = b < 0 ? (0u - (uint32_t)b) : (uint32_t)b;
    uint32_t q;
    rt_udivmod32(ua, ub, &q, NULL);
    if ((a ^ b) < 0) {
        return (int32_t)(0u - q);
    }
    return (int32_t)q;
}

int32_t RT_SYM(__hexagon_modsi3)(int32_t a, int32_t b) {
    uint32_t ua = a < 0 ? (0u - (uint32_t)a) : (uint32_t)a;
    uint32_t ub = b < 0 ? (0u - (uint32_t)b) : (uint32_t)b;
    uint32_t r;
    rt_udivmod32(ua, ub, NULL, &r);
    if (a < 0) {
        return (int32_t)(0u - r);
    }
    return (int32_t)r;
}

uint64_t RT_SYM(__hexagon_udivdi3)(uint64_t a, uint64_t b) {
    uint64_t q;
    rt_udivmod64(a, b, &q, NULL);
    return q;
}

uint64_t RT_SYM(__hexagon_umoddi3)(uint64_t a, uint64_t b) {
    uint64_t r;
    rt_udivmod64(a, b, NULL, &r);
    return r;
}

int64_t RT_SYM(__hexagon_divdi3)(int64_t a, int64_t b) {
    uint64_t ua = a < 0 ? (0ull - (uint64_t)a) : (uint64_t)a;
    uint64_t ub = b < 0 ? (0ull - (uint64_t)b) : (uint64_t)b;
    uint64_t q;
    rt_udivmod64(ua, ub, &q, NULL);
    if ((a ^ b) < 0) {
        return (int64_t)(0ull - q);
    }
    return (int64_t)q;
}

int64_t RT_SYM(__hexagon_moddi3)(int64_t a, int64_t b) {
    uint64_t ua = a < 0 ? (0ull - (uint64_t)a) : (uint64_t)a;
    uint64_t ub = b < 0 ? (0ull - (uint64_t)b) : (uint64_t)b;
    uint64_t r;
    rt_udivmod64(ua, ub, NULL, &r);
    if (a < 0) {
        return (int64_t)(0ull - r);
    }
    return (int64_t)r;
}
