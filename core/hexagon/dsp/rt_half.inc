// Part of rt.c. SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// ---------------------------------------------------------------------------
// IEEE-754 binary32 <-> binary16 conversions
// Ported from LLVM compiler-rt fp_trunc_impl.inc and fp_extend_impl.inc
// (Apache-2.0 WITH LLVM-exception).
// On Hexagon, __truncsfhf2 returns the 16-bit half in r0 (uint16_t) and
// __extendhfsf2 receives the zero-extended 16-bit half in r0 (uint16_t).
// ---------------------------------------------------------------------------

uint16_t RT_SYM(__truncsfhf2)(float a) {
    const int srcBits = 32;
    const int srcExpBits = 8;
    const int srcSigFracBits = 23;
    const int srcInfExp = (1 << srcExpBits) - 1;
    const int srcExpBias = srcInfExp >> 1;

    const int dstExpBits = 5;
    const int dstSigFracBits = 10;
    const int dstInfExp = (1 << dstExpBits) - 1;
    const int dstExpBias = dstInfExp >> 1;
    const int overflowExponent = srcExpBias + dstInfExp - dstExpBias;

    const int sigFracTailBits = srcSigFracBits - dstSigFracBits;
    const uint32_t srcMinNormal = 1u << srcSigFracBits;
    const uint32_t roundMask = (1u << sigFracTailBits) - 1u;
    const uint32_t halfway = 1u << (sigFracTailBits - 1);
    const uint32_t srcQNaN = 1u << (srcSigFracBits - 1);
    const uint32_t srcNaNCode = srcQNaN - 1u;
    const uint16_t dstQNaN = (uint16_t)(1u << (dstSigFracBits - 1));
    const uint16_t dstNaNCode = (uint16_t)(dstQNaN - 1u);

    const uint32_t aRep = rt_f32_to_u32(a);
    const uint16_t dstSign = (uint16_t)(aRep >> 31);
    const uint32_t srcExp = (aRep >> srcSigFracBits) & (uint32_t)srcInfExp;
    const uint32_t srcSigFrac = aRep & ((1u << srcSigFracBits) - 1u);

    uint16_t dstExp;
    uint16_t dstSigFrac;

    const int dstExpCandidate = ((int)srcExp - srcExpBias) + dstExpBias;
    if (dstExpCandidate >= 1 && dstExpCandidate < dstInfExp) {
        dstExp = (uint16_t)dstExpCandidate;
        dstSigFrac = (uint16_t)(srcSigFrac >> sigFracTailBits);
        const uint32_t roundBits = srcSigFrac & roundMask;
        if (roundBits > halfway) {
            dstSigFrac++;
        } else if (roundBits == halfway) {
            dstSigFrac += (uint16_t)(dstSigFrac & 1u);
        }
        if (dstSigFrac >= (uint16_t)(1u << dstSigFracBits)) {
            dstExp++;
            dstSigFrac ^= (uint16_t)(1u << dstSigFracBits);
        }
    } else if ((int)srcExp == srcInfExp && srcSigFrac) {
        dstExp = (uint16_t)dstInfExp;
        dstSigFrac = dstQNaN;
        dstSigFrac |= (uint16_t)(((srcSigFrac & srcNaNCode) >> sigFracTailBits) & dstNaNCode);
    } else if ((int)srcExp >= overflowExponent) {
        dstExp = (uint16_t)dstInfExp;
        dstSigFrac = 0;
    } else {
        uint32_t significand = srcSigFrac;
        int shift = srcExpBias - dstExpBias - (int)srcExp;
        if (srcExp) {
            significand |= srcMinNormal;
            shift += 1;
        }
        if (shift > srcSigFracBits) {
            dstExp = 0;
            dstSigFrac = 0;
        } else {
            dstExp = 0;
            const uint32_t sticky = (shift > 0 && ((significand << (srcBits - shift)) != 0)) ? 1u : 0u;
            const uint32_t denormSig = (significand >> shift) | sticky;
            dstSigFrac = (uint16_t)(denormSig >> sigFracTailBits);
            const uint32_t roundBits = denormSig & roundMask;
            if (roundBits > halfway) {
                dstSigFrac++;
            } else if (roundBits == halfway) {
                dstSigFrac += (uint16_t)(dstSigFrac & 1u);
            }
            if (dstSigFrac >= (uint16_t)(1u << dstSigFracBits)) {
                dstExp++;
                dstSigFrac ^= (uint16_t)(1u << dstSigFracBits);
            }
        }
    }

    return (uint16_t)((dstSign << 15) | (dstExp << dstSigFracBits) | dstSigFrac);
}

float RT_SYM(__extendhfsf2)(uint16_t a) {
    const int srcExpBits = 5;
    const int srcSigFracBits = 10;
    const int srcInfExp = (1 << srcExpBits) - 1;
    const int srcExpBias = srcInfExp >> 1;

    const int dstExpBits = 8;
    const int dstSigFracBits = 23;
    const int dstInfExp = (1 << dstExpBits) - 1;
    const int dstExpBias = dstInfExp >> 1;

    const uint32_t srcSign = (uint32_t)(a >> 15);
    const uint32_t srcExp = (uint32_t)((a >> srcSigFracBits) & (uint16_t)srcInfExp);
    const uint32_t srcSigFrac = (uint32_t)(a & ((1u << srcSigFracBits) - 1u));

    uint32_t dstExp;
    uint32_t dstSigFrac;

    if (srcExp >= 1u && srcExp < (uint32_t)srcInfExp) {
        dstExp = srcExp + (uint32_t)(dstExpBias - srcExpBias);
        dstSigFrac = srcSigFrac << (dstSigFracBits - srcSigFracBits);
    } else if (srcExp == (uint32_t)srcInfExp) {
        dstExp = (uint32_t)dstInfExp;
        dstSigFrac = srcSigFrac << (dstSigFracBits - srcSigFracBits);
    } else if (srcSigFrac) {
        // Renormalize subnormal half: clz in the 10-bit significand field.
        const int scale = (__builtin_clz(srcSigFrac) - (32 - srcSigFracBits)) + 1;
        dstExp = (uint32_t)(dstExpBias - srcExpBias - scale + 1);
        dstSigFrac = (srcSigFrac << (dstSigFracBits - srcSigFracBits + scale)) ^ (1u << dstSigFracBits);
    } else {
        dstExp = 0;
        dstSigFrac = 0;
    }

    return rt_u32_to_f32((srcSign << 31) | (dstExp << dstSigFracBits) | dstSigFrac);
}
