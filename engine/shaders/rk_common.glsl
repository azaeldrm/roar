#ifndef RK_COMMON_GLSL
#define RK_COMMON_GLSL

// IEEE-754 binary16 -> binary32 via pure integer bit extraction.
// NEVER uses float16_t or unpackHalf2x16: Adreno GPUs flush FP16 subnormals (< 2^-14)
// to zero, which corrupts ~41% of Cohere Q8_0 block scales.
float f16_bits_to_f32(uint h) {
    uint sign = (h & 0x8000u) << 16;
    uint exp  = (h >> 10) & 0x1Fu;
    uint mant = h & 0x03FFu;

    if (exp == 0u) {
        if (mant == 0u) {
            return uintBitsToFloat(sign);
        }
        // Normalize subnormal without loops: findMSB(mant) is in 0..9.
        int fb = findMSB(mant);
        uint shift = uint(10 - fb);
        uint m_norm = (mant << shift) & 0x03FFu;
        uint e_norm = uint(113 - int(shift)) << 23;
        return uintBitsToFloat(sign | e_norm | (m_norm << 13));
    }
    if (exp == 0x1Fu) {
        uint f_mant = (mant == 0u) ? 0u : ((mant << 13) | 0x00400000u);
        return uintBitsToFloat(sign | 0x7F800000u | f_mant);
    }
    return uintBitsToFloat(sign | ((exp + 112u) << 23) | (mant << 13));
}

float f16_lo(uint packed) {
    return f16_bits_to_f32(packed & 0xFFFFu);
}

float f16_hi(uint packed) {
    return f16_bits_to_f32(packed >> 16);
}

// Extract signed i8 lane (0..3) from a packed u32 with exact range [-128..127].
// Prefer bitfieldExtract over unpackSnorm4x8 (which clamps -128 to -127).
float q8_lane(uint packed, int lane) {
    return float(bitfieldExtract(int(packed), lane * 8, 8));
}

float rk_sigmoid(float x) {
    if (x < -88.0) return 0.0;
    if (x >  88.0) return 1.0;
    return 1.0 / (1.0 + exp(-x));
}

float rk_silu(float x) {
    return x * rk_sigmoid(x);
}

float rk_gelu_tanh(float x) {
    const float k0 = 0.7978845608028654; // sqrt(2/pi)
    const float k1 = 0.044715;
    float inner = k0 * (x + k1 * x * x * x);
    return 0.5 * x * (1.0 + tanh(clamp(inner, -15.0, 15.0)));
}

// Pure-FP32 Abramowitz & Stegun 7.1.26 erf(x) (error <= 1.5e-7, matches Whisper CPU oracle).
float rk_erf(float x) {
    float sign = (x < 0.0) ? -1.0 : 1.0;
    float ax = abs(x);
    if (ax > 6.0) return sign;
    const float a1 =  0.254829592;
    const float a2 = -0.284496736;
    const float a3 =  1.421413741;
    const float a4 = -1.453152027;
    const float a5 =  1.061405429;
    const float p  =  0.3275911;
    float t = 1.0 / (1.0 + p * ax);
    float poly = ((((a5 * t + a4) * t + a3) * t + a2) * t + a1) * t;
    float y = 1.0 - poly * exp(-ax * ax);
    return sign * y;
}

// Exact-erf GELU: 0.5 * x * (1 + erf(x / sqrt(2))).
float rk_gelu_erf(float x) {
    return 0.5 * x * (1.0 + rk_erf(x * 0.7071067811865476));
}

#endif
