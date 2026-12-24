// Part of rt.c.

// ---------------------------------------------------------------------------
// Minimal C99 snprintf / vsnprintf
// Avoids importing unproven firmware snprintf (used by ggml work-queue.c for
// thread naming: snprintf(thread_name, sizeof(thread_name), "work-queue:%u", i + 1)).
// ---------------------------------------------------------------------------

struct rt_fmt_out {
    char  *buf;
    size_t cap;
    size_t pos;
};

static inline void rt_putc(struct rt_fmt_out *o, char c) {
    if (o->buf && o->pos + 1 < o->cap) {
        o->buf[o->pos] = c;
    }
    o->pos++;
}

static void rt_put_uint(struct rt_fmt_out *o, uint64_t val, uint32_t base,
                        bool upper, int width, bool zero_pad, bool neg) {
    char tmp[32];
    int n = 0;
    const char *digits = upper ? "0123456789ABCDEF" : "0123456789abcdef";
    if (val == 0) {
        tmp[n++] = '0';
    } else {
        while (val != 0) {
            uint64_t q, r;
            rt_udivmod64(val, (uint64_t)base, &q, &r);
            tmp[n++] = digits[r];
            val = q;
        }
    }
    int total = n + (neg ? 1 : 0);
    if (!zero_pad) {
        for (int i = total; i < width; i++) {
            rt_putc(o, ' ');
        }
    }
    if (neg) {
        rt_putc(o, '-');
    }
    if (zero_pad) {
        for (int i = total; i < width; i++) {
            rt_putc(o, '0');
        }
    }
    while (n > 0) {
        rt_putc(o, tmp[--n]);
    }
}

int RT_SYM(vsnprintf)(char *buf, size_t size, const char *fmt, va_list ap) {
    struct rt_fmt_out o = { buf, size, 0 };
    if (!fmt) {
        if (buf && size > 0) buf[0] = '\0';
        return 0;
    }

    for (const char *p = fmt; *p != '\0'; p++) {
        if (*p != '%') {
            rt_putc(&o, *p);
            continue;
        }
        p++;
        if (*p == '%') {
            rt_putc(&o, '%');
            continue;
        }

        bool zero_pad = false;
        while (*p == '0' || *p == '-' || *p == '+' || *p == ' ' || *p == '#') {
            if (*p == '0') zero_pad = true;
            p++;
        }

        int width = 0;
        while (*p >= '0' && *p <= '9') {
            width = width * 10 + (*p - '0');
            p++;
        }

        int prec = -1;
        if (*p == '.') {
            p++;
            prec = 0;
            while (*p >= '0' && *p <= '9') {
                prec = prec * 10 + (*p - '0');
                p++;
            }
        }

        int len_mod = 0; // 0 = int, 1 = long/size_t, 2 = long long
        if (*p == 'l') {
            p++;
            if (*p == 'l') {
                len_mod = 2;
                p++;
            } else {
                len_mod = 1;
            }
        } else if (*p == 'z') {
            len_mod = (sizeof(size_t) == 8) ? 2 : 0;
            p++;
        } else if (*p == 'h') {
            p++;
            if (*p == 'h') p++;
        }

        switch (*p) {
            case 's': {
                const char *s = va_arg(ap, const char *);
                if (!s) s = "(null)";
                int n = 0;
                while (s[n] != '\0' && (prec < 0 || n < prec)) {
                    rt_putc(&o, s[n++]);
                }
                break;
            }
            case 'c': {
                char c = (char)va_arg(ap, int);
                rt_putc(&o, c);
                break;
            }
            case 'd':
            case 'i': {
                int64_t v = (len_mod == 2) ? va_arg(ap, long long)
                          : (len_mod == 1) ? va_arg(ap, long)
                                           : va_arg(ap, int);
                bool neg = v < 0;
                uint64_t uv = neg ? (0ull - (uint64_t)v) : (uint64_t)v;
                rt_put_uint(&o, uv, 10, false, width, zero_pad, neg);
                break;
            }
            case 'u':
            case 'x':
            case 'X': {
                uint64_t v = (len_mod == 2) ? va_arg(ap, unsigned long long)
                           : (len_mod == 1) ? va_arg(ap, unsigned long)
                                            : va_arg(ap, unsigned int);
                uint32_t base = (*p == 'u') ? 10u : 16u;
                rt_put_uint(&o, v, base, *p == 'X', width, zero_pad, false);
                break;
            }
            case 'p': {
                uintptr_t v = (uintptr_t)va_arg(ap, void *);
                rt_putc(&o, '0');
                rt_putc(&o, 'x');
                rt_put_uint(&o, (uint64_t)v, 16u, false, 0, false, false);
                break;
            }
            case 'f':
            case 'F': {
                // varargs promotes float to double; only integer/simple fallback if ever used.
                double dv = va_arg(ap, double);
                float fv = (float)dv;
                uint32_t fu = rt_f32_to_u32(fv);
                if ((fu & 0x7fffffffu) > 0x7f800000u) {
                    const char *s = "nan";
                    while (*s) rt_putc(&o, *s++);
                } else if ((fu & 0x7fffffffu) == 0x7f800000u) {
                    if (fu >> 31) rt_putc(&o, '-');
                    const char *s = "inf";
                    while (*s) rt_putc(&o, *s++);
                } else {
                    bool neg = (fu >> 31) != 0;
                    if (neg) fv = -fv;
                    if (prec < 0) prec = 6;
                    if (prec > 6) prec = 6;
                    uint64_t scale = 1;
                    for (int i = 0; i < prec; i++) scale *= 10;
                    uint64_t whole = (uint64_t)fv;
                    float frac_f = (fv - (float)whole) * (float)scale + 0.5f;
                    uint64_t frac = (uint64_t)frac_f;
                    if (frac >= scale) {
                        whole++;
                        frac -= scale;
                    }
                    rt_put_uint(&o, whole, 10, false, 0, false, neg);
                    if (prec > 0) {
                        rt_putc(&o, '.');
                        rt_put_uint(&o, frac, 10, false, prec, true, false);
                    }
                }
                break;
            }
            case '\0':
                p--;
                break;
            default:
                rt_putc(&o, '%');
                rt_putc(&o, *p);
                break;
        }
    }

    if (buf && size > 0) {
        size_t nul = o.pos < size ? o.pos : (size - 1);
        buf[nul] = '\0';
    }
    return (int)o.pos;
}

int RT_SYM(snprintf)(char *buf, size_t size, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    int n = RT_SYM(vsnprintf)(buf, size, fmt, ap);
    va_end(ap);
    return n;
}
