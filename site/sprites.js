// The skit's three characters: dragon, princess, knight, and the shadows they cast. Pure drawing; skit.js stages them. Needs art.js.
// Forms are lit, not coloured in: every part carries a surface normal, one warm light from upper left turns it into a level,
// and the level picks a step of the part's ramp (ordered dither on big volumes only). Faces, teeth and glints are placed by hand.
(() => {
  const { Grid, PAL } = window.RoarArt;
  const P = { ...PAL, S: "#F0C79E", s: "#D59A72", F: "#4E633C", f: "#859157", W: "#FFFFFF" }; // skit.js also draws with K y o R C F f
  // ---------- ramps, dark to light, hue shifted: shadows to crimson and umber, lights to orange and cream ----------
  let code = 0x100;
  const key = (hex) => { const c = String.fromCharCode(code++); P[c] = hex; return c; };
  const ramp = (line, rim, ...hex) => ({ k: hex.map(key), line: key(line), rim: rim && key(rim) });
  const RED = ramp("#26070B", "#B5431C", "#430B14", "#6E1316", "#9E2114", "#CB371B", "#E64B24", "#F87A3C", "#FFB968");
  const FAR = ramp("#1C060B", "#A8401C", "#2C0912", "#450E16", "#611619", "#7E211B", "#9A301D");
  const SKIN2 = ramp("#22060C", "#C24A1E", "#360914", "#58111B", "#7D1A1B", "#A52A1B", "#C9421F", "#E2652E"); // wing membrane
  const BRASS = ramp("#2E130B", "#B8702E", "#4A2413", "#7A471C", "#AB752B", "#D6A045", "#EFC673", "#FCEBB0");
  const HORN = ramp("#29100B", "#A05A28", "#48210F", "#7A4A1E", "#AD7630", "#D6A34C", "#EFCB7E", "#FFF0C0");
  const BONE = ramp("#35160F", null, "#7A4E33", "#B98F62", "#E4CD9C", "#FAF0D8", "#FFFDF2");
  const SKIN = ramp("#4A1D17", "#D98A58", "#8A4433", "#B9714F", "#DD9F75", "#F3C99F", "#FFE7C6");
  const HAND = { ...SKIN, soft: 0 }; // a hand laid over skin needs a darker line
  const HAIR = ramp("#260D0B", "#A4501F", "#42190F", "#6A3015", "#97501F", "#C27A35", "#E8AE5C");
  const GOWN = ramp("#23122B", "#A8687C", "#3D2348", "#5D3A68", "#83598B", "#AB83AE", "#CFACCF", "#F0DAEC");
  const STEEL = ramp("#141B22", "#A97558", "#2B3741", "#47565F", "#6A7D83", "#94A6A6", "#C1CEC8", "#EDF3E8", "#FFFFFF");
  const BLADE = { ...STEEL, rim: null };
  const BLUE = ramp("#121B25", "#6E5148", "#1E2C39", "#2F4454", "#466073", "#648394", "#8FABB6");
  const CREAM = ramp("#2E130B", null, "#8C6A4A", "#BC9C70", "#E0C899", "#F8ECD0", "#FFFBEC");
  const WOOD = ramp("#26100A", "#D97A34", "#4C2712", "#7C481D", "#AD7430", "#D9A654");
  const MAW = { k: ["#1B0508", "#3E0A10", "#7C1710", "#C93A14", "#F47A2A", "#FFC04A", "#FFF0A8"].map(key) }; MAW.line = MAW.k[0];
  const fixed = {}, FIX = (c) => (fixed[c] ||= { k: [c[0] === "#" ? key(c) : c], fix: 1 });

  // ---------- light and layers ----------
  const unit = (x, y, z) => { const l = Math.hypot(x, y, z) || 1; return [x / l, y / l, z / l]; }, clamp = (v, a = 0, b = 1) => Math.max(a, Math.min(b, v)), mix = (a, b, t) => a + (b - a) * t;
  const SUN = unit(-0.55, -0.62, 0.56), lit = (x, y, z) => clamp(0.1 + 0.84 * clamp((x * SUN[0] + y * SUN[1] + z * SUN[2] + 0.42) / 1.42) ** 1.6);
  const BAYER = [[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]].map((r) => r.map((v) => (v + 0.5) / 16 - 0.5));
  class Cel { // a grid of ramp + level + dither, resolved to colours at the very end
    constructor(w, h) { this.w = w; this.h = h; this.r = new Array(w * h).fill(null); this.v = new Float32Array(w * h); this.q = new Float32Array(w * h); this.e = new Uint8Array(w * h); }
    at(x, y) { return x < 0 || y < 0 || x >= this.w || y >= this.h ? null : this.r[y * this.w + x]; }
    put(x, y, r, v = 0, q = 0, e = 0) { if (x < 0 || y < 0 || x >= this.w || y >= this.h) return; const i = y * this.w + x; this.r[i] = r; this.v[i] = v; this.q[i] = q; this.e[i] = e; }
    add(x, y, d) { if (this.at(x, y)) this.v[y * this.w + x] += d; }
    each(x0, y0, x1, y1, f) { for (let y = Math.max(0, Math.floor(y0)); y <= Math.min(this.h - 1, y1); y++) for (let x = Math.max(0, Math.floor(x0)); x <= Math.min(this.w - 1, x1); x++) f(x, y); }
    ink(c, list) { list.forEach(([x, y, w = 1, h = 1]) => { for (let j = 0; j < h; j++) for (let i = 0; i < w; i++) this.put(x + i, y + j, FIX(c)); }); return this; }
    // Draw a part on its own layer, drop its shadow on what lies behind, line it, stamp it.
    part(draw, { cast = [2, 2, 0.2], line = true, only } = {}) {
      const t = new Cel(this.w, this.h); draw(t); const { w, h } = this;
      if (cast) for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) if (!t.at(x, y) && this.at(x, y) && !this.at(x, y).fix && (t.at(x - cast[0], y - cast[1]) || t.at(x - 1, y - 1))) this.v[y * w + x] -= cast[2];
      if (line) for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) { if (t.at(x, y) || (line.call && !line(x, y))) continue; const R = t.at(x + 1, y), L = t.at(x - 1, y), D = t.at(x, y + 1), U = t.at(x, y - 1), n = R || D || L || U; if (!n) continue;
        this.put(x, y, FIX((D || R) && !L && !U && !n.fix ? n.k[n.soft ?? 1] : n.line || "K")); } // lit edges get a coloured line, shaded ones the dark one
      for (let i = 0; i < w * h; i++) if (t.r[i]) { this.r[i] = t.r[i]; this.v[i] = t.v[i]; this.q[i] = t.q[i]; this.e[i] = t.e[i]; }
      return this;
    }
    grid() {
      const { w, h } = this, g = new Grid(w, h), open = (x, y) => !this.at(x, y);
      for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) { const i = y * w + x, r = this.r[i]; if (!r) continue; if (r.fix) { g.set(x, y, r.k[0]); continue; }
        // ember rim: a shaded edge that faces away from the light and has nothing behind it
        if (this.e[i] && r.rim && (open(x + 2, y) || open(x + 2, y + 1)) && this.at(x + 1, y)?.fix) { g.set(x, y, r.rim); continue; }
        const n = r.k.length, f = clamp(this.v[i]) * (n - 0.01) - 0.5; g.set(x, y, r.k[clamp(Math.round(f + BAYER[y & 3][x & 3] * this.q[i]), 0, n - 1)]); }
      const src = g.d.slice(), S = (x, y) => (x < 0 || y < 0 || x >= w || y >= h ? "." : src[y * w + x]); // no orphans outside dither
      for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) { const i = y * w + x, r = this.r[i]; if (!r || r.fix || this.q[i] > 0) continue; const k = S(x, y), n = [S(x - 1, y), S(x + 1, y), S(x, y - 1), S(x, y + 1), S(x - 1, y - 1), S(x + 1, y + 1), S(x + 1, y - 1), S(x - 1, y + 1)]; if (n.includes(k)) continue;
        const best = n.slice(0, 4).filter((c) => r.k.includes(c)); if (best.length) g.set(x, y, best.sort((a, b) => best.filter((c) => c === b).length - best.filter((c) => c === a).length)[0]); }
      return g;
    }
  }

  // ---------- forms ----------
  const spline = (p) => { const o = [], n = p.length; for (let i = 0; i < n - 1; i++) { const a = p[Math.max(0, i - 1)], b = p[i], c = p[i + 1], d = p[Math.min(n - 1, i + 2)], m = Math.max(3, Math.ceil(Math.hypot(c[0] - b[0], c[1] - b[1]) * 1.4)); for (let j = i ? 1 : 0; j <= m; j++) { const t = j / m; o.push([0, 1, 2].map((q) => 0.5 * (2 * b[q] + (c[q] - a[q]) * t + (2 * a[q] - 5 * b[q] + 4 * c[q] - d[q]) * t * t + (3 * b[q] - a[q] - 3 * c[q] + d[q]) * t * t * t))); } } return o; };
  // A round body along a curve of [x, y, radius]. shade(level, side -1..1, length, normal, x, y) may return a level or [ramp, level].
  const tube = (g, r, pts, { q = 0, shade, straight, sleek, dim = 0 } = {}) => {
    const s = straight ? pts.flatMap((p, i) => (i ? Array.from({ length: 13 }, (_, j) => p.map((v, a) => mix(pts[i - 1][a], v, j / 12))) : [])) : spline(pts); let len = 0, x0 = 1e9, y0 = 1e9, x1 = -1e9, y1 = -1e9;
    s.forEach((p, i) => { const a = s[Math.max(0, i - 1)], b = s[Math.min(s.length - 1, i + 1)], [tx, ty] = unit(b[0] - a[0], b[1] - a[1], 0); if (i) len += Math.hypot(p[0] - a[0], p[1] - a[1]); p[2] = Math.max(0.45, p[2]); p.push(ty, -tx, len); x0 = Math.min(x0, p[0] - p[2]); x1 = Math.max(x1, p[0] + p[2]); y0 = Math.min(y0, p[1] - p[2]); y1 = Math.max(y1, p[1] + p[2]); });
    g.each(x0, y0, x1, y1, (x, y) => { let best = -1, B, X, Y; for (const p of s) { const dx = (x + 0.5 - p[0]) / p[2], dy = (y + 0.5 - p[1]) / p[2], d = 1 - dx * dx - dy * dy; if (d < 0) continue; const z = p[2] * Math.sqrt(d); if (z > best) { best = z; B = p; X = dx; Y = dy; } }
      if (!B) return; let n = [X, Y, best / B[2]]; if (sleek) { const s = X * B[3] + Y * B[4]; n = [B[3] * s, B[4] * s, Math.sqrt(Math.max(0, 1 - s * s))]; } // lit across its width only: clean streaks along horns and bones
      let v = lit(...n) - dim, R = r; if (shade) { const o = shade(v, X * B[3] + Y * B[4], B[5], n, x, y); if (o === null) return; if (Array.isArray(o)) [R, v] = o; else v = o; }
      g.put(x, y, R, v, q, n[0] > 0.5 && n[1] > -0.75 ? 1 : 0); });
    return g;
  };
  // Muscle: ellipsoids [x, y, rx, ry, turn] melted together.
  const mass = (g, r, list, { q = 0, shade, dim = 0 } = {}) => { const L = list.map(([x, y, a, b, t = 0]) => [x, y, a, b, Math.cos(t * Math.PI / 180), Math.sin(t * Math.PI / 180)]), m = Math.max(...list.map((e) => Math.max(e[2], e[3])));
    g.each(Math.min(...list.map((e) => e[0])) - m, Math.min(...list.map((e) => e[1])) - m, Math.max(...list.map((e) => e[0])) + m, Math.max(...list.map((e) => e[1])) + m, (x, y) => { let n = [0, 0, 0], W = 0; for (const [cx, cy, a, b, c, s] of L) { const dx = x + 0.5 - cx, dy = y + 0.5 - cy, u = (dx * c + dy * s) / a, v = (dy * c - dx * s) / b, d = 1 - u * u - v * v; if (d < 0) continue; const z = Math.sqrt(d), w = Math.exp(z * Math.min(a, b) * 0.9), k = unit((u * c) / a - (v * s) / b, (u * s) / a + (v * c) / b, z / Math.min(a, b)); n = n.map((o, i) => o + k[i] * w); W += w; }
      if (!W) return; n = unit(...n); let v = lit(...n) - dim; if (shade) v = shade(v, n, x, y); g.put(x, y, r, v, q, n[0] > 0.5 && n[1] > -0.75 ? 1 : 0); }); return g; };
  // A flat shape with rounded or bevelled edges: `round` is how deep the edge turns, `tilt` leans the whole face.
  const inside = (pts, px, py) => { let c = false; for (let i = 0, j = pts.length - 1; i < pts.length; j = i++) { const [xi, yi] = pts[i], [xj, yj] = pts[j]; if (yi > py !== yj > py && px < ((xj - xi) * (py - yi)) / (yj - yi) + xi) c = !c; } return c; };
  const slab = (g, r, pts, { round = 4, tilt = [0, 0], q = 0, shade, dim = 0, only } = {}) => {
    let area = 0; pts.forEach(([x, y], i) => { const [a, b] = pts[(i + 1) % pts.length]; area += x * b - a * y; }); const o = area > 0 ? 1 : -1;
    g.each(Math.min(...pts.map((p) => p[0])), Math.min(...pts.map((p) => p[1])), Math.max(...pts.map((p) => p[0])), Math.max(...pts.map((p) => p[1])), (x, y) => { const px = x + 0.5, py = y + 0.5; if (!inside(pts, px, py) || (only && !only(x, y))) return; let nx = 0, ny = 0, W = 1e-6, near = 1e9;
      pts.forEach(([ax, ay], i) => { const [bx, by] = pts[(i + 1) % pts.length], l = (bx - ax) ** 2 + (by - ay) ** 2; if (!l) return; const t = clamp(((px - ax) * (bx - ax) + (py - ay) * (by - ay)) / l), d = Math.hypot(px - ax - t * (bx - ax), py - ay - t * (by - ay)); near = Math.min(near, d); const w = Math.exp(-d * 1.1) * Math.sqrt(l), s = Math.sqrt(l); nx += (o * (by - ay) / s) * w; ny += (-o * (bx - ax) / s) * w; W += w; });
      const e = clamp(1 - near / round) * 0.92, n = unit((nx / W) * e + tilt[0], (ny / W) * e + tilt[1], Math.sqrt(1 - e * e)); let v = lit(...n) - dim, R = r; if (shade) { const s = shade(v, n, x, y, near); if (Array.isArray(s)) [R, v] = s; else v = s; } g.put(x, y, R, v, q, n[0] > 0.45 && n[1] > -0.7 && near < 1.3 ? 1 : 0); });
    return g;
  };
  const quad = (a, c, b, n = 10) => Array.from({ length: n + 1 }, (_, i) => { const t = i / n, w = 1 - t; return [w * w * a[0] + 2 * w * t * c[0] + t * t * b[0], w * w * a[1] + 2 * w * t * c[1] + t * t * b[1]]; });
  const talon = (g, a, b, c, r = 1.5, R = BONE, dim = 0) => tube(g, R, [[...a, r], [...b, r * 0.8], [...c, 0.35]], { dim, sleek: 1 });

  // ---------- dragon, 104 x 124: it towers, and glares down at them ----------
  // Wing: root, elbow, wrist, finger tips in order, and where the skin meets the flank.
  const wing = (g, [root, el, wr, tips, end], skin, bone, { flip = 0, dim = 0, claw } = {}) => {
    const bow = (p, k) => [mix(wr[0], p[0], 0.5) - (p[1] - wr[1]) * k * (flip ? -1 : 1), mix(wr[1], p[1], 0.5) + (p[0] - wr[0]) * k * (flip ? -1 : 1)], pts = [root, el, wr], pull = (a, b, k) => [mix((a[0] + b[0]) / 2, wr[0], k), mix((a[1] + b[1]) / 2, wr[1], k)], all = [...tips, end]; pts.push(...quad(wr, bow(tips[0], 0.2), tips[0]).slice(1));
    for (let i = 1; i < all.length; i++) pts.push(...quad(all[i - 1], pull(all[i - 1], all[i], 0.36), all[i]).slice(1));
    const A = (p) => Math.atan2(p[1] - wr[1], p[0] - wr[0]), base = A(tips[0]), rel = (a) => { let d = a - base; while (d > Math.PI) d -= 2 * Math.PI; while (d < -Math.PI) d += 2 * Math.PI; return d; }, an = [...all.map((p) => rel(A(p))), rel(A(el))], reach = tips.map((p) => Math.hypot(p[0] - wr[0], p[1] - wr[1]));
    g.part((t) => { g.each(0, 0, g.w, g.h, (x, y) => { if (!inside(pts, x + 0.5, y + 0.5)) return; const a = rel(A([x + 0.5, y + 0.5])), d = Math.hypot(x + 0.5 - wr[0], y + 0.5 - wr[1]); let i = 0; while (i < an.length - 2 && (a - an[i]) * (a - an[i + 1]) > 0) i++;
      let s = clamp((a - an[i]) / (an[i + 1] - an[i] || 1)); if (flip) s = 1 - s; const far = clamp(d / (reach[Math.min(i, reach.length - 1)] || 40));
      // skin hangs from the fingers: dark under the bone it hangs from, brightest where it swings out again, with creases fanning from the wrist
      let v = 0.2 + 0.5 * Math.sin(clamp(s * 1.12) * Math.PI * 0.62) ** 1.6 - 0.2 * clamp((s - 0.84) / 0.16) + 0.12 * (far - 0.5); if (flip) v += 0.07 * Math.sin(s * 15 + far * 3) * clamp(far * 1.6 - 0.35);
      t.put(x, y, skin, v - dim, flip ? 0.6 : 0.4); }); }, { cast: null });
    // bones lie on top, bowed a little
    g.part((t) => { tips.forEach((p, i) => { tube(t, bone, [[...wr, 1.5], [...bow(p, i ? 0 : 0.1), 1.15], [...p, 0.55]], { dim: dim * 0.6, sleek: 1 }); }); }, { line: false, cast: [1, 1, 0.2] });
    g.part((t) => { tube(t, bone, [[...root, 3.6], [mix(root[0], el[0], 0.5), mix(root[1], el[1], 0.5), 3], [...el, 2.3]], { dim: dim * 0.6, sleek: 1 }); tube(t, bone, [[...el, 2.5], [mix(el[0], wr[0], 0.4) + (flip ? 1 : -1), mix(el[1], wr[1], 0.4), 2.1], [...wr, 1.8]], { dim: dim * 0.6, sleek: 1 }); }, { cast: [2, 2, 0.16] });
    if (claw) g.part((t) => talon(t, [wr[0], wr[1] - 1], claw[0], claw[1], 1.5, HORN, dim), { cast: null });
  };

  const dragon = ({ jaw, pitch, up, flare }) => {
    const g = new Cel(104, 124);
    if (flare) wing(g, [[56, 66], [64, 36], [82, 9], [[101, 27], [99, 48], [89, 63]], [58, 72]], FAR, FAR, { flip: 1, claw: [[83, 5], [87, 2]] });
    wing(g, flare ? [[37, 68], [23, 44], [9, 15], [[2.4, 42], [7, 80]], [33, 91]] : [[37, 68], [29, 50], [14, 27], [[3, 49], [8, 87]], [33, 95]], SKIN2, RED, { claw: flare ? [[6.8, 9], [9, 4]] : [[11.6, 21], [13.6, 16.4]] });
    // tail, with its blade
    g.part((t) => slab(t, RED, [[6, 84], [10, 91], [13, 99], [8.6, 97.5], [7, 101], [4.6, 98], [1.6, 101], [2.6, 92]], { round: 2.4 }), { cast: null });
    g.part((t) => { [[24, 109, -4], [18, 113, -4], [12, 112, -5]].forEach(([x, y, k]) => slab(t, HORN, [[x - 2, y], [x + 2.6, y], [x + k, y - 6.5]], { round: 1.6 })); }, { cast: null });
    g.part((t) => tube(t, RED, [[37, 100, 8], [28, 110, 5.6], [18, 116, 4], [9, 113, 2.9], [6, 105, 2.1], [6.6, 97, 1.3]], { q: 0.5 }), { cast: null });
    // far limbs, kept in the dark
    g.part((t) => (tube(t, FAR, [[48, 91, 7], [56, 96.4, 6.4], [64, 101, 3.8]], { dim: -0.12 }), tube(t, FAR, [[64, 101.4, 3.6], [59.6, 107, 3.4], [54, 112.4, 2.2]], { dim: -0.08 }), tube(t, FAR, [[55, 113, 2.5], [58, 117.4, 2.6], [66, 120, 2]], { dim: -0.12 })), {});
    g.part((t) => { talon(t, [66, 119], [70, 118.5], [73.5, 122.5], 1.5, HORN, 0.2); talon(t, [61, 120], [65, 119.6], [67.5, 122.6], 1.4, HORN, 0.2); }, { cast: null });
    g.part((t) => { tube(t, FAR, [[54, 68, 5], [60, 74, 4], [65, 77, 3]], { dim: -0.12 }); tube(t, FAR, [[65, 77, 2.8], [69.6, 72.6, 2.2], [73, 69, 2.6]], { dim: -0.14 }); }, {});
    g.part((t) => { talon(t, [74, 68], [79, 66], [81, 70.5], 1.3, HORN, 0.16); talon(t, [74, 67], [77.5, 62.5], [79.5, 66], 1.3, HORN, 0.16); talon(t, [73, 71], [77, 72], [77.5, 76], 1.3, HORN, 0.16); }, { cast: null });
    // blades down the spine, then neck, chest, waist and hip as one long body; its front is plated
    const S = [[47, 38 - up, 6], [37, 38.6 - up * 0.6, 6.2], [30.4, 46, 6.8], [31, 57, 8.6], [40, 69, 13.4], [43, 81, 11.6], [39, 92, 8], [37, 101, 8]], line = spline(S);
    g.part((t) => { for (const [f, h] of [[0.2, 6], [0.29, 7], [0.38, 7.5], [0.48, 8], [0.59, 8], [0.7, 7.5], [0.81, 7], [0.91, 6]]) { const i = Math.round(f * (line.length - 1)), [x, y, r] = line[i], b = line[i + 1], [tx, ty] = unit(b[0] - x, b[1] - y, 0), X = x - ty * (r - 1.4), Y = y + tx * (r - 1.4); slab(t, HORN, [[X - tx * 3, Y - ty * 3], [X + tx * 3, Y + ty * 3], [X - ty * h - tx * 3.4, Y + tx * h - ty * 3.4]], { round: 2 }); } }, { cast: null });
    g.part((t) => tube(t, RED, S, { q: 0.6, shade: (v, side, len) => { const edge = 0.14 - 0.22 * clamp((len - 26) / 12) + 2 * clamp((len - 68) / 4); if (side < edge) return v - (side > edge - 0.13 ? 0.17 : 0); const p = (len + side * 2.2) / 4.6, f = p - Math.floor(p); return [BRASS, f < 0.2 ? 0.1 : v * 0.8 + 0.2 + 0.34 * (0.62 - f)]; } }), { cast: [3, 1, 0.2] });
    // near thigh, shin and foot
    g.part((t) => { tube(t, RED, [[51.4, 101.4, 3.6], [45, 106.4, 3.9], [36.8, 111.2, 2.3]], { dim: 0.1 }); tube(t, RED, [[36.8, 111.4, 2.6], [38.6, 115.4, 2.4], [42, 118.4, 2.8]]); }, { cast: [2, 1, 0.2] });
    g.part((t) => { tube(t, RED, [[33, 85, 5], [36, 91.6, 8.6], [43, 97, 7.2], [51, 101, 4]], { q: 0.35 }); }, { cast: [3, 2, 0.26], line: (x, y) => y > 88 || x > 45 });
    g.part((t) => talon(t, [35, 113], [32.6, 114.6], [32, 118], 1.3, HORN), { cast: null });
    for (const [toe, m, e, r] of [[[[42, 116.4, 2.7], [48, 116.6, 2.5], [52, 118.6, 2.2]], [56.6, 118.4], [59.4, 122.6], 1.7], [[[37.6, 117, 2.3], [39.4, 119, 2.3], [41, 119.8, 2]], [44.6, 119.6], [47.4, 122.6], 1.7]]) { const p = toe[toe.length - 1]; g.part((t) => tube(t, RED, toe), { cast: null }); g.part((t) => talon(t, [p[0] + 1.4, p[1]], m, e, r), { cast: null }); }
    head(g, jaw, pitch, up);
    // near arm in front of the chest
    g.part((t) => tube(t, RED, [[36, 64, 3], [38.6, 71, 6.2], [39.6, 78, 4.8], [40.6, 83.6, 3.6]], { q: 0.5 }), { cast: [3, 3, 0.24], line: (x, y) => y > 68 });
    g.part((t) => tube(t, RED, [[40.6, 84, 3.6], [49, 87.4, 3.9], [59, 85.6, 2.6], [66, 83, 2.8]]), { cast: [1, 3, 0.16] });
    g.part((t) => talon(t, [38.6, 85], [36, 87], [34, 90.4], 1.5, HORN), { cast: null });
    g.part((t) => { tube(t, RED, [[67, 82, 2.2], [71, 78.6, 1.8], [74, 79.4, 1.5]]); tube(t, RED, [[67.6, 84, 2.2], [72, 84.4, 1.8], [74, 86, 1.5]]); tube(t, RED, [[65.4, 85, 2], [67, 88.6, 1.6]]); }, { cast: null });
    g.part((t) => { talon(t, [75, 79], [79, 79], [79.6, 84], 1.4); talon(t, [74.6, 86.4], [77.6, 88], [76.6, 93], 1.4); talon(t, [67.4, 89.4], [69.4, 92.6], [67.4, 96], 1.4); }, { cast: null });
    // a few scales, only where the light turns
    for (const [x, y] of [[29, 52], [33, 55], [29, 58], [34, 61], [30, 64], [33, 76], [36, 82], [33, 81], [38, 92], [43, 95], [40, 98], [35, 96], [27, 112], [21, 116], [31, 108], [47, 107]]) [[0, 0], [1, 1], [2, 1], [3, 0]].forEach(([a, b]) => g.add(x + a, y + b, -0.15));
    return g.grid();
  };

  // The head is Ember Jaw in the round: long low muzzle, one line from nose to brow to horn. Own units: jaw hinge at 0 0, snout along +x.
  function head(g, open, pitch, up) {
    const Z = 1.08, turn = (deg) => { const a = deg * Math.PI / 180, c = Math.cos(a), s = Math.sin(a); return ([x, y, ...r]) => [x * c - y * s, x * s + y * c, ...r]; }, tip = turn(pitch), low = turn(open), back = turn(-pitch), HX = 43.6, HY = 42 - up;
    const at = (p) => { const [x, y, ...r] = tip(p); return [x * Z + HX, y * Z + HY, ...r]; }, own = (x, y) => back([(x + 0.5 - HX) / Z, (y + 0.5 - HY) / Z]), U = (l) => l.map(at), J = (l) => l.map((p) => at(low(p)));
    const fang = (t, pts, M = U) => slab(t, BONE, M(pts), { round: 1.5, shade: (v) => v * 0.5 + 0.58 });
    // far horn, frills behind the jaw
    g.part((t) => tube(t, HORN, U([[6, -10, 2.4], [-3, -17, 2.1], [-11, -22.6, 1.4], [-16, -29.6, 0.4]]), { dim: 0.2, sleek: 1 }), { cast: null });
    g.part((t) => [[[-3, -5], [-1, 2], [-19, -3.4]], [[-4, 0], [0, 6], [-16, 6]], [[-2, 4], [3, 8], [-9, 13.4]]].forEach((s) => slab(t, RED, U(s), { round: 2.4, dim: 0.06 })), { cast: [1, 2, 0.24] });
    // inside of the mouth: lit by the fire in the throat
    const lipU = [[2, 1], [8, -2], [15, -3.4], [22, -4.4], [30, -4.4]], lipL = [[27.5, -0.4], [22, 2.2], [15, 3.8], [8, 4], [2, 3]], c = at(low([4.4, 1.2])), hot = clamp(open / 26, 0.35);
    g.part((t) => slab(t, MAW, [...U(lipU), ...J(lipL), ...J([[1, 4]])], { shade: (v, n, x, y) => clamp(0.4 + 0.62 * hot - Math.hypot(x + 0.5 - c[0], (y + 0.5 - c[1]) * 1.2) / 17), q: 0.6 }), { cast: null });
    if (open > 5) g.part((t) => tube(t, RED, J([[7, 3.4, 1.9], [13, 1.6, 2], [18, -0.6, 1.6], [22, -3, 0.7]]), { shade: (v, s, l) => v + 0.2 - l * 0.014 }), { cast: null, line: false });
    // lower jaw and its teeth
    const lo = open > 5 ? 1 : 0.62;
    g.part((t) => { fang(t, [[22, 2], [25.6, 1], [26, -3 * lo], [24.6, -7.6 * lo]], J); fang(t, [[17.8, 3], [20.8, 2.4], [19.8, -3.4 * lo]], J); fang(t, [[14, 3.6], [16.6, 3.2], [15.4, -1.6 * lo]], J); fang(t, [[10.4, 4], [12.8, 3.6], [11.6, -0.6 * lo]], J); }, { cast: null });
    g.part((t) => slab(t, RED, J([[-6, -2], [0, 1.8], [8, 3.4], [15, 3.2], [21, 1.6], [25.6, -0.4], [28.6, -2.4], [29, 1.4], [26, 5], [24.6, 8.6], [21.6, 6.6], [17.6, 7.8], [14, 12.6], [12.4, 8.6], [6, 9.4], [0, 9.6], [-6, 6]]), { round: 3.8, q: 0.4 }), { cast: [1, 5, 0.34] });
    // upper teeth, then skull and muzzle over their roots
    g.part((t) => { fang(t, [[25.4, -4], [29.6, -4.4], [29, 1.6], [26.6, 7]]); fang(t, [[19.6, -4], [23, -4.2], [22, 0.6], [20.2, 4.4]]); fang(t, [[15.4, -3.4], [18, -3.6], [16.2, 3]]); fang(t, [[11.6, -2.8], [14, -3], [12.2, 2.4]]); }, { cast: [1, 1, 0.1] });
    g.part((t) => slab(t, RED, U([[-10, -5], [-6, -10], [1, -13], [8, -10.6], [14, -9.2], [19, -9.6], [22.6, -12.6], [27, -13], [31, -10], [32.4, -5.6], [31, -1.4], [28.6, -3.6], [23, -3], [18, -3.4], [13, -2.4], [8, -1.2], [4, 2.6], [0, 7], [-6, 6], [-10, 1]]), { round: 3.6, q: 0.4, shade: (v, n, x, y) => { const [a, b] = own(x, y); let o = v;
      if (a > 9) { const e = -8.4 - (a > 20 ? (a - 20) * 0.22 : 0); o += b < e ? 0.1 : -0.07; if (b > -4.6 && a < 29) o += 0.12; for (const k of [15, 18.4, 21.8]) if (Math.abs(a - k - (b + 6) * 0.7) < 0.5 && b > -8 && b < -5) o -= 0.24; } return o; } }), { cast: [1, 3, 0.26] });
    // cheek: a hard bone edge from ear to lip
    g.part((t) => slab(t, RED, U([[-8, -3], [0, -4], [8, -4.4], [6, -1.4], [3.4, 3.4], [-1, 7], [-6, 6], [-9, 2]]), { round: 3 }), { line: false, cast: [1, 1, 0.2] });
    // eye: a slit of fire under the brow
    g.part((t) => slab(t, FIX("K"), U([[0, -9], [14, -6], [11, -3], [3.4, -4]])), { line: false, cast: null });
    { const [x, y] = at([6.6, -5.6]).map(Math.floor); g.ink("#F2952B", [[x - 3, y - 1, 3, 1], [x - 2, y, 6, 2]]).ink("#FFD257", [[x - 2, y, 5, 1], [x - 1, y + 1, 3, 1]]).ink("#FFF6C4", [[x - 1, y, 2, 1]]).ink("K", [[x + 1, y, 1, 2]]); }
    g.part((t) => slab(t, RED, U([[-5, -11], [1, -15.4], [3.6, -13.6], [9, -11.4], [16, -8], [17.6, -5], [12, -5.8], [6, -8], [-1, -8.4]]), { round: 2.2, shade: (v) => v + 0.06 }), { cast: [0, 1, 0.26] });
    { const [x, y] = at([28, -9]).map(Math.floor); g.ink("K", [[x - 1, y, 3, 1], [x - 2, y + 1, 2, 1]]).ink(RED.k[5], [[x - 1, y - 1, 3, 1]]); }
    // near horns: the great one, and the short one below; ringed at the root, smooth to the point
    const ring = (v, s, l) => (l > 4 && l < 20 && l % 4 < 1 && s < 0.2 ? v - 0.3 : v + 0.08);
    g.part((t) => tube(t, HORN, U([[-4, -3.6, 2], [-11, -4.6, 1.7], [-18, -7.4, 1.2], [-23, -12, 0.4]]), { sleek: 1, dim: 0.06 }), {});
    g.part((t) => tube(t, HORN, U([[0, -10.6, 3], [-9, -13.6, 2.7], [-19, -17.4, 2], [-28, -26, 0.4]]), { shade: ring, sleek: 1 }), {});
  }

  // ---------- princess, 44 x 54 ----------
  const princess = (pose) => {
    const g = new Cel(44, 54), talk = pose === "talk" || pose === "talk2", lean = pose === "lean", X = 24 + (lean ? -2 : talk ? 1 : 0), z = talk ? 1 : -1; // z: which way she faces
    // back hair, combed into locks
    const locks = (v, s, l, n, x, y) => v + 0.13 * Math.sin(x * 1.7 + y * 0.22) - 0.05;
    g.part((t) => { mass(t, HAIR, [[X, 18, 10, 10.4]]); tube(t, HAIR, [[X + 5, 18, 5], [X + 7, 27, 4.4], [X + 6, 34, 3.6], [X + 8, 39, 1]], { shade: locks }); tube(t, HAIR, [[X - 5, 20, 4], [X - 6, 28, 3.4], [X - 5, 35, 1.4]], { shade: locks, dim: 0.1 }); }, { cast: null });
    // skirt: a bell of pleats
    const pleat = (x, y) => { const f = clamp((y - 37) / 15), w = 5 + 8.4 * f ** 0.8, u = (x + 0.5 - 24) / w; return [f, u, Math.asin(clamp(u, -1, 1)) * 5.2 + z * 0.5]; };
    g.part((t) => g.each(8, 37, 40, 53, (x, y) => { const [f, u, p] = pleat(x, y); if (Math.abs(u) > 1) return; const hem = 51.2 + (1 - u * u) * 1.2; if (y > hem) return; const fold = Math.cos(p), v = 0.56 - 0.3 * u + (0.14 + 0.22 * f) * Math.sin(p + 0.9) - 0.1 * f; t.put(x, y, y > hem - 2 ? BRASS : GOWN, y > hem - 2 ? v + 0.1 : v, 0.3, u > 0.86 ? 1 : 0); }), { cast: null });
    // bodice and girdle
    g.part((t) => slab(t, GOWN, [[X - 5.6, 28], [X + 5.6, 28], [X + 5, 33], [29, 39], [19, 39], [X - 5, 33]], { round: 5, q: 0.3 }), { cast: null });
    g.part((t) => { g.each(18, 37, 29, 39, (x, y) => t.put(x, y, BRASS, 0.86 - (x - 18) * 0.055 - (y === 39 ? 0.25 : 0))); }, { cast: [0, 2, 0.2], line: false });
    g.part((t) => slab(t, CREAM, [[X - 4, 28], [X + 4, 28], [X + z, 33]], { round: 2 }), { cast: null, line: false });
    const sleeve = (pts) => g.part((t) => tube(t, GOWN, pts, { shade: (v, s, l) => v + (l % 4 < 1 && l > 3 ? -0.12 : 0.05) }), {}), hand = (pts) => g.part((t) => pts.forEach((p) => tube(t, SKIN, p)), { cast: null });
    if (!talk) { sleeve([[X + 5, 31, 3.2], [34, 36, 2.6], [31, 41, 2.2]]); hand([[[30, 43, 1.7], [28, 44, 1.4]]]); }
    // neck, face
    g.part((t) => tube(t, SKIN, [[X, 24, 2.4], [X, 29, 2.4]], { dim: 0.24 }), { line: false, cast: null });
    g.part((t) => mass(t, SKIN, [[X + z * 0.6, 17.6, 7.6, 7], [X + z * 1.2, 21, 5.6, 5.2]], { shade: (v) => v * 0.62 + 0.36 }), { cast: [0, 2, 0.2] });
    face(g, X + (talk ? 0 : 1), pose);
    // fringe, parted, then the crown
    g.part((t) => { const f = z; tube(t, HAIR, [[X + f * 2, 11, 2.6], [X - f * 5, 11.6, 2.4], [X - f * 8.8, 17, 1.7], [X - f * 9.4, 24, 1]], { shade: locks, dim: -0.14 }); tube(t, HAIR, [[X + f * 2, 11, 2.4], [X + f * 7, 12.4, 1.8], [X + f * 8.8, 17, 1.1], [X + f * 9, 21, 0.6]], { shade: locks, dim: -0.1 }); }, { cast: [0, 1, 0.14] });
    g.part((t) => g.each(X - 7, 2, X + 7, 12, (x, y) => { const u = (x + 0.5 - X) / 6.5; if (Math.abs(u) > 1) return; const top = [3, 5, 7, 7, 5, 2, 2, 5, 7, 7, 5, 3][clamp(x - X + 6, 0, 11)], bot = 10 + Math.sqrt(1 - u * u) * 1.4; if (y < top || y > bot) return; t.put(x, y, BRASS, 0.78 - 0.42 * u - (y > bot - 1 ? 0.3 : 0) + (y > bot - 3 && y <= bot - 2 ? 0.2 : 0)); }), { cast: [0, 1, 0.12] });
    g.ink("#C32A1C", [[X - 1, 7, 2, 2]]).ink("#FF9A6A", [[X - 1, 7]]).ink("#FFFDF2", [[X - 6, 3], [X - 1, 2], [X - 4, 9, 2, 1]]);
    // the ear
    const ex = X - (talk ? 9.4 : 10), ey = 18, rx = lean ? 6.6 : talk ? 5.1 : 5.8, ry = lean ? 8.8 : talk ? 6.9 : 8;
    const shape = (k, ox = 0, oy = 0) => { const p = (u, v) => [ex + ox + u * rx * k, ey + oy + v * ry * k]; return [...quad(p(0.9, -0.35), p(0.7, -1.05), p(-0.1, -1)), ...quad(p(-0.1, -1), p(-1.1, -0.9), p(-1, -0.2)), ...quad(p(-1, -0.2), p(-0.9, 0.35), p(-0.45, 0.6)), ...quad(p(-0.45, 0.6), p(-0.3, 1.05), p(0.2, 1)), ...quad(p(0.2, 1), p(0.7, 0.9), p(0.8, 0.3))]; };
    g.part((t) => { slab(t, SKIN, shape(1), { round: 2.6, shade: (v) => v + 0.1 }); slab(t, SKIN, shape(0.66, 0.7, -0.8), { round: 3.4, shade: (v, n) => lit(-n[0], -n[1], n[2]) * 0.72 - 0.08 }); slab(t, SKIN, shape(0.34, 1.5, 0.4), { shade: () => 0.06 }); tube(t, SKIN, [[ex + rx * 0.1, ey - ry * 0.5, 0.9], [ex - rx * 0.3, ey - ry * 0.1, 1], [ex - rx * 0.05, ey + ry * 0.42, 0.9]], { shade: (v) => v + 0.12 }); }, { cast: [2, 1, 0.16] });
    // arms in front
    if (talk) { const y2 = pose === "talk2" ? 27 : 30;
      sleeve([[X - 5, 31, 3.2], [14, 39, 2.7], [10, 36, 2.2]]);
      ["..aaa......", ".aeeda.....", ".aeeeca....", "..aeedca...", "..aeeddaaa.", "...aeedddca", "...aedaaaab", "...aeeddddcL", "...aedaaaabL", "...aeddddcbL", "....accccbL.", ".....LLLLL.."].forEach((r, y) => [...r].forEach((c, x) => { if (c !== ".") g.put(x + 2, y + 25, FIX(c === "L" ? SKIN.line : SKIN.k["abcde".indexOf(c)])); })); // a fist, the thumb jerked back over the shoulder
     
      sleeve([[X + 5, 31, 3.2], [33, 36, 2.5], [37, y2 + 4, 2.1]]); hand([[[38, y2 + 1, 1.8], [39, y2, 1.7]], [[39.6, y2 - 1, 0.8], [41.6, y2 - 3, 0.7]]]);
    } else { sleeve([[X - 5, 32, 3.2], [ex - 1, 39, 2.7], [ex - 3.4, ey + ry + 5, 2.2]]); hand([[[ex - 2.6, ey + ry + 2, 1.9], [ex - rx * 0.7, ey + ry * 0.72, 1.7]], [[ex - rx * 0.75, ey + ry * 0.8, 1.2], [ex - rx - 0.6, ey + ry * 0.1, 0.9]]]); }
    return g.grid();
  };
  function face(g, X, pose) {
    const k = HAIR.line, e = (c, l) => g.ink(c, l.map(([x, y, ...r]) => [X + x, y, ...r])), eye = (x, look) => { e(k, [[x, 16, 3, 1], [x, 17, 3, 3]]); e("W", [[x, 17, 3, 3]]); e("#3B5A34", [[x + look, 17, 2, 3]]); e("#1C0B0A", [[x + look, 18, 2, 1]]); e(k, [[x, 16, 3, 1]]); };
    if (pose === "lean") { e(k, [[-5, 19, 3, 1], [-6, 18], [1, 19, 3, 1], [4, 18]]); e(HAIR.k[1], [[-5, 15, 3, 1], [0, 14, 3, 1]]); e("#7C2A22", [[-2, 23, 2, 2]]); e("#F0997A", [[2, 21, 3, 1]]); }
    else if (pose === "listen") { for (const x of [-4, 2]) { eye(x, 0); e("W", [[x + 1, 17, 2, 3]]); e("#3B5A34", [[x + 1, 17, 1, 3]]); e("#1C0B0A", [[x, 17, 1, 3]]); } e(HAIR.k[0], [[-4, 14, 2, 1], [-2, 15, 2, 1], [2, 14], [3, 13, 3, 1]]); e("#9A3F34", [[-3, 24, 3, 1]]); e("#F0997A", [[2, 21, 3, 1]]); }
    else { eye(-3, 1); eye(3, 1); e(HAIR.k[1], [[-3, 14, 3, 1], [3, 14, 3, 1]]); e("#F0997A", [[-4, 21, 3, 1]]); if (pose === "talk") { e("#5A1418", [[1, 23, 4, 3]]); e("W", [[1, 23, 4, 1]]); e("#D9543F", [[2, 25, 2, 1]]); } else e("#5A1418", [[2, 24, 3, 1]]); }
  }

  // ---------- knight, 40 x 58 ----------
  const knight = (pose) => {
    const g = new Cel(40, 58), alarm = pose === "alarm", j = alarm ? -1 : 0, T = 6 + j;
    // spear
    g.part((t) => g.each(34, 10, 35, 56, (x, y) => t.put(x, y, WOOD, (x === 34 ? 0.8 : 0.42) - (y % 9 === 4 ? 0.2 : 0))), { cast: null });
    g.part((t) => slab(t, BLADE, [[34, 2], [36, 2], [38, 7], [36, 12], [34, 12], [32, 7]], { shade: (v, n, x, y) => (x < 35 ? 0.82 : 0.38) + (y < 5 ? 0.1 : 0) }), { cast: null });
    // legs
    for (const x of [24.5, 15]) g.part((t) => { tube(t, BLADE, [[x, 43, 3.1], [x - 0.3, 53, 2.7]], { shade: (v, s, l) => (l > 4 && l < 5.4 ? v - 0.26 : v) }); mass(t, BLADE, [[x - 1.6, 55, 4.4, 2.2]]); }, {});
    // tabard
    g.part((t) => g.each(8, 27, 32, 50, (x, y) => { const f = clamp((y - 27) / 23), w = y < 39 ? 9.4 - 1.6 * clamp((y - 30) / 9) : 7.8 + 2.4 * clamp((y - 39) / 11), u = (x + 0.5 - 20) / w; if (Math.abs(u) > 1) return; const p = u * 5.4, hem = 48.6 + 0.8 * Math.cos(p); if (y > hem) return; const fold = y > 40 ? 0.17 * Math.sin(p + 0.7) : 0; t.put(x, y, y > hem - 1 ? BRASS : BLUE, 0.52 - 0.34 * u + fold - (y > 40 && y < 42 ? 0.15 : 0), 0.4, u > 0.84 ? 1 : 0); }), { cast: [1, 2, 0.24] });
    g.part((t) => g.each(12, 38, 27, 39, (x, y) => t.put(x, y, BRASS, 0.9 - (x - 12) * 0.045 - (y > 38 ? 0.22 : 0))), { cast: null });
    // spear arm: gauntlet on the shaft, then elbow, then a ridged pauldron over both
    g.part((t) => tube(t, BLADE, [[30, 40, 2.6], [35, 36, 2.2]]), {});
    g.part((t) => { mass(t, BLADE, [[35, 35, 2.9, 3]]); }, { cast: null }); g.ink(STEEL.k[1], [[33, 35, 4, 1]]);
    g.part((t) => tube(t, BLADE, [[29, 33 + j, 3], [30, 40, 2.8]]), {});
    g.part((t) => mass(t, STEEL, [[28.4, 31 + j, 5.4, 4.8, 15]], { dim: -0.1, shade: (v, n) => (n[1] > 0.5 ? v + 0.2 : v) }), { cast: [1, 2, 0.3] });
    // plume, in three layers
    const pl = alarm ? [[[20, 7, 2], [25, 4.8, 2.6], [30, 7, 2], [31, 13, 0.5]], [[20, 8, 2], [25, 7, 2.4], [28.4, 12, 0.6]]] : [[[20, 8, 2], [25, 5, 2.8], [30.4, 9, 2.2], [31, 18, 0.5]], [[20, 9, 2], [26, 8.4, 2.6], [29.6, 17, 0.6]]];
    pl.forEach((p, i) => g.part((t) => tube(t, RED, p, { dim: i ? -0.12 : 0 }), { cast: [1, 1, 0.15] }));
    // helm: a barrel turned to the left, its ridge in brass
    g.part((t) => g.each(8, T, 30, 24 + T, (x, y) => { const Y = y + 0.5 - T, dome = Y < 11, w = 9.8 * (dome ? Math.sqrt(1 - ((11 - Y) / 11) ** 2) : 1 - 0.012 * (Y - 11)), u = (x + 0.5 - 19) / w; if (Math.abs(u) > 1) return; const ny = dome ? -(11 - Y) / 11 : 0.05, n = unit(u, ny, Math.sqrt(Math.max(0, 1 - u * u - ny * ny * 0.6))); let v = lit(...n) ** 1.2 * 0.98; if (Y > 22) v -= 0.2; t.put(x, y, STEEL, v, 0.5, u > 0.8 ? 1 : 0); }), { cast: [1, 3, 0.3] });
    g.part((t) => g.each(13, T, 15, T + 23, (x, y) => { const Y = y - T, bx = 14 + Math.max(0, 5 - Y * 1.1) * 0.8; if (Math.abs(x - bx) > 1 || (Y > 10 && Y < 17)) return; t.put(x, y, BRASS, x < bx ? 0.9 : 0.5); }), { line: false, cast: null });
    g.ink("K", [[8, T + 11, 17, alarm ? 7 : 5]]).ink(STEEL.k[5], [[9, T + 10, 14, 1]]).ink(STEEL.k[1], [[9, T + (alarm ? 18 : 16), 15, 1]]);
    for (const y of [19, 21]) g.ink("K", [[10, y + T], [12, y + T], [17, y + T], [19, y + T], [21, y + T]]);
    if (alarm) g.ink("W", [[9, T + 11, 5, 6], [17, T + 11, 5, 6]]).ink("K", [[11, T + 13, 2, 2], [18, T + 13, 2, 2]]); else g.ink("W", [[10, T + 12, 3, 2], [17, T + 12, 3, 2]]).ink("K", [[10, T + 12, 1, 2], [17, T + 12, 1, 2]]);
    if (alarm) for (const [x, y] of [[4, 7], [2, 13], [32, 18]]) g.ink("#8FC4D8", [[x, y], [x - 1, y + 1, 2, 2]]).ink("#E8FAFF", [[x - 1, y + 1]]);
    // shield: thick, turned a little, brass bound
    const q = alarm ? -4 : 0, sh = (k, o = 0) => [[1, 30], [9, 28.6], [18, 30], [18, 40], [15, 46.6], [9.6, 51.6], [4, 46.6], [1, 40]].map(([x, y]) => [10.5 + (x - 9.5) * k + o, 39 + (y - 39) * k + q]);
    g.part((t) => { slab(t, BRASS, sh(1, 1.6), { shade: () => 0.18 }); slab(t, BRASS, sh(1), { round: 2.2, shade: (v) => v + 0.06 }); }, { cast: [2, 2, 0.26] });
    g.part((t) => { slab(t, CREAM, sh(0.76), { round: 7, q: 0.4, shade: (v, n, x) => 0.98 - (x - 3) * 0.04 }); g.each(0, 0, 40, 58, (x, y) => { if (!t.at(x, y)) return; const d = y - q - (35 + Math.abs(x + 0.5 - 10.5) * 0.85); if (d >= 0 && d < 4.4) t.put(x, y, d < 1 || d >= 3.4 ? BRASS : RED, d < 1 ? 0.75 : d >= 3.4 ? 0.3 : 0.72 - (x - 3) * 0.028); }); }, { cast: null });
    return g.grid();
  };

  // ---------- shadows, falling right and toward us ----------
  const shadow = () => { const g = new Grid(160, 12), A = key("#060201e0"), B = key("#080302b8"), C = key("#0c050380");
    // [feet x, half width of the core, length of the cast]: a dark core under the feet, then a long tail leaning right and back
    const list = [[42, 31, 48], [102, 16, 25], [140, 15, 20]];
    for (let y = 0; y < 12; y++) for (let x = 0; x < 160; x++) { let m = 0; for (const [cx, w, l] of list) { const X = x + 0.5 - cx, Y = y + 0.5 - 9.4, core = 1.25 - (X / w) ** 2 - (Y / 3) ** 2, t = clamp((X + w * 0.5) / (l + w * 0.5)), mid = 0.6 - t * 5.6, tail = X < -w * 0.5 ? 0 : (1 - (Math.abs(Y - mid) / (4.6 - t * 1.4)) ** 2) * (1.15 - t * 0.8) * (t < 1 ? 1 : 0); m = Math.max(m, core, tail); }
      if (m <= 0) continue; const b = BAYER[y & 3][x & 3] + 0.5; if (m * 2.6 > b) g.set(x, y, m > 0.75 + b * 0.3 ? A : m > 0.3 + b * 0.3 ? B : C); } return g; };

  // poses: dragon rest | half | roarA | roarB | open; princess listen | lean | talk | talk2; knight calm | alarm
  const D = { rest: { jaw: -3, pitch: 9, up: 0 }, half: { jaw: 14, pitch: 6, up: 0, flare: 1 }, roarA: { jaw: 34, pitch: 4, up: 1, flare: 1 }, roarB: { jaw: 30, pitch: 4, up: 0, flare: 1 }, open: { jaw: 28, pitch: 6, up: 0 } };
  window.RoarSprites = { P, dragon: (pose) => dragon(D[pose]), princess, knight, shadow };
})();
