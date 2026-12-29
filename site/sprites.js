// The skit's three characters, version 3: a four-legged dragon, a princess, a knight, and the shadows they cast. Pure drawing. Needs art.js.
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
    constructor(w, h, ox = 0) { this.w = w; this.h = h; this.ox = ox; this.r = new Array(w * h).fill(null); this.v = new Float32Array(w * h); this.q = new Float32Array(w * h); this.e = new Uint8Array(w * h); this.b = [w, h, -1, -1]; }
    at(x, y) { return x < 0 || y < 0 || x >= this.w || y >= this.h ? null : this.r[y * this.w + x]; }
    put(x, y, r, v = 0, q = 0, e = 0) { x += this.ox; if (x < 0 || y < 0 || x >= this.w || y >= this.h) return; const i = y * this.w + x, b = this.b; if (x < b[0]) b[0] = x; if (x > b[2]) b[2] = x; if (y < b[1]) b[1] = y; if (y > b[3]) b[3] = y; this.r[i] = r; this.v[i] = v; this.q[i] = q; this.e[i] = e; }
    add(x, y, d) { if (this.at(x, y)) this.v[y * this.w + x] += d; }
    each(x0, y0, x1, y1, f) { for (let y = Math.max(0, Math.floor(y0)); y <= Math.min(this.h - 1, y1); y++) for (let x = Math.max(0, Math.floor(x0)); x <= Math.min(this.w - 1, x1); x++) f(x, y); }
    ink(c, list) { list.forEach(([x, y, w = 1, h = 1]) => { for (let j = 0; j < h; j++) for (let i = 0; i < w; i++) this.put(x + i, y + j, FIX(c)); }); return this; }
    // Draw a part on its own layer, drop its shadow on what lies behind, line it, stamp it.
    part(draw, { cast = [2, 2, 0.2], line = true, melt } = {}) {
      const { w, h, ox } = this, t = (this.layer ||= new Cel(w, h)); t.ox = ox; draw(t); this.ox = 0; const [a, b, c, d] = t.b; if (c < 0) { this.ox = ox; return this; }
      const m = cast ? Math.max(1, cast[0], cast[1]) : 1, box = (f) => this.each(a - 1, b - 1, c + m, d + m, f);
      if (cast) box((x, y) => { const o = this.at(x, y); if (o && !o.fix && !t.at(x, y) && (t.at(x - cast[0], y - cast[1]) || t.at(x - 1, y - 1))) this.v[y * w + x] -= cast[2]; });
      if (line) box((x, y) => { if (t.at(x, y) || (line.call && !line(x, y))) return; const R = t.at(x + 1, y), L = t.at(x - 1, y), D = t.at(x, y + 1), U = t.at(x, y - 1), n = R || D || L || U; if (!n) return;
        this.put(x, y, FIX((D || R) && !L && !U && !n.fix ? n.k[n.soft ?? 1] : n.line || "K")); }); // lit edges get a coloured line, shaded ones the dark one
      if (melt) box((x, y) => { const i = y * w + x, r = t.r[i], n = r && melt(x, y); if (!n || this.r[i] !== r) return; let near = n + 1; for (let q = -n; q <= n; q++) for (let p = -n; p <= n; p++) if (!t.at(x + p, y + q)) near = Math.min(near, Math.hypot(p, q)); t.v[i] = mix(this.v[i], t.v[i], clamp((near - 0.5) / n)); });
      box((x, y) => { const i = y * w + x; if (!t.r[i]) return; this.put(x, y, t.r[i], t.v[i], t.q[i], t.e[i]); t.r[i] = null; });
      t.b = [w, h, -1, -1]; this.ox = ox; return this;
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
    const N = s.length, fx = Float64Array.from(s, (p) => p[0]), fy = Float64Array.from(s, (p) => p[1]), fr = Float64Array.from(s, (p) => p[2]);
    g.each(x0, y0, x1, y1, (x, y) => { let best = -1, B, X, Y; for (let i = 0; i < N; i++) { const r = fr[i], ax = x + 0.5 - fx[i], ay = y + 0.5 - fy[i]; if (ax > r || ax < -r || ay > r || ay < -r) continue; const dx = ax / r, dy = ay / r, d = 1 - dx * dx - dy * dy; if (d < 0) continue; const z = r * Math.sqrt(d); if (z > best) { best = z; B = s[i]; X = dx; Y = dy; } }
      if (!B) return; let n = [X, Y, best / B[2]]; if (sleek) { const s = X * B[3] + Y * B[4]; n = [B[3] * s, B[4] * s, Math.sqrt(Math.max(0, 1 - s * s))]; } // lit across its width only: clean streaks along horns and bones
      let v = lit(...n) - dim, R = r, Q = q; if (shade) { const o = shade(v, X * B[3] + Y * B[4], B[5], n, x, y); if (o === null) return; if (Array.isArray(o)) [R, v, Q = q] = o; else v = o; }
      g.put(x, y, R, v, Q, n[0] > 0.5 && n[1] > -0.75 ? 1 : 0); });
    return g;
  };
  // Muscle: ellipsoids [x, y, rx, ry, turn] melted together.
  const mass = (g, r, list, { q = 0, shade, dim = 0 } = {}) => { const L = list.map(([x, y, a, b, t = 0]) => [x, y, a, b, Math.cos(t * Math.PI / 180), Math.sin(t * Math.PI / 180)]), m = Math.max(...list.map((e) => Math.max(e[2], e[3])));
    g.each(Math.min(...list.map((e) => e[0])) - m, Math.min(...list.map((e) => e[1])) - m, Math.max(...list.map((e) => e[0])) + m, Math.max(...list.map((e) => e[1])) + m, (x, y) => { let n = [0, 0, 0], W = 0; for (const [cx, cy, a, b, c, s] of L) { const dx = x + 0.5 - cx, dy = y + 0.5 - cy, u = (dx * c + dy * s) / a, v = (dy * c - dx * s) / b, d = 1 - u * u - v * v; if (d < 0) continue; const z = Math.sqrt(d), w = Math.exp(z * Math.min(a, b) * 0.9), k = unit((u * c) / a - (v * s) / b, (u * s) / a + (v * c) / b, z / Math.min(a, b)); n = n.map((o, i) => o + k[i] * w); W += w; }
      if (!W) return; n = unit(...n); let v = lit(...n) - dim; if (shade) v = shade(v, n, x, y); g.put(x, y, r, v, q, n[0] > 0.5 && n[1] > -0.75 ? 1 : 0); }); return g; };
  // A flat shape with rounded or bevelled edges: `round` is how deep the edge turns, `tilt` leans the whole face.
  const inside = (pts, px, py) => { let c = false; for (let i = 0, j = pts.length - 1; i < pts.length; j = i++) { const [xi, yi] = pts[i], [xj, yj] = pts[j]; if (yi > py !== yj > py && px < ((xj - xi) * (py - yi)) / (yj - yi) + xi) c = !c; } return c; };
  const slab = (g, r, pts, { round = 4, tilt = [0, 0], q = 0, shade, dim = 0, only } = {}) => {
    let area = 0; pts.forEach(([x, y], i) => { const [a, b] = pts[(i + 1) % pts.length]; area += x * b - a * y; }); const o = area > 0 ? 1 : -1, E = pts.map(([ax, ay], i) => { const [bx, by] = pts[(i + 1) % pts.length], l = (bx - ax) ** 2 + (by - ay) ** 2, s = Math.sqrt(l); return [ax, ay, bx - ax, by - ay, l, s, o * (by - ay) / s, -o * (bx - ax) / s]; }).filter((e) => e[4]);
    g.each(Math.min(...pts.map((p) => p[0])), Math.min(...pts.map((p) => p[1])), Math.max(...pts.map((p) => p[0])), Math.max(...pts.map((p) => p[1])), (x, y) => { const px = x + 0.5, py = y + 0.5; if (!inside(pts, px, py) || (only && !only(x, y))) return; let nx = 0, ny = 0, W = 1e-6, near = 1e9;
      for (let i = 0; i < E.length; i++) { const e = E[i], ax = px - e[0], ay = py - e[1]; let t = (ax * e[2] + ay * e[3]) / e[4]; t = t < 0 ? 0 : t > 1 ? 1 : t; const p = ax - t * e[2], q = ay - t * e[3], d = Math.sqrt(p * p + q * q), w = Math.exp(-d * 1.1) * e[5]; if (d < near) near = d; nx += e[6] * w; ny += e[7] * w; W += w; }
      const e = clamp(1 - near / round) * 0.92, n = unit((nx / W) * e + tilt[0], (ny / W) * e + tilt[1], Math.sqrt(1 - e * e)); let v = lit(...n) - dim, R = r; if (shade) { const s = shade(v, n, x, y, near); if (Array.isArray(s)) [R, v] = s; else v = s; } g.put(x, y, R, v, q, n[0] > 0.45 && n[1] > -0.7 && near < 1.3 ? 1 : 0); });
    return g;
  };
  const quad = (a, c, b, n = 10) => Array.from({ length: n + 1 }, (_, i) => { const t = i / n, w = 1 - t; return [w * w * a[0] + 2 * w * t * c[0] + t * t * b[0], w * w * a[1] + 2 * w * t * c[1] + t * t * b[1]]; });
  const talon = (g, a, b, c, r = 1.5, R = BONE, dim = 0) => tube(g, R, [[...a, r], [...b, r * 0.8], [...c, 0.35]], { dim, sleek: 1 });

  // ---------- dragon, 182 x 128, on four legs, facing right: it towers, and glares down at them ----------
  // Wing: root on the shoulder blade, elbow, wrist, finger tips in order, and where the skin meets the flank.
  const wing = (g, { root, el, wr, tips, end, claw }, skin, bone, { flip = 0, dim = 0 } = {}) => {
    const F = flip ? -1 : 1, bow = (p, k) => [mix(wr[0], p[0], 0.5) - (p[1] - wr[1]) * k * F, mix(wr[1], p[1], 0.5) + (p[0] - wr[0]) * k * F], pull = (a, b, k) => [mix((a[0] + b[0]) / 2, wr[0], k), mix((a[1] + b[1]) / 2, wr[1], k)], all = [...tips, end], edge = [], lead = quad(wr, bow(tips[0], 0.25), tips[0]);
    for (let i = 1; i < all.length; i++) edge.push(...quad(all[i - 1], pull(all[i - 1], all[i], 0.3), all[i]));
    const pts = [root, el, wr, ...lead.slice(1), ...edge, ...quad(end, [mix(end[0], root[0], 0.5), mix(end[1], root[1], 0.5) - 6], root)], A = (p) => Math.atan2(p[1] - wr[1], p[0] - wr[0]), base = A(tips[0]), rel = (a) => { let d = a - base; while (d > Math.PI) d -= 2 * Math.PI; while (d < -Math.PI) d += 2 * Math.PI; return d; }, an = [...all.map((p) => rel(A(p))), rel(A(el))], reach = all.map((p) => Math.hypot(p[0] - wr[0], p[1] - wr[1]));
    g.part((t) => g.each(Math.min(...pts.map((p) => p[0])), Math.min(...pts.map((p) => p[1])), Math.max(...pts.map((p) => p[0])), Math.max(...pts.map((p) => p[1])), (x, y) => { const px = x + 0.5, py = y + 0.5; if (!inside(pts, px, py)) return; const a = rel(A([px, py])), d = Math.hypot(px - wr[0], py - wr[1]); let i = 0; while (i < an.length - 2 && (a - an[i]) * (a - an[i + 1]) > 0) i++;
      let s = clamp((a - an[i]) / (an[i + 1] - an[i] || 1)); const o = s; if (flip) s = 1 - s; const far = clamp(d / (reach[Math.min(i, reach.length - 1)] || 40)); let hem = 99; for (const [ex, ey] of edge) hem = Math.min(hem, Math.hypot(ex - px, ey - py));
      // skin hangs from the fingers: dark under the bone it hangs from, brightest where it swings out again; creases fan from the wrist, light glows through near the hem
      let v = 0.17 + 0.44 * Math.sin(clamp(s * 1.12) * Math.PI * 0.62) ** 1.5 - 0.2 * clamp((s - 0.86) / 0.14) + 0.14 * (far - 0.5);
      v += 0.09 * Math.sin(s * 17 + far * 3.4 + i) * clamp(far * 1.7 - 0.4) + 0.17 * clamp(1 - hem / 9) * clamp(o * 5) * clamp((1 - o) * 5);
      // veins: thin forks leaving the finger, bending to the hem
      const w = o * (4 + i) + far * 1.4; if (far > 0.34 && Math.abs(((far * 5.2 + o * 2.4 + i * 0.37) % 1) - 0.5) < 0.035 + 0.02 * (1 - far) && o > 0.12 && o < 0.62) v -= 0.13;
      t.put(x, y, skin, v - dim, 0.5); }), { cast: null });
    g.part((t) => tips.forEach((p, i) => { const b = i ? 0.05 : 0.12; tube(t, bone, [[...wr, 2], [...bow(p, b), 1.5], [...p, 0.55]], { dim: dim * 0.6, sleek: 1 }); }), { line: false, cast: [1, 2, 0.2] });
    if (!flip) tips.forEach((p, i) => { if (!i) return; const [x, y] = bow(p, i ? 0.05 : 0.12); g.part((t) => mass(t, bone, [[x, y, 2, 1.9]], { dim: dim * 0.6 - 0.04 }), { line: false, cast: null }); }); // knuckles
    const on = (a, b, k, o) => { const [nx, ny] = unit(b[1] - a[1], a[0] - b[0], 0); return [mix(a[0], b[0], k) + nx * o * F, mix(a[1], b[1], k) + ny * o * F]; };
    g.part((t) => tube(t, bone, [[...root, 7], [...on(root, el, 0.3, 1.6), 6], [...on(root, el, 0.66, 1.4), 4], [...on(root, el, 0.86, 0.4), 3.5], [...el, 4.2]], { dim: dim * 0.6, q: 0.5 }), { cast: [2, 3, 0.18] });
    g.part((t) => { tube(t, bone, [[...el, 4.2], [...on(el, wr, 0.2, 1), 3.9], [...on(el, wr, 0.5, 1.8), 2.7], [...on(el, wr, 0.82, 0.8), 2], [...wr, 3]], { dim: dim * 0.6, q: 0.4 }); }, { cast: [2, 2, 0.16], line: (x, y) => Math.hypot(x - el[0], y - el[1]) > 5.4 || y < el[1] });
    crease(g, [on(root, el, 0.2, -1.6), on(root, el, 0.55, -0.6), on(root, el, 0.8, 0)], bone, 0.14); crease(g, [on(el, wr, 0.1, 0.6), on(el, wr, 0.4, 2), on(el, wr, 0.62, 2)], bone, 0.14);
    g.part((t) => talon(t, [wr[0], wr[1] - 1.4], claw[0], claw[1], 1.8, HORN, dim), { cast: null });
  };
  // Three toes and their hooks, far one first. x, y: the ankle's foot.
  const paw = (g, R, C, x, y, o = {}) => {
    const T = [[[[x + 2, y - 4.6, 3.2], [x + 8.6, y - 4.4, 3.1], [x + 12.8, y - 1.2, 2.6]], [x + 16.6, y - 1.6], [x + 18.6, y + 3.4]], [[[x, y - 3.4, 3.4], [x + 5, y - 3, 3.3], [x + 8.6, y - 0.1, 2.8]], [x + 12.4, y - 0.4], [x + 14.2, y + 4.2]], [[[x - 2.4, y - 2, 3.5], [x + 0.6, y - 1.2, 3.3], [x + 3.4, y + 1.2, 2.8]], [x + 7, y + 0.8], [x + 8.6, y + 4.9]]];
    for (const [toe, m, e] of T) { const p = toe[2]; g.part((t) => tube(t, R, toe, { dim: o.dim || 0, q: 0.2 }), { cast: [2, 1, 0.16] }); g.part((t) => talon(t, [p[0] + 1.6, p[1] - 0.2], m, e, 1.7, C, o.far ? 0.22 : 0), { cast: null }); }
  };
  // Scales: small lit cups with a shaded lower lip, laid in offset rows inside an ellipse and thinned toward its edge.
  const scales = (g, [cx, cy, a, b], turn, R, k = 0.13) => { const c = Math.cos(turn), s = Math.sin(turn); for (let j = -9; j <= 9; j++) for (let i = -9; i <= 9; i++) { const u = (i + (j & 1) / 2) * 5.4, v = j * 3.7, x = Math.round(cx + u * c - v * s), y = Math.round(cy + u * s + v * c), d = ((x - cx) / a) ** 2 + ((y - cy) / b) ** 2; if (d > 1) continue; const f = k * (1.15 - d * 0.6);
      for (const [p, q, w] of [[0, 0, -1], [1, 1, -1], [2, 1, -1], [3, 0, -1], [1, 0, 0.7], [2, 0, 0.7]]) if (g.at(x + p, y + q) === R) g.add(x + p, y + q, w * f); } };

  // A fold between muscles: a dark thread with a lit lip under it.
  const crease = (g, pts, R, k = 0.2) => { const seen = {}; for (const [px, py] of spline(pts.map((p) => [...p, 1]))) { const x = Math.round(px), y = Math.round(py); if (seen[x + "," + y]) continue; seen[x + "," + y] = 1; if (g.at(x, y) === R) g.add(x, y, -k); if (g.at(x, y + 1) === R && !seen[x + "," + (y + 1)]) g.add(x + 1, y + 1, k * 0.5); } };

  // tail, back, ribs, neck, skull: one line of [x, y, radius]
  const SPINE = [[6.4, 85, 1.7], [7.6, 97, 3.2], [15.6, 104, 4.8], [26, 98.6, 7.4], [36, 90, 10], [47, 81.6, 12], [62, 80.6, 12.4], [80, 83.6, 13], [97, 86, 15.4], [111, 84.6, 16], [119, 71, 11.8], [112, 58.6, 9.8], [109.6, 50, 9], [117, 45, 7.4]];
  const FOLDED = { root: [97, 70], el: [71, 55], wr: [75, 25], tips: [[33, 34], [14, 55], [22, 78]], end: [57, 80], claw: [[75, 18], [77.4, 13]] };
  const FLARED = { root: [97, 70], el: [72, 47], wr: [73, 15], tips: [[25, 11], [3, 30], [9, 60]], end: [54, 78], claw: [[73.6, 7.4], [77, 2.4]] };
  const FARWING = { root: [112, 66], el: [126, 34], wr: [140, 9], tips: [[179, 8], [180, 36], [166, 60]], end: [124, 80], claw: [[140.6, 4.6], [143.6, 2]] };
  // jaw and pitch in degrees; go: how far the head lunges
  const D = { rest: { jaw: -3, pitch: 23 }, half: { jaw: 14, pitch: 19, go: 2, flare: 1 }, roarA: { jaw: 35, pitch: 14, up: 1, go: 4, flare: 1 }, roarB: { jaw: 31, pitch: 15, go: 4, flare: 1 }, open: { jaw: 28, pitch: 19 } };
  const Z = 1.26, HEAD = [118, 46.4], GROUND = 122.4, turn = (deg) => { const a = deg * Math.PI / 180, c = Math.cos(a), s = Math.sin(a); return ([x, y, ...r]) => [x * c - y * s, x * s + y * c, ...r]; };
  const dragon = (pose) => {
    const { jaw, pitch, up = 0, go = 0, flare } = D[pose], g = new Cel(182, 128), S = SPINE.map(([x, y, r], i) => [x + go * clamp((i - 9) / 3), y - (i > 11 ? up : 0), r]);
    if (flare) wing(g, FARWING, FAR, FAR, { flip: 1, dim: -0.02 });
    // far legs, kept in the dark
    g.part((t) => { tube(t, FAR, [[58, 84, 11], [69, 91, 8.6], [74, 99, 5.8]], { dim: -0.1, q: 0.4 }); tube(t, FAR, [[74, 99, 5.6], [67, 106, 4.4], [58, 111, 3.6]], { dim: -0.08, q: 0.3 }); }, {});
    g.part((t) => tube(t, FAR, [[58, 111, 3.8], [56, 116, 3.5], [57.6, 119, 3.6]], { dim: -0.12 }), {}); paw(g, FAR, HORN, 57, GROUND - 0.6, { far: 1, dim: -0.12 });
    g.part((t) => tube(t, FAR, [[116, 100, 5.4], [123, 106, 5], [130, 113, 3.9], [131, 119, 3.8]], { dim: -0.12, q: 0.3 }), {}); g.part((t) => tube(t, FAR, [[120, 84, 11], [118, 93, 8.4], [116, 100, 5.8]], { dim: -0.08, q: 0.4 }), {}); paw(g, FAR, HORN, 131, GROUND - 0.6, { far: 1, dim: -0.12 });
    // blades down the spine, the tail's blade, then one long body; its front is plated
    const line = spline(S), L = []; line.reduce((l, p, i) => (L[i] = l + (i ? Math.hypot(p[0] - line[i - 1][0], p[1] - line[i - 1][1]) : 0)), 0);
    g.part((t) => { for (const [f, h] of [[0.17, 5], [0.215, 6], [0.262, 7], [0.31, 7.6], [0.36, 8], [0.41, 8], [0.735, 8], [0.785, 9], [0.835, 9], [0.885, 8.6], [0.93, 7.6]]) { const l = f * L[L.length - 1], i = L.findIndex((v) => v >= l), [x, y, r] = line[i], b = line[i + 1], [tx, ty] = unit(b[0] - x, b[1] - y, 0), X = x + ty * (r - 1.6), Y = y - tx * (r - 1.6); slab(t, HORN, [[X - tx * 3.6, Y - ty * 3.6], [X + tx * 3.6, Y + ty * 3.6], [X + ty * h - tx * 4.4, Y - tx * h - ty * 4.4]], { round: 2.2 }); } }, { cast: null });
    g.part((t) => slab(t, RED, [[7, 61], [11, 69], [14.6, 80], [10, 78.4], [8.6, 86], [5, 85], [4.4, 79], [1.8, 81], [2.4, 71]], { round: 3, q: 0.3, shade: (v, n, x, y) => { const d = x - (7 + (y - 61) * 0.06); return d < -1 ? v + 0.06 : d < 0 ? v + 0.24 : v - 0.2 + (y % 5 === 2 ? -0.1 : 0); } }), { cast: null });
    g.part((t) => tube(t, RED, S, { q: 0.6, shade: (v, side, len, n, x, y) => { const edge = -0.4 - 0.62 * clamp((74 - len) / 14) + 0.18 * clamp((len - 128) / 20);
      if (side > edge) { if (side < edge + 0.1) v -= 0.16; v -= 0.1 * clamp((56 - len) / 16) * clamp((len - 14) / 14); if (x > 60 && x < 96 && y > 74) v -= 0.07 * Math.max(0, Math.sin(x * 0.95 + y * 0.35)); return v; }
      const p = x < 92 && y > 88 ? (x + (y - 90) * 0.35) / 5.8 : (len + side * 2.4) / 6.2, f = p - Math.floor(p); return [BRASS, f < 0.19 ? 0.06 : f > 0.78 ? Math.max(v, 0.3) * 0.5 + 0.52 : Math.max(v, 0.2) * 0.8 + 0.12 + 0.3 * (f - 0.2), f < 0.19 || f > 0.78 ? 0 : 0.5]; } }), { cast: [3, 1, 0.2] });
    // near hind leg: a thick shin back to a clear hock, the foot, and the thigh running out of the spine into the knee
    g.part((t) => tube(t, RED, [[57, 90.6, 7.6], [51, 95.4, 8], [43, 101, 6.4], [36, 105, 4.7], [31.6, 106.4, 4.5]], { q: 0.5, dim: 0.05 }), { cast: [2, 1, 0.2] });
    g.part((t) => tube(t, RED, [[31.4, 105.8, 5], [29.4, 111.4, 5], [27, 118, 5.4]], { q: 0.4 }), { cast: [2, 1, 0.16], melt: (x, y) => (y < 106 ? 3 : 0), line: (x, y) => y > 107 || x < 28 }); paw(g, RED, BONE, 24.6, GROUND);
    g.part((t) => mass(t, RED, [[48.6, 81.4, 11.6, 14.4, -26], [54, 88, 9, 10.6, -36], [58.4, 93, 6.6, 6.8, -30]], { q: 0.6, dim: -0.05 }), { cast: [3, 2, 0.22], melt: (x, y) => (y < 76 ? 5 : y < 88 && x < 50 ? 2 : 0), line: (x, y) => (x > 57 && y > 80) || (y > 93 && x > 44) });
    crease(g, [[38, 80], [40, 88], [46, 95]], RED, 0.2); crease(g, [[37, 81], [39, 89], [45, 96]], RED, 0.12); crease(g, [[54, 75], [57, 82], [57, 89]], RED, 0.12); crease(g, [[49, 101], [43, 104.6], [36, 107]], RED, 0.15);
    head(g, jaw, pitch, up, go);
    wing(g, flare ? FLARED : FOLDED, SKIN2, RED);
    // near foreleg: forearm and paw, upper arm, then the shoulder blade running down from the back
    g.part((t) => tube(t, RED, [[89, 98, 6.8], [94, 104, 6.6], [100, 113, 4.8], [101, 119, 4.8]], { q: 0.5, dim: -0.05 }), { cast: [2, 1, 0.22] }); paw(g, RED, BONE, 101, GROUND);
    g.part((t) => mass(t, RED, [[97, 88, 7.6, 12, 34], [90, 96.4, 6.4, 6.8, 30]], { q: 0.55, dim: 0.02 }), { cast: [3, 3, 0.22], melt: (x, y) => (y < 86 ? 5 : 0), line: (x, y) => y > 86 && (x < 90 || y > 97) });
    g.part((t) => mass(t, RED, [[95, 71, 7, 8.6, 40], [101, 78, 8.6, 13, 6], [100, 88, 6.4, 9, 26]], { q: 0.6, dim: -0.04 }), { cast: [3, 3, 0.2], melt: (x, y) => (x < 98 || y < 76 ? 6 : 3), line: (x, y) => x > 101 && y > 84 });
    crease(g, [[93, 104], [97, 109], [99, 115]], RED, 0.16); crease(g, [[99, 70], [97, 80], [92, 90]], RED, 0.12); crease(g, [[86, 72], [90, 66], [97, 63.6]], RED, 0.1);
    for (const [e, a] of [[[45, 80, 7, 6], 0.5], [[52, 90, 4, 5], 0.6], [[102, 82, 5, 6], 0.4], [[82, 82, 6, 4.6], 0.05], [[70, 83, 5, 4], 0], [[111, 64, 5, 7], 1.2], [[29, 97, 5, 5], -0.7], [[45, 100, 5, 3], -0.5]]) scales(g, e, a, RED, 0.17);
    return g.grid();
  };

  // The head is Ember Jaw in the round: long low muzzle, one line from nose to brow to horn. Own units: jaw hinge at 0 0, snout along +x.
  function head(g, open, pitch, up, go) {
    const tip = turn(pitch), low = turn(open), back = turn(-pitch), HX = HEAD[0] + go, HY = HEAD[1] - up;
    const at = (p) => { const [x, y, ...r] = tip(p); return [x * Z + HX, y * Z + HY, ...r.map((v) => v * Z)]; }, own = (x, y) => back([(x + 0.5 - HX) / Z, (y + 0.5 - HY) / Z]), U = (l) => l.map(at), J = (l) => l.map((p) => at(low(p)));
    const fang = (t, pts, M = U) => slab(t, BONE, M(pts), { round: 1.5, shade: (v) => v * 0.5 + 0.58 });
    const horn = (rings, k = 0) => (v, s, l) => 0.52 - s * 0.36 - (s > 0.55 ? 0.12 : 0) - (s < -0.86 ? 0.12 : 0) + k - (l > 3 && l < rings ? [0.3, 0.3, -0.08, 0][Math.floor(((l + s * 1.2) % 4.4) / 1.1)] : 0);
    // far horn, frills behind the jaw
    g.part((t) => tube(t, HORN, U([[6, -10, 2.4], [-3, -17, 2.1], [-11, -22.6, 1.4], [-16, -29.6, 0.4]]), { shade: horn(20, -0.24), sleek: 1 }), { cast: null });
    g.part((t) => [[[-3, -5], [-1, 2], [-19, -3.4]], [[-4, 0], [0, 6], [-16, 6]], [[-2, 4], [3, 8], [-9, 13.4]]].forEach((s) => slab(t, RED, U(s), { round: 2.4, dim: 0.06 })), { cast: [1, 2, 0.24] });
    // inside of the mouth: lit by the fire in the throat
    const lipU = [[2, 1], [8, -2], [15, -3.4], [22, -4.4], [30, -4.4]], lipL = [[27.5, -0.4], [22, 2.2], [15, 3.8], [8, 4], [2, 3]], c = at(low([8.4, 0.2])), hot = clamp(open / 26, 0.35);
    g.part((t) => slab(t, MAW, [...U(lipU), ...J(lipL), ...J([[1, 4]])], { shade: (v, n, x, y) => clamp(0.36 + 0.74 * hot - Math.hypot(x + 0.5 - c[0], (y + 0.5 - c[1]) * 1.1) / 21), q: 0.6 }), { cast: null });
    if (open > 5) g.part((t) => tube(t, RED, J([[7, 3.4, 1.9], [13, 1.6, 2], [18, -0.6, 1.6], [22, -3, 0.7]]), { shade: (v, s, l) => v + 0.26 - l * 0.013 }), { cast: null, line: false });
    // lower jaw and its teeth
    const lo = open > 5 ? 1 : 0.62;
    g.part((t) => { fang(t, [[22, 2], [25.6, 1], [26, -3 * lo], [24.6, -7.6 * lo]], J); fang(t, [[17.8, 3], [20.8, 2.4], [19.8, -3.4 * lo]], J); fang(t, [[14, 3.6], [16.6, 3.2], [15.4, -1.6 * lo]], J); fang(t, [[10.4, 4], [12.8, 3.6], [11.6, -0.6 * lo]], J); }, { cast: null });
    g.part((t) => slab(t, RED, J([[-6, -2], [0, 1.8], [8, 3.4], [15, 3.2], [21, 1.6], [25.6, -0.4], [28.6, -2.4], [29, 1.4], [26, 5], [24.6, 8.6], [21.6, 6.6], [17.6, 7.8], [14, 12.6], [12.4, 8.6], [6, 9.4], [0, 9.6], [-6, 6]]), { round: 3.8, q: 0.4 }), { cast: [1, 5, 0.34] });
    // upper teeth, then skull and muzzle over their roots
    g.part((t) => { fang(t, [[25.4, -4], [29.6, -4.4], [29, 1.6], [26.6, 7]]); fang(t, [[19.6, -4], [23, -4.2], [22, 0.6], [20.2, 4.4]]); fang(t, [[15.4, -3.4], [18, -3.6], [16.2, 3]]); fang(t, [[11.6, -2.8], [14, -3], [12.2, 2.4]]); }, { cast: [1, 1, 0.1] });
    g.part((t) => slab(t, RED, U([[-10, -5], [-6, -10], [1, -13], [8, -10.6], [14, -9.2], [19, -9.6], [22.6, -12.6], [27, -13], [31, -10], [32.4, -5.6], [31, -1.4], [28.6, -3.6], [23, -3], [18, -3.4], [13, -2.4], [8, -1.2], [4, 2.6], [0, 7], [-6, 6], [-10, 1]]), { round: 3.6, q: 0.4, shade: (v, n, x, y) => { const [a, b] = own(x, y); let o = v;
      if (a > 9) { const e = -8.4 - (a > 20 ? (a - 20) * 0.22 : 0); o += b < e ? 0.1 : -0.07; if (b > -4.6 && a < 29) o += 0.12; for (const k of [15, 18.4, 21.8]) if (Math.abs(a - k - (b + 6) * 0.7) < 0.5 && b > -8 && b < -5) o -= 0.24; } return o; } }), { cast: [1, 3, 0.26] });
    // cheek: a hard bone edge from ear to lip
    g.part((t) => slab(t, RED, U([[-8, -3], [0, -4], [8, -4.4], [6, -1.4], [3.4, 3.4], [-1, 7], [-6, 6], [-9, 2]]), { round: 5, q: 0.5 }), { line: false, cast: [1, 1, 0.2] });
    // eye: a slit of fire under the brow
    g.part((t) => slab(t, FIX("K"), U([[0, -9], [14, -6], [11, -3], [3.4, -4]])), { line: false, cast: null });
    g.part((t) => slab(t, RED, U([[-5, -10.6], [-1, -13.4], [3, -14.4], [7, -13], [12, -10.8], [15, -9], [17.4, -6.8], [16.6, -5], [13, -5], [10, -6], [6, -7.8], [2, -8.8], [-1, -8]]), { round: 3.4, q: 0.5, shade: (v, n, x, y) => { const [a, b] = own(x, y), d = b - (-14.4 + Math.max(0, a - 3) * 0.5); return 0.74 - d * 0.09 - clamp((a - 9) / 10) * 0.14 + (v - 0.5) * 0.3 + (d < 1.6 && a > 0 && a < 13 ? 0.12 : 0); } }), { cast: [0, 2, 0.24] });
    { const [x, y] = at([6.4, -5]).map(Math.floor); g.ink("K", [[x - 5, y - 3, 4, 1], [x - 5, y - 2, 6, 1], [x - 5, y - 1, 9, 1], [x - 4, y, 10, 1], [x - 3, y + 1, 10, 1], [x - 1, y + 2, 7, 1]]).ink("#E2652E", [[x - 4, y - 2, 2, 1], [x - 4, y - 1, 6, 1], [x - 3, y, 8, 1], [x - 1, y + 1, 6, 1]]).ink("#FFC04A", [[x - 3, y - 1, 4, 1], [x - 2, y, 6, 1], [x, y + 1, 3, 1]]).ink("#FFF6C4", [[x - 3, y - 1, 2, 1], [x - 2, y, 2, 1]]).ink("K", [[x + 1, y - 1, 1, 3]]); }
    { const [x, y] = at([28, -9]).map(Math.floor); g.ink("K", [[x - 1, y, 3, 1], [x - 2, y + 1, 3, 1]]).ink(RED.k[1], [[x - 2, y + 2, 2, 1], [x + 2, y]]).ink(RED.k[5], [[x - 1, y - 1, 3, 1]]).ink(RED.k[6], [[x, y - 1]]); }
    const fold = (pts, k = 0.18) => crease(g, U(pts), RED, k); fold([[23.4, -10.6], [22, -8], [23.6, -5]]); fold([[19.6, -8.4], [18.6, -6.4], [20, -4.4]]); fold([[25, -5.6], [28, -5], [30.6, -5.8]], 0.14); fold([[-5, -2], [-1, 1.4], [3, 1.6]], 0.14); fold([[-6, 1.6], [-3, 4.4], [0, 4.6]], 0.14);
    { const [x, y] = at([-0.4, 0]), [p, q] = at(low([9, 6.4])); scales(g, [x, y, 6.4, 5], pitch / 57, RED, 0.14); scales(g, [p, q, 9, 2.4], (pitch + open) / 57, RED, 0.11); }
    // near horns: the great one, and the short one below; ringed at the root, smooth to the point
    g.part((t) => tube(t, HORN, U([[-4, -3.6, 2], [-11, -4.6, 1.7], [-18, -7.4, 1.2], [-23, -12, 0.4]]), { shade: horn(13, -0.05), sleek: 1 }), {});
    g.part((t) => tube(t, HORN, U([[0, -10.6, 3], [-9, -13.6, 2.7], [-19, -17.4, 2], [-28, -26, 0.4]]), { shade: horn(27), sleek: 1 }), {});
  }

  // ---------- princess, 44 x 54 ----------
  const princess = (pose) => {
    const g = new Cel(44, 54), talk = pose === "talk" || pose === "talk2", lean = pose === "lean", X = 24 + (lean ? -2 : talk ? 1 : 0), z = talk ? 1 : -1; // z: which way she faces
    // back hair, combed into locks
    const locks = (v, s, l, n, x, y) => v + 0.13 * Math.sin(x * 1.7 + y * 0.22) - 0.05;
    g.part((t) => { mass(t, HAIR, [[X, 18, 10, 10.4]]); tube(t, HAIR, [[X + 5, 18, 5], [X + 7, 27, 4.4], [X + 6, 34, 3.6], [X + 8, 39, 1]], { shade: locks }); tube(t, HAIR, [[X - 5, 20, 4], [X - 6, 28, 3.4], [X - 5, 35, 1.4]], { shade: locks, dim: 0.1 }); }, { cast: null });
    const stamp = (x, y, rows) => rows.forEach((r, j) => [...r].forEach((c, i) => { if (c !== ".") g.put(x + i, y + j, FIX(c === "L" ? SKIN.line : SKIN.k["abcde".indexOf(c)])); }));
    // skirt: a bell of pleats
    const pleat = (x, y) => { const f = clamp((y - 37) / 15), w = 5 + 8.4 * f ** 0.8, u = (x + 0.5 - 24) / w; return [f, u, Math.asin(clamp(u, -1, 1)) * 5.2 + z * 0.5]; };
    g.part((t) => g.each(8, 37, 40, 53, (x, y) => { const [f, u, p] = pleat(x, y); if (Math.abs(u) > 1) return; const hem = 51.2 + (1 - u * u) * 1.2; if (y > hem) return; const fold = Math.cos(p), v = 0.56 - 0.3 * u + (0.14 + 0.22 * f) * Math.sin(p + 0.9) - 0.1 * f; t.put(x, y, y > hem - 2 ? BRASS : GOWN, y > hem - 2 ? v + 0.1 : v, 0.3, u > 0.86 ? 1 : 0); }), { cast: null });
    if (talk) { const y2 = pose === "talk2" ? 35 : 31; // far arm: starts behind the torso, open hand held out low to the knight
      g.part((t) => tube(t, GOWN, [[X + 5, 31, 3], [X + 7.6, 37.4, 2.6], [36, y2 + 4, 2]], { dim: 0.1, shade: (v, s, l) => v + (l % 4 < 1 && l > 3 ? -0.12 : 0.02) }), {}); stamp(36, y2, ["....aa..", "aa.aea..", "aeaedaa.", "aeeeeeda", ".acdddcL", "..aabbL."]); }
    // bodice and girdle
    g.part((t) => slab(t, GOWN, [[X - 5.6, 28], [X + 5.6, 28], [X + 5, 33], [29, 39], [19, 39], [X - 5, 33]], { round: 5, q: 0.3 }), { cast: null });
    g.part((t) => { g.each(18, 37, 29, 39, (x, y) => t.put(x, y, BRASS, 0.86 - (x - 18) * 0.055 - (y === 39 ? 0.25 : 0))); }, { cast: [0, 2, 0.2], line: false });
    g.part((t) => slab(t, CREAM, [[X - 4, 28], [X + 4, 28], [X + z, 33]], { round: 2 }), { cast: null, line: false });
    const sleeve = (pts) => g.part((t) => tube(t, GOWN, pts, { shade: (v, s, l) => v + (l % 4 < 1 && l > 3 ? -0.12 : 0.05) }), {}), hand = (pts) => g.part((t) => pts.forEach((p) => tube(t, SKIN, p)), { cast: null });
    if (!talk) { sleeve([[X + 5, 31, 3.2], [X + 7.4 + (lean ? 1 : 0), 36, 2.7], [31.6, 41.4, 2.2]]); stamp(29, 43, [".LdcL.", ".aedb.", "aeedcb", "aeaddb", ".aedab", ".aedab", "..aaL."]); } // it hangs, the hand at rest on the gown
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
    if (talk) { // near arm over the torso: a fist by the shoulder, thumb back at the dragon
      sleeve([[X - 4.6, 31, 3.2], [15.6, 39, 2.8], [11, 36.6, 2.2]]);
      stamp(4, 25, [".aa.......", "aeea......", "aedda.....", ".aedcaaa..", "..aeeeeda.", "..aedaaab.", "..aeeeedcL", "..aedaaabL", "..aeedddcL", "...accbbL.", "....LLLL.."]);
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
    g.part((t) => tube(t, BLADE, [[30.6, 39, 2.4], [35, 36, 2.1]]), {});
    g.part((t) => tube(t, BLADE, [[29.4, 33 + j, 2.8], [30.6, 39, 2.5]]), {});
    g.part((t) => mass(t, STEEL, [[28.4, 31 + j, 5.4, 4.8, 15]], { dim: -0.1, shade: (v, n) => (n[1] > 0.5 ? v + 0.2 : v) }), { cast: [1, 2, 0.3] });
    // the gauntlet closes round the shaft: four plated fingers across it, thumb below
    [".LLLLL.", "Lefed cL".replace(" ", ""), "LbbbbbL", "LdfedcL", "LbbbbbL", "LdeedbL", "LabbbaL", "LcedcbL", ".LLLLL."].forEach((r, y) => [...r].forEach((c, x) => { if (c !== ".") g.put(x + 32, y + 31, FIX(c === "L" ? STEEL.line : STEEL.k["abcdef".indexOf(c)])); }));
    // shield arm: from under the helm down to the elbow, then forward behind the shield
    { const e = alarm ? 40.6 : 41.6, ARM = { ...BLADE, soft: 0 }; g.part((t) => tube(t, ARM, [[20.6, 30 + j, 2.6], [23, 35.6, 2.2], [24.2, e, 2.3]], { dim: -0.22 }), { cast: [2, 1, 0.4] }); g.part((t) => tube(t, ARM, [[24.6, e + 0.4, 2.5], [21, alarm ? 39.6 : e + 0.8, 2.3], [16, alarm ? 37 : e + 1, 2.2]], { dim: -0.1 }), { cast: [2, 2, 0.3] }); }
    // plume, in three layers
    const pl = alarm ? [[[20, 7, 2], [25, 4.8, 2.6], [29.6, 7, 2], [29.6, 11, 0.5]], [[20, 8, 2], [25, 7, 2.4], [28.4, 12, 0.6]]] : [[[20, 8, 2], [25, 5, 2.8], [30.4, 9, 2.2], [31, 18, 0.5]], [[20, 9, 2], [26, 8.4, 2.6], [29.6, 17, 0.6]]];
    if (alarm) g.ox = 2;
    pl.forEach((p, i) => g.part((t) => tube(t, RED, p, { dim: i ? -0.12 : 0 }), { cast: [1, 1, 0.15] }));
    if (alarm) { g.ox = 0; g.part((t) => slab(t, BLADE, [[34, 2], [36, 2], [38, 7], [36, 12], [34, 12], [32, 7]], { shade: (v, n, x, y) => (x < 35 ? 0.82 : 0.38) + (y < 5 ? 0.1 : 0) }), { cast: null }); g.ox = 2; }
    // helm: a barrel turned to the left, its ridge in brass
    g.part((t) => g.each(8, T, 30, 24 + T, (x, y) => { const Y = y + 0.5 - T, dome = Y < 11, w = 9.8 * (dome ? Math.sqrt(1 - ((11 - Y) / 11) ** 2) : 1 - 0.012 * (Y - 11)), u = (x + 0.5 - 19) / w; if (Math.abs(u) > 1) return; const ny = dome ? -(11 - Y) / 11 : 0.05, n = unit(u, ny, Math.sqrt(Math.max(0, 1 - u * u - ny * ny * 0.6))); let v = lit(...n) ** 1.2 * 0.98; if (Y > 22) v -= 0.2; t.put(x, y, STEEL, v, 0.5, u > 0.8 ? 1 : 0); }), { cast: [1, 3, 0.3] });
    g.part((t) => g.each(13, T, 15, T + 23, (x, y) => { const Y = y - T, bx = 14 + Math.max(0, 5 - Y * 1.1) * 0.8; if (Math.abs(x - bx) > 1 || (Y > 10 && Y < 17)) return; t.put(x, y, BRASS, x < bx ? 0.9 : 0.5); }), { line: false, cast: null });
    g.ink("K", [[8, T + 11, 17, alarm ? 7 : 5]]).ink(STEEL.k[5], [[9, T + 10, 14, 1]]).ink(STEEL.k[1], [[9, T + (alarm ? 18 : 16), 15, 1]]);
    for (const y of [19, 21]) g.ink("K", [[10, y + T], [12, y + T], [17, y + T], [19, y + T], [21, y + T]]);
    if (alarm) g.ink("W", [[9, T + 11, 5, 6], [17, T + 11, 5, 6]]).ink("K", [[11, T + 13, 2, 2], [18, T + 13, 2, 2]]); else g.ink("W", [[10, T + 12, 3, 2], [17, T + 12, 3, 2]]).ink("K", [[10, T + 12, 1, 2], [17, T + 12, 1, 2]]);
    g.ox = 0;
    if (alarm) for (const [x, y] of [[4, 7], [2, 13], [32, 18]]) g.ink("#8FC4D8", [[x, y], [x - 1, y + 1, 2, 2]]).ink("#E8FAFF", [[x - 1, y + 1]]);
    // shield: thick, turned a little, brass bound
    const q = alarm ? -4 : 0, sh = (k, o = 0) => [[1, 30], [9, 28.6], [18, 30], [18, 40], [15, 46.6], [9.6, 51.6], [4, 46.6], [1, 40]].map(([x, y]) => [10.5 + (x - 9.5) * k + o, 39 + (y - 39) * k + q]);
    g.part((t) => { slab(t, BRASS, sh(1, 1.6), { shade: () => 0.18 }); slab(t, BRASS, sh(1), { round: 2.2, shade: (v) => v + 0.06 }); }, { cast: [2, 2, 0.26] });
    g.part((t) => { slab(t, CREAM, sh(0.76), { round: 7, q: 0.4, shade: (v, n, x) => 0.98 - (x - 3) * 0.04 }); g.each(0, 0, 40, 58, (x, y) => { if (!t.at(x, y)) return; const d = y - q - (35 + Math.abs(x + 0.5 - 10.5) * 0.85); if (d >= 0 && d < 4.4) t.put(x, y, d < 1 || d >= 3.4 ? BRASS : RED, d < 1 ? 0.75 : d >= 3.4 ? 0.3 : 0.72 - (x - 3) * 0.028); }); }, { cast: null });
    return g.grid();
  };

  // ---------- shadows, falling right and toward us ----------
  const shadow = () => { const g = new Grid(240, 12), A = key("#060201e0"), B = key("#080302b8"), C = key("#0c050380");
    // [feet x, half width of the core, length of the cast]: a dark core under the feet, then a long tail leaning right and back
    const list = [[33, 17, 30], [66, 17, 30], [110, 17, 30], [140, 17, 24], [182, 16, 25], [220, 15, 20]];
    for (let y = 0; y < 12; y++) for (let x = 0; x < 240; x++) { let m = 0.62 * (1 - ((x + 0.5 - 84) / 72) ** 2 - ((y - 8) / 4.4) ** 2); for (const [cx, w, l] of list) { const X = x + 0.5 - cx, Y = y + 0.5 - 10.2, core = 1.25 - (X / w) ** 2 - (Y / 3) ** 2, t = clamp((X + w * 0.5) / (l + w * 0.5)), mid = 0.6 - t * 5.6, tail = X < -w * 0.5 ? 0 : (1 - (Math.abs(Y - mid) / (4.6 - t * 1.4)) ** 2) * (1.15 - t * 0.8) * (t < 1 ? 1 : 0); m = Math.max(m, core, tail); }
      if (m <= 0) continue; const b = BAYER[y & 3][x & 3] + 0.5; if (m * 2.6 > b) g.set(x, y, m > 0.75 + b * 0.3 ? A : m > 0.3 + b * 0.3 ? B : C); } return g; };

  // poses: dragon rest | half | roarA | roarB | open; princess listen | lean | talk | talk2; knight calm | alarm
  const AT = { dragon: [0, 0], princess: [159, 74], knight: [200, 70], shadow: [0, 116] };
  // stage positions: the roar's mouth, and her ear in each pose
  const MOUTH = (() => { const r = D.roarA, p = turn(r.pitch), a = p([18, -3]), b = p(turn(r.jaw)([18, 3])); return [Math.round((a[0] + b[0]) / 2 * Z + HEAD[0] + r.go), Math.round((a[1] + b[1]) / 2 * Z + HEAD[1] - r.up)]; })();
  const EARS = { listen: [173, 92], lean: [171, 92], talk: [175, 92], talk2: [175, 92] };
  window.RoarSprites3 = { P, W: 240, H: 128, AT, MOUTH, EARS, dragon, princess, knight, shadow };
})();
