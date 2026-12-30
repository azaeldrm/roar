// Pixel art engine and sprites for the Roar deck. Everything is plotted on an integer grid:
// marks and icons become SVG paths (shape-rendering="crispEdges"), scenes become low-res canvases scaled by whole numbers.
(() => {
  // ---------- palette keys used by sprites ----------
  const PAL = {
    K: "#2B0D08", r: "#94240F", R: "#E04322", o: "#F47A45", y: "#F8B455",
    G: "#D4A34A", g: "#8A5E22", L: "#EBCB80", D: "#C2371A", C: "#F7EBD2", c: "#C9AE80",
  };

  class Grid {
    constructor(w, h) { this.w = w; this.h = h; this.d = new Array(w * h).fill("."); }
    get(x, y) { return x < 0 || y < 0 || x >= this.w || y >= this.h ? "." : this.d[y * this.w + x]; }
    set(x, y, k) { if (x >= 0 && y >= 0 && x < this.w && y < this.h) this.d[y * this.w + x] = k; return this; }
    // Fill a polygon: a cell is in when its centre is inside. `only` restricts it to cells already holding those keys.
    poly(k, pts, only) {
      let x0 = this.w, y0 = this.h, x1 = -1, y1 = -1;
      for (const [px, py] of pts) { if (px < x0) x0 = px; if (px > x1) x1 = px; if (py < y0) y0 = py; if (py > y1) y1 = py; }
      const ym = Math.min(this.h - 1, Math.ceil(y1)), xm = Math.min(this.w - 1, Math.ceil(x1));
      for (let y = Math.max(0, Math.floor(y0)); y <= ym; y++) for (let x = Math.max(0, Math.floor(x0)); x <= xm; x++) {
        const px = x + 0.5, py = y + 0.5; let inside = false;
        for (let i = 0, j = pts.length - 1; i < pts.length; j = i++) {
          const [xi, yi] = pts[i], [xj, yj] = pts[j];
          if (yi > py !== yj > py && px < ((xj - xi) * (py - yi)) / (yj - yi) + xi) inside = !inside;
        }
        if (inside && (!only || only.includes(this.get(x, y)))) this.set(x, y, k);
      }
      return this;
    }
    // Fill a curved path ("M x y L x y Q cx cy x y Z"), drawn in a 48-unit space and scaled to this grid.
    path(k, d, only, u = 48) {
      const n = d.match(/[MLQZ]|-?[\d.]+/g), pts = [], z = this.w / u; let i = 0, x = 0, y = 0;
      while (i < n.length) { const c = n[i++]; if (c === "Z") break;
        if (c === "Q") { const [a, b, p, q] = n.slice(i, i + 4).map(Number); i += 4; for (let t = 1; t <= 16; t++) { const v = t / 16, w = 1 - v; pts.push([(w * w * x + 2 * w * v * a + v * v * p) * z, (w * w * y + 2 * w * v * b + v * v * q) * z]); } x = p; y = q; }
        else { x = +n[i++]; y = +n[i++]; pts.push([x * z, y * z]); } }
      return this.poly(k, pts, only);
    }
    rect(k, x, y, w, h) { for (let j = y; j < y + h; j++) for (let i = x; i < x + w; i++) this.set(i, j, k); return this; }
    dots(k, list) { list.forEach(([x, y, w = 1, h = 1]) => this.rect(k, x, y, w, h)); return this; }
    stamp(g, ox, oy, map) { for (let y = 0; y < g.h; y++) for (let x = 0; x < g.w; x++) { const k = g.get(x, y); if (k !== ".") this.set(x + ox, y + oy, map ? map[k] || k : k); } return this; }
    // One-cell outline around everything drawn so far.
    outline(k, diag = false) {
      const add = [];
      for (let y = 0; y < this.h; y++) for (let x = 0; x < this.w; x++) {
        if (this.get(x, y) !== ".") continue;
        const n = [[1, 0], [-1, 0], [0, 1], [0, -1], ...(diag ? [[1, 1], [-1, -1], [1, -1], [-1, 1]] : [])];
        if (n.some(([a, b]) => this.get(x + a, y + b) !== ".")) add.push([x, y]);
      }
      add.forEach(([x, y]) => this.set(x, y, k));
      return this;
    }
    svg(pal = PAL, attrs = "") {
      const by = {};
      for (let y = 0; y < this.h; y++) for (let x = 0; x < this.w; x++) {
        const k = this.get(x, y); if (k === ".") continue;
        let n = 1; while (this.get(x + n, y) === k && x + n < this.w) n++;
        (by[k] ||= []).push(`M${x} ${y}h${n}v1h-${n}z`); x += n - 1;
      }
      return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${this.w} ${this.h}" shape-rendering="crispEdges" ${attrs}>` +
        Object.entries(by).map(([k, p]) => `<path fill="${pal[k] || PAL[k] || k}" d="${p.join("")}"/>`).join("") + `</svg>`;
    }
  }
  const ascii = (rows) => { const g = new Grid(Math.max(...rows.map((r) => r.length)), rows.length); rows.forEach((r, y) => [...r].forEach((k, x) => k !== " " && g.set(x, y, k))); return g; };

  const S = {}, lazy = (name, fn) => Object.defineProperty(S, name, { configurable: true, enumerable: true, get() { const v = fn(); Object.defineProperty(S, name, { value: v, enumerable: true }); return v; } }); // name -> Grid (heavy vector sprites build on first use)

  // ---------- the dragon ----------
  // One drawing in curves: a long narrow muzzle, and a single line running nose, brow, horn, neck.
  // Marks rasterise it at their own grid and pick their colours.
  const DR = {
    horn: "M26 13 Q15 11 2 1 Q7 13 20 18 Z", horn2: "M20 17 Q11 17 3 11 Q8 20 18 22 Z",
    neck: "M18 18 Q9 23 8 33 Q7 42 1 48 Q14 47 20 41 Q18 37 21 34 Q23 31 27 30 L25 20 Z",
    fins: "M14 20 L6 21 L10 25 L3 28 L8 31 L1 35 L7 38 L1 42 L5 45 L12 36 Z",
    skull: "M17 19 Q20 13 27 12.5 Q33 13 38 9.5 Q42 6.5 45 7.5 Q47.5 9.5 48 13 L46.5 17 Q45.5 14 43 14.5 Q36 16 31 20 Q28 22.5 26.5 26 L18 27 Z",
    jaw: "M17 24 L26 25 Q29 28.5 34 28.5 Q39 28 44 23.5 Q43 29.5 38 32 Q36 33 34.5 33 L30 38 L30 33 Q23 32 18 29 Z",
    cheek: "M26 19 L20 20 L12 23 L18 25 L12 29 L19 28.5 L17 33 L27 29 Z",
    mouth: "M26 26 Q29 21 36 17.5 L43 14.5 L41 26 Q37 28.5 33 28.5 Q29 28 26 26 Z",
    lit: "M20 14.5 Q24 12 28 12.5 Q33 13 38 9.5 Q42 6.5 45 7.5 L46.5 9 Q42 9 38.5 11.5 Q33 15 27 14.5 Q23 14.5 20 16 Z",
    under: "M18 28 Q24 30.5 31 31 Q38 31 43 26 Q42 30 38 32 L34.5 33 L30 38 L30 33 Q23 32 18 29 Z",
    back: "M18 18 Q9 23 8 33 Q7 42 1 48 Q9 46 12 38 Q13 29 25 27 L24 20 Z",
    throat: "M27 30 Q23 31 21 34 Q18 37 20 41 Q17 44 13 45.5 Q14 38 17 34 Q20 30.5 24 29.5 Z",
    brow: "M25 14.5 L34 15.5 L32 17 L27 16.5 Z", eye: "M26.5 16 L32 16.8 L30 18.6 L28 18.6 Z",
    teeth: ["M44 14 L46.5 15 L45 20 Z", "M38.5 15.5 L41.5 14.5 L40.5 19 Z", "M34 18 L36.5 16.5 L36 20.5 Z", "M40 27.5 L42.5 25.5 L41.5 21.5 Z", "M34.5 29 L37 29 L36 25 Z"],
    tongue: "M27 26 Q32 25.5 35 23 Q37 21.5 40 22 Q37 23.5 35.5 25 Q32 28 28 27 Z",
  };

  // ---------- A: Banner Crest, 48 grid: the full head and neck, outlined, with sound ----------
  lazy("crest", () => {
    const g = new Grid(48, 48);
    const d = new Grid(48, 48);
    d.path("g", DR.horn2, null, 53).path("r", DR.fins, null, 53).path("R", DR.neck, null, 53).path("r", DR.back, "R", 53).path("G", DR.throat, "R", 53);
    for (let y = 29; y < 44; y += 3) d.poly("g", [[10, y + 1], [24, y - 2], [24, y - 1], [10, y + 2]], "G");
    d.path("R", DR.cheek, null, 53).path("K", DR.mouth, null, 53).path("R", DR.jaw, null, 53).path("r", DR.under, "R", 53).path("R", DR.skull, null, 53).path("o", DR.lit, "R", 53);
    d.path("y", DR.tongue, "K", 53); DR.teeth.forEach((t) => d.path("C", t, null, 53));
    d.path("G", DR.horn, null, 53).path("K", DR.brow, null, 53).path("y", DR.eye, null, 53);
    d.outline("K"); g.stamp(d, 0, 1);
    g.dots("R", [[44, 17, 1, 1], [45, 18, 1, 5], [44, 23, 1, 1]]).dots("o", [[46, 14, 1, 2], [47, 16, 1, 9], [46, 25, 1, 2]]);
    return g;
  });

  // ---------- B: Ember Jaw, 48 grid: head only, flat colour, no outline ----------
  // `shut` turns the lower jaw up around its hinge, in degrees; the open mouth is the mark.
  const turn = (d, deg, from = 0) => { const a = -deg * Math.PI / 180, c = Math.cos(a), n = Math.sin(a), hx = 21, hy = 25; let k = 0;
    return d.replace(/(-?[\d.]+) (-?[\d.]+)/g, (m, x, y) => (k++ < from ? m : `${(hx + (x - hx) * c - (y - hy) * n).toFixed(2)} ${(hy + (x - hx) * n + (y - hy) * c).toFixed(2)}`)); };
  const head = (n, shut = 0) => {
    const g = new Grid(n, n), t = (d, from) => (shut ? turn(d, shut, from) : d);
    g.path("g", DR.horn2).path("r", DR.fins).path("R", DR.neck).path("r", DR.back, "R");
    g.path("R", DR.cheek).path("K", t(DR.mouth, 4)); if (shut > 15) g.path("R", DR.jaw.replace(/L30 38.*Z/, "L26 32 Z"), "x");
    g.path("R", t(DR.jaw)).path("r", t(DR.under), "R"); g.path("y", t(DR.tongue), "K"); DR.teeth.slice(3).forEach((d) => g.path("C", t(d), shut > 15 ? "K" : null));
    g.path("R", DR.skull).path("o", DR.lit, "R"); DR.teeth.slice(0, 3).forEach((d) => g.path("C", d));
    return g.path("G", DR.horn).path("K", DR.brow).path("y", DR.eye);
  };
  // Masters: one per grid, so the mark always lands on whole pixels. 48 serves 48, 96, 192; 32 serves 32, 64; 24 and 16 serve themselves.
  lazy("jaw", () => head(48)); lazy("jaw32", () => head(32)); lazy("jaw24", () => head(24));
  // The roar: jaw shut, half, open, then the sound leaves in two bursts. 64 x 48 frames (reusing S.jaw for open frames).
  const arc = (g, x, y, h, k) => g.dots(k, [[x, y - h, 1, 2], [x + 1, y - h + 2, 1, 2 * h - 4], [x, y + h - 2, 1, 2]]);
  lazy("roar", () => {
    const open = S.jaw, strip = new Grid(384, 48);
    [head(48, 22), head(48, 11), open, open, open, open].forEach((h, i) => {
      const g = new Grid(64, 48).stamp(h, 0, 0);
      if (i === 3 || i === 4) arc(g, 50, 20, 5, "R");
      if (i === 4 || i === 5) arc(g, 54, 20, 8, "o");
      if (i === 5) arc(g, 58, 20, 11, "y");
      strip.stamp(g, i * 64, 0);
    });
    return strip;
  });

  // ---------- C: Pennant Wyrm, 48 grid ----------
  // The same head in brass is the charge on every banner in the deck.
  lazy("charge", () => new Grid(32, 32).stamp(S.jaw32, 0, 0, { R: "G", r: "g", o: "L", G: "C", g: "c" }).path("R", DR.eye));
  lazy("wyrm", () => {
    const g = new Grid(48, 48);
    g.poly("R", [[5, 4], [43, 4], [43, 46], [42, 46], [24, 38], [6, 46], [5, 46]]);
    // cloth folds, ordered dither between two reds
    for (let y = 4; y < 46; y++) for (let x = 5; x < 43; x++) {
      const v = Math.sin((x - 5) / 5.2) * 0.5 + 0.5, b = [[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]][y & 3][x & 3] / 16;
      if (g.get(x, y) === "R" && v * 1.25 - 0.45 > b) g.set(x, y, "D");
    }
    // brass hem
    const cloth = g.d.slice(), at = (x, y) => (x < 0 || y < 0 || x > 47 || y > 47 ? "." : cloth[y * 48 + x]);
    for (let y = 4; y < 47; y++) for (let x = 4; x < 44; x++) if (at(x, y) !== "." && [[1, 0], [-1, 0], [0, 1]].some(([a, b]) => at(x + a, y + b) === ".")) g.set(x, y, "G");
    // rod and finials
    g.rect("G", 2, 1, 44, 2).rect("g", 2, 3, 44, 1).rect("G", 0, 0, 3, 4).rect("G", 45, 0, 3, 4).dots("C", [[1, 1], [46, 1]]);
    const h = new Grid(34, 34).stamp(S.charge, 1, 1).outline("K");
    g.stamp(h, 7, 5);
    return g;
  });

  // ---------- D: Sonic Wyvern, 48 grid: the same head in one colour, roaring a level meter ----------
  lazy("sonic", () => {
    const g = new Grid(48, 48), part = (d) => { const p = new Grid(48, 48).path("R", d), e = new Grid(48, 48).stamp(p, 0, 0).outline("x"); e.d.forEach((k, i) => { if (k === "x") g.d[i] = "."; }); g.stamp(p, 0, 0); };
    g.path("R", DR.fins).path("R", DR.neck); part(DR.cheek); g.path(".", DR.mouth).path("R", DR.jaw).path("R", DR.skull);
    part(DR.horn2); part(DR.horn); g.path(".", DR.eye).path(".", "M26 15.5 L33 16.5 L32 17.5 L26 17 Z");
    g.path("R", DR.teeth[0]);
    [[30, 23, 2], [33, 22, 4], [36, 20, 7], [39, 18, 9]].forEach(([x, y, h]) => g.rect(".", x - 1, y - 1, 4, h + 1).rect("R", x, y, 2, h));
    return g;
  });

  // ---------- 16 x 16 redraws: one horn line, one eye, two fangs ----------
  S.jaw16 = ascii([
    "G...............", "GG...........oo.", ".GGG......oooRR.", "g.GGGGooooRRRRRR", ".ggGGRKKRRRRRRRR", "..ggRRyyRRKKKC.R", "..rRRRRRRKKKKC..", ".rrRRRRRKKKKK...",
    "..rrRRRRKyyKC.R.", "rrrRRRRRRRRRRR..", ".rrrRRRRRRrrr...", "rrrRRR...rr.....", ".rrRRR...r......", "rrrRR...........", ".rRRR...........", "rRR............."]);
  S.crest16 = ascii([
    "G...............", "GG........oo....", ".GGG....ooRRR...", "g.GGGoooRRRRRR..", ".ggGRKKRRRRC.R..", "..rRRyyRRKKC...o", ".rRRRRRKKKKK..o.", "rrrRRRKKyyK...o.",
    ".rrRRRyyKC.R..o.", "rrRrRRRRRRRR...o", ".rrRRRRRRRr.....", "rrrRG.rrrr......", ".rrRG..r........", "rrrRG...........", ".rRG............", "rr.............."]);
  S.wyrm16 = ascii([
    "GGGGGGGGGGGGGGGG", ".CRRRRRRRRRRRRR.", ".RCCRRRRRGGGRRR.", ".RRCCCGGGGGGGGR.", ".RcRGGKKGGGGCGR.", ".RRgGGGGKKKKCRR.", ".RggGGGKKKKKRRR.", ".RRgGGGKyyKKRRR.",
    ".RggGGGyKKCGRRR.", ".RRgGgGGGGGGRRR.", ".RggGGGGGGgRRRR.", ".RRgGRRggRRRRRR.", ".RggRRRgRRRRRRR.", ".RRRRRR..RRRRRR.", ".RRRR......RRRR.", ".RR..........RR."]);
  S.sonic16 = ascii([
    "R...............", "RR..........RR..", ".RRR......RRRRR.", "R.RRRRRRRRRRRRRR", ".RR.R...RRRRRR.R", "...RRR.RRR......", ".RRRRRRR....R...", "RRRRRRR...R.R...",
    ".RRRRRR.R.R.R...", "RRRRRRR...R.R.R.", ".RRRRRRR......R.", "RRRRRRRRRRRRRR..", ".RRRR.RRRRRR....", "RRRRR..RR.......", ".RRR...R........", "RR.............."]);

  // ---------- icons, 16 grid. Same hand as the mark: lit from above, dark below, corners cut like blades ----------
  // X ink; A L D red, lit, dark; B Y b brass, lit, dark; E e green, dark
  const I = {
    mic: ["......XXXX......", ".....XLLLAX.....", ".....XLAADX.....", ".....XXXXXX.....", ".....XLAADX.....", ".....XXXXXX.....", "X....XLAADX....X", "XX...XLADDX...XX", ".XX...XXXX...XX.", "..XX........XX..", "...XXXX..XXXX...", ".....XXXXXX.....", ".......XX.......", ".......XX.......", ".....XXXXXX.....", "...XXXX..XXXX..."],
    stop: ["................", "...XXXXXXXXXX...", "..XLLLLLLLLLLX..", ".XLLLLLLLLLLAAX.", ".XLAAAAAAAAAADX.", ".XLAAAAAAAAAADX.", ".XLAAAAAAAAAADX.", ".XLAAAAAAAAAADX.", ".XLAAAAAAAAAADX.", ".XLAAAAAAAAAADX.", ".XLAAAAAAAAAADX.", ".XLAAAAAAAAAADX.", ".XAADDDDDDDDDDX.", "..XDDDDDDDDDDX..", "...XXXXXXXXXX...", "................"],
    cancel: ["X..............X", "XXX..........XXX", ".XXX........XXX.", "..XXX......XXX..", "...XXX....XXX...", "....XXX..XXX....", ".....XXXXXX.....", "......XXXX......", "......XXXX......", ".Y...XXXXXX...Y.", ".YB.XXX..XXX.BY.", "..BBXX....XXBB..", "...BB......BB...", "..LABB....BBAL..", ".LAD.bb..bb.DAL.", ".AD..........DA."],
    speak: ["................", "..........Y.....", ".........LL.....", "......Y..LA.....", "......L..LA..Y..", "...Y..LA.LA..L..", "...L..LA.LA..LA.", "XX.LA.LA.LA..LA.", "XX.LA.LA.LA..LA.", "...L..LA.AD..LA.", "...Y..LA.AD..D..", "......D..AD..Y..", "......Y..AD.....", ".........DD.....", "..........Y.....", "................"],
    npu: [".......XX.......", ".....XXXXXX.....", "...XXX....XXX...", ".XXX...L....XXX.", ".X.....LL.....X.", ".X..L..LA.....X.", ".X..LLLAA..L..X.", ".X..LAAAAALA..X.", ".X..LAAYAAAA..X.", ".X..AAYYYAAD..X.", ".X..DAYYYYAD..X.", ".X...DAYYAD...X.", ".XXX..DDDD..XXX.", "...XXX....XXX...", ".....XXXXXX.....", ".......XX......."],
    gpu: ["XX............XX", "XXXXXXXXXXXXXXXX", ".XLLLLLXX.....X.", ".XLAAAAXX.....X.", ".XLAAAAXX.....X.", ".XLAAAAXX.....X.", ".XAAAADXX.....X.", ".XXXXXXXXXXXXXX.", ".XXXXXXXXXXXXXX.", ".X.....XXLLLLLX.", ".X.....XXLAAADX.", "..X....XXAAADX..", "...X...XXAADX...", "....XX.XXDXX....", "......XXXX......", ".......XX......."],
    cpu: ["...X..X..X..X...", "...X..X..X..X...", "...XXXXXXXXXX...", "XXX..........XXX", "..X.LLLLLLLL.X..", "..X.LAAAAAAD.X..", "XXX.LA.XX.AD.XXX", "..X.LAXXXXAD.X..", "..X.LAXXXXAD.X..", "XXX.LA.XX.AD.XXX", "..X.LAAAAAAD.X..", "..X.ADDDDDDD.X..", "XXX..........XXX", "...XXXXXXXXXX...", "...X..X..X..X...", "...X..X..X..X..."],
    download: ["......LLLL......", "......LAAD......", "......LAAD......", "......LAAD......", ".L....LAAD....L.", ".LL...LAAD...LD.", "..LAL.LAAD.LAD..", "...LAALAADAAD...", "....LAAAAAAD....", ".....LAAAAD.....", "......LAAD......", "XX.....LD.....XX", ".XX..........XX.", ".XYYYYYYYYYYYYX.", ".XBbbbbbbbbbbBX.", "..XXXXXXXXXXXX.."],
    shield: ["XX............XX", "XXXXXXXXXXXXXXXX", ".X............X.", ".X.........EE.X.", ".X........EEe.X.", ".X.......EEe..X.", ".X.E....EEe...X.", ".X.EE..EEe....X.", ".X.eEEEEe.....X.", "..X.eEEe.....X..", "..X..ee......X..", "...X........X...", "....X......X....", ".....XX..XX.....", "......XXXX......", ".......XX......."],
    wifi: ["................", "....XXXXXXXX....", "..XXX......XXX..", ".XX..........XX.", "XX............XX", "X....XXXXXX....X", "...XXX....XXX...", "..XX........XX..", "..X..........X..", ".....LLLLLL.....", "....LL....AA....", "....L......A....", ".......LL.......", "......LAAD......", ".......DD.......", "................"],
    offline: [".....XXXXXX.....", "....XX....XX....", "...XX......XX...", "...X........X...", "...X........X...", "..XXXXXXXXXXXX..", ".XYYYYYYYYYYYYX.", ".XYBBBBXXBBBBbX.", ".XYBBBXXXXBBBbX.", ".XYBBBXXXXBBBbX.", ".XYBBBBXXBBBBbX.", ".XYBBBBXXBBBBbX.", ".XYBBBBXXBBBBbX.", ".XBbbbbbbbbbbbX.", "..XXXXXXXXXXXX..", "................"],
    copy: ["................", ".....XXXXXXXXX..", "....XX.......XX.", "....X.........X.", "..XXXXXXXX....X.", ".XLLLLLLLLX...X.", ".XLAAAAAAAX...X.", ".XLAAAAAADX...X.", ".XLAAAAAADX...X.", ".XLAAAAAADX...X.", ".XLAAAAAADX..XX.", ".XLAAAAAADXXXX..", ".XLAAAAAADX.....", ".XADDDDDDDX.....", "..XXXXXXXX......", "................"],
    terminal: ["................", ".XXXXXXXXXXXXXX.", "XXYXBXbXXXXXXXXX", "XXXXXXXXXXXXXXXX", "X..............X", "X.LL...........X", "X..LL..........X", "X...LA.........X", "X....AA........X", "X...AD.........X", "X..AD..........X", "X.DD...YYYYY...X", "X......bbbbb...X", "X..............X", ".XXXXXXXXXXXXXX.", "................"],
    github: ["X..............X", "XX............XX", "XXX..........XXX", "XXXXXXXXXXXXXXXX", "XXXXXXXXXXXXXXXX", "XX...XXXXXX...XX", "XX.LAXXXXXX.LAXX", "XX.LAXXXXXX.LAXX", "XXXXXXXXXXXXXXXX", ".XXXXXXXXXXXXXX.", "..XXXXXXXXXXXX..", "X....XXXXXX.....", "XX..XXXXXXXX....", ".XXXXXXXXXXX....", "....XXXXXXXX....", "....XX.XX.XX...."],
    settings: ["......XXXX......", ".X....XXXX....X.", "XXXX.XXXXXX.XXXX", ".XXXXXXXXXXXXXX.", "..XXXX....XXXX..", "..XXX.LLLL.XXX..", ".XXX.LL..AA.XXX.", "XXXX.L....A.XXXX", "XXXX.L....D.XXXX", ".XXX.AA..DD.XXX.", "..XXX.ADDD.XXX..", "..XXXX....XXXX..", ".XXXXXXXXXXXXXX.", "XXXX.XXXXXX.XXXX", ".X....XXXX....X.", "......XXXX......"],
    sun: [".......LL.......", ".L.....LL.....L.", "..LL........LL..", "..LA..XXXX..AL..", ".....XYYYYX.....", "....XYYYBBBX....", "...XYYYBBBBBX...", "LL.XYYBBBBBbX.AA", "LL.XYBBBBBBbX.AA", "...XYBBBBBbbX...", "....XBBBbbbX....", ".....XbbbbX.....", "..AD..XXXX..DA..", "..AA........AA..", ".A.....AA.....A.", ".......AA......."],
    moon: ["........XX......", ".....XXXX.......", "...XXYYX........", "..XYYYX....L....", "..XYYX....LLA...", ".XYYBX.....A....", ".XYYBX..........", ".XYYBBX.........", ".XYBBBX........X", ".XYBBBBXX....XXX", "..XYBBBBBXXXXbX.", "..XBBBBBBBBbbX..", "...XXBBBbbbXX...", ".....XXXXXX.....", "................", "................"],
    wind: ["................", "........LLLL....", ".......LL..AA...", "............A...", "XXXXXXXXXXXXA...", ".XXXXXXXXXXX....", "................", "LLLLLLLLLLLLL...", ".AAAAAAAAAAAAA..", ".............AA.", "XXXXXXXXX.....A.", ".XXXXXXXXX...AA.", ".........X.DDD..", "......X..X......", "......XXXX......", "................"],
    cut: ["................", "..XXXX..........", ".XYYYYX......XX.", ".XY..bX.....XLLX", ".XY..bX....XLAAX", ".XBBBBX...XLAADX", "..XXXXX..XLAADX.", "......XXXLAAX...", "......XXBYXX....", "......XXXLAAX...", "..XXXXX..XLAADX.", ".XBBBBX...XLAADX", ".XY..bX....XLAAX", ".XY..bX.....XLLX", ".XYYYYX......XX.", "..XXXX.........."],
    quill: ["..........XXXXX.", "........XXLLLLLX", ".......XLLAAAAAX", "......XLLAAYAAX.", ".....XLLAAYAAX..", ".....XLAAYAADXX.", "....XLLAYAA.X...", "....XLAYAAXX....", "...XLLYAADX.....", "...XLYAADX......", "..XX.YADX.......", "..XXYADX........", "..XBBXX.........", ".XXbX...........", ".XXX..YYYYYYYYY.", "......bbbbbbbbb."],
  };
  Object.entries(I).forEach(([k, v]) => (S["i-" + k] = ascii(v)));

  // ---------- scenes ----------
  const BAYER = [[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]].map((r) => r.map((v) => (v + 0.5) / 16));
  const rng = (s) => () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296);
  const hash = (x, y) => { let h = (x * 374761393 + y * 668265263) | 0; h = Math.imul(h ^ (h >>> 13), 1274126177); return ((h ^ (h >>> 16)) >>> 0) / 4294967296; };
  const noise = (x, y) => { const a = Math.floor(x), b = Math.floor(y), u = x - a, v = y - b, s = (t) => t * t * (3 - 2 * t);
    const m = (p, q, t) => p + (q - p) * t; return m(m(hash(a, b), hash(a + 1, b), s(u)), m(hash(a, b + 1), hash(a + 1, b + 1), s(u)), s(v)); };
  // pick from a ramp with ordered dither, so every tone step is a Bayer pattern
  const ramp = (r, t, x, y) => { const f = Math.max(0, Math.min(0.9999, t)) * (r.length - 1), i = Math.floor(f); return r[f - i > BAYER[y & 3][x & 3] ? i + 1 : i]; };

  const LUT = {
    hearth: {
      sky: ["#161210", "#1D1512", "#2A1913", "#421F15", "#642817", "#8D381B", "#B95425", "#DB8240"], glow: "#EDB066",
      far: "#4A2A1B", mid: "#39301D", keep: "#2A1A13", win: "#F4A94C",
      grass: ["#231F13", "#33301B", "#434629", "#4E633C", "#677947", "#859157", "#AFA35C"], tip: ["#677947", "#859157", "#AFA35C"], flower: ["#D4A34A", "#C9532E", "#E6D3A8"],
    },
    vellum: {
      sky: ["#F4ECD9", "#F2E6CC", "#F0DDB9", "#EED2A2", "#EAC48B", "#E4B377"], glow: "#F8EBC8",
      far: "#B9A878", mid: "#96935C", keep: "#8C7650", win: "#F4ECD9",
      grass: ["#4A4C2A", "#4E633C", "#677947", "#788749", "#939A58", "#B0A861", "#CDB973"], tip: ["#939A58", "#B0A861", "#D6C27C"], flower: ["#C9331A", "#F4ECD9", "#D9A03C"],
    },
  };
  const hex = (h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16));
  const cache = new Map();
  const surface = (w, h) => {
    const img = new ImageData(w, h);
    return { w, h, img, mask: null, put(x, y, c) { x |= 0; y |= 0; if (x < 0 || y < 0 || x >= w || y >= h) return; if (this.mask) this.mask[y * w + x] = 1; const i = (y * w + x) * 4, [r, g, b] = hexes[c] || (hexes[c] = hex(c)); img.data[i] = r; img.data[i + 1] = g; img.data[i + 2] = b; img.data[i + 3] = 255; } };
  };
  const hexes = {};

  // The meadow: dithered sky, two hills, a keep, then grass painted blade by blade from back to front.
  // Sky and land only; the low sun goes between them. `land` marks every pixel that hides it.
  const ground = (w, h, theme, { horizon = 0.56, keep = 0.8, seed = 7, calm = 1.5 } = {}) => {
    const id = [w, h, theme, horizon, keep, seed, calm].join();
    if (cache.has(id)) return cache.get(id);
    const L = LUT[theme], s = surface(w, h), hz = Math.round(h * horizon), r = rng(seed);
    const ridge = (x, amp, f, o) => Math.round(amp * (noise(x / f + o, 3.1) - 0.5) * 2);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      const cloud = noise(x / 34, y / 5 + 40) > 0.66 ? 0.09 : 0;
      s.put(x, y, ramp(L.sky, Math.pow(Math.min(1, y / Math.max(1, hz)), calm) * 0.98 + cloud * (y / hz), x, y));
    }
    // the low sun rests half behind the hills
    const sr = Math.max(5, Math.round(h * 0.09)), sx = Math.round(w * (keep > 0.5 ? 0.36 : 0.7)), sy = hz - Math.round(sr * 0.7);
    const land = (s.mask = new Uint8Array(w * h));
    // keep on the far hill
    const kx = Math.round(w * keep), ky = hz - Math.round(h * 0.055) + ridge(kx, h * 0.03, 40, 2);
    const block = (x, y, bw, bh) => { for (let j = 0; j < bh; j++) for (let i = 0; i < bw; i++) s.put(x + i, y + j, L.keep); for (let i = 0; i < bw; i += 2) s.put(x + i, y - 1, L.keep); };
    if (keep > 0) { const u = h > 110 && w > 150 ? 2 : 1; block(kx - 7 * u, ky - 5 * u, 14 * u, 12 * u); block(kx - 9 * u, ky - 9 * u, 4 * u + 1, 16 * u); block(kx + 5 * u, ky - 12 * u, 4 * u + 1, 18 * u); block(kx - 2 * u, ky - 8 * u, 4 * u + 1, 12 * u);
      [[-7, -5], [7, -8], [0, -4]].forEach(([a, b]) => { s.put(kx + a * u, ky + b * u, L.win); s.put(kx + a * u, ky + b * u + 1, L.win); }); }
    for (let x = 0; x < w; x++) {
      const a = hz - Math.round(h * 0.05) + ridge(x, h * 0.03, 40, 2), b = hz - Math.round(h * 0.015) + ridge(x, h * 0.022, 26, 9);
      for (let y = a; y < h; y++) s.put(x, y, L.far);
      for (let y = b; y < h; y++) s.put(x, y, (y - b < 2 && BAYER[y & 3][x & 3] > 0.5) ? L.far : L.mid);
    }
    // ground tone
    const g0 = hz + Math.round(h * 0.02);
    for (let y = g0; y < h; y++) for (let x = 0; x < w; x++) {
      const d = (y - g0) / (h - g0);
      s.put(x, y, ramp(L.grass, 0.72 - d * 0.62 + (noise(x / (10 + d * 26), y / (2 + d * 7)) - 0.5) * 0.42, x, y));
    }
    // blades
    for (let y = g0; y < h + 8; y += 1) {
      const d = (y - g0) / (h - g0), n = Math.round(w * (0.10 + 0.05 * (1 - d)));
      for (let k = 0; k < n; k++) {
        const x = Math.floor(r() * w), tall = Math.max(1, Math.round((0.8 + d * d * h * 0.085) * (0.6 + r() * 0.8)));
        const light = noise(x / (12 + d * 30), y / (4 + d * 9)), lean = r() < 0.5 ? 1 : -1, base = 0.12 + (1 - d) * 0.34 + (light - 0.5) * 0.4;
        for (let j = 0; j < tall; j++) {
          const t = tall < 2 ? 0.5 : j / (tall - 1), bx = x + (t > 0.72 && tall > 4 ? lean : 0);
          s.put(bx, y - j, j === tall - 1 && light > 0.5 ? L.tip[Math.floor(r() * 3)] : L.grass[Math.max(0, Math.min(6, Math.round((base + t * 0.36) * 6)))]);
        }
        if (tall > 3 && r() < 0.022) { const f = L.flower[Math.floor(r() * 3)]; s.put(x + lean, y - tall, f); if (d > 0.45) { s.put(x + lean + 1, y - tall, f); s.put(x + lean, y - tall - 1, f); } }
      }
    }
    const out = { img: s.img, land, w, h, sr, sx, sy }; cache.set(id, out); return out;
  };
  // Suns ride a wheel that only turns one way: turn 1 is above the scene, 0 is at rest on the horizon, below 0 has set.
  const sun = (img, g, theme, turn) => {
    if (turn <= -1 || turn >= 1) return;
    const c = hex(LUT[theme].glow), R = g.sr, a = (turn * Math.PI) / 2, cx = g.sx + Math.round((1 - Math.cos(a)) * g.w * 0.16), cy = Math.round(g.sy - Math.sin(a) * (g.sy + R));
    for (let y = -R; y <= R; y++) for (let x = -R; x <= R; x++) {
      const X = cx + x, Y = cy + y; if (x * x + y * y >= R * R || X < 0 || Y < 0 || X >= g.w || Y >= g.h || g.land[Y * g.w + X]) continue;
      const i = (Y * g.w + X) * 4; img.data[i] = c[0]; img.data[i + 1] = c[1]; img.data[i + 2] = c[2];
    }
  };
  const meadow = (w, h, theme, o) => { const g = ground(w, h, theme, o); if (!g.done) { g.done = new ImageData(new Uint8ClampedArray(g.img.data), w, h); sun(g.done, g, theme, 0); } return g.done; };
  // Mid-change: `k` is the light, 0 day to 1 night; `wheel` counts suns, even ones by day and odd ones by night.
  // Both themes share one drawing, so every pixel just changes colour.
  const between = (w, h, k, wheel, o) => {
    const a = ground(w, h, "vellum", o), b = ground(w, h, "hearth", o), out = new ImageData(w, h), p = a.img.data, q = b.img.data, z = out.data;
    for (let i = 0; i < z.length; i++) z[i] = p[i] + (q[i] - p[i]) * k;
    for (const n of [Math.floor(wheel), Math.floor(wheel) + 1]) sun(out, a, n % 2 ? "hearth" : "vellum", n - wheel);
    return out;
  };

  // The war standard: one cloth sprite, eight wave frames in a strip, played with steps(8).
  const FR = 8, BW = 74, CL = 66, CH = 40;
  const weave = (charge) => {
    const g = new Grid(CL, CH);
    g.poly("R", [[0, 0], [CL, 5], [CL - 15, 20], [CL, 35], [0, 40]]);
    const src = g.d.slice(), at = (x, y) => (x < 0 ? "R" : x >= CL || y < 0 || y >= CH ? "." : src[y * CL + x]);
    for (let y = 0; y < CH; y++) for (let x = 0; x < CL; x++) if (at(x, y) !== "." && [[1, 0], [0, 1], [0, -1]].some(([a, b]) => at(x + a, y + b) === "." )) g.set(x, y, "G");
    for (let y = 0; y < CH; y++) for (let x = 0; x < CL; x++) if (g.get(x, y) === "R" && [[2, 0], [0, 2], [0, -2]].some(([a, b]) => at(x + a, y + b) === ".")) g.set(x, y, "r");
    return g.stamp(charge, 9, 3);
  };
  const DARK = { R: "#B02E15", r: "#7A1D0C", G: "#A87A30", g: "#6B4718", C: "#D3C09A", c: "#A48860", L: "#C9A557", y: "#D08F3A", K: "#2B0D08" };
  const LITE = { R: "#EE5A2E", r: "#A82D14", G: "#E8C272", g: "#9C6D2B", C: "#FFF8E8", c: "#D9C194", L: "#F6DD9C", y: "#FFCB72", K: "#2B0D08" };
  // Family flags: the same cloth, pole and wind with another field and charge. Original motifs, 34 x 34 cells, seen in tones of the meadow and hearth.
  const tone = (p, k, to) => Object.fromEntries(Object.entries(p).map(([n, c]) => { const t = hex(to); return [n, n === "K" ? c : "#" + hex(c).map((v, i) => Math.round(v + (t[i] - v) * k).toString(16).padStart(2, "0")).join("")]; }));
  const fill = (g, k, f) => { for (let y = 0; y < g.h; y++) for (let x = 0; x < g.w; x++) if (f(x + 0.5, y + 0.5)) g.set(x, y, k); return g; };
  // a rounded stone: 1 body, 2 lit upper edge, 3 shaded foot
  const stone = (g, [a, b, c], cx, cy, rx, ry, turn = 0) => {
    const co = Math.cos(turn), si = Math.sin(turn), at = (x, y) => { const u = (x - cx) * co + (y - cy) * si, v = (y - cy) * co - (x - cx) * si; return Math.abs(u / rx) ** 2.5 + Math.abs(v / ry) ** 2.5 <= 1; };
    const t = new Grid(g.w, g.h); fill(t, a, at); fill(t, b, (x, y) => at(x, y) && !at(x - 0.6, y - 1.2)); fill(t, c, (x, y) => at(x, y) && !at(x + 0.5, y + 1.6)); return g.stamp(t.outline("K"), 0, 0);
  };
  const near = (x, y, ax, ay, bx, by) => { const t = Math.max(0, Math.min(1, ((x - ax) * (bx - ax) + (y - ay) * (by - ay)) / ((bx - ax) ** 2 + (by - ay) ** 2))); return Math.hypot(x - ax - t * (bx - ax), y - ay - t * (by - ay)); };
  const PEB = { S: "#EADFC6", s: "#FFF6E0", t: "#BFAE88", O: "#DD7350", o: "#F29A74", q: "#A84C30", V: "#A886A4", v: "#C6A8C0", w: "#785A76", B: "#D4A34A", b: "#F0CF86", d: "#8A5E22" };
  const pill = (g, [a, b, c], ax, ay, bx, by, r) => { const at = (x, y) => (ax === bx ? Math.hypot(x - ax, y - ay) : near(x, y, ax, ay, bx, by)) <= r, t = new Grid(g.w, g.h); fill(t, a, at); fill(t, b, (x, y) => at(x, y) && !at(x, y - 1)); fill(t, c, (x, y) => at(x, y) && !at(x, y + 1.6)); return g.stamp(t.outline("K"), 0, 0); };
  const disc = (x, y, cx, cy, r) => Math.hypot(x - cx, y - cy) <= r;
  // lit(g, [body, lit, shade], test): fill a shape with a lit upper edge and a shaded foot, outline it, stamp it
  const lit = (g, [a, b, c], at, line = true) => { const t = new Grid(g.w, g.h); fill(t, a, at); fill(t, b, (x, y) => at(x, y) && !at(x, y - 1)); fill(t, c, (x, y) => at(x, y) && !at(x, y + 1.6)); return g.stamp(line ? t.outline("K") : t, 0, 0); };
  const inside = (pts) => (x, y) => { let n = false; for (let i = 0, j = pts.length - 1; i < pts.length; j = i++) { const [a, b] = pts[i], [c, d] = pts[j]; if (b > y !== d > y && x < ((c - a) * (y - b)) / (d - b) + a) n = !n; } return n; };
  const CORAL = ["O", "o", "q"], CREAM = ["S", "s", "t"];
  const CANARY = { R: "#5E4470", r: "#412E50" }, NEMO = { R: "#1F3D2E", r: "#122619" }, OMNI = { R: "#96702A", r: "#6A4D1A" };
  const FUN = { R: "#7A3550", r: "#552338" }, QWEN = { R: "#94502F", r: "#69351D" }, MOON = { R: "#292A52", r: "#1A1B38" }, FIRE = { R: "#C4B490", r: "#9A8762" };
  const GOLD = { ...PEB, Y: "#EDBE4A", y: "#FBE08E", z: "#B27A24", E: "#1F2830" };
  const IRIS = { ...PEB, V: "#B3A5E8", v: "#DDD5F8", w: "#6A58AE" };
  const LIME = { ...PEB, A: "#A3CC52", a: "#D6EE94", e: "#6A9430" };
  const SAGE = { R: "#6A7A5E", r: "#47553F" };
  const FLAG = {
    // coral cluster: separate pills and dots in two staggered rows, with cloth showing between them
    "cohere-a": { field: SAGE, pal: PEB, charge() { const g = new Grid(34, 34); pill(g, ["S", "s", "t"], 6, 10, 15, 10, 5); pill(g, ["O", "o", "q"], 28, 10, 28, 10, 4); pill(g, ["B", "b", "d"], 6, 24, 6, 24, 4); pill(g, ["O", "o", "q"], 19, 24, 28, 24, 5); return g; } },
    // speech seal: an angular C on a shield, with one ember in its mouth
    "cohere-c": { field: SAGE, pal: { ...PEB, N: "#2A2018" }, charge() {
      const g = new Grid(34, 34), sh = (k, m) => g.poly(k, [[2 + m, 1 + m], [32 - m, 1 + m], [32 - m, 17 - m * 0.2], [28 - m * 0.8, 25 - m * 0.5], [17, 33 - m * 1.3], [6 + m * 0.8, 25 - m * 0.5], [2 + m, 17 - m * 0.2]]); sh("K", 0); sh("B", 1); sh("d", 2.6); sh("N", 3.6);
      const c = new Grid(34, 34); c.poly("S", [[13, 6.5], [22, 6.5], [25, 5], [25, 12.5], [22.5, 12.5], [20.5, 10], [15.5, 10], [13.5, 12], [13.5, 19], [15.5, 21], [20, 21], [22.5, 18.5], [25, 18.5], [23, 22.5], [20, 25], [13, 25], [9, 21], [9, 10.5]]);
      for (let y = 0; y < 34; y++) for (let x = 0; x < 34; x++) if (c.get(x, y) === "S") g.set(x, y, c.get(x, y - 1) === "." ? "s" : c.get(x, y + 1) === "." ? "t" : "S");
      return g.poly("O", [[19, 12.7], [21.8, 15.5], [19, 18.3], [16.2, 15.5]]).dots("o", [[18, 13, 2, 1]]); } },
    // a coral sprig with pebble leaves
    "cohere-b": { field: { R: "#4B6243", r: "#33452F" }, pal: { ...PEB, V: "#B08BB0", v: "#D3B4D0", w: "#7C5A7C" }, charge() {
      const g = new Grid(34, 34); fill(g, "B", (x, y) => Math.min(near(x, y, 17, 33, 17, 10), near(x, y, 17, 27, 8, 19), near(x, y, 17, 24, 26, 15)) < 1.3); g.outline("K");
      stone(g, ["O", "o", "q"], 17, 7.5, 5, 6.5); stone(g, ["V", "v", "w"], 8, 17, 6, 4.6, 0.7); stone(g, ["V", "v", "w"], 26.5, 13.5, 6, 4.6, -0.7); stone(g, ["S", "s", "t"], 10, 27, 4.4, 3.2, 0.45); stone(g, ["S", "s", "t"], 24.5, 25.5, 4.4, 3.2, -0.45); return g; } },
    // a parakeet in profile: round head, hooked beak, folded wing, long tail
    "parakeet-a": { field: { R: "#2F5552", r: "#1F3B3A" }, pal: { ...PEB, M: "#8FB36A", m: "#C0DA92", n: "#5C7C42", E: "#1F2830" }, charge() {
      const g = new Grid(34, 34); pill(g, ["B", "b", "d"], 12, 22, 6, 31, 2); pill(g, ["M", "m", "n"], 19, 15, 13, 23, 5.6); g.poly("O", [[25, 7], [29.5, 9], [29, 14], [26, 12]]);
      stone(g, ["B", "b", "d"], 21, 9.5, 6, 5.6); stone(g, ["S", "s", "t"], 14, 19.5, 3.4, 6.4, 0.62); g.rect("E", 22, 8, 2, 2); g.rect("B", 16, 27, 2, 3); g.rect("B", 20, 25, 2, 5); g.rect("B", 11, 30, 15, 2); return g.outline("K"); } },
    // three links, each over one neighbour and under the other
    "whisper-a": { field: { R: "#3E4A50", r: "#28323A" }, pal: { S: "#EADFC6", O: "#C9AE80", V: "#9DB0A4", s: "#FFF6E0", o: "#E2CC9C", v: "#BCCBBF" }, charge() {
      const g = new Grid(34, 34), L = [0, 1, 2].map((i) => { const a = Math.PI / 2 + (i * Math.PI) / 3, u = Math.cos(a) * 8.2, v = Math.sin(a) * 8.2; return (x, y) => Math.abs(near(x, y, 17 - u, 17 - v, 17 + u, 17 + v) - 5.7); });
      for (let y = 0; y < 34; y++) for (let x = 0; x < 34; x++) { const d = L.map((f) => f(x + 0.5, y + 0.5)); let top = null; for (let i = 0; i < 3; i++) if (d[i] < 2.6 && (top === null || (i + 1) % 3 === top)) top = i; if (top !== null) g.set(x, y, d[top] > 1.6 ? "K" : "SOV"[top]); }
      const c = g.d.slice(); for (let y = 1; y < 34; y++) for (let x = 0; x < 34; x++) { const k = c[y * 34 + x]; if ("SOV".includes(k) && c[(y - 1) * 34 + x] === "K") g.set(x, y, k.toLowerCase()); } return g; } },
    // a spoken wave on a six-sided shield
    "whisper-b": { field: { R: "#3E4A50", r: "#28323A" }, pal: { H: "#D4A34A", h: "#8A5E22", N: "#1F2830", S: "#EADFC6", s: "#FFF6E0", O: "#DD7350", o: "#F29A74" }, charge() {
      const g = new Grid(34, 34), hexa = (k, m) => g.poly(k, [[17, m], [32 - m * 0.87, 8.5 + m * 0.5], [32 - m * 0.87, 25.5 - m * 0.5], [17, 34 - m], [2 + m * 0.87, 25.5 - m * 0.5], [2 + m * 0.87, 8.5 + m * 0.5]]); hexa("K", 0); hexa("H", 1.2); hexa("h", 3); hexa("N", 4);
      [[7, 3], [10, 7], [13, 4], [16, 10], [19, 6], [22, 8], [25, 3]].forEach(([x, h], i) => { const k = i === 3 ? "O" : "S"; g.rect(k, x, 17 - h, 2, h * 2).rect(k.toLowerCase(), x, 17 - h, 2, 1); }); return g; } },
    // sound running forward: three chevrons, each louder than the last
    "nemotron-a": { field: NEMO, pal: LIME, charge() {
      const g = new Grid(34, 34); [[2, 6], [11, 10], [20, 14]].forEach(([x, h], i) => { const d = h * 0.5; lit(g, i ? ["A", "a", "e"] : CREAM, inside([[x, 17 - h], [x + 5, 17 - h], [x + 5 + d, 17], [x + 5, 17 + h], [x, 17 + h], [x + d, 17]])); }); return g; } },
    // a canary at full song: slim, upright, head thrown back, facing the pole (Parakeet looks away from it)
    "canary-a": { field: CANARY, pal: GOLD, charge() {
      const g = new Grid(34, 34), Y = ["Y", "y", "z"];
      lit(g, Y, inside([[20, 21], [25, 18], [33, 28], [30.6, 28.4], [30, 31.4], [27.6, 30]]));
      stone(g, Y, 18.4, 18, 8.8, 6.4, 0.78); stone(g, Y, 12.6, 9.6, 5, 4.9); fill(g, "Y", (x, y) => disc(x, y, 14.6, 13.4, 3.6)); fill(g, "y", (x, y) => disc(x, y, 12.6, 16.5, 2));
      stone(g, CREAM, 22, 18.6, 6.6, 3.1, 0.9); g.rect("t", 21, 18, 2, 1).rect("t", 22, 20, 2, 1).rect("t", 23, 22, 2, 1);
      g.poly("O", [[9, 6.6], [3.4, 1.6], [6, 8.6]]).poly("q", [[8.4, 9], [2.4, 8.6], [7.6, 11.6]]);
      g.rect("E", 11, 7, 2, 2); g.rect("B", 15, 25, 2, 4).rect("B", 19, 25, 2, 4); g.rect("B", 7, 29, 20, 2).rect("d", 7, 30, 20, 1); return g.outline("K"); } },
    // a desk globe on a brass arm: every line of longitude is a language
    "omnilingual-a": { field: OMNI, pal: { ...PEB, T: "#2C6C80", U: "#1D4A5E", H: "#EFC766", h: "#A87A30" }, charge() {
      const g = new Grid(34, 34), c = 15.5, m = 13.5, R = 11.4, at = (x, y) => disc(x, y, c, m, R), t = fill(new Grid(34, 34), "T", at);
      const arm = (x, y) => { const d = Math.hypot(x - c, y - m); return (d > 13.6 && d < 16.4 && x - c > 1 - (y - m) * 0.55 && y > 4) || (x > 13 && x < 18 && y > 27 && y < 31) || (x > 7 && x < 24 && y > 30 && y < 33); };
      lit(g, ["H", "s", "h"], arm); fill(t, "U", (x, y) => at(x, y) && !disc(x, y, c - 2.2, m - 2, R));
      fill(t, "s", (x, y) => at(x, y) && (Math.abs(y - m) < 1 || Math.abs(x - c) < 1 || Math.abs(Math.hypot((x - c) / 6.9, (y - m) / R) - 1) < 0.1)); fill(t, "O", (x, y) => Math.abs(x - c) < 2 && Math.abs(y - m) < 2); return g.stamp(t.outline("K"), 0, 0); } },
    // two voices braided into one wave, over and under
    "funasr-b": { field: FUN, pal: GOLD, charge() {
      const g = new Grid(34, 34), w = (s) => (x, y) => { const t = ((x - 1) / 32) * Math.PI * 3, m = 17 + s * Math.sin(t) * 9; return x > 0.6 && x < 33.4 && Math.abs(y - m) / Math.hypot(1, Math.cos(t) * 2.65) < 2.3; }, a = w(1), b = w(-1);
      lit(g, CORAL, a); lit(g, ["Y", "y", "z"], b); const over = new Grid(34, 34); lit(over, CORAL, a); for (let y = 0; y < 34; y++) for (let x = 0; x < 34; x++) if ((x > 6 && x < 17 || x > 28) && over.get(x, y) !== ".") g.set(x, y, over.get(x, y)); return g; } },
    // an open six-point star, laid on its side: six cut arms turning round an empty hexagon
    "qwen3-a": { field: QWEN, pal: IRIS, charge() {
      const g = new Grid(34, 34), c = 17, H = Math.PI / 6, at = (a, r) => [c + Math.cos(a) * r, c + Math.sin(a) * r];
      for (let i = 0; i < 6; i++) { const a = i * 2 * H; g.poly(i % 2 ? "V" : "v", [at(a - H, 4), at(a - H, 10.8), at(a, 17), at(a + H, 4)]).poly("w", [at(a, 17), at(a + H, 10.8), at(a + H, 4)]); }
      g.poly(".", Array.from({ length: 6 }, (_, i) => at(i * 2 * H + H, 6))); return g.outline("K"); } },
    // a crescent moon laying its light on still water
    "moonshine-a": { field: MOON, pal: { ...GOLD, A: "#7C8CC0", a: "#C3CCE8", e: "#4D5992" }, charge() {
      const g = new Grid(34, 34); lit(g, ["Y", "y", "z"], (x, y) => disc(x, y, 15.4, 11.4, 10.8) && !disc(x, y, 20.4, 8, 8.8));
      lit(g, ["A", "a", "e"], (x, y) => (y > 24 && y < 27 && x > 2 && x < 32) || (y > 29 && y < 32 && x > 8 && x < 26)); for (const [x, y, w] of [[10, 24, 12], [13, 29, 8]]) g.rect("y", x, y, w, 1).rect("Y", x, y + 1, w, 2);
      return lit(g, CREAM, inside([[24, 5], [25.4, 8.6], [29, 10], [25.4, 11.4], [24, 15], [22.6, 11.4], [19, 10], [22.6, 8.6]])); } },
    // a living ember: one plume, three tongues, a white heart
    "firered-a": { field: FIRE, pal: { ...GOLD, F: "#B3261B", f: "#D8452C", h: "#7A1512" }, charge() {
      const g = new Grid(34, 34); g.path("F", "M24 47 Q8 46 6 33 Q5 24 11 17 Q12 23 16 25 Q14 12 27 1 Q27 11 34 17 Q36 19 36 22 Q39 20 39 14 Q46 25 42 35 Q38 46 24 47 Z");
      const at = g.d.slice(), s = (x, y) => y >= 0 && y < 34 && at[y * 34 + x] === "F"; for (let y = 0; y < 34; y++) for (let x = 0; x < 34; x++) if (s(x, y)) { if (!s(x - 1, y)) g.set(x, y, "f"); else if (!s(x + 1, y) || !s(x, y + 1)) g.set(x, y, "h"); }
      g.path("O", "M24 45 Q13 44 12 34 Q12 29 15 27 Q19 29 21 27 Q20 19 27 13 Q28 21 33 25 Q36 28 36 33 Q35 44 24 45 Z"); g.path("Y", "M24 45 Q17 44 17 37 Q18 31 25 24 Q26 31 30 34 Q32 37 31 40 Q29 45 24 45 Z"); g.path("s", "M24 45 Q20 43 21 39 Q22 36 25 33 Q28 38 28 41 Q27 45 24 45 Z"); return g.outline("K"); } },
  };
  const standard = (n) => {
    const id = "cloth" + n; if (cache.has(id)) return cache.get(id);
    const f = FLAG[n], p = f ? { ...PAL, ...f.pal, ...f.field } : PAL, v = { cloth: weave(f ? f.charge() : new Grid(34, 34).stamp(S.charge, 1, 1).outline("K")), base: p, dark: f ? tone(p, 0.27, "#1A0F0A") : DARK, lite: f ? tone(p, 0.17, "#FFEFC8") : LITE };
    cache.set(id, v); return v;
  };
  const banner = (ph, n = "") => {
    const { cloth, base, dark, lite } = standard(n), id = "banner" + ph + n; if (cache.has(id)) return cache.get(id);
    const s = surface(BW * FR, ph);
    for (let f = 0; f < FR; f++) {
      const o = f * BW;
      for (let y = 3; y < ph; y++) { s.put(o + 1, y, "#8A5E22"); s.put(o + 2, y, "#D4A34A"); s.put(o + 3, y, "#6B4718"); }
      [[2, 0], [1, 1], [2, 1], [3, 1], [1, 2], [2, 2], [3, 2]].forEach(([x, y]) => s.put(o + x, y, y === 1 && x === 2 ? "#F7EBD2" : "#D4A34A"));
      for (let x = 0; x < CL; x++) {
        const k = x / CL, a = 3.4 * Math.min(1, k * 1.6), p = 2 * Math.PI * (x / 34 - f / FR);
        const dy = Math.round(a * Math.sin(p)), slope = Math.cos(p) * Math.min(1, 0.35 + k);
        for (let y = 0; y < CH; y++) {
          const key = cloth.get(x, y); if (key === ".") continue;
          const b = BAYER[y & 3][x & 3], m = slope > 0.1 && slope * 0.95 > b ? dark : slope < -0.1 && -slope * 0.8 > b ? lite : base;
          s.put(o + 4 + x, y + dy + 7, m[key]);
        }
      }
      // tuft hiding the foot of the pole
      [[0, 2], [1, 4], [2, 3], [3, 5], [4, 3], [5, 2]].forEach(([x, t]) => { for (let j = 0; j < t; j++) s.put(o + x, ph - 1 - j, j > 2 ? "#859157" : "#4E633C"); });
    }
    cache.set(id, s.img); return s.img;
  };

  // ---------- elements ----------
  const themeOf = (el) => (el.closest("[data-theme]")?.dataset.theme === "vellum" ? "vellum" : "hearth");
  const live = new Set();
  // turn(root, theme): changes the theme. The low sun sets while the next comes down from above, always the same way round.
  // A click halfway sends the wheel on to the sun after; only the light turns back.
  const TURN = 1400, sky = { raf: 0, root: null, last: 0, wheel: 0, from: 0, to: 0, u: 1 };
  const seen = (e) => { const r = e.getBoundingClientRect(); return r.width && r.bottom > 0 && r.right > 0 && r.top < innerHeight && r.left < innerWidth; };
  const redraw = () => live.forEach((e) => e.draw());
  // The page's own ground colour says how far the light has turned, so sky and page can never drift apart.
  const light = () => { const [d, n] = ["vellum", "hearth"].map((t) => hex(LUT[t].sky[0])[0]), v = parseFloat(getComputedStyle(sky.root).getPropertyValue("--bg").replace(/^\D+/, "")); return v >= 0 ? Math.max(0, Math.min(1, (v - d) / (n - d))) : +(sky.root.dataset.theme === "hearth"); };
  // cubic-bezier(.65, 0, .35, 1), the same curve as --turn in roar.css: soft start, quick middle, soft landing
  const ease = (u) => { let a = 0, b = 1; for (let i = 0; i < 24; i++) { const s = (a + b) / 2; 3 * (1 - s) ** 2 * s * 0.65 + 3 * (1 - s) * s * s * 0.35 + s ** 3 < u ? (a = s) : (b = s); } const s = (a + b) / 2; return s * s * (3 - 2 * s); };
  const tick = (now) => {
    const d = Math.max(0, now - (sky.last ?? now)) / TURN; sky.last = now;
    sky.u = Math.min(1, sky.u + d);
    // run on the colours' own clock, so sun and colours share every frame; a click halfway falls back to ours
    if (!(sky.from % 1)) { sky.css ||= sky.root.getAnimations().find((a) => a.transitionProperty === "--bg"); const at = sky.css?.currentTime; if (at != null) sky.u = Math.min(1, at / TURN); }
    sky.wheel = sky.from + (sky.to - sky.from) * (sky.from % 1 ? 1 - (1 - sky.u) ** 2 : ease(sky.u));
    if (sky.u === 1) { sky.raf = 0; delete sky.root.dataset.turning; return redraw(); }
    live.forEach((e) => e.localName === "px-scene" && e.draw());
    sky.raf = requestAnimationFrame(tick);
  };
  const turnTo = (root, theme) => {
    const goal = theme === "hearth" ? 1 : 0;
    if (root.dataset.motion === "off" || matchMedia("(prefers-reduced-motion: reduce)").matches) { cancelAnimationFrame(sky.raf); sky.raf = 0; delete root.dataset.turning; root.dataset.theme = theme; return redraw(); }
    if (root.dataset.theme === theme) return;
    if (!sky.raf) { sky.wheel = sky.to = 1 - goal; sky.raf = requestAnimationFrame(tick); }
    sky.from = sky.wheel; sky.to++; sky.u = 0; sky.last = sky.css = null; // the clock starts on the next frame, as the CSS does
    sky.root = root; root.dataset.turning = ""; root.dataset.theme = theme;
  };
  // Inside a scaled device frame a canvas gets a full-size backing so the browser can shrink it cleanly.
  // The cache holds pixel data, not canvases: Chrome can drop the contents of an idle OffscreenCanvas.
  const blit = (cv, src, px, framed) => {
    const k = framed ? px : 1; cv.width = src.width * k; cv.height = src.height * k;
    const c = cv.getContext("2d");
    if (k === 1) c.putImageData(src, 0, 0);
    else { const t = document.createElement("canvas"); t.width = src.width; t.height = src.height; t.getContext("2d").putImageData(src, 0, 0); c.imageSmoothingEnabled = false; c.drawImage(t, 0, 0, cv.width, cv.height); }
    cv.style.imageRendering = framed ? "auto" : "pixelated";
  };
  class Px extends HTMLElement {
    connectedCallback() { live.add(this); this.ro ||= new ResizeObserver(() => this.draw()); this.ro.observe(this); this.draw(); }
    disconnectedCallback() { live.delete(this); this.ro.disconnect(); }
  }
  // <px-scene px="4" horizon=".56" keep=".8" calm="3">: fills its box. A higher calm keeps the sky dark or pale for longer, for text.
  customElements.define("px-scene", class extends Px {
    draw() {
      // If paired with a sibling <px-skit>, wait for px-skit to align px so sky+meadow and characters paint in the same frame.
      if (!this.dataset.skitReady && this.parentElement?.querySelector("px-skit")) return;
      const W = this.offsetWidth, H = this.offsetHeight; if (!W || !H) return;
      const px = +this.getAttribute("px") || 4, w = Math.ceil(W / px), h = Math.ceil(H / px), n = (k, d) => (this.hasAttribute(k) ? +this.getAttribute(k) : d);
      const o = { horizon: n("horizon", 0.56), keep: n("keep", 0.8), seed: n("seed", 7), calm: n("calm", 1.5) }, framed = !!this.closest(".uxf-frame");
      const turning = sky.raf && this.closest("[data-theme]") === sky.root; if (turning && this.key && !seen(this)) return;
      const key = turning ? "turning" : [w, h, px, themeOf(this)].join(); if (!turning && key === this.key && this.firstElementChild?.width) return; this.key = key;
      const cv = this.querySelector(":scope > canvas") || this.appendChild(document.createElement("canvas"));
      blit(cv, turning ? between(w, h, light(), sky.wheel, o) : meadow(w, h, themeOf(this), o), px, framed);
      cv.style.width = w * px + "px"; cv.style.height = h * px + "px";
    }
  });
  // <px-banner px="4" pole="90" flag="cohere-a">: 74 x pole cells. Without flag it is the dragon standard.
  customElements.define("px-banner", class extends Px {
    draw() {
      const px = +this.getAttribute("px") || 4, ph = +this.getAttribute("pole") || 56, flag = this.getAttribute("flag") || "", key = [px, ph, flag].join(); if (this.key === key && this.firstElementChild) return; this.key = key;
      this.style.width = BW * px + "px"; this.style.height = ph * px + "px";
      this.innerHTML = ""; const cv = this.appendChild(document.createElement("canvas"));
      blit(cv, banner(ph, flag), px, !!this.closest(".uxf-frame"));
      cv.style.width = BW * FR * px + "px"; cv.style.height = ph * px + "px";
    }
  });
  // <px-art name="jaw">: a mark or icon as SVG.
  // On a coloured face the three tones of a hue collapse to one (--ico-a, --ico-b), so icons stay clear there.
  const ICON = { X: "currentColor", A: "var(--ico-a, var(--red))", L: "var(--ico-a, var(--red-lit))", D: "var(--ico-a, var(--red-deep))", B: "var(--ico-b, var(--brass))", Y: "var(--ico-b, var(--brass-lit))", b: "var(--ico-b, var(--brass-dim))", E: "var(--ico-a, var(--green-text))", e: "var(--ico-a, var(--green))" };
  // name="mark" is Ember Jaw; it picks the master that fits the size it is shown at
  const master = (px) => (px % 48 === 0 ? "jaw" : px % 32 === 0 ? "jaw32" : px % 24 === 0 ? "jaw24" : px % 16 === 0 ? "jaw16" : px > 64 ? "jaw" : "jaw32");
  customElements.define("px-art", class extends Px {
    connectedCallback() { live.add(this); this.draw(); } disconnectedCallback() { live.delete(this); }
    draw() { const a = this.getAttribute("name"), n = a === "mark" ? master(Math.round(parseFloat(getComputedStyle(this).fontSize))) : a; if (!S[n]) return console.error("no sprite", n); this.innerHTML = S[n].svg(n.startsWith("i-") ? ICON : PAL, 'aria-hidden="true"'); }
  });

  // <px-roar>: the mark opening its jaw and roaring, 6 frames moved by CSS steps(6). Still frame: the mark itself.
  customElements.define("px-roar", class extends HTMLElement { connectedCallback() { this.innerHTML = S.roar.svg(PAL, 'aria-hidden="true"'); } });

  window.RoarArt = { Grid, ascii, head, DR, S, PAL, ICON, LUT, meadow, banner, redraw, turn: turnTo, wheel: () => sky.wheel };
})();
