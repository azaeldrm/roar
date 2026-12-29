// The dragon skit: a dragon roars, a princess with a very large ear listens, then tells the knight what it said.
// One 240 x 128 stage, scaled by whole numbers, aligned right: a narrow screen cuts off the dragon's rear. The characters are in sprites3.js (sprites.js on the site), which loads first, after art.js.
(() => {
  const { Grid } = window.RoarArt, { P, W, H, AT, MOUTH, dragon, princess, knight, shadow } = window.RoarSprites3;
  const OWN = { "#": "#5B7043", "=": "#FFC04D", "~": "#F47A42", "+": "#E04122", "%": "#F7EBD2", "@": "#2B0D08" }; // grass, sound, bubble
  // ---------- the stage ----------
  const LINES = [
    "I’ll burn you to a crisp.",
    "Can’t wait to chew on your bones.",
    "The blood of your village will run down the river.",
    "I’ll bite your head off.",
    "Charred human flesh… just what I need.",
    "I’ll burn your entire village.",
    "Give me the sheep and nobody gets toasted.",
  ];
  const at = (cls, g, x, y, pal = P) => g.svg(pal, `class="${cls}" aria-hidden="true" style="left:calc(${x} * var(--p));top:calc(${y} * var(--p));width:calc(${g.w} * var(--p));height:calc(${g.h} * var(--p))"`);
  const wave = (q, k) => { const g = new Grid(44, 44); for (let y = 0; y < 44; y++) for (let x = 0; x < 44; x++) { const d = Math.hypot(x + 0.5, y + 0.5), a = Math.atan2(y + 0.5, x + 0.5); if (d >= q - 1.6 && d < q + 1.2 && a > 0.3 && a < 1.15) g.set(x, y, k); } return g; }; // rings spreading down from the jaw
  const ground = (() => { const g = new Grid(W, 6); for (let x = 1; x < W; x += 4) { const t = 1 + ((x * 7) % 3); if ((x * 13) % 5 < 3) g.rect("#", x, 5 - t, 1, t + 1); } return g; })(); // blades in front of the feet
  const tail = window.RoarArt.ascii(["%%%%%%%", "@%%%%@.", ".@%%%@.", ".@%%@..", "..@%@..", "..@@...", "..@...."]);
  const PARTS = [
    ["shade", () => at("shade", shadow(), ...AT.shadow)],
    ["ground", () => at("ground", ground, 0, H - 6, OWN)],
    ["tail", () => at("tail", tail, 178, 67, OWN)],
    ...["rest", "half", "roarA", "roarB", "open"].map((k, i) => ["d" + i, () => at("d d" + i, dragon(k), ...AT.dragon)]),
    ...["calm", "alarm"].map((k, i) => ["k" + i, () => at("k k" + i, knight(k), ...AT.knight)]),
    ...["listen", "lean", "talk", "talk2"].map((k, i) => ["p" + i, () => at("p p" + i, princess(k), ...AT.princess)]),
    ...[[22, "="], [29, "~"], [36, "+"]].map(([q, k], i) => ["w" + i, () => at("w w" + i, wave(q, k), ...MOUTH, OWN)]),
  ], byId = Object.fromEntries(PARTS), cache = {};
  const part = (id) => (cache[id] ||= byId[id]());
  // roar: jaw opens, waves travel. hear: she leans in. talk: she turns, the bubble opens. rest: back to the start.
  const BEATS = [["roar", 2100], ["hear", 1500], ["talk", 5200], ["rest", 700]], calm = matchMedia("(prefers-reduced-motion: reduce)");
  customElements.define("px-skit", class extends HTMLElement {
    connectedCallback() {
      this.host = this.closest("[data-motion]") || document.body;
      const first = this.still() ? ["shade", "ground", "tail", "d4", "p2", "k1", "w0", "w1", "w2"] : ["shade", "ground", "tail", "d0", "p0", "k0"];
      this.have = new Set(first);
      this.innerHTML = `<div class="stage16"><div class="bub"><small>The dragon says:</small> <q></q></div>${first.map(part).join("")}</div><button type="button" class="again" aria-label="Hear another line from the dragon"></button><span class="sr" aria-live="polite"></span>`;
      this.stage = this.querySelector(".stage16");
      this.dataset.beat = this.still() ? "still" : "rest";
      this.n ??= 0; this.line();
      this.size = () => { const w = this.clientWidth, p = Math.max(2, Math.min(+this.getAttribute("max") || 4, Math.floor(w / W), Math.floor(this.hasAttribute("fit") ? (innerHeight - 290) / (H + 6) : innerHeight / (H + 4)))); this.style.setProperty("--p", p + "px"); this.toggleAttribute("data-crop", w < W * p); this.meadow(p); this.style.setProperty("--edge", Math.max(0, Math.min(12, Math.floor((w - 318) / 4))) + "px"); };
      this.ro = new ResizeObserver(this.size); this.ro.observe(this); this.size();
      this.io = new IntersectionObserver(([e]) => { this.seen = e.isIntersecting; this.play(); }, { threshold: 0.35 }); this.io.observe(this);
      this.mo = new MutationObserver(() => this.play()); this.mo.observe(this.host, { attributes: true, attributeFilter: ["data-motion"] });
      this.again = () => this.play(); calm.addEventListener("change", this.again); document.addEventListener("visibilitychange", this.again);
      this.querySelector("button").onclick = () => { this.hydrateAll(); this.n++; this.line(); this.querySelector(".sr").textContent = this.querySelector(".bub").textContent; if (!this.still()) this.go(2); };
      this.hydrate();
    }
    disconnectedCallback() { clearTimeout(this.t); cancelAnimationFrame(this.hf); this.ro.disconnect(); this.io.disconnect(); this.mo.disconnect(); calm.removeEventListener("change", this.again); document.removeEventListener("visibilitychange", this.again); }
    addPart(id) { if (this.have.has(id)) return; this.have.add(id); this.stage.insertAdjacentHTML("beforeend", part(id)); }
    hydrateAll() { cancelAnimationFrame(this.hf); PARTS.forEach(([id]) => this.addPart(id)); this.ready = true; }
    // Build remaining animation poses one per frame after first paint so frame 1 (meadow + characters) renders immediately.
    hydrate() {
      const todo = PARTS.map(([id]) => id).filter((id) => !this.have.has(id));
      const step = () => {
        if (!todo.length) { this.ready = true; this.play(); return; }
        this.addPart(todo.shift());
        this.hf = requestAnimationFrame(step);
      };
      this.hf = requestAnimationFrame(step);
    }
    // the meadow behind takes the same cell size and lines up with the same grid
    meadow(p) { const s = this.closest(".hero, .end, .skitp")?.querySelector(":scope > px-scene"); if (!s) return; s.dataset.skitReady = "1"; const a = this.stage.getBoundingClientRect(), b = s.parentElement.getBoundingClientRect(), off = (d) => p + ((((-Math.round(d) - p) % p) + p) % p); s.style.setProperty("--sx", -off(a.left - b.left) + "px"); s.style.setProperty("--sy", -off(a.top - b.top) + "px"); if (s.getAttribute("px") !== String(p) || s.at !== s.offsetWidth) { s.setAttribute("px", p); s.at = s.offsetWidth; s.draw(); } }
    still() { return calm.matches || this.host.dataset.motion === "off"; }
    line() { this.querySelector("q").textContent = LINES[this.n % LINES.length]; }
    play() { clearTimeout(this.t); if (this.still()) { this.hydrateAll(); this.dataset.beat = "still"; } else if (this.ready && this.seen && !document.hidden) this.go(0); else this.dataset.beat ||= "rest"; }
    go(i) { clearTimeout(this.t); this.dataset.beat = BEATS[i][0]; this.t = setTimeout(() => { if (i === 2) this.next = true; if (i === 3 && this.next) { this.next = false; this.n++; this.line(); } this.go((i + 1) % 4); }, BEATS[i][1]); }
  });
  window.RoarSkit = { P, W, H, LINES, dragon, princess, knight };
})();
