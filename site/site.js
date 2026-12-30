// Theme, motion, tabs and copy buttons on every page, then the homepage demo.
(() => {
  const d = document.documentElement.dataset, $ = (s, e = document) => [...e.querySelectorAll(s)], put = (k, v) => { try { localStorage.setItem(k, v); } catch {} };
  const tb = $("[data-theme-btn]")[0], mb = $("button[data-motion]")[0];
  const paint = () => { const dark = d.theme !== "vellum"; tb.setAttribute("aria-label", dark ? "Use the light theme" : "Use the dark theme"); mb.setAttribute("aria-label", d.motion === "on" ? "Turn motion off" : "Turn motion on"); mb.title = mb.getAttribute("aria-label"); mb.style.opacity = d.motion === "on" ? 1 : .6; };
  tb.onclick = () => { RoarArt.turn(document.documentElement, d.theme === "vellum" ? "hearth" : "vellum"); put("roar-theme", d.theme); paint(); };
  mb.onclick = () => { d.motion = d.motion === "on" ? "off" : "on"; put("roar-motion", d.motion); paint(); };
  paint();
  // tabs: each tablist drives only its own panels
  const pick = (t) => $("[role=tab]", t.closest("[role=tablist]")).forEach((x) => { const on = x === t; x.classList.toggle("on", on); x.setAttribute("aria-selected", on); x.tabIndex = on ? 0 : -1; document.getElementById(x.getAttribute("aria-controls")).hidden = !on; });
  // on setup.html the address follows the tab, so #kotlin opens the Kotlin guide
  const guide = document.getElementById("setup"), choose = (t) => { pick(t); if (guide) history.replaceState(null, "", "#" + t.id.slice(4)); };
  $("[role=tablist]").forEach((l) => { const all = $("[role=tab]", l); all.forEach((t, i) => { t.onclick = () => choose(t); t.onkeydown = (e) => { const n = { ArrowRight: (i + 1) % all.length, ArrowLeft: (i - 1 + all.length) % all.length, Home: 0, End: all.length - 1 }[e.key]; if (n !== undefined) { e.preventDefault(); choose(all[n]); all[n].focus(); } }; }); });
  if (guide) { const open = () => { const t = document.getElementById("tab-" + location.hash.slice(1)); if (t) pick(t); }; addEventListener("hashchange", open); open(); }
  const copy = async (s) => { try { await navigator.clipboard.writeText(s); return true; } catch { const t = document.createElement("textarea"); t.value = s; t.style.cssText = "position:fixed;top:0;opacity:0"; document.body.append(t); t.select(); const ok = document.execCommand("copy"); t.remove(); return ok; } };
  $("[data-copy]").forEach((b) => (b.onclick = async () => { b.textContent = (await copy(b.previousElementSibling.textContent)) ? "Copied" : "Select it"; setTimeout(() => (b.textContent = "Copy"), 1600); }));
  if (!$(".stage")[0]) return; // the rest is the homepage
  // speed chart: the switch scales each bar to its own model or to the slowest of all
  const bench = $(".bench")[0], strips = $(".strip", bench);
  // each label ends under its tick, then moves just enough to stay in the strip and clear of its neighbour
  const place = () => strips.forEach((s) => {
    const W = s.clientWidth, k = bench.classList.contains("shared") ? +getComputedStyle(s.firstElementChild).getPropertyValue("--s") : 1, t = [...s.lastElementChild.children].map((el) => ({ el, w: el.offsetWidth, x: el.dataset.at * k * W, flow: el.offsetLeft - s.lastElementChild.offsetLeft }));
    t.forEach((o, i) => (o.l = Math.max(0, o.x - o.w, i ? t[i - 1].l + t[i - 1].w + 12 : 0)));
    let end = W; for (const o of [...t].reverse()) { o.l = Math.max(0, Math.min(o.l, end - o.w)); end = o.l - 12; }
    t.forEach((o) => (o.el.style.transform = `translateX(${Math.round(o.l - o.flow)}px)`));
  });
  const scale = $(".seg button", bench); scale.forEach((t) => (t.onclick = () => { bench.classList.toggle("shared", t.dataset.v === "shared"); scale.forEach((x) => x.setAttribute("aria-pressed", x === t)); place(); }));
  new ResizeObserver(place).observe(bench); document.fonts.ready.then(place);
  // bars fill in steps, fastest model first, the first time they come into view
  if (d.motion === "on" && !matchMedia("(prefers-reduced-motion: reduce)").matches && bench.getBoundingClientRect().top > innerHeight) {
    $("li.row", bench).forEach((r, i) => r.style.setProperty("--i", i)); bench.classList.add("armed");
    const fill = () => { bench.classList.replace("armed", "filled"); io.disconnect(); }, io = new IntersectionObserver(([e]) => e.isIntersecting && fill(), { rootMargin: "0px 0px -30% 0px" });
    io.observe(bench); mb.addEventListener("click", () => { bench.classList.remove("armed", "filled"); io.disconnect(); });
  }
  // demo: four connected steps driven on a crisp 100 ms stepped clock
  const bt = $("[data-step]"), pn = $(".stage > div");
  const TICKS = 45, reduced = () => d.motion !== "on" || matchMedia("(prefers-reduced-motion: reduce)").matches;
  let at = 0, tick = 0, ltick = 0, lrf = 3, seen = false, mine = false, hover = false;
  // Step 0: scrolling speech envelope (phrase 1 -> natural pause -> phrase 2), continuous monotonic scroll
  const ENV = [22, 54, 78, 66, 38, 62, 88, 94, 72, 48, 30, 58, 84, 76, 44, 68, 90, 74, 52, 34, 12, 9, 8, 8, 9, 11, 28, 64, 82, 58, 42, 76, 92, 86, 62, 46, 70, 88, 78, 56, 38, 60, 72, 48, 24, 12, 9, 8];
  const lbars = $(".lwave i"), lroar = $(".lroar")[0], lsegs = $(".lvlseg i"), llvl = $("[data-lvl]")[0], lfr = $("[data-frame]")[0];
  // live text: words two back from the newest are locked, the rest may still change
  const LIVE = "Check the Traefik route on my-host, then open the logs".split(" "), ltext = $("[data-ltext]")[0];
  const draw0 = (k, still) => {
    const n = still ? 6 : Math.min(LIVE.length, Math.max(0, Math.floor((k - 3) / 3.6))), lock = !still && k > 41 ? n : Math.max(0, n - 2);
    if (ltext) { ltext.textContent = LIVE.slice(0, lock).join(" ") + (lock ? " " : ""); const g = document.createElement("i"); g.textContent = LIVE.slice(lock, n).join(" "); if (n > lock) ltext.append(g); }
    const off = still ? 0 : ltick;
    let last = 74;
    lbars.forEach((b, i) => { const h = ENV[(i + off) % ENV.length]; b.style.setProperty("--h", h); b.classList.toggle("quiet", h < 16); if (i === lbars.length - 1) last = h; });
    const target = last < 16 ? 0 : last < 36 ? 1 : last < 56 ? 2 : last < 72 ? 3 : last < 86 ? 4 : 5;
    lrf = still ? 3 : target > lrf ? lrf + 1 : target < lrf ? lrf - 1 : lrf;
    lroar.style.setProperty("--rf", lrf);
    const lit = Math.max(1, Math.round((last / 100) * lsegs.length));
    lsegs.forEach((s, i) => s.classList.toggle("on", i >= lsegs.length - lit));
    llvl.textContent = (last / 100).toFixed(2);
    lfr.textContent = still ? "50 ms frames" : `${((ltick + 1) * 0.05).toFixed(2)} s · 50 ms`;
  };
  // Step 1: record piece 1 -> detect quiet pause -> cut & transcribe piece 1 while piece 2 records
  const cutw = $(".cutw")[0], cbars = $(".cwave i"), p1 = $("[data-p1]")[0], p1s = $("[data-p1s]")[0], p1t = $("[data-p1t]")[0], p1b = $("[data-p1] .hbar i")[0];
  const p2 = $("[data-p2]")[0], p2s = $("[data-p2s]")[0], p2t = $("[data-p2t]")[0], p2b = $("[data-p2] .hbar i")[0];
  const draw1 = (k, still) => {
    const t = still ? 38 : k, cut = t >= 22, rec = Math.min(cbars.length, t + 1);
    cbars.forEach((b, i) => b.classList.toggle("lit", i < rec));
    cutw.classList.toggle("cut-ready", cut);
    if (!cut) {
      p1.className = "hcard live"; p1s.textContent = "Recording"; p1t.textContent = "Listening for a natural pause…"; p1b.style.width = Math.min(100, Math.round((t / 21) * 100)) + "%";
      p2.className = "hcard"; p2s.textContent = "Waiting"; p2t.textContent = "Starts after the pause cut"; p2b.style.width = "0%";
    } else if (t < 34) {
      const pct = Math.min(100, Math.round(((t - 21) / 13) * 100));
      p1.className = "hcard busy"; p1s.textContent = "Transcribing"; p1t.textContent = "Running in the background…"; p1b.style.width = pct + "%";
      p2.className = "hcard live"; p2s.textContent = "Recording"; p2t.textContent = "Still capturing live audio…"; p2b.style.width = Math.min(100, Math.round(((t - 21) / 21) * 100)) + "%";
    } else {
      p1.className = "hcard done"; p1s.textContent = "Ready"; p1t.textContent = "“Check the Traefik route on my-host,”"; p1b.style.width = "100%";
      p2.className = "hcard live"; p2s.textContent = "Recording"; p2t.textContent = "Still capturing live audio…"; p2b.style.width = Math.min(100, Math.round(((t - 21) / 21) * 100)) + "%";
    }
  };
  // Step 2: piece 1 runs wholly on Hexagon NPU (encode -> decode), Vulkan/CPU standby fallback
  const rnpu = $('[data-rt="npu"]')[0], rgpu = $('[data-rt="gpu"]')[0], rsn = $('[data-rts="npu"]')[0], rsg = $('[data-rts="gpu"]')[0];
  const ptot = $("[data-ptot]")[0], pphase = $("[data-pphase]")[0];
  const sprep = $(".ps.prep i")[0], [senc, sdec] = $(".ps.npu i");
  const draw2 = (k, still) => {
    const t = still ? 40 : k;
    const p = Math.max(0, Math.min(1, t / 4));
    const e = Math.max(0, Math.min(1, (t - 4) / 18));
    const d = Math.max(0, Math.min(1, (t - 22) / 12));
    sprep.style.width = Math.round(p * 100) + "%";
    senc.style.width = Math.round(e * 100) + "%";
    sdec.style.width = Math.round(d * 100) + "%";
    ptot.textContent = Math.round(p * 14 + e * 120 + d * 120) + " ms";
    const enc = !still && t >= 4 && t < 22, dec = !still && t >= 22 && t < 34, done = still || t >= 34;
    rnpu.className = "rcard npu" + (done ? " done" : enc || dec ? " hot" : "");
    rgpu.className = "rcard gpu";
    rsn.textContent = enc ? "Encoding…" : dec ? "Decoding…" : done ? "100% on NPU" : "Up next";
    rsg.textContent = "Fallback";
    pphase.className = "pphase" + (done ? " done" : "");
    pphase.textContent = done ? "Done" : dec ? "Decoding on NPU" : enc ? "Encoding on NPU" : "Preparing audio";
  };
  // Step 3: hints morph the single sentence in place, with struck-through raw words above each fix
  const hchips = $(".hchip"), toks = $(".tok"), spstat = $("[data-spstat]")[0];
  const draw3 = (k, still) => {
    const stage = still ? 4 : k < 8 ? 0 : k < 17 ? 1 : k < 26 ? 2 : k < 35 ? 3 : 4;
    for (let i = 0; i < 3; i++) {
      const done = stage > i, now = !still && stage === i + 1, tk = toks[i];
      hchips[i].classList.toggle("on", done); hchips[i].classList.toggle("now", now);
      tk.classList.toggle("fixed", done); tk.classList.toggle("now", now);
      tk.querySelector(".cur").textContent = done ? tk.dataset.fix : tk.dataset.raw;
    }
    if (stage === 0) { spstat.className = "hstat spstat"; spstat.textContent = "Raw transcript"; }
    else if (stage < 4) { spstat.className = "hstat spstat busy"; spstat.textContent = `Applying hint: ${toks[stage - 1].dataset.fix}`; }
    else { spstat.className = "hstat spstat done"; spstat.textContent = "3 terms fixed"; }
  };
  const draws = [draw0, draw1, draw2, draw3];
  const paintStep = () => {
    const still = reduced();
    if (still) draws.forEach((fn) => fn(0, true));
    else draws[at](tick, false);
    bt.forEach((b, k) => {
      const auto = k === at && !mine && !still && !hover;
      b.classList.toggle("auto", auto);
      b.style.setProperty("--p", auto ? Math.round((tick / (TICKS - 1)) * 100) + "%" : "0%");
    });
  };
  const show = (i) => { at = i; tick = 0; bt.forEach((b, k) => b.setAttribute("aria-pressed", k === i)); pn.forEach((p, k) => p.classList.toggle("on", k === i)); paintStep(); };
  bt.forEach((b, i) => (b.onclick = () => { mine = true; show(i); }));
  const stage = $(".stage")[0], steps = $(".steps")[0];
  [steps, stage].forEach((el) => {
    el.addEventListener("pointermove", (e) => { if (e.pointerType === "mouse" && !hover) { hover = true; paintStep(); } });
    el.addEventListener("pointerleave", () => { if (hover) { hover = false; paintStep(); } });
  });
  mb.addEventListener("click", paintStep);
  new IntersectionObserver(([e]) => (seen = e.isIntersecting), { threshold: .35 }).observe(stage);
  paintStep();
  setInterval(() => {
    if (!seen || document.hidden || reduced()) return;
    tick++;
    if (at === 0) ltick++;
    if (tick >= TICKS) { if (!mine && !hover) show((at + 1) % 4); else { tick = 0; paintStep(); } return; }
    paintStep();
  }, 100);
})();
