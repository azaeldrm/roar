// Theme, motion, demo, tabs and copy buttons.
(() => {
  const d = document.documentElement.dataset, $ = (s) => [...document.querySelectorAll(s)], put = (k, v) => { try { localStorage.setItem(k, v); } catch {} };
  const tb = $("[data-theme-btn]")[0], mb = $("button[data-motion]")[0];
  const paint = () => { const dark = d.theme !== "vellum"; tb.setAttribute("aria-label", dark ? "Use the light theme" : "Use the dark theme"); mb.setAttribute("aria-label", d.motion === "on" ? "Turn motion off" : "Turn motion on"); mb.title = mb.getAttribute("aria-label"); mb.style.opacity = d.motion === "on" ? 1 : .6; };
  tb.onclick = () => { RoarArt.turn(document.documentElement, d.theme === "vellum" ? "hearth" : "vellum"); put("roar-theme", d.theme); paint(); };
  mb.onclick = () => { d.motion = d.motion === "on" ? "off" : "on"; put("roar-motion", d.motion); paint(); };
  paint();
  addEventListener("click", (e) => { const t = e.target.closest(".seg button"); if (!t) return; t.closest(".bench").classList.toggle("show-acc", t.dataset.v === "accuracy"); t.parentNode.querySelectorAll("button").forEach((x) => x.setAttribute("aria-pressed", x === t)); });
  // demo: four connected steps driven on a crisp 100 ms stepped clock
  const bt = $("[data-step]"), pn = $(".stage > div");
  const TICKS = 45, reduced = () => d.motion !== "on" || matchMedia("(prefers-reduced-motion: reduce)").matches;
  let at = 0, tick = 0, ltick = 0, lrf = 3, seen = false, mine = false, hover = false;
  // Step 0: scrolling speech envelope (phrase 1 -> natural pause -> phrase 2), continuous monotonic scroll
  const ENV = [22, 54, 78, 66, 38, 62, 88, 94, 72, 48, 30, 58, 84, 76, 44, 68, 90, 74, 52, 34, 12, 9, 8, 8, 9, 11, 28, 64, 82, 58, 42, 76, 92, 86, 62, 46, 70, 88, 78, 56, 38, 60, 72, 48, 24, 12, 9, 8];
  const lbars = $(".lwave i"), lroar = $(".lroar")[0], lsegs = $(".lvlseg i"), llvl = $("[data-lvl]")[0], lfr = $("[data-frame]")[0];
  const draw0 = (k, still) => {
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
  // Step 2: piece 1 flows through prep -> Hexagon NPU encode -> Vulkan GPU decode (one active chip at a time)
  const rnpu = $('[data-rt="npu"]')[0], rgpu = $('[data-rt="gpu"]')[0], rsn = $('[data-rts="npu"]')[0], rsg = $('[data-rts="gpu"]')[0];
  const ptot = $("[data-ptot]")[0], pphase = $("[data-pphase]")[0];
  const sprep = $(".ps.prep i")[0], snpu = $(".ps.npu i")[0], sgpu = $(".ps.gpu i")[0];
  const draw2 = (k, still) => {
    const t = still ? 40 : k;
    const p = Math.max(0, Math.min(1, t / 5));
    const n = Math.max(0, Math.min(1, (t - 5) / 13));
    const g = Math.max(0, Math.min(1, (t - 18) / 16));
    sprep.style.width = Math.round(p * 100) + "%";
    snpu.style.width = Math.round(n * 100) + "%";
    sgpu.style.width = Math.round(g * 100) + "%";
    ptot.textContent = Math.round(p * 43 + n * 134 + g * 185) + " ms";
    const inNpu = !still && t >= 5 && t < 18, doneNpu = still || t >= 18;
    const inGpu = !still && t >= 18 && t < 34, doneGpu = still || t >= 34;
    rnpu.className = "rcard npu" + (inNpu ? " hot" : doneNpu ? " done" : "");
    rgpu.className = "rcard gpu" + (inGpu ? " hot" : doneGpu ? " done" : "");
    rsn.textContent = inNpu ? "Encoding…" : doneNpu ? "Encoded · 134 ms" : "Up next";
    rsg.textContent = inGpu ? "Decoding…" : doneGpu ? "Decoded · 185 ms" : "Up next";
    pphase.className = "pphase" + (doneGpu ? " done" : "");
    pphase.textContent = doneGpu ? "Done" : inGpu ? "Decoding on Vulkan" : inNpu ? "Encoding on NPU" : "Preparing audio";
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
  const tabs = $("[role=tab]"), pick = (t) => tabs.forEach((x) => { const on = x === t; x.classList.toggle("on", on); x.setAttribute("aria-selected", on); x.tabIndex = on ? 0 : -1; document.getElementById(x.getAttribute("aria-controls")).hidden = !on; });
  tabs.forEach((t, i) => { t.onclick = () => pick(t); t.onkeydown = (e) => { const idx = { ArrowRight: (i + 1) % tabs.length, ArrowLeft: (i - 1 + tabs.length) % tabs.length, Home: 0, End: tabs.length - 1 }[e.key]; if (idx !== undefined) { e.preventDefault(); const n = tabs[idx]; pick(n); n.focus(); } }; });
  const copy = async (s) => { try { await navigator.clipboard.writeText(s); return true; } catch { const t = document.createElement("textarea"); t.value = s; t.style.cssText = "position:fixed;top:0;opacity:0"; document.body.append(t); t.select(); const ok = document.execCommand("copy"); t.remove(); return ok; } };
  $("[data-copy]").forEach((b) => (b.onclick = async () => { b.textContent = (await copy(b.previousElementSibling.textContent)) ? "Copied" : "Select it"; setTimeout(() => (b.textContent = "Copy"), 1600); }));
})();
