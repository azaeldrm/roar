// Theme, motion, demo, tabs and copy buttons.
(() => {
  const d = document.documentElement.dataset, $ = (s) => [...document.querySelectorAll(s)], put = (k, v) => { try { localStorage.setItem(k, v); } catch {} };
  const tb = $("[data-theme-btn]")[0], mb = $("button[data-motion]")[0];
  const paint = () => { const dark = d.theme !== "vellum"; tb.setAttribute("aria-label", dark ? "Use the light theme" : "Use the dark theme"); mb.setAttribute("aria-label", d.motion === "on" ? "Turn motion off" : "Turn motion on"); mb.title = mb.getAttribute("aria-label"); mb.style.opacity = d.motion === "on" ? 1 : .6; };
  tb.onclick = () => { RoarArt.turn(document.documentElement, d.theme === "vellum" ? "hearth" : "vellum"); put("roar-theme", d.theme); paint(); };
  mb.onclick = () => { d.motion = d.motion === "on" ? "off" : "on"; put("roar-motion", d.motion); paint(); };
  paint();
  addEventListener("click", (e) => { const t = e.target.closest(".seg button"); if (!t) return; t.closest(".bench").classList.toggle("show-acc", t.dataset.v === "accuracy"); t.parentNode.querySelectorAll("button").forEach((x) => x.setAttribute("aria-pressed", x === t)); });
  // demo: plays while it is on screen, until someone takes over
  const bt = $("[data-step]"), pn = $(".stage > div"); let at = 0, seen = false, mine = false;
  const show = (i) => { at = i; bt.forEach((b, k) => b.setAttribute("aria-pressed", k === i)); pn.forEach((p, k) => p.classList.toggle("on", k === i)); };
  bt.forEach((b, i) => (b.onclick = () => { mine = true; show(i); }));
  new IntersectionObserver(([e]) => (seen = e.isIntersecting), { threshold: .6 }).observe($(".stage")[0]);
  setInterval(() => { if (seen && !mine && d.motion === "on" && !document.hidden) show((at + 1) % 4); }, 4500);
  const tabs = $("[role=tab]"), pick = (t) => tabs.forEach((x) => { const on = x === t; x.classList.toggle("on", on); x.setAttribute("aria-selected", on); x.tabIndex = on ? 0 : -1; document.getElementById(x.getAttribute("aria-controls")).hidden = !on; });
  tabs.forEach((t, i) => { t.onclick = () => pick(t); t.onkeydown = (e) => { const idx = { ArrowRight: (i + 1) % tabs.length, ArrowLeft: (i - 1 + tabs.length) % tabs.length, Home: 0, End: tabs.length - 1 }[e.key]; if (idx !== undefined) { e.preventDefault(); const n = tabs[idx]; pick(n); n.focus(); } }; });
  const copy = async (s) => { try { await navigator.clipboard.writeText(s); return true; } catch { const t = document.createElement("textarea"); t.value = s; t.style.cssText = "position:fixed;top:0;opacity:0"; document.body.append(t); t.select(); const ok = document.execCommand("copy"); t.remove(); return ok; } };
  $("[data-copy]").forEach((b) => (b.onclick = async () => { b.textContent = (await copy(b.previousElementSibling.textContent)) ? "Copied" : "Select it"; setTimeout(() => (b.textContent = "Copy"), 1600); }));
})();
