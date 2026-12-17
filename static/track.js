/* JEEQGen anonymous engagement tracker — measures time-on-screen and feature use so the owner can see,
   in Maruti, how long students spend on what. No recording, no location, no contacts, no fingerprint.
   One-time notice + permanent opt-out below. Honours Do-Not-Track and prefers-reduced-motion is irrelevant here. */
(() => {
  const OFF = "jq_track_off", SEEN = "jq_track_notice";
  try { if (localStorage.getItem(OFF) === "1") return; } catch (e) {}
  if (navigator.doNotTrack === "1" || window.doNotTrack === "1") return;

  const screenOf = p =>
    p === "/" || p.startsWith("/home") ? "Home" :
    p.startsWith("/last-questions") ? "Questions" :
    p.startsWith("/analysis") ? "Analysis" :
    p.startsWith("/character-profile") ? "Profile" :
    p.startsWith("/history") ? "History" :
    p.startsWith("/answer") || p.startsWith("/solution") ? "Solution" :
    p.startsWith("/survey") ? "Surveys" : "Other";

  // ephemeral per-tab id; the server replaces it with the signed-in guest nickname when there is one
  let sid;
  try { sid = sessionStorage.getItem("jq_sid") || (Math.random().toString(36).slice(2, 10));
        sessionStorage.setItem("jq_sid", sid); } catch (e) { sid = "anon"; }

  const scr = screenOf(location.pathname);
  const goal = (document.querySelector("[data-goal]") || {}).dataset?.goal ||
    (/(JEE Advanced|JEE Mains|IPhO)/.exec(document.body.innerText || "") || [])[0] || "";
  const subject = (document.querySelector("[data-subject]") || {}).dataset?.subject ||
    (/(Physics|Chemistry|Mathematics|Maths)/.exec((document.querySelector(".tag, .pill, .subject-tag") || {}).textContent || "") || [])[0] || "";

  let secs = 0, events = {}, lastTick = Date.now(), engaged = true;
  const bump = f => { events[f] = (events[f] || 0) + 1; };

  function tick() {
    const now = Date.now();
    if (engaged && !document.hidden) secs += (now - lastTick) / 1000;
    lastTick = now;
  }
  function payload() { tick(); const p = { sid, screens: secs > 0 ? { [scr]: secs } : {}, events, goal, subject };
    secs = 0; events = {}; return p; }
  function send(useBeacon) {
    const p = payload();
    if (!p.screens[scr] && !Object.keys(p.events).length) return;
    const body = JSON.stringify(p);
    try {
      if (useBeacon && navigator.sendBeacon) navigator.sendBeacon("/api/track", new Blob([body], { type: "application/json" }));
      else fetch("/api/track", { method: "POST", headers: { "Content-Type": "application/json" }, body, keepalive: true, credentials: "same-origin" });
    } catch (e) {}
  }

  document.addEventListener("visibilitychange", () => { tick(); engaged = !document.hidden; if (document.hidden) send(true); lastTick = Date.now(); });
  addEventListener("blur", () => { tick(); engaged = false; });
  addEventListener("focus", () => { engaged = true; lastTick = Date.now(); });
  addEventListener("pagehide", () => send(true));
  setInterval(() => send(false), 15000);

  // feature use, by delegation (undercounting is fine; we never record what was typed)
  const MAP = [
    [el => el.closest("[data-hint]") || /(^|\s)hint/i.test(el.textContent || ""), "hint"],
    [el => el.closest("[data-check]") || /check$/i.test((el.textContent || "").trim()), "quick_check"],
    [el => /full solution|complete solution|solve:/i.test(el.textContent || ""), "full_solution"],
    [el => /analyze my solution/i.test(el.textContent || ""), "upload"],
    [el => el.matches?.("button[type=submit].primary") && scr === "Home", "generate"],
    [el => /smart practice|practise/i.test(el.textContent || ""), "smart_practice"],
    [el => /re-?grade|fix what we read/i.test(el.textContent || ""), "regrade"],
    [el => /reveal/i.test(el.textContent || ""), "reveal_answer"],
  ];
  document.addEventListener("click", e => {
    const el = e.target.closest("button, a, .button, [data-hint], [data-check]"); if (!el) return;
    for (const [m, f] of MAP) { try { if (m(el)) { bump(f); break; } } catch (_) {} }
  }, true);

  // one-time, unobtrusive notice with a real opt-out
  try {
    if (!localStorage.getItem(SEEN)) {
      const b = document.createElement("div");
      b.setAttribute("role", "note");
      b.style.cssText = "position:fixed;left:50%;bottom:18px;transform:translateX(-50%);z-index:9999;max-width:min(560px,92vw);" +
        "background:#161b22;color:#e2e8f0;border:1px solid #30363d;border-radius:14px;padding:12px 14px;" +
        "box-shadow:0 14px 40px rgba(0,0,0,.5);font:14px/1.5 Inter,system-ui,sans-serif;display:flex;gap:12px;align-items:center";
      b.innerHTML = '<span style="flex:1">We measure <b>anonymous</b> usage (which features, how long) to improve JEEQGen. ' +
        'No recording, no personal data.</span>' +
        '<button id="jqtOk" style="background:linear-gradient(135deg,#6366f1,#8b5cf6);color:#fff;border:0;border-radius:10px;padding:8px 14px;font:inherit;font-weight:700;cursor:pointer">OK</button>' +
        '<button id="jqtNo" style="background:transparent;color:#8b949e;border:1px solid #30363d;border-radius:10px;padding:8px 12px;font:inherit;cursor:pointer">Don\u2019t track me</button>';
      const close = () => b.remove();
      document.body.appendChild(b);
      b.querySelector("#jqtOk").onclick = () => { try { localStorage.setItem(SEEN, "1"); } catch (e) {} close(); };
      b.querySelector("#jqtNo").onclick = () => { try { localStorage.setItem(OFF, "1"); localStorage.setItem(SEEN, "1"); } catch (e) {} close(); location.reload(); };
    }
  } catch (e) {}
})();
