/* Tiny survey engine: declarative steps, validation, timing, no back-button (answers are locked once given). */
(function () {
  const $ = (s, r) => (r || document).querySelector(s);
  const el = (t, c, h) => { const e = document.createElement(t); if (c) e.className = c; if (h != null) e.innerHTML = h; return e; };
  const esc = s => String(s == null ? '' : s).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
  const shuffle = a => { a = a.slice(); for (let i = a.length - 1; i > 0; i--) { const j = Math.floor(Math.random() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; } return a; };

  window.Survey = function (cfg) {
    const A = {}, T = {}, EXTRA = {};
    const steps = cfg.steps;
    let idx = -1, t0 = 0;
    const root = $('#app');
    root.innerHTML = '<div class="wrap"><div class="top"><span class="logo">🧠 JEEQGen</span><span class="tag" id="tg"></span></div><div class="bar"><i id="pg"></i></div><div class="meta"><span id="st"></span><span id="eta"></span></div><div id="stage"></div></div>';
    $('#tg').textContent = cfg.tag;
    const stage = $('#stage');

    const ctx = {
      A, EXTRA, esc, el, shuffle,
      set(k, v) { A[k] = v; },
      get(k) { return A[k]; },
    };

    function field(f, box) {
      if (f.when && !f.when(A)) return;
      const wrap = el('div'); wrap.dataset.f = f.id;
      if (f.type === 'note') { wrap.innerHTML = f.html; box.appendChild(wrap); return; }
      wrap.appendChild(el('div', 'q' + (f.optional ? '' : ' req'), esc(f.q) + (f.hint ? `<small>${esc(f.hint)}</small>` : '')));
      const body = el('div'); wrap.appendChild(body);
      const rerender = () => render(false);
      if (f.type === 'single' || f.type === 'multi') {
        const chips = el('div', 'chips');
        f.options.forEach(o => {
          const val = typeof o === 'string' ? o : o.v, lab = typeof o === 'string' ? o : o.l;
          const b = el('button', 'chip', esc(lab)); b.type = 'button';
          const on = () => f.type === 'single' ? A[f.id] === val : (A[f.id] || []).includes(val);
          if (on()) b.classList.add('on');
          b.onclick = () => {
            if (f.type === 'single') A[f.id] = val;
            else { const s = new Set(A[f.id] || []); if (f.exclusive && f.exclusive === val) s.clear(); else if (f.exclusive) s.delete(f.exclusive); s.has(val) ? s.delete(val) : s.add(val); A[f.id] = [...s]; }
            rerender();
          };
          chips.appendChild(b);
        });
        body.appendChild(chips);
      } else if (f.type === 'scale') {
        const n = f.max - f.min + 1, g = el('div', 'scale'); g.style.gridTemplateColumns = `repeat(${n},1fr)`;
        for (let v = f.min; v <= f.max; v++) { const b = el('button', 'chip' + (A[f.id] === v ? ' on' : ''), v); b.type = 'button'; b.onclick = () => { A[f.id] = v; rerender(); }; g.appendChild(b); }
        body.appendChild(g); body.appendChild(el('div', 'lab', `<span>${esc(f.lo || '')}</span><span>${esc(f.hi || '')}</span>`));
      } else if (f.type === 'slider') {
        const r = el('input'); r.type = 'range'; r.min = f.min; r.max = f.max; r.step = f.step || 1; r.value = A[f.id] != null ? A[f.id] : Math.round((f.min + f.max) / 2);
        const out = el('div', 'lab', `<span>${esc(f.lo || f.min)}</span><span class="rv"></span><span>${esc(f.hi || f.max)}</span>`);
        const show = () => out.querySelector('.rv').textContent = A[f.id] != null ? r.value + (f.unit || '') : 'drag to answer';
        r.oninput = () => { A[f.id] = +r.value; show(); }; show();
        body.appendChild(r); body.appendChild(out);
      } else if (f.type === 'text') {
        const t = el('textarea'); t.placeholder = f.placeholder || ''; t.value = A[f.id] || ''; t.oninput = () => A[f.id] = t.value;
        body.appendChild(t);
      } else if (f.type === 'alloc') {
        const cur = A[f.id] || (A[f.id] = Object.fromEntries(f.options.map(o => [o, 0])));
        const left = () => f.total - Object.values(cur).reduce((a, b) => a + b, 0);
        const head = el('div', 'small'); const upd = () => { const l = left(); head.innerHTML = `Left to place: <span class="left ${l === 0 ? 'z' : l < 0 ? 'o' : ''}">${l}</span> ${esc(f.unit || '')}`; };
        const g = el('div', 'alloc');
        f.options.forEach(o => {
          const r = el('div', 'row', `<span>${esc(o)}</span><span><button type="button">−</button> <span class="n">${cur[o]}</span> <button type="button">+</button></span>`);
          const [mi, pl] = r.querySelectorAll('button'), n = r.querySelector('.n');
          mi.onclick = () => { if (cur[o] > 0) { cur[o]--; n.textContent = cur[o]; upd(); } };
          pl.onclick = () => { if (left() > 0) { cur[o]++; n.textContent = cur[o]; upd(); } };
          g.appendChild(r);
        });
        body.appendChild(head); upd(); body.appendChild(g);
      }
      box.appendChild(wrap);
    }

    function missing(s) {
      for (const f of s.fields || []) {
        if (f.type === 'note' || f.optional || (f.when && !f.when(A))) continue;
        const v = A[f.id];
        if (f.type === 'multi' ? !(v && v.length) : f.type === 'text' ? !(v && v.trim().length >= (f.min || 1)) :
          f.type === 'alloc' ? Object.values(v || {}).reduce((a, b) => a + b, 0) !== f.total : v == null) return f;
      }
      return null;
    }

    function render(fresh) {
      const s = steps[idx];
      if (fresh) { stage.innerHTML = ''; }
      let card = stage.firstChild;
      if (!card || fresh) { card = el('div', 'card'); stage.innerHTML = ''; stage.appendChild(card); }
      const y = window.scrollY;
      card.innerHTML = '';
      if (s.title) card.appendChild(el('h2', '', esc(s.title)));
      if (s.sub) card.appendChild(el('p', 'sub', s.sub));
      const body = el('div'); card.appendChild(body);
      (s.fields || []).forEach(f => field(f, body));
      const err = el('div', 'err');
      const nav = el('div', 'nav'); const last = idx === steps.length - 1;
      const nextBtn = el('button', 'btn', s.cta || (last ? 'Submit' : 'Continue →')); nextBtn.type = 'button';
      let custom = null;
      if (s.custom) custom = s.custom(body, ctx, { next: () => advance(), setReady: v => { nextBtn && (nextBtn.disabled = !v); }, hideNav: v => nav.classList.toggle('hide', v) });
      card.appendChild(err);
      nav.appendChild(el('span', 'small', ''));
      nextBtn.onclick = () => {
        const m = missing(s);
        if (m) { err.textContent = 'Please answer: “' + m.q + '”'; const t = card.querySelector(`[data-f="${m.id}"]`); t && t.scrollIntoView({ behavior: 'smooth', block: 'center' }); return; }
        if (s.validate) { const e = s.validate(A); if (e) { err.textContent = e; return; } }
        advance();
      };
      nav.appendChild(nextBtn); card.appendChild(nav);
      if (s.customReady === false) nextBtn.disabled = true;
      if (!fresh) window.scrollTo(0, y); else window.scrollTo({ top: 0 });
    }

    function advance() {
      if (idx >= 0) T[steps[idx].id] = Math.round((Date.now() - t0) / 100) / 10;
      idx++; t0 = Date.now();
      const done = idx >= steps.length;
      $('#pg').style.width = Math.min(100, Math.round(100 * idx / steps.length)) + '%';
      if (done) return submit();
      $('#st').textContent = `Step ${idx + 1} of ${steps.length}`;
      $('#eta').textContent = '≈ ' + Math.max(1, Math.ceil((steps.length - idx) * (cfg.minPerStep || 0.7))) + ' min left';
      render(true);
    }

    async function submit() {
      stage.innerHTML = '<div class="card"><h2>Saving your answers…</h2><p class="sub">One second.</p></div>';
      const payload = { survey: cfg.kind, version: cfg.version, answers: A, extra: EXTRA, seconds_per_step: T,
        total_seconds: Math.round(Object.values(T).reduce((a, b) => a + b, 0)), meta: { tz: Intl.DateTimeFormat().resolvedOptions().timeZone, w: innerWidth, h: innerHeight, ua: navigator.userAgent.slice(0, 120), at: new Date().toISOString() } };
      let ok = false;
      try {
        const r = await fetch((window.JEEQGEN_BASE || '') + '/api/survey/' + cfg.kind, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload) });
        ok = r.ok;
      } catch (e) { ok = false; }
      stage.innerHTML = '';
      const c = el('div', 'card'); stage.appendChild(c);
      c.innerHTML = `<h1>${ok ? 'Thank you! 🙏' : 'Almost done'}</h1>` + (ok ? '<p class="sub">Your response is saved anonymously. No name, email or phone was collected.</p>' :
        '<p class="sub">We couldn’t reach the server (are you offline, or did you open this as a file?). Please download your answers and send the file to the person who shared this form.</p>');
      if (!ok) { const b = el('button', 'btn', '⬇ Download my answers'); b.onclick = () => { const a = document.createElement('a'); a.href = URL.createObjectURL(new Blob([JSON.stringify(payload, null, 1)], { type: 'application/json' })); a.download = 'jeeqgen_' + cfg.kind + '_response.json'; a.click(); }; c.appendChild(b); }
      if (cfg.after) cfg.after(c, ctx);
      $('#pg').style.width = '100%'; $('#st').textContent = 'Done'; $('#eta').textContent = '';
    }

    advance();
  };
  window.SurveyUtil = { el, esc, shuffle, $ };
})();
