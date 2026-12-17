/* JEEQGen shared front-end helpers (no dependencies). */
(function () {
  const $ = (s, r) => (r || document).querySelector(s);

  /* ── Job progress: poll /api/job/<id> and paint a live stage list ───────── */
  window.watchJob = function (jobId, ui) {
    // ui: {list, bar, timer, onDone(result), onError(msg)}
    let stopped = false;
    const paint = (j) => {
      if (ui.list) {
        ui.list.innerHTML = j.stages.map((s, i) => {
          const cls = j.status === 'done' || i < j.stage_index ? 'completed' : i === j.stage_index && j.status === 'running' ? 'active' : '';
          return '<div class="stage ' + cls + '"><span class="stage-indicator"></span><span>' + s.label + '</span></div>';
        }).join('');
      }
      if (ui.bar) {
        const pct = j.status === 'done' ? 100 : Math.round(((j.stage_index + 0.4) / j.stages.length) * 100);
        ui.bar.style.width = pct + '%';
      }
      if (ui.timer) ui.timer.textContent = j.elapsed < 60 ? j.elapsed + 's' : Math.floor(j.elapsed / 60) + 'm ' + (j.elapsed % 60) + 's';
    };
    const tick = async () => {
      if (stopped) return;
      try {
        const r = await fetch('/api/job/' + jobId, { headers: { Accept: 'application/json' } });
        if (r.status === 401) { location.href = '/'; return; }
        const j = await r.json();
        if (j.error && !j.stages) { ui.onError && ui.onError(j.error); return; }
        paint(j);
        if (j.status === 'done') { stopped = true; ui.onDone && ui.onDone(j.result); return; }
        if (j.status === 'error') { stopped = true; ui.onError && ui.onError(j.error || 'Something went wrong.'); return; }
      } catch (e) { /* transient network blip: keep polling */ }
      setTimeout(tick, 1200);
    };
    tick();
    return () => { stopped = true; };
  };

  /* ── Client-side image shrink (faster uploads on phones, fewer AI tokens) ─ */
  window.compressImage = function (file, maxSide) {
    maxSide = maxSide || 1800;
    return new Promise((resolve) => {
      if (!/^image\/(jpeg|png|webp)$/.test(file.type) || file.size < 350 * 1024) return resolve(file);
      const img = new Image();
      const url = URL.createObjectURL(file);
      img.onload = () => {
        const k = Math.min(1, maxSide / Math.max(img.width, img.height));
        const c = document.createElement('canvas');
        c.width = Math.round(img.width * k); c.height = Math.round(img.height * k);
        const g = c.getContext('2d');
        g.fillStyle = '#fff'; g.fillRect(0, 0, c.width, c.height);
        g.drawImage(img, 0, 0, c.width, c.height);
        URL.revokeObjectURL(url);
        c.toBlob((b) => resolve(b && b.size < file.size ? new File([b], file.name.replace(/\.\w+$/, '') + '.jpg', { type: 'image/jpeg' }) : file), 'image/jpeg', 0.86);
      };
      img.onerror = () => { URL.revokeObjectURL(url); resolve(file); };
      img.src = url;
    });
  };

  /* ── tiny helpers ─────────────────────────────────────────────────────── */
  window.escapeHtml = (s) => String(s == null ? '' : s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  window.typeset = (el) => { if (window.MathJax && MathJax.typesetPromise) MathJax.typesetPromise(el ? [el] : undefined).catch(() => {}); };
  window.toast = function (msg) {
    let t = $('#toast');
    if (!t) { t = document.createElement('div'); t.id = 'toast'; document.body.appendChild(t); }
    t.textContent = msg; t.className = 'toast show';
    clearTimeout(t._h); t._h = setTimeout(() => (t.className = 'toast'), 2600);
  };
})();
