/* JEEQGen motion layer: aurora, cursor spotlight, scroll bar, staggered reveals, tilt, ripples,
   count-ups, confetti on a correct verdict, smooth page exits. No dependencies. */
(() => {
  const reduce = matchMedia('(prefers-reduced-motion: reduce)').matches;
  const fine = matchMedia('(pointer: fine)').matches;
  const $$ = (s, r = document) => [...r.querySelectorAll(s)];

  // ripples work even with reduced motion (they're instant feedback)
  document.addEventListener('pointerdown', e => {
    const b = e.target.closest('.button, button, .btn, input[type=submit]');
    if (!b || b.disabled) return;
    b.classList.add('fx-ripple');
    const r = b.getBoundingClientRect(), s = Math.max(r.width, r.height), sp = document.createElement('span');
    sp.className = 'fx-rip';
    sp.style.cssText = `width:${s}px;height:${s}px;left:${e.clientX - r.left - s / 2}px;top:${e.clientY - r.top - s / 2}px`;
    b.appendChild(sp); setTimeout(() => sp.remove(), 700);
    try { navigator.vibrate && navigator.vibrate(6); } catch (_) {}
  }, {passive: true});
  if (reduce) return;

  // ambient layers
  const au = document.createElement('div'); au.className = 'fx-aurora'; au.setAttribute('aria-hidden', 'true'); au.innerHTML = '<i></i><i></i><i></i>';
  const spot = document.createElement('div'); spot.className = 'fx-spot';
  const bar = document.createElement('div'); bar.className = 'fx-scroll';
  document.body.prepend(au, spot, bar);
  if (fine) addEventListener('pointermove', e => { spot.style.setProperty('--mx', e.clientX + 'px'); spot.style.setProperty('--my', e.clientY + 'px'); }, {passive: true});
  const onScroll = () => { const h = document.documentElement.scrollHeight - innerHeight; bar.style.transform = `scaleX(${h > 0 ? scrollY / h : 0})`; };
  addEventListener('scroll', onScroll, {passive: true}); onScroll();

  // staggered reveal on scroll
  const REVEAL = '.question-card, .profile-section, .gen-form, .focus-card, .stat-row, .mini-stat, .stat-pill, .feature, .start-card, .card, .history-item, .mastery-row, .verdict-banner ~ *, .analysis-section, section';
  const io = new IntersectionObserver(es => es.forEach(en => { if (en.isIntersecting) { en.target.classList.add('fx-in'); io.unobserve(en.target); } }), {threshold: .08, rootMargin: '0px 0px -30px 0px'});
  const groups = new Map();
  $$(REVEAL).forEach(el => {
    if (el.closest('.loading-overlay') || el.classList.contains('fx-r')) return;
    const p = el.parentElement, n = groups.get(p) || 0; groups.set(p, n + 1);
    el.style.setProperty('--fxd', Math.min(n, 10) * 70 + 'ms');
    el.classList.add('fx-r'); io.observe(el);
  });

  // 3D tilt with glare (desktop pointers only)
  if (fine) $$('.question-card, .start-card, .focus-card, .mini-stat, .stat-pill, .feature').forEach(el => {
    el.classList.add('fx-tilt');
    el.addEventListener('pointermove', e => {
      if (e.target.closest('input, textarea, select')) return;
      const r = el.getBoundingClientRect(), x = (e.clientX - r.left) / r.width, y = (e.clientY - r.top) / r.height;
      const k = el.classList.contains('question-card') ? 3 : 7;
      el.style.transform = `perspective(900px) rotateX(${(.5 - y) * k}deg) rotateY(${(x - .5) * k}deg) translateY(-2px)`;
      el.style.setProperty('--gx', x * 100 + '%'); el.style.setProperty('--gy', y * 100 + '%'); el.classList.add('fx-hot');
    });
    el.addEventListener('pointerleave', () => { el.style.transform = ''; el.classList.remove('fx-hot'); });
  });

  // magnetic primary buttons
  if (fine) $$('.button.primary').forEach(b => {
    b.addEventListener('pointermove', e => { const r = b.getBoundingClientRect();
      b.style.transform = `translate(${(e.clientX - r.left - r.width / 2) * .12}px, ${(e.clientY - r.top - r.height / 2) * .2}px)`; });
    b.addEventListener('pointerleave', () => { b.style.transform = ''; });
  });

  // count-up numbers
  const countUp = el => {
    const m = el.textContent.trim().match(/^(\D*)(\d+(?:\.\d+)?)(.*)$/); if (!m) return;
    const to = parseFloat(m[2]), dec = (m[2].split('.')[1] || '').length, t0 = performance.now(), dur = 1100;
    const step = now => { const k = Math.min(1, (now - t0) / dur), e = 1 - Math.pow(1 - k, 4);
      el.textContent = m[1] + (to * e).toFixed(dec) + m[3]; if (k < 1) requestAnimationFrame(step); };
    requestAnimationFrame(step);
  };
  const cio = new IntersectionObserver(es => es.forEach(en => { if (en.isIntersecting) { countUp(en.target); cio.unobserve(en.target); } }));
  $$('.mini-stat b, .stat-number, [data-count]').forEach(el => cio.observe(el));

  // mastery bars grow from zero
  $$('.mastery-row .bar > i').forEach(i => { const w = i.style.width; i.style.width = '0'; const o = new IntersectionObserver(es => { if (es[0].isIntersecting) { setTimeout(() => i.style.width = w, 120); o.disconnect(); } }); o.observe(i); });

  // confetti for a correct verdict
  window.fxConfetti = (n = 160) => {
    const c = document.createElement('canvas'); c.className = 'fx-confetti'; document.body.appendChild(c);
    const x = c.getContext('2d'), dpr = devicePixelRatio || 1; c.width = innerWidth * dpr; c.height = innerHeight * dpr; x.scale(dpr, dpr);
    const cols = ['#6366f1', '#8b5cf6', '#06b6d4', '#10b981', '#f59e0b', '#ec4899'];
    const P = Array.from({length: n}, () => ({x: innerWidth / 2 + (Math.random() - .5) * 120, y: innerHeight * .32, vx: (Math.random() - .5) * 13, vy: -Math.random() * 13 - 4,
      r: Math.random() * 6 + 4, a: Math.random() * 6.28, va: (Math.random() - .5) * .3, c: cols[(Math.random() * cols.length) | 0], s: Math.random() < .5}));
    let t = 0;
    (function f() { x.clearRect(0, 0, innerWidth, innerHeight); t++;
      P.forEach(p => { p.vy += .32; p.vx *= .99; p.x += p.vx; p.y += p.vy; p.a += p.va;
        x.save(); x.translate(p.x, p.y); x.rotate(p.a); x.globalAlpha = Math.max(0, 1 - t / 160); x.fillStyle = p.c;
        p.s ? x.fillRect(-p.r / 2, -p.r / 4, p.r, p.r / 2) : (x.beginPath(), x.arc(0, 0, p.r / 2.4, 0, 6.28), x.fill()); x.restore(); });
      t < 165 ? requestAnimationFrame(f) : c.remove(); })();
  };
  if (document.querySelector('.verdict-correct')) setTimeout(() => window.fxConfetti(), 450);

  // smooth exit on internal navigation
  document.addEventListener('click', e => {
    const a = e.target.closest('a[href]'); if (!a || e.defaultPrevented || e.metaKey || e.ctrlKey || a.target === '_blank' || a.hasAttribute('download')) return;
    const u = new URL(a.href, location.href); if (u.origin !== location.origin || u.pathname === location.pathname || a.getAttribute('href').startsWith('#')) return;
    e.preventDefault(); document.body.classList.add('fx-leave'); setTimeout(() => location.href = a.href, 220);
  });
  addEventListener('pageshow', ev => { if (ev.persisted) document.body.classList.remove('fx-leave'); });
})();
