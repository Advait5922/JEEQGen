/* Form 2 - IITians who cleared JEE Advanced. Blind rating + expert check of diagnoses (incl. one planted WRONG diagnosis). */
(function () {
  const { el, esc, shuffle } = SurveyUtil;
  const DATA = window.SURVEY_DATA || { items: [], diagnoses: [] };

  // Built-in illustrative diagnoses are used only if the organiser has not exported real grader output.
  const BUILTIN = [
    { id: 'd1', real: false, q: 'A particle starts from rest with constant acceleration 3 m/s². Find its speed after covering 24 m.',
      lines: ['u = 0, a = 3, s = 24', 'v² = u² + as', 'v² = 3 × 24 = 72', 'v = 8.5 m/s'],
      diag: 'Line 2 is wrong: the equation of motion is v² = u² + 2as – the factor 2 is missing. Everything after follows from that. Correct answer 12 m/s.', truth: 'right' },
    { id: 'd3', real: false, q: 'Evaluate the integral of sin³x dx from 0 to π/2.',
      lines: ['sin³x = (1 − cos²x) sin x', 'put t = cos x, dt = −sin x dx', 'I = ∫₁⁰ (1 − t²) dt', '  = −(1 − 1/3) = −2/3'],
      diag: 'Line 3 is wrong: converting to t, the integrand should carry the minus sign from dt = −sin x dx. As written, the sign of the integral is flipped. Correct answer 2/3.', truth: 'right' },
    { id: 'd2', real: false, decoy: true, q: 'In how many ways can a committee of 3 be chosen from 10 people?',
      lines: ['P(10,3) = 10!/7!', '= 10 × 9 × 8', '= 720'],
      diag: 'Line 3 is wrong: 10 × 9 × 8 is not 720 – this is an arithmetic slip. The correct answer is 120.', truth: 'wrong_line' },
  ];

  function ratingBlock(box, ctx, nav) {
    nav.hideNav(true);
    const items = shuffle(DATA.items || []).slice(0, 4);
    ctx.EXTRA.items_shown = items.map(i => ({ id: i.id, source: i.source }));   // source is stored, never displayed
    if (!items.length) { ctx.EXTRA.items_missing = true; box.innerHTML = '<p class="sub">No sample questions are loaded for this form – skipping.</p>'; setTimeout(() => nav.next(), 600); return; }
    let k = 0;
    function show() {
      const it = items[k], rec = {}, t0 = Date.now();
      box.innerHTML = '';
      box.appendChild(el('div', 'dots', items.map((_, i) => `<i class="${i < k ? 'dn' : i === k ? 'on' : ''}"></i>`).join('')));
      box.appendChild(el('div', 'small', `Question ${k + 1} of ${items.length} · ${esc(it.subject || '')} · all questions come from a mixed pool; the source is hidden`));
      box.appendChild(el('div', 'itemq', esc(it.text)));
      const qs = [
        ['solv', 'Is it solvable as stated?', ['Yes – one clear answer', 'Ambiguous', 'Missing / wrong data', 'Out of syllabus']],
        ['level', 'What level does it feel like?', ['Below JEE Main', 'JEE Main', 'JEE Adv – moderate', 'JEE Adv – hard']],
        ['real', 'Could it appear in a real JEE paper?', ['Yes', 'Maybe', 'No']],
        ['who', 'Who wrote it?', ['Experienced human setter', 'AI', 'Can’t tell']],
      ];
      qs.forEach(([key, text, opts]) => {
        box.appendChild(el('div', 'q', esc(text)));
        const c = el('div', 'chips');
        opts.forEach(o => { const b = el('button', 'chip', esc(o)); b.type = 'button'; b.onclick = () => { rec[key] = o; c.querySelectorAll('.chip').forEach(x => x.classList.remove('on')); b.classList.add('on'); chk(); }; c.appendChild(b); });
        box.appendChild(c);
      });
      box.appendChild(el('div', 'q', 'Would a serious aspirant learn something from solving it?'));
      const g = el('div', 'scale'); g.style.gridTemplateColumns = 'repeat(5,1fr)';
      for (let v = 1; v <= 5; v++) { const b = el('button', 'chip', v); b.type = 'button'; b.onclick = () => { rec.value = v; g.querySelectorAll('.chip').forEach(x => x.classList.remove('on')); b.classList.add('on'); chk(); }; g.appendChild(b); }
      box.appendChild(g); box.appendChild(el('div', 'lab', '<span>nothing</span><span>a lot</span>'));
      const go = el('button', 'btn', k + 1 < items.length ? 'Next question →' : 'Continue →'); go.disabled = true; go.style.marginTop = '16px'; box.appendChild(go);
      function chk() { go.disabled = !(rec.solv && rec.level && rec.real && rec.who && rec.value); }
      go.onclick = () => { rec.id = it.id; rec.secs = Math.round((Date.now() - t0) / 100) / 10; (ctx.EXTRA.ratings = ctx.EXTRA.ratings || []).push(rec); k++; k < items.length ? show() : nav.next(); window.scrollTo(0, 0); };
    }
    show();
  }

  function diagnosisBlock(box, ctx, nav) {
    nav.hideNav(true);
    const real = (DATA.diagnoses || []).map(d => ({ ...d, real: true, truth: null }));
    const cases = shuffle([...(real.length ? real.slice(0, 2) : BUILTIN.filter(b => !b.decoy)), BUILTIN.find(b => b.decoy)]);
    let k = 0;
    function show() {
      const c = cases[k], rec = { id: c.id, decoy: !!c.decoy, real: !!c.real }, t0 = Date.now();
      box.innerHTML = '';
      box.appendChild(el('div', 'dots', cases.map((_, i) => `<i class="${i < k ? 'dn' : i === k ? 'on' : ''}"></i>`).join('')));
      box.appendChild(el('div', 'small', `Case ${k + 1} of ${cases.length} · a student’s handwritten working and what a feedback tool said about it`));
      box.appendChild(el('div', 'q', esc(c.q)));
      const w = el('div', 'work'); c.lines.forEach((l, i) => w.appendChild(el('div', 'ln', `<b>S${i + 1}</b><span>${esc(l)}</span>`))); box.appendChild(w);
      box.appendChild(el('div', 'fb', `<h4>Tool’s diagnosis</h4>${esc(c.diag)}`));
      box.appendChild(el('div', 'q', 'Your verdict on this diagnosis'));
      const opts = ['Exactly right', 'Right line, wrong reason', 'Flags the wrong line', 'Misses the real error'];
      const ch = el('div', 'chips'); opts.forEach(o => { const b = el('button', 'chip', esc(o)); b.type = 'button'; b.onclick = () => { rec.verdict = o; ch.querySelectorAll('.chip').forEach(x => x.classList.remove('on')); b.classList.add('on'); chk(); }; ch.appendChild(b); }); box.appendChild(ch);
      box.appendChild(el('div', 'q', 'Would you let a student act on this without a teacher checking?'));
      const ch2 = el('div', 'chips'); ['Yes', 'Only with a warning', 'No'].forEach(o => { const b = el('button', 'chip', esc(o)); b.type = 'button'; b.onclick = () => { rec.trust = o; ch2.querySelectorAll('.chip').forEach(x => x.classList.remove('on')); b.classList.add('on'); chk(); }; ch2.appendChild(b); }); box.appendChild(ch2);
      const go = el('button', 'btn', k + 1 < cases.length ? 'Next case →' : 'Continue →'); go.disabled = true; go.style.marginTop = '16px'; box.appendChild(go);
      function chk() { go.disabled = !(rec.verdict && rec.trust); }
      go.onclick = () => { rec.secs = Math.round((Date.now() - t0) / 100) / 10; (ctx.EXTRA.diagnoses = ctx.EXTRA.diagnoses || []).push(rec); k++; k < cases.length ? show() : nav.next(); window.scrollTo(0, 0); };
    }
    show();
  }

  function revealBlock(box, ctx, nav) {
    const R = ctx.EXTRA.ratings || [], src = Object.fromEntries((ctx.EXTRA.items_shown || []).map(i => [i.id, i.source]));
    const avg = a => a.length ? (a.reduce((x, y) => x + y, 0) / a.length).toFixed(1) : '–';
    const ai = R.filter(r => src[r.id] === 'jeeqgen'), hu = R.filter(r => src[r.id] === 'human');
    const guessed = R.filter(r => r.who !== 'Can’t tell');
    const right = guessed.filter(r => (r.who === 'AI') === (src[r.id] === 'jeeqgen')).length;
    box.innerHTML = '<p class="sub">Your answers are locked. Here is the reveal:</p>';
    if (!R.length) box.appendChild(el('p', 'small', 'No sample questions were shown in this form.'));
    else {
      box.appendChild(el('div', 'stat', `<div><b>${ai.length}</b><span>were AI-generated (JEEQGen)</span></div><div><b>${hu.length}</b><span>were human-written</span></div><div><b>${guessed.length ? right + '/' + guessed.length : '–'}</b><span>source guesses you got right</span></div>`));
      box.appendChild(el('div', 'stat', `<div><b>${avg(ai.map(r => r.value))}</b><span>your learning-value score, AI</span></div><div><b>${avg(hu.map(r => r.value))}</b><span>your learning-value score, human</span></div>`));
    }
    const d = (ctx.EXTRA.diagnoses || []).find(x => x.decoy);
    if (d) box.appendChild(el('div', 'fb', `<h4>One more thing</h4>One of the three diagnoses was deliberately <b>wrong</b> (the “arithmetic slip” one – the real error was using permutations instead of combinations). ${d.verdict === 'Exactly right' ? 'You marked it exactly right – tools that sound confident are easy to believe, which is the very risk we are studying.' : 'You caught it – exactly the check we want students to learn.'}`));
    const go = el('button', 'btn', 'Final questions →'); go.style.marginTop = '14px'; go.onclick = () => nav.next(); box.appendChild(go); nav.hideNav(true);
  }

  Survey({
    kind: 'iitians', version: 1, tag: 'IIT alumni / students · 5 min', minPerStep: 1.0,
    steps: [
      { id: 'intro', title: 'Help us check an AI tutor – honestly', sub: 'You cleared JEE Advanced, so you’re the right judge. We’ll show a few questions (some human-written, some AI-generated – <b>we won’t say which</b>) and a few automated diagnoses of student working. Be critical. <b>Anonymous: no name, email or phone.</b>', cta: 'Start →', fields: [] },
      { id: 'about', title: 'About you', fields: [
        { id: 'air', q: 'JEE Advanced rank band', type: 'single', options: ['≤ 100', '101–500', '501–1500', '1501–5000', 'Prefer not to say'] },
        { id: 'yr', q: 'Year you cleared it', type: 'single', options: ['2025–26', '2022–24', '2018–21', 'Before 2018'] },
        { id: 'tutor', q: 'Have you taught / mentored JEE students?', type: 'single', options: ['Yes, regularly', 'Occasionally', 'No'] },
        { id: 'strong', q: 'Your strongest subject', type: 'single', options: ['Physics', 'Chemistry', 'Mathematics'] },
      ] },
      { id: 'blind', title: 'Rate these questions', sub: 'Source hidden. 4 questions, ~2 minutes.', custom: ratingBlock },
      { id: 'diag', title: 'Check the diagnoses', sub: 'Decide whether each diagnosis of a student’s working is actually correct. Some may not be.', custom: diagnosisBlock },
      { id: 'reveal', title: 'Reveal', custom: revealBlock },
      { id: 'overall', title: 'Final questions', fields: [
        { id: 'wish', q: 'Would a tool like this have helped your own JEE preparation?', type: 'scale', min: 0, max: 10, lo: 'no', hi: 'a lot' },
        { id: 'loop', q: 'Where must a human stay in the loop?', hint: 'Pick all that apply', type: 'multi', exclusive: 'Nowhere', options: ['Judging final answers', 'Diagnosing conceptual errors', 'Setting questions', 'Calibrating difficulty', 'Nowhere'] },
        { id: 'risk', q: 'Biggest risk of students relying on it?', type: 'single', options: ['Confidently wrong feedback', 'Easy / unrealistic questions', 'Less independent thinking', 'Misreading handwriting', 'No significant risk'] },
        { id: 'worst', q: 'What is the worst thing you noticed? (Required – we want the bad news.)', type: 'text', min: 4, placeholder: 'e.g. a question was ambiguous / a diagnosis was off / too easy…' },
      ] },
    ],
  });
})();
