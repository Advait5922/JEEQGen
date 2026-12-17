/* Form 1 - JEE aspirants. Every block measures behaviour or learning, not opinion about JEEQGen. */
(function () {
  const { el, esc, shuffle } = SurveyUtil;

  // Two parallel "find the mistake" problems. One gets answer-only feedback (A), the other line-level diagnosis (B);
  // which is which, and the order, are randomised per respondent. A twin question after each feedback = transfer test.
  const PROBLEMS = {
    p1: {
      q: 'Evaluate  ∫₀^{π/2} sin³x dx',
      lines: ['sin³x = (1 − cos²x) sin x', 'put t = cos x, so dt = −sin x dx', 'I = ∫₁⁰ (1 − t²) dt', '  = −(1 − 1/3) = −2/3'],
      bad: 2,
      fbA: 'Your final answer −2/3 is incorrect.<br>Correct answer: <b>2/3</b>',
      fbB: '<b>Line 3 is the first wrong line.</b> You changed the limits to 1→0 but dropped the minus sign that comes from dt = −sin x dx, so the whole integral flipped sign.<br><b>Skill to practise:</b> substitution – track the sign of dt and the limits together.<br><b>Fix:</b> ∫₁⁰ (1 − t²)(−dt) = ∫₀¹ (1 − t²) dt = <b>2/3</b>',
      tq: 'Using t = cos x, evaluate  ∫₀^{π/2} sin x · cos²x dx',
      topts: ['1/3', '−1/3', '2/3', '1/2'], tright: 0, ttrap: 1,
    },
    p2: {
      q: 'If f(x) = sin(x²), find f′(√π).',
      lines: ['f(x) = sin(x²)', 'f′(x) = cos(x²)', 'f′(√π) = cos(π)', '       = −1'],
      bad: 1,
      fbA: 'Your final answer −1 is incorrect.<br>Correct answer: <b>−2√π</b>',
      fbB: '<b>Line 2 is the first wrong line.</b> You differentiated sin(·) but did not multiply by the derivative of the inside function, 2x.<br><b>Skill to practise:</b> chain rule on composite functions.<br><b>Fix:</b> f′(x) = 2x·cos(x²) ⇒ f′(√π) = 2√π·cos π = <b>−2√π</b>',
      tq: 'If g(x) = e^{x²}, find g′(1).',
      topts: ['e', '2e', '2', '2e²'], tright: 1, ttrap: 0,
    },
  };

  function learningTest(box, ctx, nav) {
    nav.hideNav(true);
    const order = shuffle(['p1', 'p2']);
    const bFirst = Math.random() < 0.5;
    const arms = { [order[0]]: bFirst ? 'B' : 'A', [order[1]]: bFirst ? 'A' : 'B' };
    ctx.EXTRA.arms = arms; ctx.EXTRA.problem_order = order;
    let r = 0;

    function round() {
      box.innerHTML = '';
      const id = order[r], P = PROBLEMS[id], arm = arms[id];
      const dots = el('div', 'dots', order.map((_, i) => `<i class="${i < r ? 'dn' : i === r ? 'on' : ''}"></i>`).join(''));
      box.appendChild(dots);
      box.appendChild(el('div', 'small', `Problem ${r + 1} of 2 · a classmate’s attempt`));
      box.appendChild(el('div', 'q', esc(P.q)));
      const work = el('div', 'work pick');
      P.lines.forEach((l, i) => work.appendChild(el('div', 'ln', `<b>S${i + 1}</b><span>${esc(l)}</span>`)));
      box.appendChild(work);
      const t0 = Date.now();
      let pick = null;
      box.appendChild(el('div', 'q', 'Their final answer is wrong. <b>Tap the first line that goes wrong.</b>'));
      const conf = el('div'); conf.innerHTML = '<div class="q">How sure are you?</div>';
      const sl = el('input'); sl.type = 'range'; sl.min = 0; sl.max = 100; sl.step = 5; sl.value = 50; let touched = false;
      const lab = el('div', 'lab', '<span>guessing</span><span class="rv">drag to answer</span><span>certain</span>');
      sl.oninput = () => { touched = true; lab.querySelector('.rv').textContent = sl.value + '%'; go.disabled = pick == null; };
      conf.appendChild(sl); conf.appendChild(lab); box.appendChild(conf);
      const go = el('button', 'btn', 'Check →'); go.disabled = true; go.style.marginTop = '14px'; box.appendChild(go);
      work.querySelectorAll('.ln').forEach((n, i) => n.onclick = () => { pick = i; work.querySelectorAll('.ln').forEach(x => x.classList.remove('on')); n.classList.add('on'); go.disabled = !touched; });
      sl.addEventListener('input', () => go.disabled = pick == null || !touched);
      go.onclick = () => {
        const rec = { arm, detect_pick: pick + 1, detect_correct: pick === P.bad, confidence: +sl.value, detect_secs: Math.round((Date.now() - t0) / 100) / 10 };
        feedback(id, P, arm, rec, work);
      };
    }

    function feedback(id, P, arm, rec, work) {
      box.innerHTML = '';
      box.appendChild(el('div', 'small', `Problem ${r + 1} of 2 · feedback`));
      box.appendChild(el('div', 'q', esc(P.q)));
      const w = el('div', 'work'); P.lines.forEach((l, i) => w.appendChild(el('div', 'ln' + (i === P.bad ? ' bad' : ''), `<b>S${i + 1}</b><span>${esc(l)}</span>`))); box.appendChild(w);
      box.appendChild(el('div', 'small', rec.detect_correct ? '✓ You found it before seeing any feedback.' : `You tapped S${rec.detect_pick}. Here is the feedback a student would get:`));
      box.appendChild(el('div', 'fb' + (arm === 'A' ? ' plain' : ''), `<h4>Feedback</h4>${arm === 'A' ? P.fbA : P.fbB}`));
      const go = el('button', 'btn', 'Got it → try a similar one'); box.appendChild(go);
      const t0 = Date.now();
      go.onclick = () => transfer(id, P, rec, t0);
    }

    function transfer(id, P, rec, tReadStart) {
      rec.read_secs = Math.round((Date.now() - tReadStart) / 100) / 10;
      box.innerHTML = '';
      box.appendChild(el('div', 'small', `Problem ${r + 1} of 2 · your turn`));
      box.appendChild(el('div', 'q', esc(P.tq)));
      const chips = el('div', 'chips'); box.appendChild(chips);
      const t0 = Date.now();
      shuffle(P.topts.map((o, i) => ({ o, i }))).forEach(({ o, i }) => {
        const b = el('button', 'chip', esc(o)); b.type = 'button';
        b.onclick = () => {
          rec.transfer_correct = i === P.tright; rec.transfer_trap = i === P.ttrap; rec.transfer_secs = Math.round((Date.now() - t0) / 100) / 10;
          ctx.EXTRA['round_' + id] = rec;
          box.innerHTML = '';
          box.appendChild(el('div', 'fb', rec.transfer_correct ? '✓ Correct.' : `Not quite – the answer is <b>${esc(P.topts[P.tright])}</b>.`));
          const q = el('div'); q.innerHTML = '<div class="q">How useful was that feedback for avoiding the mistake next time?</div>';
          const g = el('div', 'scale'); g.style.gridTemplateColumns = 'repeat(5,1fr)';
          for (let v = 1; v <= 5; v++) { const c = el('button', 'chip', v); c.type = 'button'; c.onclick = () => { rec.helpful = v; r++; r < 2 ? round() : (nav.hideNav(false), nav.next()); }; g.appendChild(c); }
          q.appendChild(g); q.appendChild(el('div', 'lab', '<span>not at all</span><span>very</span>')); box.appendChild(q);
        };
        chips.appendChild(b);
      });
    }
    round();
  }

  Survey({
    kind: 'aspirants', version: 1, tag: 'JEE aspirants · 4 min', minPerStep: 0.65,
    steps: [
      { id: 'intro', title: 'Quick study for JEE students', sub: 'We’re testing how well AI practice and feedback actually help students. <b>No name, email or phone is collected.</b> Answer honestly – “this didn’t help” is a useful answer.', cta: 'Start →', fields: [] },
      { id: 'about', title: 'About you', fields: [
        { id: 'stage', q: 'Where are you now?', type: 'single', options: ['Class 11', 'Class 12', 'Dropper / repeater', 'Other'] },
        { id: 'target', q: 'Target', type: 'single', options: ['JEE Main only', 'JEE Main + Advanced'] },
        { id: 'hours', q: 'Self-study hours per week', type: 'single', options: ['< 10', '10–25', '25–40', '40+'] },
        { id: 'check', q: 'How do you check your own solutions today?', hint: 'Pick all that apply', type: 'multi', exclusive: 'I usually don’t check', options: ['Coaching teacher / doubt class', 'Answer key only', 'Friends', 'YouTube / online solutions', 'AI chatbot', 'I usually don’t check'] },
      ] },
      { id: 'base', title: 'Your last mock test', fields: [
        { id: 'named_pct', q: 'Of the questions you got wrong, what % could you name the exact cause of afterwards?', type: 'slider', min: 0, max: 100, step: 5, unit: '%', lo: '0%', hi: '100%' },
        { id: 'flawed', q: 'How often did a practice question turn out to be flawed (wrong key, missing data, ambiguous)?', type: 'single', options: ['Never', '1–2 times', 'Several times', 'I wouldn’t know'] },
      ] },
      { id: 'task', title: 'Mini task: find the slip', sub: 'Two short problems, about 2 minutes. Not graded – we’re comparing kinds of feedback, not testing you.', custom: learningTest },
      { id: 'used', title: 'Your experience with JEEQGen', fields: [
        { id: 'used', q: 'Have you used JEEQGen?', type: 'single', options: [{ v: 'yes', l: 'Yes' }, { v: 'bit', l: 'Just tried it once' }, { v: 'no', l: 'No' }] },
        { id: 'flag_real', q: 'When it flagged a mistake in your working, was it a real mistake?', type: 'single', when: A => A.used !== 'no', options: ['Almost always', 'Usually', 'About half the time', 'Often it was not a real mistake', 'I didn’t check'] },
        { id: 'missed', q: 'Did it ever miss a mistake that you later found?', type: 'single', when: A => A.used !== 'no', options: ['Never noticed', 'Once or twice', 'Often'] },
        { id: 'q_flawed', q: 'How many of its questions seemed flawed (wrong answer, unclear, out of syllabus)?', type: 'single', when: A => A.used !== 'no', options: ['None', '1–2', '3–5', 'More than 5', 'Didn’t count'] },
        { id: 'reattempt', q: 'After a flagged mistake, did you try a similar question again?', type: 'single', when: A => A.used !== 'no', options: ['Never', 'Sometimes', 'Usually'] },
        { id: 'trust', q: 'Compared with your teacher’s feedback, how much would you trust it?', type: 'scale', min: 1, max: 5, lo: 'far less', hi: 'about the same or more', when: A => A.used !== 'no' },
      ] },
      { id: 'alloc', title: 'If you had 10 study hours next week', sub: 'Place all 10 hours. This shows what you’d actually spend time on.', fields: [
        { id: 'hours_alloc', q: 'Where would they go?', type: 'alloc', total: 10, unit: 'hours', options: ['Coaching / DPP problems', 'Past-year papers', 'Practice built from my own mistakes (JEEQGen-style)', 'Theory revision', 'Full-length mocks'] },
        { id: 'wait', q: 'Longest you’d wait for line-by-line feedback on a handwritten solution?', type: 'single', options: ['10 sec', '30 sec', '1 min', '2 min', '5+ min', 'I wouldn’t use it'] },
      ] },
      { id: 'open', title: 'Last one', fields: [
        { id: 'worst', q: 'What was wrong, confusing or unhelpful? (This matters most to us.)', hint: 'If nothing, write “nothing” – but try to think of one thing.', type: 'text', placeholder: 'e.g. it misread my handwriting / the hint was too obvious…' },
      ] },
    ],
    after(card, ctx) {
      const r = ['p1', 'p2'].map(k => ctx.EXTRA['round_' + k]).filter(Boolean);
      if (!r.length) return;
      const det = r.filter(x => x.detect_correct).length, tr = r.filter(x => x.transfer_correct).length;
      const conf = Math.round(r.reduce((a, x) => a + x.confidence, 0) / r.length);
      card.appendChild(el('div', 'stat', `<div><b>${det}/2</b><span>mistakes you spotted unaided</span></div><div><b>${conf}%</b><span>average confidence</span></div><div><b>${tr}/2</b><span>correct on the follow-ups</span></div>`));
      card.appendChild(el('p', 'small', 'If your confidence was much higher than your hit-rate, that gap is exactly what line-by-line feedback is meant to close.'));
    },
  });
})();
