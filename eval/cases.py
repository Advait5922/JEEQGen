"""
Benchmark cases for the grader. Every `truth` below is re-derived with sympy by
`python -m eval.verify_cases`, so the gold labels are not taken on faith.

A variant is one simulated student attempt:
    lines    : what the "student" writes, one entry per line
    verdict  : the verdict a correct grader must return
    bad_line : index into `lines` of the FIRST genuinely wrong line (None if no error)
    kind     : category used in the scorecard
Kinds: correct | equivalent | skipped | sign | dropped | arithmetic | concept | partial | blank
"""

CASES = [
    dict(id="kin1", subject="Physics", goal="JEE Mains",
         question="A particle starts from rest and moves with constant acceleration 3 m/s^2. Find its speed (in m/s) after it has covered 24 m.",
         truth="12",
         variants=[
             dict(kind="correct", verdict="correct", bad_line=None,
                  lines=["u = 0, a = 3, s = 24", "v^2 = u^2 + 2as", "v^2 = 0 + 2(3)(24) = 144", "v = 12 m/s"]),
             dict(kind="dropped", verdict="incorrect", bad_line=1,
                  lines=["u = 0, a = 3, s = 24", "v^2 = u^2 + as", "v^2 = 0 + 3 x 24 = 72", "v = 8.5 m/s"]),
             dict(kind="skipped", verdict="correct", bad_line=None,
                  lines=["v = sqrt(2as) = sqrt(144) = 12 m/s"]),
         ]),
    dict(id="int1", subject="Mathematics", goal="JEE Advanced",
         question="Evaluate the integral of sin^3(x) dx from 0 to pi/2.",
         truth="2/3",
         variants=[
             dict(kind="correct", verdict="correct", bad_line=None,
                  lines=["I = int (1 - cos^2 x) sin x dx", "put t = cos x, dt = - sin x dx", "I = int_0^1 (1 - t^2) dt", "I = 1 - 1/3 = 2/3"]),
             dict(kind="sign", verdict="incorrect", bad_line=2,
                  lines=["I = int (1 - cos^2 x) sin x dx", "put t = cos x, dt = - sin x dx", "I = int_1^0 (1 - t^2) dt", "= -(1 - 1/3) = -2/3"]),
             dict(kind="equivalent", verdict="correct", bad_line=None,
                  lines=["sin^3 x = (3 sin x - sin 3x)/4", "I = [ -3cos x /4 + cos 3x /12 ] from 0 to pi/2", "= (0 + 0) - (-3/4 + 1/12)", "= 3/4 - 1/12 = 8/12 = 0.666... = 2/3"]),
         ]),
    dict(id="alg1", subject="Mathematics", goal="JEE Mains",
         question="If alpha and beta are the roots of x^2 - 5x + 6 = 0, find alpha^2 + beta^2.",
         truth="13",
         variants=[
             dict(kind="correct", verdict="correct", bad_line=None,
                  lines=["alpha + beta = 5, alpha beta = 6", "alpha^2 + beta^2 = (alpha+beta)^2 - 2 alpha beta", "= 25 - 12 = 13"]),
             dict(kind="concept", verdict="incorrect", bad_line=1,
                  lines=["alpha + beta = 5, alpha beta = 6", "alpha^2 + beta^2 = (alpha+beta)^2 + 2 alpha beta", "= 25 + 12 = 37"]),
             dict(kind="arithmetic", verdict="incorrect", bad_line=2,
                  lines=["alpha + beta = 5, alpha beta = 6", "alpha^2 + beta^2 = (alpha+beta)^2 - 2 alpha beta", "= 25 - 12 = 11"]),
         ]),
    dict(id="proj1", subject="Physics", goal="JEE Mains",
         question="A projectile is launched at 20 m/s at 30 degrees above the horizontal on level ground. Taking g = 10 m/s^2, find its range in metres.",
         truth="20*sqrt(3)",
         variants=[
             dict(kind="correct", verdict="correct", bad_line=None,
                  lines=["R = u^2 sin(2 theta) / g", "= 400 x sin 60 / 10", "= 40 x (sqrt3 / 2) = 20 sqrt3 m  (about 34.6 m)"]),
             dict(kind="concept", verdict="incorrect", bad_line=1,
                  lines=["R = u^2 sin(theta) / g", "= 400 x sin 30 / 10", "= 40 x 1/2 = 20 m"]),
         ]),
    dict(id="comb1", subject="Mathematics", goal="JEE Mains",
         question="In how many ways can a committee of 3 be chosen from 10 people?",
         truth="120",
         variants=[
             dict(kind="correct", verdict="correct", bad_line=None,
                  lines=["C(10,3) = 10!/(3! 7!)", "= (10 x 9 x 8)/6", "= 120"]),
             dict(kind="concept", verdict="incorrect", bad_line=0,
                  lines=["P(10,3) = 10!/7!", "= 10 x 9 x 8", "= 720"]),
         ]),
    dict(id="ckt1", subject="Physics", goal="JEE Mains",
         question="Resistors of 6 ohm and 3 ohm are connected in parallel across a 12 V battery. Find the total current drawn from the battery in amperes.",
         truth="6",
         variants=[
             dict(kind="correct", verdict="correct", bad_line=None,
                  lines=["1/R = 1/6 + 1/3 = 1/2", "R = 2 ohm", "I = V/R = 12/2 = 6 A"]),
             dict(kind="concept", verdict="incorrect", bad_line=0,
                  lines=["series: R = 6 + 3 = 9 ohm", "I = V/R = 12/9", "I = 1.33 A"]),
         ]),
    dict(id="ph1", subject="Chemistry", goal="JEE Mains",
         question="Find the pH of a 0.01 M aqueous solution of HCl at 25 C.",
         truth="2",
         variants=[
             dict(kind="correct", verdict="correct", bad_line=None,
                  lines=["HCl is a strong acid, fully dissociated", "[H+] = 0.01 = 10^-2 M", "pH = -log(10^-2) = 2"]),
             dict(kind="sign", verdict="incorrect", bad_line=2,
                  lines=["HCl is a strong acid, fully dissociated", "[H+] = 0.01 = 10^-2 M", "pH = log(10^-2) = -2"]),
         ]),
    dict(id="der1", subject="Mathematics", goal="JEE Advanced",
         question="If f(x) = x^2 ln x, find f'(e).",
         truth="3*e",
         variants=[
             dict(kind="correct", verdict="correct", bad_line=None,
                  lines=["f'(x) = 2x ln x + x^2 (1/x)", "= 2x ln x + x", "f'(e) = 2e + e = 3e"]),
             dict(kind="dropped", verdict="incorrect", bad_line=0,
                  lines=["f'(x) = 2x ln x", "f'(e) = 2e (ln e) = 2e", "answer 2e"]),
         ]),
    dict(id="multi1", subject="Mathematics", goal="JEE Advanced",
         question="(a) Find the roots of x^2 - 7x + 10 = 0. (b) Hence find the sum of the cubes of the roots.",
         truth="(a) 2, 5  (b) 133",
         variants=[
             dict(kind="correct", verdict="correct", bad_line=None,
                  lines=["(a) (x-2)(x-5) = 0, roots 2 and 5", "(b) 2^3 + 5^3 = 8 + 125 = 133"]),
             dict(kind="partial", verdict="partially_correct", bad_line=1,
                  lines=["(a) (x-2)(x-5) = 0, roots 2 and 5", "(b) 2^3 + 5^3 = 8 + 25 = 33"]),
         ]),
    dict(id="lim1", subject="Mathematics", goal="JEE Advanced",
         question="Evaluate the limit of (sin x - x)/x^3 as x tends to 0.",
         truth="-1/6",
         variants=[
             dict(kind="correct", verdict="correct", bad_line=None,
                  lines=["sin x = x - x^3/6 + x^5/120 ...", "(sin x - x)/x^3 = -1/6 + x^2/120 ...", "limit = -1/6"]),
             dict(kind="sign", verdict="incorrect", bad_line=1,
                  lines=["sin x = x - x^3/6 + x^5/120 ...", "(sin x - x)/x^3 = 1/6 - ...", "limit = 1/6"]),
         ]),
]

# A blank page and an off-topic scribble must never be graded as an attempt.
BLANKS = [
    dict(id="blank1", subject="Physics", goal="JEE Mains", question=CASES[0]["question"], kind="blank", verdict="unreadable"),
]
