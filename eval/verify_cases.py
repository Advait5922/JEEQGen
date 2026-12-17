"""Re-derive every gold answer with sympy so the benchmark's labels are independently checked."""
import sympy as sp
x = sp.symbols("x")
checks = {
    "kin1": sp.sqrt(2*3*24) == 12,
    "int1": sp.integrate(sp.sin(x)**3, (x, 0, sp.pi/2)) == sp.Rational(2, 3),
    "alg1": sp.Poly(x**2-5*x+6).nroots() and sum(r**2 for r in sp.solve(x**2-5*x+6)) == 13,
    "proj1": sp.simplify(400*sp.sin(sp.pi/3)/10 - 20*sp.sqrt(3)) == 0,
    "comb1": sp.binomial(10, 3) == 120,
    "ckt1": 12/(1/(sp.Rational(1, 6)+sp.Rational(1, 3))) == 6,
    "ph1": -sp.log(sp.Rational(1, 100), 10) == 2,
    "der1": sp.simplify(sp.diff(x**2*sp.log(x), x).subs(x, sp.E) - 3*sp.E) == 0,
    "multi1": sorted(sp.solve(x**2-7*x+10)) == [2, 5] and sum(r**3 for r in sp.solve(x**2-7*x+10)) == 133,
    "lim1": sp.limit((sp.sin(x)-x)/x**3, x, 0) == sp.Rational(-1, 6),
}
bad = [k for k, v in checks.items() if not v]
print("gold answers verified:", len(checks)-len(bad), "/", len(checks), "FAILED:" if bad else "", bad)
raise SystemExit(1 if bad else 0)
