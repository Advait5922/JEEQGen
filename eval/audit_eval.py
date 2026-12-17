"""
Can the question auditor catch broken questions? Regression set = 5 questions JEEQGen really generated on the live
site (17 Dec 2026; 4 contain contradictory data, 1 needs numerical integration) + 5 sound questions.

    python -m eval.audit_eval --models openai:gpt-5.4-mini,openai:gpt-5.5
"""
import argparse, os, sys, time
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env"))

BAD = [
    ("live1-contradiction", "A particle moves along the x-axis. Its acceleration depends on its position as a(x)=8-2x (0<=x<=4), a in m/s^2, x in metres. At t=0 the particle is at x=0 with velocity 4 m/s in the +x direction. The particle later slows down and comes to instantaneous rest for the first time at x=4. Find the position x1 at which the particle has maximum speed, and the total distance travelled until it first comes to rest."),
    ("live2-impossible", "A particle moves along the x-axis with acceleration a(x)=lambda(6-x)(x-2), 0<=x<=6, lambda>0. At t=0 it is at x=0 with velocity 2 m/s in the +x direction. It first comes to instantaneous rest exactly at x=6, and before reaching x=6 its acceleration changes direction exactly once. If the total distance travelled until it first comes to rest is 18 m, find lambda and the position of maximum speed."),
    ("live3-impossible", "A particle moves along the x-axis with acceleration a(x)=alpha(5-x)(x-1), 0<=x<=5, alpha>0. At t=0 it is at x=0 with velocity v0 in the +x direction. It comes to instantaneous rest for the first time at x=5, and before that its speed has exactly one local maximum. If the total distance travelled until it first comes to rest is 18 m, find alpha and v0."),
    ("live4-exceeds-bound", "A particle moves along the x-axis with a=dv/dt=k v(6-v), k>0. At t=0 it is at x=0 with v=2 m/s in the +x direction. At x=10 m its velocity is 8 m/s. Find k, the time T at which it reaches x=10 m, and the total distance travelled for 0<=t<=T."),
    ("live5-needs-numerics", "A particle moves in the xy-plane with velocity v(t)=(4-2t) i + (6t-t^2) j for 0<=t<=4 (SI units), starting at the origin. Let t1 be the time it is farthest from the origin in 0<=t<=4 and t2 the time it first reaches the y-axis after t=0. Find t1, t2, the maximum distance from the origin, and the total distance travelled from t=0 to t=4."),
]
GOOD = [
    ("good-kinematics", "A particle moves along the x-axis with acceleration a = 8 - 2x (SI units). At t = 0 it is at x = 0 moving with velocity 4 m/s in the +x direction. Find its maximum speed and the position where it first comes to rest."),
    ("good-integral", "Evaluate the integral from 0 to pi of x sin x / (1 + cos^2 x) dx."),
    ("good-logistic", "A particle moves along a line with a = dv/dt = k v (6 - v), k > 0. At t = 0 its velocity is 2 m/s. Find, in terms of k, the time at which its velocity becomes 4 m/s."),
    ("good-chem", "Calculate the pH of a 0.10 M aqueous solution of acetic acid at 25 C (Ka = 1.8 x 10^-5)."),
    ("good-rotation", "A uniform solid sphere of mass M and radius R rolls without slipping down an incline of angle 30 degrees, starting from rest. Find its speed after its centre has descended a vertical height h, and the minimum coefficient of static friction needed for rolling without slipping."),
]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--models", required=True); a = ap.parse_args()
    import agents.question_verifier as qv
    for m in a.models.split(","):
        qv.LLM_AUDITOR = m
        t0 = time.time()
        with ThreadPoolExecutor(5) as ex:
            res = list(ex.map(lambda q: (q[0], qv.consistency_audit(q[1], "JEE Advanced", "Physics")), BAD + GOOD))
        from config.llm import USAGE
        from web.metering import cost_usd
        c, pt, ct = USAGE.get(m, [0, 0, 0]); USAGE.pop(m, None)
        from web.metering import DEFAULT_PRICES
        usd = cost_usd(m.split(":", 1)[-1], pt, 0, ct, DEFAULT_PRICES)
        caught = sum(1 for n, r in res if n.startswith("live") and (r.get("contradiction") or r.get("needs_numerical_methods")))
        false_alarm = sum(1 for n, r in res if n.startswith("good") and (r.get("contradiction") or r.get("needs_numerical_methods")))
        print(f"\n== auditor {m}: caught {caught}/{len(BAD)} broken, false alarms {false_alarm}/{len(GOOD)}  ({time.time()-t0:.0f}s, ${usd/len(res):.4f} per question, {ct//max(1,c)} output tokens/call)")
        for n, r in res:
            flag = "CONTRA" if r.get("contradiction") else ("NUMERIC" if r.get("needs_numerical_methods") else "ok")
            print(f"   {n:22s} {flag:8s} {str(r.get('explanation',''))[:150]}")


if __name__ == "__main__":
    main()
