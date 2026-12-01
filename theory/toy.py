"""Toy checks for the blended-referee theory.

A. Theorem 1: the gated product of experts is the minimiser of KL(q||pi_T) + g * KL(q||pi_S).
B. Proposition 3: two constraints, two safety policies that each protect only their own constraint.
   Compares task-only, switching, line search, switching to the combined safety policy, and the blend.
C. Rate-limit claim (did not hold): 1-D spring with an actuator rate limit and a memoryless critic.
   Switching vs blend: margin needed for zero overshoot, strain reached, and robustness to an unknown rate limit.
Run: python theory/toy.py  -> prints tables, writes theory/toy_results.json
"""
import os, json, numpy as np
from scipy.optimize import minimize

R = {}

# ---------------- A. closed form of the blend ----------------
def kl_gauss(m1, s1, m2, s2):  # KL(N1 || N2)
    return np.log(s2 / s1) + (s1 ** 2 + (m1 - m2) ** 2) / (2 * s2 ** 2) - 0.5

def blend_closed(mT, sT, mS, sS, g):
    prec = (1 / sT ** 2 + g / sS ** 2)
    mean = (mT / sT ** 2 + g * mS / sS ** 2) / prec
    return mean, np.sqrt((1 + g) / prec)

rng = np.random.default_rng(0); errs = []
for _ in range(200):
    mT, mS = rng.normal(size=2); sT, sS = np.exp(rng.normal(size=2) * 0.5); g = np.exp(rng.normal() * 1.5)
    f = lambda p: kl_gauss(p[0], np.exp(p[1]), mT, sT) + g * kl_gauss(p[0], np.exp(p[1]), mS, sS)
    o = minimize(f, [0., 0.], method='BFGS', options=dict(gtol=1e-10))
    m, s = blend_closed(mT, sT, mS, sS, g)
    errs.append(max(abs(o.x[0] - m), abs(np.exp(o.x[1]) - s)))
# non-Gaussian experts on a grid: minimiser over all densities is p_T^(1/(1+g)) p_S^(g/(1+g)) normalised
x = np.linspace(-8, 8, 4001); dx = x[1] - x[0]
pT = 0.6 * np.exp(-(x - 1) ** 2 / 0.5) + 0.4 * np.exp(-(x + 2) ** 2 / 0.3); pT /= pT.sum() * dx
pS = np.exp(-np.abs(x)); pS /= pS.sum() * dx; g = 2.0
qstar = pT ** (1 / (1 + g)) * pS ** (g / (1 + g)); qstar /= qstar.sum() * dx
F = lambda q: (np.sum(q * np.log(q / pT)) + g * np.sum(q * np.log(q / pS))) * dx
worse = 0
for _ in range(200):  # random perturbations of q* never do better
    q = qstar * np.exp(0.2 * rng.normal(size=x.size).cumsum() / 30); q /= q.sum() * dx
    worse += F(q) >= F(qstar) - 1e-12
R['A'] = dict(max_abs_err_closed_form=float(max(errs)), perturbations_not_better=f'{worse}/200')
print('A. Theorem 1  max |numeric - closed form| over 200 Gaussian cases:', f'{max(errs):.2e}',
      '| non-Gaussian: perturbations no better', f'{worse}/200')

# ---------------- B. two constraints ----------------
DT, TAU, STEPS = 0.1, 1.0, 40
aT_of = lambda s: np.array([1., 1.]) / np.sqrt(2)          # task: push toward (x, y) up-right
aS = [np.array([-1., 1.]) * 0.5, np.array([1., -1.]) * 0.5]  # S1 retracts x but slides y; S2 the mirror
Q = [lambda s, a: s[0] + a[0] * DT, lambda s, a: s[1] + a[1] * DT]   # exact peak of own coordinate under own safety continuation
SIG, TEMP = 0.3, 0.02

def safe_all(s, a): return all(Q[k](s, a) <= TAU for k in range(2))

def line(s, a_hi, a_lo):  # largest alpha on segment a_lo -> a_hi that is safe for ALL constraints
    for al in (1, .8, .6, .4, .2, 0):
        a = a_lo + al * (a_hi - a_lo)
        if safe_all(s, a): return a
    return a_lo

def policy(name, s):
    aT = aT_of(s)
    if name == 'task only': return aT
    worst = int(np.argmax([Q[k](s, aT) - TAU for k in range(2)]))
    if name == 'switch to own safety': return aT if safe_all(s, aT) else aS[worst]
    if name == 'line-search to own safety': return aT if safe_all(s, aT) else line(s, aT, aS[worst])
    aSS = (aS[0] + aS[1]) / 2                                   # PoE of the two safety experts, equal widths
    if name == 'switch to combined safety': return aT if safe_all(s, aT) else aSS
    if name == 'blend (ours)':
        g = [np.exp(np.clip((Q[k](s, aT) - TAU) / TEMP, -30, 30)) for k in range(2)]
        a = (aT + g[0] * aS[0] + g[1] * aS[1]) / (1 + g[0] + g[1])  # equal sigma: precision-weighted mean
        return a if safe_all(s, a) else line(s, a, aSS)

B = {}
starts = np.random.default_rng(1).uniform(0, 0.8, size=(500, 2))
for name in ['task only', 'switch to own safety', 'line-search to own safety', 'switch to combined safety', 'blend (ours)']:
    viol, prog = 0, []
    for s0 in starts:
        s = s0.copy(); v = False
        for _ in range(STEPS):
            s = s + policy(name, s) * DT; v |= (s[0] > TAU + 1e-9) or (s[1] > TAU + 1e-9)
        viol += v; prog.append(s.sum())
    B[name] = dict(violation_pct=100 * viol / len(starts), mean_final_x_plus_y=float(np.mean(prog)))
R['B'] = B
print('\nB. Proposition 3 (two constraints, 500 starts; best possible x+y = 2.00)')
for k, v in B.items(): print(f'   {k:28s} violations {v["violation_pct"]:5.1f}%   final x+y {v["mean_final_x_plus_y"]:.3f}')

# ---------------- C. rate-limited spring ----------------
def run_spring(kind, m, T=0.05, r=2.0, ubar=1.0, dt=0.1, n=120, critic='memoryless'):
    x, v, peak = 0., 0., 0.
    for _ in range(n):
        if critic == 'memoryless': q = lambda u: x + u * dt                      # ignores actuator state
        else: q = lambda u: x + max(v, u) * dt + max(v, u) ** 2 / (2 * r)        # knows velocity and braking distance
        if kind == 'switch': u = ubar if q(ubar) <= TAU - m else 0.
        elif kind == 'line': u = next((al * ubar for al in (1, .8, .6, .4, .2, 0) if q(al * ubar) <= TAU - m), 0.)
        else:
            g = np.exp(np.clip((q(ubar) - (TAU - m)) / T, -30, 30)); u = ubar / (1 + g)
            if q(u) > TAU - m: u = 0.
        v = v + np.clip(u - v, -r * dt, r * dt); x = x + v * dt; peak = max(peak, x)
    return peak, x

C = {}
for critic in ('memoryless', 'knows velocity'):
    for kind in ('switch', 'line', 'blend'):
        ms = np.round(np.arange(0, 0.6, 0.005), 3)
        best = None
        for m in ms:
            Ts = [0.05] if kind != 'blend' else [0.01, 0.02, 0.05, 0.1, 0.2]
            for T in Ts:
                pk, fx = run_spring(kind, m, T=T, critic=critic)
                if pk <= TAU + 1e-9 and (best is None or fx > best[2]): best = (m, T, fx)
        C[f'{critic}/{kind}'] = dict(margin=best[0], temp=best[1], final_strain=round(best[2], 4))
# robustness: tune each at r = 2, then run with other rate limits
rob = {}
for kind in ('switch', 'line', 'blend'):
    b = C[f'memoryless/{kind}']; rob[kind] = {}
    for r in (1.0, 1.5, 2.0, 3.0, 5.0):
        pk, fx = run_spring(kind, b['margin'], T=b['temp'], r=r)
        rob[kind][r] = dict(peak=round(pk, 3), final=round(fx, 3), violates=bool(pk > TAU + 1e-9))
R['C'] = dict(tuned=C, robustness_to_rate_limit=rob, braking_distance=1.0 ** 2 / (2 * 2.0))
print('\nC. Rate-limited spring (limit 1.0, braking distance ubar^2/2r = 0.25)')
for k, v in C.items(): print(f'   {k:26s} smallest safe margin {v["margin"]:.3f} (T={v["temp"]})  final strain {v["final_strain"]:.3f}')
print('   robustness, tuned at r=2 (peak / violates):')
for kind in rob: print('   ', kind, {r: (d['peak'], d['violates']) for r, d in rob[kind].items()})
json.dump(R, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'toy_results.json'), 'w'), indent=1, default=str)
