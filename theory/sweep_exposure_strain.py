"""How much exposure does each strain level buy? Scripted grasp, then a steady lift with no safety back-off.
Strain response is the same for every tissue profile (only the limits differ), so one sweep covers all.
Run: python theory/sweep_exposure_strain.py  -> theory/sweep_exposure_strain.json
"""
import os, json, sys, numpy as np, gym, surrol.gym  # noqa: F401
from surrol.tasks.tissue_retract_exposure import reach_and_grasp

env = gym.make('TissueRetractExposure-v0').unwrapped
env.FAIL = 5.0                                     # no profile limit gets in the way of the sweep
rows = []
for ep in range(int(sys.argv[1]) if len(sys.argv) > 1 else 16):
    np.random.seed(1000 + ep); obs = env.reset(); lift = [0.15, 0.3, 0.6][ep % 3]
    for t in range(80):
        a = reach_and_grasp(env, obs, lambda tip: np.array([0., 0., lift, 0., -1.]))
        obs, _, _, info = env.step(a)
        m = env._last_metrics
        if env.grasped():
            rows.append(dict(ep=ep, t=t, lift=lift, strain=m['strain_p95'], exposure=m['exposure'],
                             geo=m['clearance'], z=float(obs['observation'][2])))
json.dump(rows, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'sweep_exposure_strain.json'), 'w'))
r = np.array([[x['strain'], x['exposure'], x['geo']] for x in rows])
print('grasped steps', len(r), 'episodes with grasp', len({x['ep'] for x in rows}))
for lo, hi in [(0, .05), (.05, .1), (.1, .15), (.15, .2), (.2, .25), (.25, .3), (.3, .4), (.4, .6), (.6, 9)]:
    k = (r[:, 0] >= lo) & (r[:, 0] < hi)
    if k.any(): print(f'strain {lo:.2f}-{hi:.2f}: n {k.sum():4d}  exposure mean {r[k,1].mean():.3f} max {r[k,1].max():.3f}  geo mean {r[k,2].mean():.3f}')
for e in (0.5, 0.8, 0.9, 0.95, 0.98):
    k = r[:, 1] >= e
    print(f'first strain reaching exposure >= {e}: median {np.median([min(x["strain"] for x in rows if x["ep"]==ep and x["exposure"]>=e) for ep in {x["ep"] for x in rows if x["exposure"]>=e}]) if k.any() else float("nan"):.3f}')
