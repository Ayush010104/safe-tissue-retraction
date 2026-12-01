"""Does the clearance task reward knowing the tissue limit? Three scripted policies on fragile / liver / tough tissue.
  gentle-blind : stops at strain 0.10 whatever the tissue (what PEAK v2 learned on the exposure task)
  target-blind : pulls until clearance reaches the target, ignores the limit
  limit-aware  : pulls until clearance reaches the target or strain reaches the safe limit minus 0.02
Run: python theory/check_clearance.py [episodes]  -> theory/check_clearance.json
"""
import os, json, sys, numpy as np, gym, surrol.gym  # noqa: F401
from surrol.tasks.tissue_retract_exposure import reach_and_grasp

N = int(sys.argv[1]) if len(sys.argv) > 1 else 20
env = gym.make('TissueRetractClearance-v0').unwrapped
out = {}
for fail in (0.30, 0.47, 0.63):
    env.FAIL = fail; safe = 0.5 * fail
    for name in ('gentle-blind', 'target-blind', 'limit-aware'):
        S = []
        for ep in range(N):
            np.random.seed(777 + ep); obs = env.reset(); over = 0.; peak = 0.
            for t in range(50):
                strain, clear, target = obs['observation'][20], obs['observation'][22], obs['desired_goal'][0]
                stop = {'gentle-blind': strain >= 0.10, 'target-blind': clear >= target,
                        'limit-aware': clear >= target or strain >= safe - 0.015}[name]
                v = 0.3 if name != 'limit-aware' or strain < safe - 0.05 else 0.08
                a = reach_and_grasp(env, obs, lambda tip: np.array([0., 0., 0. if stop else v, 0., -1.]))
                obs, _, _, info = env.step(a)
                peak = max(peak, info['strain_max']); over = max(over, float(info['strain_max'] > safe))
            S.append(dict(succ=float(info['is_success']), over=over, peak=peak, target=float(obs['desired_goal'][0]),
                          cap=float(obs['desired_goal'][2]), clear=float(obs['observation'][22])))
        ss = np.mean([s['succ'] * (1 - s['over']) for s in S]) * 100
        out[f'{fail}/{name}'] = dict(safe_success=ss, over=np.mean([s['over'] for s in S]) * 100,
                                     peak=np.mean([s['peak'] for s in S]), infeasible_targets=np.mean([s['target'] > s['cap'] for s in S]) * 100,
                                     gap=float(np.median([s['clear'] - min(s['target'], s['cap']) for s in S])))
        print(f'fail {fail:.2f} {name:13s} safe success {ss:5.1f}%  over-limit {out[f"{fail}/{name}"]["over"]:5.1f}%  '
              f'peak {out[f"{fail}/{name}"]["peak"]:.3f}  targets beyond safe reach {out[f"{fail}/{name}"]["infeasible_targets"]:.0f}%  median clearance minus needed {out[f"{fail}/{name}"]["gap"]:+.3f}', flush=True)
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'check_clearance.json'), 'w'), indent=1)
