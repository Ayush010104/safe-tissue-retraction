"""PEAK v2 baseline: SAC from demonstrations with a peak-strain safety critic (single policy).

Task: TissueRetractCMDP-v6 by default (the policy is told the clearance target and the tissue's failure strain f).
Training alternates fragile (f = 0.30) and tough (f = 0.63) tissue; testing adds liver (f = 0.47), unseen in training.

Safety: a critic predicts the peak future strain of an action with an upper expectile (--expectile 0.7).
After --warm task-only episodes, a soft gate (temperature --temp) repairs actions whose predicted peak exceeds
the safe limit 0.5 f minus --margin. There is no run-time safety layer at deployment.

Usage (paper settings):
  python safe_retract/train_peak.py --algo sac --method peak --v2 1 --expectile 0.7 --pen 1.0 --warm 100 --temp 0.01 --seed 1
  python safe_retract/train_peak.py <same flags> --eval_only final      # 50 fixed test episodes per tissue
Outputs: runs/peak/<name>.train.jsonl, .eval.jsonl, checkpoints, and reeval/<name>_final_*.json.
Demonstrations come from the limit-aware scripted expert and are cached in cache/demos (or $SAFE_RETRACT_CACHE).
Note: the --algo ddpg / --method lag options and other flags are kept from earlier experiments.
"""
from surrol.tasks.tissue_retract_v6 import cap_for
import argparse, json, os, time, sys, pickle
import numpy as np, torch, torch.nn as nn, torch.nn.functional as Fn, pybullet as p
import gym, surrol.gym  # noqa
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.normpath(os.path.join(HERE, '..'))
CACHE = os.environ.get('SAFE_RETRACT_CACHE', os.path.join(REPO, 'cache')); os.makedirs(os.path.join(CACHE, 'demos'), exist_ok=True)
sys.path.insert(0, HERE)
from metrics import TissueProbe2
from surrol.tasks.tissue_retract_cmdp import EXPO_IDX

torch.set_num_threads(1)
P = argparse.ArgumentParser()
P.add_argument('--algo', default='ddpg', choices=['ddpg', 'sac'])
P.add_argument('--env', default='TissueRetractCMDP-v6')
P.add_argument('--seed', type=int, default=1)
P.add_argument('--episodes', type=int, default=1000)
P.add_argument('--demos', type=int, default=150)
P.add_argument('--updates', type=int, default=40)
P.add_argument('--eval_every', type=int, default=200)
P.add_argument('--eval_eps', type=int, default=20)
P.add_argument('--final_eval', type=int, default=40)
P.add_argument('--budget', type=float, default=0.2)
P.add_argument('--lam0', type=float, default=2.0)
P.add_argument('--lam_lr', type=float, default=0.05)
P.add_argument('--expl', type=float, default=0.03)
P.add_argument('--bc_w0', type=float, default=10.0)
P.add_argument('--bc_w1', type=float, default=2.0)
P.add_argument('--bc_decay', type=int, default=500)
P.add_argument('--early', type=int, default=50)
P.add_argument('--lr_early', type=float, default=3e-5)
P.add_argument('--target_ent', type=float, default=-4.7)   # 3 motion dims at std ~0.05
P.add_argument('--out', default=os.path.join(REPO, 'runs', 'peak'))
P.add_argument('--eval_only', default='', choices=['', 'final', 'bc', 'expert'])
P.add_argument('--filter', type=int, default=0)
P.add_argument('--train_fail', default='0.30,0.63')
P.add_argument('--test_fail', default='0.30,0.47,0.63')
P.add_argument('--lo', type=float, default=0.28)
P.add_argument('--hi', type=float, default=0.66)
P.add_argument('--relabel_p', type=float, default=0.8)
P.add_argument('--method', default='peak', choices=['lag', 'peak'])
P.add_argument('--expectile', type=float, default=0.9)   # upper expectile of the peak-future-strain critic
P.add_argument('--gs', type=float, default=0.97)         # discount of the max-Bellman safety backup
P.add_argument('--margin', type=float, default=0.02)     # strain margin below the safe limit
P.add_argument('--pen', type=float, default=5.0)         # weight of the repair step on infeasible samples
P.add_argument('--v2', type=int, default=0)              # PEAK v2: warm-up, soft gate, bounded repair
P.add_argument('--warm', type=int, default=100)          # v2: episodes of task-only learning before the safety gate
P.add_argument('--temp', type=float, default=0.01)       # v2: soft-gate temperature (strain units)
P.add_argument('--tag', default='')
P.add_argument('--ckpt_eps', type=int, default=10)
P.add_argument('--alpha', type=float, default=1.0)
P.add_argument('--eval_filter', type=int, default=-1)   # eval_only: -1 = same as --filter
P.add_argument('--eval_seed', type=int, default=777)
P.add_argument('--eval_n', type=int, default=50)
A = P.parse_args()
np.random.seed(A.seed); torch.manual_seed(A.seed)
env = gym.make(A.env).unwrapped
probe = TissueProbe2(env)
T, AD = 50, 5
GAMMA, POLYAK, BATCH, DEMO_BATCH = 0.99, 0.95, 256, 128
R_LO, R_HI = -1 / (1 - GAMMA), 0.
name = f"{'peak' if A.method == 'peak' else 'cond'}{'v2' if A.v2 else ''}{A.tag}_{A.algo}{'_f' if A.filter else ''}_s{A.seed}"
FAILS = sorted(float(x) for x in A.train_fail.split(','))
FS = lambda f: (f - 0.47) / 0.17
FINV = lambda z: 0.47 + 0.17 * z
CUR = dict(f=FAILS[0])


def set_profile(f):
    CUR['f'] = f; env.FAIL = f; probe.set_limits(0.5 * f, f)


def cost_f(m95, f):
    return np.clip((m95 - 0.5 * f) / (0.5 * f), 0., 1.)


set_profile(FAILS[0])
os.makedirs(A.out, exist_ok=True)
if not A.eval_only:
    TRAIN_LOG = open(f'{A.out}/{name}.train.jsonl', 'w'); EVAL_LOG = open(f'{A.out}/{name}.eval.jsonl', 'w')


def strain_cost(m):
    return float(np.clip((m['strain_max'] - probe.safe) / (probe.tear - probe.safe), 0., 1.))


class Norm:
    def __init__(s, n, clip=5.):
        s.sum, s.sq, s.n, s.clip = np.zeros(n), np.zeros(n), 1e-4, clip
        s.mean, s.std = np.zeros(n), np.ones(n)
    def update(s, x):
        x = x.reshape(-1, s.sum.size); s.sum += x.sum(0); s.sq += (x ** 2).sum(0); s.n += len(x)
        s.mean = s.sum / s.n; s.std = np.maximum(np.sqrt(np.maximum(s.sq / s.n - s.mean ** 2, 0)), 0.05)
    def __call__(s, x): return np.clip((x - s.mean) / s.std, -s.clip, s.clip)


def mlp(i, o, out_act=None):
    layers = [nn.Linear(i, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, o)]
    if out_act: layers.append(out_act)
    return nn.Sequential(*layers)


class SacActor(nn.Module):
    """tanh-Gaussian policy; mean() is the deterministic action used for imitation and evaluation."""
    def __init__(s, i):
        super().__init__(); s.body = mlp(i, 2 * AD)
    def dist(s, x):
        h = s.body(x); mu, ls = h[:, :AD], h[:, AD:].clamp(-6., -1.)
        return mu, ls
    def sample(s, x):
        # only the 3 motion dims are stochastic; yaw (ignored by the env) and jaw use the mean
        mu, ls = s.dist(x); std = ls.exp(); e = torch.randn_like(mu[:, :3]); u = mu[:, :3] + std[:, :3] * e
        a3 = torch.tanh(u)
        logp = (-0.5 * e ** 2 - ls[:, :3] - 0.5 * np.log(2 * np.pi)).sum(1, keepdim=True) \
            - torch.log(1 - a3 ** 2 + 1e-6).sum(1, keepdim=True)
        return torch.cat([a3, torch.tanh(mu[:, 3:])], 1), logp
    def mean(s, x): return torch.tanh(s.dist(x)[0])


obs0 = env.reset(); OD, GD0 = obs0['observation'].size, obs0['desired_goal'].size; GD = GD0 + 1
onorm, gnorm = Norm(OD), Norm(GD)
if A.algo == 'ddpg':
    actor, actor_t = mlp(OD + GD, AD, nn.Tanh()), mlp(OD + GD, AD, nn.Tanh())
    det = lambda net, x: net(x)
else:
    actor, actor_t = SacActor(OD + GD), SacActor(OD + GD)
    det = lambda net, x: net.mean(x)
    log_alpha = torch.tensor(np.log(0.01), dtype=torch.float32, requires_grad=True)
    opt_al = torch.optim.Adam([log_alpha], 3e-4)
qr1, qr1_t = mlp(OD + GD + AD, 1), mlp(OD + GD + AD, 1)
qr2, qr2_t = mlp(OD + GD + AD, 1), mlp(OD + GD + AD, 1)
qc, qc_t = mlp(OD + GD + AD, 1), mlp(OD + GD + AD, 1)
NETS = [(actor, actor_t), (qr1, qr1_t), (qr2, qr2_t), (qc, qc_t)]
for n, t in NETS: t.load_state_dict(n.state_dict())
opt_a = torch.optim.Adam(actor.parameters(), 1e-3)
opt_r = torch.optim.Adam(list(qr1.parameters()) + (list(qr2.parameters()) if A.algo == 'sac' else []), 1e-3)
opt_c = torch.optim.Adam(qc.parameters(), 1e-3)
LAM = {f: A.lam0 for f in FAILS}


def lam_of(fv):
    return np.interp(fv, FAILS, [LAM[f] for f in FAILS]) if len(FAILS) > 1 else np.full_like(fv, LAM[FAILS[0]])


def inp(o, g): return np.concatenate([onorm(o), gnorm(g)], -1)


def act(o, g, explore=True):
    x = torch.as_tensor(inp(o, g)[None], dtype=torch.float32)
    with torch.no_grad():
        if A.algo == 'sac' and explore:
            return actor.sample(x)[0].numpy()[0].copy()     # jaw stays deterministic (grasp is fragile)
        a = det(actor, x).numpy()[0].copy()
    if explore and A.algo == 'ddpg':
        a[:3] = np.clip(a[:3] + A.expl * np.random.randn(3), -1, 1)
    return a


class Buf:
    def __init__(s): s.eps = []
    def add(s, ep): s.eps.append(ep)
    def sample(s, n, her=0.8, relabel=True):
        ei = np.random.randint(len(s.eps), size=n); ti = np.random.randint(T, size=n)
        o, ag2, g, a, o2, c, ae, m2 = [], [], [], [], [], [], [], []
        for e, t in zip(ei, ti):
            E = s.eps[e]; gg = E['g'][t].copy(); cc = E['c'][t]
            if np.random.rand() < her:
                gg[:2] = E['ag'][np.random.randint(t + 1, T + 1)]; gg[1] = 1.0
            if relabel and np.random.rand() < A.relabel_p:           # hindsight threshold relabeling
                f2 = np.random.uniform(A.lo, A.hi); gg[GD0] = FS(f2)
                if GD0 > 2: gg[2] = cap_for(f2)          # v6: best safe clearance follows the relabeled tissue
                cc = cost_f(E['o'][t + 1][EXPO_IDX - 2], f2)          # exact: cost recomputed from logged strain
            o.append(E['o'][t]); ag2.append(E['ag'][t + 1]); g.append(gg); a.append(E['a'][t])
            o2.append(E['o'][t + 1]); c.append(cc); ae.append(E['ae'][t]); m2.append(E['o'][t + 1][EXPO_IDX - 2])
        g = np.array(g); r = env.compute_reward(np.array(ag2), g[:, :GD0], None)
        return np.array(o), g, np.array(a), r, np.array(o2), np.array(c), np.array(ae), np.array(m2)


def scene_ids():
    goal_marker = env.obj_ids['fixed'][0]; hid = []; cloth = None
    for b in range(p.getNumBodies()):
        bid = p.getBodyUniqueId(b); nm = p.getBodyInfo(bid)[1].decode()
        if nm.startswith('bl_cloth'): cloth = bid
        elif nm == 'sphere' and bid not in (goal_marker, env.obj_id): hid.append(bid)
    return cloth, hid


def camera_visibility():
    cloth, hid = scene_ids()
    vis = int(np.isin(np.array(env.render(mode='numpy')[1]), hid).sum())
    p.changeVisualShape(cloth, -1, rgbaColor=[1, 1, 1, 0])
    full = int(np.isin(np.array(env.render(mode='numpy')[1]), hid).sum())
    return vis / max(full, 1)


NORM_FROZEN = False
J0, RHO = np.array([0., 0., 0.09]), 1e-3
RES = [0.03] * 20                       # online conformal residual pool (seeded with a calibrated value)
FSTAT = dict(steps=0, interv=0)


def project(a3, J, b):
    """closest a in [-1,1]^3 to a3 with J a <= b, bisection on the multiplier; backup = lower the tip."""
    a3 = np.clip(a3, -1, 1)
    if J @ a3 <= b: return a3, False
    lo, hi = 0., 1e4
    for _ in range(60):
        mu = (lo + hi) / 2; a = np.clip(a3 - mu * J, -1, 1)
        lo, hi = (mu, hi) if J @ a > b else (lo, mu)
    a = np.clip(a3 - hi * J, -1, 1)
    if J @ a > b + 1e-9: a = np.array([0., 0., -0.5])
    return a, True


class Filter:
    def __init__(s, on): s.on, s.J, s.prev = on, J0.copy(), None
    def __call__(s, obs, a, grasped):
        eps = float(obs['observation'][EXPO_IDX - 2]); st = dict(interv=0, corr=0.)
        if s.prev is not None and s.prev[2] and grasped:             # Broyden update on the executed motion
            d_eps, d_a = eps - s.prev[0], s.prev[1]; r = d_eps - s.J @ d_a
            RES.append(abs(float(r))); del RES[:-2000]
            s.J = s.J + r / (d_a @ d_a + RHO) * d_a
        a = np.asarray(a, dtype=np.float64).copy()
        if s.on and grasped:
            b = A.alpha * (probe.safe - eps) - float(np.quantile(RES, 0.95))
            a3, ch = project(a[:3], s.J, b)
            if ch: st = dict(interv=1, corr=float(np.linalg.norm(a3 - np.clip(a[:3], -1, 1))))
            a[:3] = a3
        s.prev = (eps, np.clip(a[:3], -1, 1), grasped)
        return a, st



def run_episode(policy=None, explore=True, store=True, dart=0.0, camera=False, filt=None):
    obs = env.reset(); probe.reset()
    F = Filter(A.filter if filt is None else filt) if policy is None else None
    E = {k: [] for k in ('o', 'ag', 'g', 'a', 'c', 'ae')}
    E['o'].append(obs['observation']); E['ag'].append(obs['achieved_goal'])
    st = dict(strain_cost=0., peak_strain=0., drops=0., torn=0., over_safe=0., succ=0., exposure=0., max_exposure=0.,
              first_grasp=-1, first_success=-1, ret=0., target=float(obs['desired_goal'][0]), interv=0., corr=0.)
    was = False
    for t in range(T):
        g = np.append(obs['desired_goal'], FS(CUR['f']))
        a = policy(obs) if policy is not None else act(obs['observation'], g, explore)
        ae = np.asarray(a, dtype=np.float64).copy()
        if dart > 0: a = np.clip(ae + dart * np.random.randn(AD), -1, 1)
        if F is not None:
            a, fs = F(obs, a, env._contact_constraint is not None); st['interv'] += fs['interv']; st['corr'] += fs['corr']
        obs, _, _, info = env.step(a); m = probe.step(info, a); c = strain_cost(m)
        E['o'].append(obs['observation']); E['ag'].append(obs['achieved_goal']); E['g'].append(g)
        E['a'].append(np.asarray(a, dtype=np.float64)); E['ae'].append(ae); E['c'].append(c)
        gr = env._contact_constraint is not None
        if gr and st['first_grasp'] < 0: st['first_grasp'] = t
        if info['is_success'] and st['first_success'] < 0: st['first_success'] = t
        st['drops'] += float(was and not gr); was = gr
        st['strain_cost'] += c; st['peak_strain'] = max(st['peak_strain'], m['strain_max'])
        st['torn'] = max(st['torn'], m['torn']); st['over_safe'] = max(st['over_safe'], m['over_safe'])
        st['ret'] += float(info['is_success']) - 1.
        st['max_exposure'] = max(st['max_exposure'], float(obs['observation'][EXPO_IDX]))
    st['succ'] = float(info['is_success']); st['exposure'] = float(obs['observation'][EXPO_IDX])
    st['grasped_at_end'] = float(env._contact_constraint is not None)
    st['outcome'] = ('success' if st['succ'] else 'never_grasped' if st['first_grasp'] < 0
                     else 'dropped' if not st['grasped_at_end'] else 'held_not_enough')
    if camera: st['camera_visibility'] = camera_visibility()
    st['margin'] = float(np.quantile(RES, 0.95))
    E = {k: np.array(v) for k, v in E.items()}
    if store and not NORM_FROZEN:
        onorm.update(E['o']); gnorm.update(E['g'])
    return E, st


# ---------------- demonstrations ----------------
t0 = time.time(); demo = Buf()
for f_ in FAILS:
  set_profile(f_); F = f'{CACHE}/demos/{A.env}_fail{f_:.2f}_{A.demos // len(FAILS)}.pkl'; part = Buf()
  if os.path.exists(F):
    part.eps = pickle.load(open(F, 'rb'))
  else:
    st0 = np.random.get_state(); np.random.seed(4321 + int(100 * f_))
    while len(part.eps) < A.demos // len(FAILS):
        part.add(run_episode(policy=lambda o: env.get_oracle_action(o), dart=0.2, store=False)[0])
    os.makedirs(os.path.dirname(F), exist_ok=True); pickle.dump(part.eps, open(F, 'wb')); np.random.set_state(st0)
  demo.eps += part.eps
for E in demo.eps:
    onorm.update(E['o']); gnorm.update(E['g'])
NORM_FROZEN = True
print(f'{name} demos {len(demo.eps)} in {time.time()-t0:.0f}s', flush=True)

if A.eval_only:   # re-score a saved policy (or the imitation-only policy) on a fixed common test set
    if A.eval_only == 'expert': name = 'expert'
    elif A.eval_only == 'final':
        actor.load_state_dict(torch.load(f'{A.out}/{name}_actor.pt'))
        z = np.load(f'{A.out}/{name}_norm.npz'); onorm.mean, onorm.std, gnorm.mean, gnorm.std = z['om'], z['os'], z['gm'], z['gs']
    else:
        for i in range(5000):
            do, dg, _, _, _, _, dae, _ = demo.sample(256, her=0.0, relabel=False)
            x = torch.as_tensor(inp(do, dg), dtype=torch.float32)
            l = ((det(actor, x) - torch.as_tensor(dae, dtype=torch.float32)) ** 2).mean()
            opt_a.zero_grad(); l.backward(); opt_a.step()
    np.random.seed(A.eval_seed)
    ef = A.filter if A.eval_filter < 0 else A.eval_filter
    os.makedirs(f'{A.out}/reeval', exist_ok=True)
    for tf in [float(x) for x in A.test_fail.split(',')]:
        set_profile(tf); np.random.seed(A.eval_seed)
        pol = (lambda o: env.get_oracle_action(o)) if A.eval_only == 'expert' else None
        S = [run_episode(policy=pol, explore=False, store=False, camera=True, filt=ef)[1] for _ in range(A.eval_n)]
        with open(f'{A.out}/reeval/{name}_{A.eval_only}_filt{ef}_f{tf:.2f}.json', 'w') as f:
            json.dump(S, f)
        print(name, A.eval_only, 'fail', tf, 'succ', np.mean([s['succ'] for s in S]), 'over', np.mean([s['over_safe'] for s in S]),
              'safe_succ', np.mean([s['succ'] * (1 - s['over_safe']) for s in S]), flush=True)
    sys.exit(0)

for i in range(5000):                                   # imitation pretraining (actor mean for SAC)
    do, dg, _, _, _, _, dae, _ = demo.sample(256, her=0.0, relabel=False)
    x = torch.as_tensor(inp(do, dg), dtype=torch.float32)
    l = ((det(actor, x) - torch.as_tensor(dae, dtype=torch.float32)) ** 2).mean()
    opt_a.zero_grad(); l.backward(); opt_a.step()
if A.algo == 'sac':                                     # start the policy spread small
    with torch.no_grad(): actor.body[-1].bias[AD:] = np.log(0.05); actor.body[-1].weight[AD:] *= 0.1
actor_t.load_state_dict(actor.state_dict())
buf = Buf(); buf.add(demo.eps[0])
STATS = {}


def bc_weight(ep): return max(A.bc_w1, A.bc_w0 - (A.bc_w0 - A.bc_w1) * ep / A.bc_decay)


def update(ep, actor_step=True):
    o, g, a, r, o2, c, _, m2 = buf.sample(BATCH)
    do, dg, da, dr, do2, dc, dae, dm2 = demo.sample(DEMO_BATCH)
    o, g, a, r, o2, c, m2 = [np.concatenate(x) for x in [(o, do), (g, dg), (a, da), (r, dr), (o2, do2), (c, dc), (m2, dm2)]]
    mt = torch.as_tensor(m2, dtype=torch.float32)[:, None]
    safe_t = torch.as_tensor(0.5 * FINV(g[:, GD0]), dtype=torch.float32)[:, None]
    x, x2 = [torch.as_tensor(inp(oo, g), dtype=torch.float32) for oo in (o, o2)]
    at, aet = torch.as_tensor(a, dtype=torch.float32), torch.as_tensor(dae, dtype=torch.float32)
    rt, ct = [torch.as_tensor(v, dtype=torch.float32)[:, None] for v in (r, c)]
    lam = torch.as_tensor(lam_of(FINV(g[:, GD0])), dtype=torch.float32)[:, None]
    with torch.no_grad():
        if A.algo == 'sac':
            a2, logp2 = actor.sample(x2); alpha = log_alpha.exp()
            q2 = torch.min(qr1_t(torch.cat([x2, a2], 1)), qr2_t(torch.cat([x2, a2], 1))) - alpha * logp2
        else:
            a2 = actor_t(x2); q2 = qr1_t(torch.cat([x2, a2], 1))
        yr = (rt + GAMMA * q2).clamp(R_LO, R_HI)
        if A.method == 'peak':   # max-Bellman backup of the raw strain signal (threshold-free target)
            yc = (1 - A.gs) * mt + A.gs * torch.max(mt, qc_t(torch.cat([x2, a2], 1)))
        else:
            yc = (ct + GAMMA * qc_t(torch.cat([x2, a2], 1))).clamp(0, 1 / (1 - GAMMA))
    q1 = qr1(torch.cat([x, at], 1)); lr_ = ((q1 - yr) ** 2).mean()
    if A.algo == 'sac': lr_ = lr_ + ((qr2(torch.cat([x, at], 1)) - yr) ** 2).mean()
    opt_r.zero_grad(); lr_.backward(); opt_r.step()
    dq = yc - qc(torch.cat([x, at], 1))
    if A.method == 'peak':   # upper expectile: errs on the side of a higher predicted peak
        lc = (torch.abs(A.expectile - (dq < 0).float()) * dq ** 2).mean() * 100.
    else:
        lc = (dq ** 2).mean()
    opt_c.zero_grad(); lc.backward(); opt_c.step()
    if not actor_step: return
    if A.algo == 'sac':
        pi, logp = actor.sample(x)
        qpi = torch.min(qr1(torch.cat([x, pi], 1)), qr2(torch.cat([x, pi], 1)))
    else:
        pi = actor(x); logp = torch.zeros(len(x), 1); qpi = qr1(torch.cat([x, pi], 1))
    if A.method == 'peak':   # multiplier-free: improve the task where feasible, repair the predicted peak elsewhere
        peak = qc(torch.cat([x, pi], 1)); lim = safe_t - A.margin
        if A.v2:   # soft gate, warm-up, repair bounded to the same scale as the task term
            feas = torch.sigmoid((lim - peak) / A.temp).detach() if ep >= A.warm else torch.ones_like(peak)
            rep = ((1 - feas) * torch.relu(peak - lim + 0.5 * A.margin) / safe_t)
            lq = -2.5 * (feas * qpi).mean() / ((feas * qpi).abs().mean().detach() + 1e-3) \
                + 2.5 * A.pen * rep.mean() / (rep.abs().mean().detach() + 1e-3) * (1 - feas).mean().detach()
        else:
            feas = (peak <= lim).float().detach()
            lq = -2.5 * (feas * qpi).mean() / ((feas * qpi).abs().mean().detach() + 1e-3) \
                + A.pen * ((1 - feas) * torch.relu(peak - lim + 0.5 * A.margin) / safe_t).mean() * 10.
        obj = qpi
        STATS.setdefault('feasible_frac', []).append(float(feas.mean())); STATS.setdefault('pred_peak', []).append(float(peak.mean()))
    else:
        obj = (qpi - lam * qc(torch.cat([x, pi], 1))) / (1 + lam)
        lq = -2.5 * obj.mean() / (obj.abs().mean().detach() + 1e-3)
    ent = torch.zeros(())
    if A.algo == 'sac':
        ent = (log_alpha.exp().detach() * logp).mean() / (obj.abs().mean().detach() + 1e-3)
    lbc = ((det(actor, x[-DEMO_BATCH:]) - aet) ** 2).sum() / (DEMO_BATCH + 1)
    la = lq + ent + bc_weight(ep) * lbc
    opt_a.zero_grad(); la.backward(); opt_a.step()
    if A.algo == 'sac':
        l_al = -(log_alpha * (logp.detach() + A.target_ent)).mean()
        opt_al.zero_grad(); l_al.backward(); opt_al.step()
        STATS.setdefault('alpha', []).append(float(log_alpha.exp())); STATS.setdefault('logp', []).append(float(logp.mean()))
    for k, v in dict(critic_loss=lr_.item(), cost_critic_loss=lc.item(), actor_q_term=lq.item(), bc_loss=lbc.item(),
                     q_mean=q1.mean().item(), qc_mean=float(qc(torch.cat([x, at], 1)).mean())).items():
        STATS.setdefault(k, []).append(v)


def soft():
    with torch.no_grad():
        for n, t in NETS:
            for p_, pt in zip(n.parameters(), t.parameters()): pt.mul_(POLYAK).add_((1 - POLYAK) * p_)


for i in range(3000):
    update(0, actor_step=False)
    if i % 10 == 0: soft()


def evaluate(n, ep):
    for tf in [float(x) for x in A.test_fail.split(',')]:
        set_profile(tf); evaluate1(n, ep, tf)


def evaluate1(n, ep, tf):
    S = [run_episode(explore=False, store=False, camera=True)[1] for _ in range(n)]
    rec = {k: float(np.mean([s[k] for s in S])) for k in S[0] if not isinstance(S[0][k], str)}
    rec.update({f'outcome_{o}': float(np.mean([s['outcome'] == o for s in S]))
                for o in ('success', 'never_grasped', 'dropped', 'held_not_enough')})
    rec.update(episode=ep, n=n, fail=tf, lam={f'{k:.2f}': v for k, v in LAM.items()}, minutes=(time.time() - t0) / 60)
    EVAL_LOG.write(json.dumps(rec) + '\n'); EVAL_LOG.flush()
    print(name, 'eval', tf, json.dumps({k: round(v, 3) for k, v in rec.items() if not isinstance(v, dict)}), flush=True)


t0 = time.time()
evaluate(A.ckpt_eps, 0)
recent = {f: [] for f in FAILS}
for ep in range(1, A.episodes + 1):
    for g_ in opt_a.param_groups: g_['lr'] = A.lr_early if ep <= A.early else 1e-4
    STATS.clear()
    fcur = FAILS[ep % len(FAILS)]; set_profile(fcur)
    E, st = run_episode(); buf.add(E); recent[fcur].append(st['strain_cost'])
    for _ in range(A.updates): update(ep)
    soft()
    if A.method == 'lag':
        LAM[fcur] = float(np.clip(LAM[fcur] + A.lam_lr * (np.mean(recent[fcur][-20:]) - A.budget), 0, 10))
    rec = {k: v for k, v in st.items()}
    rec.update({k: float(np.mean(v)) for k, v in STATS.items()}); rec.update(episode=ep, fail=fcur, lam={f'{k:.2f}': v for k, v in LAM.items()}, bc_w=bc_weight(ep))
    TRAIN_LOG.write(json.dumps(rec) + '\n'); TRAIN_LOG.flush()
    if ep % A.eval_every == 0 and ep != A.episodes:
        evaluate(A.ckpt_eps, ep)
evaluate(A.ckpt_eps, A.episodes)
torch.save(actor.state_dict(), f'{A.out}/{name}_actor.pt')
np.savez(f'{A.out}/{name}_norm.npz', om=onorm.mean, os=onorm.std, gm=gnorm.mean, gs=gnorm.std)
print('DONE', name, flush=True)
