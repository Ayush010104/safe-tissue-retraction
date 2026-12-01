"""Rewrite the charts, tables and numbers in docs/index.html from the result files.
  python results/make_tables.py && python docs/build_data.py
Everything between <!--b:name--> and <!--/b--> in the page is generated.
"""
import json, os, re

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
PAGE = os.path.join(ROOT, 'docs', 'index.html')


def load(*path):
    return json.load(open(os.path.join(ROOT, *path)))


S, T = load('results', 'summary.json'), load('results', 'training_summary.json')
SCRIPTED, TOY = load('theory', 'check_clearance.json'), load('theory', 'toy_results.json')['B']
SWEEP = load('theory', 'sweep_exposure_strain.json')
TISSUES = ['0.30', '0.47', '0.63']
LABELS = ['Fragile', 'Liver (unseen)', 'Tough']
NAMES = {'peak': 'PEAK v2', 'blend_soft': 'Blended, soft gate', 'blend': 'Blended, sharp gate (ours)',
         'sac_lag': 'SAC-Lagrangian', 'leash_plus': 'LEASH+ (switching)'}
COLORS = {'peak': 'var(--power)', 'blend_soft': 'var(--ok)', 'blend': 'var(--accent)'}
EXPERT = [80, 80, 85]   # scripted expert on the clearance task, entered by hand
ORDER = ['peak', 'blend_soft', 'blend']


def per_seed(task, method, mode='on', key='safe_success'):
    d = S[task][method][mode]
    return [[d[f][s][key] for s in sorted(d[f], key=int)] for f in TISSUES]


def train(task, method, key):
    return [r[key] for r in T[task][method].values()]


def mean(v):
    return sum(v) / len(v)


def pct(x):
    return f'{int(x + 0.5)}%'


def text(x, y, s, extra=''):
    return f'<text x="{x:.1f}" y="{y:.1f}"{extra}>{s}</text>'


def line(x1, y1, x2, y2, extra):
    return f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" {extra}/>'


def sweep_chart(width=0.02, top=0.42):
    bins = []
    for i in range(int(round(top / width))):
        k = [r for r in SWEEP if i * width <= r['strain'] < (i + 1) * width]
        if len(k) >= 3:
            bins.append(((i + 0.5) * width, mean([r['exposure'] for r in k]), mean([r['geo'] for r in k])))
    L, Tp, W, H = 44, 12, 700, 270
    x = lambda v: L + v / top * W
    y = lambda v: Tp + H - v * H
    out = []
    for v in (0, .25, .5, .75, 1):
        out += [line(L, y(v), L + W, y(v), 'class="grid"'), text(L - 8, y(v) + 4, v, ' text-anchor="end"')]
    out += [text(x(v), Tp + H + 18, v, ' text-anchor="middle"') for v in (0, .1, .2, .3, .4)]
    out.append(text(L + W / 2, Tp + H + 36, 'tissue strain', ' text-anchor="middle"'))
    for v, name in ((.15, 'fragile'), (.235, 'liver'), (.315, 'tough')):
        out += [line(x(v), Tp, x(v), Tp + H, 'stroke="var(--muted)" stroke-dasharray="4 4"'), text(x(v) + 5, Tp + H - 8, name)]
    for col, color in ((1, 'var(--power)'), (2, 'var(--accent)')):
        pts = ' '.join(f'{x(b[0]):.1f},{y(b[col]):.1f}' for b in bins)
        out.append(f'<polyline fill="none" stroke="{color}" stroke-width="2.5" points="{pts}"/>')
    return ''.join(out)


def bar_chart(series, height, ref=None):
    L, Tp, W, bw = 44, 20, 700, 50
    H, gw = height - Tp - 30, W / 3
    y = lambda v: Tp + H - v / 100 * H
    out = []
    for v in (0, 25, 50, 75, 100):
        out += [line(L, y(v), L + W, y(v), 'class="grid"'), text(L - 8, y(v) + 4, f'{v}%', ' text-anchor="end"')]
    for i, tissue in enumerate(LABELS):
        gx = L + gw * i + (gw - len(series) * (bw + 4)) / 2
        out.append(text(L + gw * i + gw / 2, height - 8, tissue, ' text-anchor="middle" class="lbl"'))
        for j, (label, color, data) in enumerate(series):
            vals, bx = data[i], gx + j * (bw + 4)
            m = mean(vals)
            out.append(f'<g><title>{label}, {tissue}: {", ".join(map(pct, vals))}</title>'
                       f'<rect x="{bx:.1f}" y="{y(m):.1f}" width="{bw}" height="{y(0) - y(m):.1f}" rx="3" fill="{color}"/>')
            for k, v in enumerate(vals):
                cx = bx + bw / 2 + (k - (len(vals) - 1) / 2) * 9
                out.append(f'<circle cx="{cx:.1f}" cy="{y(v):.1f}" r="3" fill="var(--surface)" stroke="var(--ink-2)" stroke-width="1.3"/>')
            out.append(text(bx + bw / 2, y(max(vals + [m])) - 7, pct(m), ' text-anchor="middle" class="val"') + '</g>')
        if ref:
            out.append(line(gx - 8, y(ref[i]), gx + len(series) * (bw + 4) + 4, y(ref[i]),
                            'stroke="var(--ink)" stroke-width="1.6" stroke-dasharray="5 4"'))
    return ''.join(out)


def table(head, rows, ours):
    row = lambda r, tag: ''.join(f'<{tag}>{c}</{tag}>' for c in r)
    body = ''.join(('<tr class="ours">' if i == ours else '<tr>') + row(r, 'td') + '</tr>' for i, r in enumerate(rows))
    return f'<thead><tr>{row(head, "th")}</tr></thead><tbody>{body}</tbody>'


def cell(v):
    return f'{pct(mean(v))} <span>({", ".join(str(int(x + 0.5)) for x in v)})</span>'


def scripted_rows():
    rows = []
    for key, name in (('gentle-blind', 'Gentle, ignores tissue'), ('target-blind', 'Chases target, ignores limit'),
                      ('limit-aware', 'Limit-aware')):
        cells = [SCRIPTED[f'{f}/{key}'] for f in ('0.3', '0.47', '0.63')]
        rows.append([name] + [f'{pct(c["safe_success"])} <span>/ {pct(c["over"])}</span>' for c in cells])
    return rows


def commas(v):
    return ', '.join(map(str, v))


blocks = {
    'sweep': sweep_chart(),
    'scripted': table(['Scripted policy', 'Fragile', 'Liver', 'Tough'], scripted_rows(), 2),
    'chart1': bar_chart([(NAMES[m], COLORS[m], per_seed('clearance_task', m)) for m in ORDER], 320, EXPERT),
    'chart2': bar_chart([('Referee on', 'var(--accent)', per_seed('clearance_task', 'blend', 'on', 'over_limit')),
                         ('Referee removed', 'var(--bad)', per_seed('clearance_task', 'blend', 'off', 'over_limit'))], 260),
    'training': table(['Method', 'Tears per run', 'Over safe limit after warm-up, per run'],
                      [[NAMES[m], commas(train('clearance_task', m, 'tears')), commas(train('clearance_task', m, 'over_limit_after_ep100'))] for m in ORDER], 2),
    'original': table(['Method', 'Runs'] + LABELS + ['Training tears per run'],
                [['Blended, soft gate (ours)' if m == 'blend' else NAMES[m], len(per_seed('exposure_task', m)[0])]
                 + [cell(v) for v in per_seed('exposure_task', m)] + [commas(train('exposure_task', m, 'tears'))]
                 for m in ['sac_lag', 'peak', 'leash_plus', 'blend']], 3),
    'toy': f'{TOY["blend (ours)"]["violation_pct"]:.0f}% violations, against '
           f'{TOY["switch to own safety"]["violation_pct"]:.0f}% when switching to one safety policy at a time.',
}
for m in ('peak', 'blend'):
    for i, vals in enumerate(per_seed('clearance_task', m)):
        blocks[f'val:{m}:{i}'] = pct(mean(vals))
    blocks[f'tears:{m}'] = str(sum(train('clearance_task', m, 'tears')))
    blocks[f'over:{m}'] = str(sum(train('clearance_task', m, 'over_limit_after_ep100')))

html, count = re.subn(r'<!--b:([\w:]+)-->.*?<!--/b-->',
                      lambda g: f'<!--b:{g[1]}-->{blocks[g[1]]}<!--/b-->', open(PAGE).read(), flags=re.S)
open(PAGE, 'w').write(html)
print(f'wrote {count} blocks into docs/index.html')
