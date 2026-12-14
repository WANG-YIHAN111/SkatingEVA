#!/usr/bin/env python3
"""Judge-referenced evaluation of element-level GOE predictions (SkatingEVA).

Usage:
    python evaluate.py                                  # skater-disjoint splits, all released models
    python evaluate.py --splits program                 # program-disjoint splits
    python evaluate.py --pred my_predictions.csv        # your own predictions (same CSV format)

Prediction CSV columns: model, seed, clip_name, element_key, goe_pred
  goe_pred is on the normalized scale of `target` in data/elements.csv (trimmed mean of the
  nine judges' grades divided by the maximum grade, 3 or 5). Clip predictions of one element
  are averaged (post-hoc averaging). Each validation element of each seed must be predicted.

Reported per model, as mean +- SD over the seeds:
  Against the nine-judge target y_e (Tables 2 and 4 of the paper):
    MSE9, Pearson r9, Spearman rho9
  Judge-referenced (Tables 3 and 4): for each judge j, the reference r_ej is the trimmed mean of the
  other eight judges' integer grades divided by the maximum grade; every metric is computed
  against r_ej and averaged over the nine judges:
    MSE_j       mean squared error against r_ej
    rho_all_j   Spearman correlation over all elements
    AUC-neg     ROC AUC for separating r_ej < 0 from r_ej >= 0 (score: -prediction)
    rho_neg     Spearman correlation among elements with r_ej < 0
    rho_nonneg  Spearman correlation among elements with r_ej >= 0
  Two references are evaluated in the same way:
    single judge     judge j's own grade (divided by the maximum grade) as the prediction
    starting order   least-squares line y = a + b * position fitted on the training elements of
                     the split, position = (starting number - 1) / (max starting number - 1)
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
ORDER = ['full', 'cls_goe', 'motion_goe', 'motion_goe_scratch', 'musdl', 'core', 'dancemvp', 'dmvp_mt']


def load_elements():
    E = {}
    for r in csv.DictReader(open(HERE / 'data/elements.csv')):
        mx = int(r['goe_scale'])
        E[r['element_key']] = dict(
            y=float(r['target']), mx=mx, g=np.array([int(r['judge%d' % j]) for j in range(1, 10)], float),
            pos=(int(r['start_no']) - 1) / (int(r['max_start_no']) - 1))
    return E


def ref(e, j):
    o = np.sort(np.delete(e['g'], j))
    return o[1:-1].mean() / e['mx']


def sp(a, b):
    return spearmanr(a, b)[0]


def judge_referenced(E, keys, predfn):
    o = defaultdict(list)
    for j in range(9):
        r = np.array([ref(E[k], j) for k in keys])
        p = predfn(j)
        m = r >= 0
        o['MSE_j'].append(((p - r) ** 2).mean())
        o['rho_all_j'].append(sp(p, r))
        o['AUC-neg'].append(roc_auc_score(r < 0, -p))
        o['rho_neg'].append(sp(p[~m], r[~m]))
        o['rho_nonneg'].append(sp(p[m], r[m]))
    return {a: float(np.nanmean(b)) for a, b in o.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--splits', choices=['skater', 'program'], default='skater')
    ap.add_argument('--pred', default=None, help='prediction CSV (default: released predictions)')
    a = ap.parse_args()
    name = {'skater': 'skater_disjoint', 'program': 'program_disjoint'}[a.splits]
    E = load_elements()
    S = json.load(open(HERE / 'splits' / f'{name}.json'))['splits']
    pred_file = Path(a.pred) if a.pred else HERE / 'predictions' / f'{name}.csv'

    clip = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for r in csv.DictReader(open(pred_file)):
        clip[r['model']][r['seed']][r['element_key']].append(float(r['goe_pred']))
    models = [m for m in ORDER if m in clip] + sorted(m for m in clip if m not in ORDER)

    R = defaultdict(lambda: defaultdict(list))
    for s in sorted(S):
        va, tr = S[s]['val'], S[s]['train']
        y = np.array([E[k]['y'] for k in va])
        ytr = np.array([E[k]['y'] for k in tr])
        R['mean predictor']['MSE9'].append(float(((y - ytr.mean()) ** 2).mean()))
        w = np.linalg.lstsq(np.array([[1, E[k]['pos']] for k in tr]), ytr, rcond=None)[0]
        preds = {'starting order': np.array([w[0] + w[1] * E[k]['pos'] for k in va])}
        for m in models:
            el = clip[m].get(s, {})
            missing = set(va) - set(el)
            assert not missing, f'{m} seed {s}: {len(missing)} validation elements without prediction'
            preds[m] = np.array([np.mean(el[k]) for k in va])
        for m, p in preds.items():
            R[m]['MSE9'].append(float(((p - y) ** 2).mean()))
            R[m]['r9'].append(pearsonr(p, y)[0])
            R[m]['rho9'].append(sp(p, y))
            for k2, v in judge_referenced(E, va, lambda j: p).items():
                R[m][k2].append(v)
        G = np.array([E[k]['g'] / E[k]['mx'] for k in va])
        for k2, v in judge_referenced(E, va, lambda j: G[:, j]).items():
            R['single judge'][k2].append(v)

    cols = ['MSE9', 'r9', 'rho9', 'MSE_j', 'rho_all_j', 'AUC-neg', 'rho_neg', 'rho_nonneg']
    fmt = lambda v: '%.3f+-%.3f' % (np.mean(v), np.std(v, ddof=1)) if v else '--'
    print(f'{name} splits, seeds {", ".join(sorted(S))}; mean +- SD over seeds')
    print('model'.ljust(24) + ''.join(c.rjust(15) for c in cols))
    for m in ['single judge', 'starting order', 'mean predictor'] + models:
        print(m.ljust(24) + ''.join(fmt(R[m].get(c, [])).rjust(15) for c in cols))


if __name__ == '__main__':
    main()
