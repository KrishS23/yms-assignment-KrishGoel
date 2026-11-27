#!/usr/bin/env python3
"""Fit the model on TRAINING dates only and write model.json.

  python fit_model.py --kit . --user user_historical_info.csv --target-precision 0.76

Logistic regression on log_ivd, res_today, res_after, lr_last, lr_ewma, usvix (see predict.py, features.py).
Threshold: smallest probability cut-off whose in-sample training precision >= target.
"""
import argparse, json, os, sys
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features import range_features_all  # noqa: E402

FEATS = ['log_ivd', 'res_today', 'res_after', 'lr_last', 'lr_ewma', 'usvix']
ap = argparse.ArgumentParser()
ap.add_argument('--kit', default='.')
ap.add_argument('--user', default='user_historical_info.csv')
ap.add_argument('--target-precision', type=float, default=0.76)
ap.add_argument('--out', default='model.json')
a = ap.parse_args()

hist = os.path.join(a.kit, 'data', 'historical_info')
calendar = open(os.path.join(a.kit, 'data', 'all_dates.txt')).read().split()
info = pd.concat([pd.read_csv(os.path.join(hist, f)) for f in sorted(os.listdir(hist)) if f.endswith('_n50.info.csv')])
info['date'] = info.date.astype(str)
rf = range_features_all(hist, calendar)
rf = pd.DataFrame([(d, n, v[0], v[1]) for d, x in rf.items() for n, v in x.items()],
                  columns=['date', 'name', 'lr_last', 'lr_ewma'])
lab = pd.read_csv(os.path.join(a.kit, 'data', 'train_labels.csv'), dtype={'date': str})
usr = pd.read_csv(a.user, dtype={'date': str})
df = info.merge(lab, on=['date', 'name']).merge(usr, on=['date', 'name'], how='left').merge(rf, on=['date', 'name'])
df = df[(df.vix > 0) & df.usvix.notna()].copy()
df['log_ivd'] = np.log(df.vix / np.sqrt(252))
df[['res_today', 'res_after']] = df[['res_today', 'res_after']].fillna(0)
X, y = df[FEATS].values, df.moved.astype(int).values
m = LogisticRegression(C=1e6, max_iter=3000).fit(X, y)
p = m.predict_proba(X)[:, 1]
thr = next(t for t in np.round(np.arange(0.30, 0.95, 0.0025), 4)
           if (p >= t).sum() >= 30 and y[p >= t].mean() >= a.target_precision)
f = p >= thr
model = dict(intercept=float(m.intercept_[0]), coef={k: float(c) for k, c in zip(FEATS, m.coef_[0])},
             threshold=float(thr), target_train_precision=a.target_precision, train_rows=int(len(y)),
             train_precision=round(float(y[f].mean()), 4), train_recall=round(float(y[f].sum() / y.sum()), 4),
             train_flagged=int(f.sum()), calendar=calendar)
json.dump(model, open(a.out, 'w'), indent=1)
print(json.dumps({k: v for k, v in model.items() if k != 'calendar'}, indent=1))
