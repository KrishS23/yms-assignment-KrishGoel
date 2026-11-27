#!/usr/bin/env python3
"""Predict which Nifty-50 stocks will trade more than 2% away from the previous close today.

  python predict.py --date YYYYMMDD --historical-info DIR --user-historical-info FILE --out-dir DIR

Model (fitted on training dates only by fit_model.py; parameters in model.json):
  log_ivd   = log(vix / sqrt(252))   option-implied daily sd, %          (info file for D)
  res_today = results board meeting today                                (user_historical_info.csv)
  res_after = results released since the previous session                (user_historical_info.csv)
  lr_last, lr_ewma = previous session's high-low range and its average   (info files dated <= D; features.py)
  usvix     = log US VIX close on the last US session before D            (user_historical_info.csv)
  P(moved)  = sigmoid(intercept + sum(coef * feature));  prediction = P(moved) >= threshold
A stock with no vix, no range history or no usvix is not flagged. Standard library only.
"""
import argparse, csv, json, math, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from features import range_features_all, _num  # noqa: E402

FEATS = ['log_ivd', 'res_today', 'res_after', 'lr_last', 'lr_ewma', 'usvix']


def load_user(path, date):
    out = {}
    if not path or not os.path.exists(path):
        return out
    with open(path, newline='') as f:
        for r in csv.DictReader(f):
            if r.get('date') == date:
                out[r['name']] = (_num(r.get('res_today')) or 0.0, _num(r.get('res_after')) or 0.0, _num(r.get('usvix')))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--date', required=True)
    ap.add_argument('--historical-info', required=True)
    ap.add_argument('--user-historical-info', default=None)
    ap.add_argument('--out-dir', required=True)
    a = ap.parse_args()
    m = json.load(open(os.path.join(HERE, 'model.json')))
    user = load_user(a.user_historical_info, a.date)
    rng = range_features_all(a.historical_info, m['calendar'], upto=a.date).get(a.date, {})

    with open(os.path.join(a.historical_info, a.date + '_n50.info.csv'), newline='') as f:
        today = list(csv.DictReader(f))

    rows = []
    for r in today:
        vix, name = _num(r.get('vix')), r['name']
        move = False
        res_today, res_after, usvix = user.get(name, (0.0, 0.0, None))
        if vix is not None and vix > 0 and name in rng and usvix is not None:
            x = dict(log_ivd=math.log(vix / math.sqrt(252)), res_today=res_today, res_after=res_after,
                     lr_last=rng[name][0], lr_ewma=rng[name][1], usvix=usvix)
            z = m['intercept'] + sum(m['coef'][k] * x[k] for k in FEATS)
            move = 1.0 / (1.0 + math.exp(-z)) >= m['threshold']
        rows.append(dict(name=name, prediction=move))

    os.makedirs(a.out_dir, exist_ok=True)
    with open(os.path.join(a.out_dir, a.date + '.predictions.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['name', 'prediction'])
        w.writeheader()
        w.writerows(rows)


if __name__ == '__main__':
    main()
