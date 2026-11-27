"""Range features shared by fit_model.py and predict.py (standard library only).

For each stock, the info file dated t gives the previous session's high and low, so
  lr_t = log(100 * log(phi / plo))      (log of the previous session's high-low range, in %)
is public before 09:15 on t. For day D, using only info files dated <= D:
  lr_last = the most recent available lr
  lr_ewma = exponentially weighted average of lr with decay ALPHA per TRADING DAY: an observation
            g trading days after the previous one updates m <- ALPHA**g * m + (1 - ALPHA**g) * lr.
Missing or blanked high/low values are skipped. Trading days come from the calendar (all_dates.txt),
so a day with no info file still counts as elapsed time.
"""
import csv, math, os

ALPHA = 0.7


def _num(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def lr_of(row):
    hi, lo = _num(row.get('phi')), _num(row.get('plo'))
    if hi is None or lo is None or hi <= 0 or lo <= 0:
        return None
    return math.log(100 * max(math.log(hi / lo), 1e-4))


def range_features_all(info_dir, calendar, upto=None):
    """Return {date: {name: (lr_last, lr_ewma)}} for every info file dated <= upto."""
    files = sorted(f for f in os.listdir(info_dir) if f.endswith('_n50.info.csv'))
    dates = [f[:8] for f in files if upto is None or f[:8] <= upto]
    idx = {d: i for i, d in enumerate(sorted(set(calendar) | set(dates)))}
    state, out = {}, {}               # name -> (last_idx, lr_last, lr_ewma)
    for d in dates:
        with open(os.path.join(info_dir, d + '_n50.info.csv'), newline='') as f:
            for r in csv.DictReader(f):
                v, name = lr_of(r), r['name']
                if v is not None:
                    if name in state:
                        li, _, m = state[name]
                        w = ALPHA ** (idx[d] - li)
                        m = w * m + (1 - w) * v
                    else:
                        m = v
                    state[name] = (idx[d], v, m)
                if name in state:
                    out.setdefault(d, {})[name] = state[name][1:]
    return out
