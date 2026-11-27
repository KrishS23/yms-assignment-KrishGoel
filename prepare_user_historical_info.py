#!/usr/bin/env python3
"""Build user_historical_info.csv: company results-calendar flags for every (date, name).

  python prepare_user_historical_info.py --dates data/all_dates.txt --names data/n50_names.txt \
                                         --results results_dates.txt --out user_historical_info.csv

Source: results_dates.txt lists, for each Nifty-50 company, the date its board approved and filed its
quarterly results on NSE (collected from public results calendars; see NOTES.md).

Columns written for day D (all public before 09:15 on D, so no look-ahead):
  res_today  1 if the company's results board meeting is scheduled ON day D. Listed companies must
             announce these meetings in advance, so the date is known before D's open.
  res_after  1 if results were released after the previous weekday's open and before D, i.e. on the
             previous weekday or over the weekend/holiday. D is then the first session to react.
  usvix      log of the US VIX (CBOE) close on the last US trading day strictly before D (us_vix.txt,
             from FRED VIXCLS). The US close is at about 01:30-02:30 IST, before India's 09:15 open.
"""
import argparse
import csv
import datetime as dt
import math


def prev_weekday(d):
    d -= dt.timedelta(days=1)
    while d.weekday() >= 5:
        d -= dt.timedelta(days=1)
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dates', default='data/all_dates.txt')
    ap.add_argument('--names', default='data/n50_names.txt')
    ap.add_argument('--results', default='results_dates.txt')
    ap.add_argument('--us-vix', default='us_vix.txt')
    ap.add_argument('--out', default='user_historical_info.csv')
    a = ap.parse_args()
    dates = open(a.dates).read().split()
    names = open(a.names).read().split()

    events = {}
    with open(a.results) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            name, date = line.split(',')[:2]
            events.setdefault(name, set()).add(dt.date.fromisoformat(date))

    usv = {}
    with open(a.us_vix) as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith('#'):
                d0, v = line.split(',')[:2]
                usv[dt.date.fromisoformat(d0)] = float(v)

    def usvix_before(D):
        ks = [k for k in usv if k < D]
        return math.log(usv[max(ks)]) if ks else ''

    n_today = n_after = 0
    with open(a.out, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['date', 'name', 'res_today', 'res_after', 'usvix'])
        for ds in dates:
            D = dt.datetime.strptime(ds, '%Y%m%d').date()
            p = prev_weekday(D)
            uv = usvix_before(D)
            for n in names:
                ev = events.get(n, set())
                today = int(D in ev)
                after = int(any(p <= x < D for x in ev))
                n_today += today
                n_after += after
                w.writerow([ds, n, today, after, uv])
    print('wrote %s: %d dates x %d names; res_today=%d res_after=%d' % (a.out, len(dates), len(names), n_today, n_after))


if __name__ == '__main__':
    main()