#!/usr/bin/env python3
"""Independent check (pandas/numpy, no course code) of latest_buy and lb+item_knn on one window.
  python independent_check_hybrid.py DATA_DIR out/dev_0601/summary.json 2021-06-01 2021-07-01
"""
import hashlib, json, math, sys
import numpy as np, pandas as pd

data, summ, CUT, END = sys.argv[1:5]
ai = pd.read_csv(f'{data}/asset_information.csv', dtype=str, keep_default_na=False)
ai = ai[ai.timestamp.str[:10] < CUT]
cp = pd.read_csv(f'{data}/close_prices.csv', dtype={'ISIN': str, 'timestamp': str})
priced = set(cp[(cp.timestamp.str[:10] < CUT) & (cp.closePrice > 0)].ISIN)
isins = sorted(set(ai.ISIN) & priced)
idx = {i: k for k, i in enumerate(isins)}
tx = pd.read_csv(f'{data}/transactions.csv', dtype=str, keep_default_na=False).drop_duplicates()
tx = tx[tx.transactionID.astype(int) >= 0]
tx = tx[tx.ISIN.isin(idx)]
buys = tx[tx.transactionType == 'Buy']
past = buys[buys.timestamp.str[:10] < CUT]
fut = buys[(buys.timestamp.str[:10] >= CUT) & (buys.timestamp.str[:10] < END)]
truth = fut.groupby('customerID').ISIN.agg(set).to_dict()
ci = pd.read_csv(f'{data}/customer_information.csv', dtype=str, keep_default_na=False)
known = set(ci[ci.timestamp.str[:10] < CUT].customerID)
pairs = past[['customerID', 'ISIN']].drop_duplicates()
users = sorted((u for u in pairs.customerID.unique() if u in known),
               key=lambda u: (hashlib.sha256(('42:' + u).encode()).hexdigest(), u))
pop = past.groupby('ISIN').customerID.nunique().reindex(isins).fillna(0).values
pop_order = sorted(isins, key=lambda i: (-pop[idx[i]], i))
last = past.assign(d=past.timestamp.str[:10]).groupby(['customerID', 'ISIN']).d.max()
cust = sorted(pairs.customerID.unique()); cu = {u: k for k, u in enumerate(cust)}
B = np.zeros((len(cust), len(isins)))
for u, i in pairs.itertuples(index=False):
    B[cu[u], idx[i]] = 1
norm = np.sqrt(B.sum(0)); norm[norm == 0] = 1
S = (B.T @ B) / np.outer(norm, norm); np.fill_diagonal(S, 0)
def ndcg(r, t):
    if not t: return 0.0
    return sum(1/math.log2(k+2) for k, i in enumerate(r[:10]) if i in t) / sum(1/math.log2(k+2) for k in range(min(10, len(t))))
lb_s, hy_s = [], []
for u in users:
    t = truth.get(u, set()); lb = last.loc[u]
    own = sorted(lb.index, key=lambda i: (-pd.Timestamp(lb[i]).toordinal(), i))[:10]
    lb_list = (own + [i for i in pop_order if i not in own])[:10]
    cnt = past[past.customerID == u].groupby('ISIN').size()
    w = np.zeros(len(isins))
    for i, c in cnt.items(): w[idx[i]] = c
    s = np.round(S @ w, 12)  # buy-count-weighted, as in compare_dev.py
    order = [isins[j] for j in np.lexsort((np.array(isins), -s))]
    hy = (own + [i for i in order if i not in own])[:10]
    lb_s.append(ndcg(lb_list, t)); hy_s.append(ndcg(hy, t))
ref = json.load(open(summ))['summary']
print('users', len(users))
print('latest_buy  indep %.6f  run %.6f' % (np.mean(lb_s), ref['latest_buy']['ndcg_all']))
print('lb+item_knn indep %.6f  run %.6f' % (np.mean(hy_s), ref['lb+item_knn']['ndcg_all']))
