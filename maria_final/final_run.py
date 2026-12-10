#!/usr/bin/env python3
"""Group 7 final method: Latest buy + item-kNN fill (frozen on development data).

The configuration is the one compared on development data in compare_dev.py (commit de34465)
and reproduced by Anastasia and Dilara: the user's previously bought assets in Latest-buy
order, then the remaining Top-10 slots filled by item-based kNN (cosine similarity on the
binary customer x asset Buy matrix before the cutoff; candidate score = similarity-weighted
sum over the user's assets, weighted by buy count). Ties: score rounded to 1e-12, then ISIN.
The matched control is Latest buy itself (same prefix, popularity fill).

Writes predictions.csv (team method only, header method,user_id,rank,ISIN),
control_predictions.csv (latest_buy) and run_meta.json (timing, hashes, settings).

  python final_run.py --course-dir RecSys-LLMs/project --data-dir FAR-Trans \
      --users-file users.txt --cutoff 2021-09-01 --horizon-days 60 --output-dir out/avito_official
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import platform
import time
from pathlib import Path

import numpy as np
from scipy import sparse

METHOD = 'latest_buy_item_knn'
CONTROL = 'latest_buy'
DATA_FILES = ('transactions.csv', 'asset_information.csv', 'customer_information.csv', 'close_prices.csv')


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def ndcg(rank, truth):
    if not truth:
        return 0.0
    dcg = sum(1 / math.log2(k + 2) for k, i in enumerate(rank[:10]) if i in truth)
    return dcg / sum(1 / math.log2(k + 2) for k in range(min(10, len(truth))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--course-dir', type=Path, required=True)
    ap.add_argument('--data-dir', type=Path, required=True)
    ap.add_argument('--users-file', type=Path, default=None, help='omit = all warm users (development)')
    ap.add_argument('--cutoff', required=True)
    ap.add_argument('--horizon-days', type=int, required=True)
    ap.add_argument('--output-dir', type=Path, required=True)
    args = ap.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    spec = importlib.util.spec_from_file_location('st', args.course_dir / 'far-trans' / 'starter.py')
    st = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(st)

    t_start = time.perf_counter()
    assets, profiles, history, truth, end, excluded = st.load_data(args.data_dir, args.cutoff, args.horizon_days)
    if args.users_file:
        users = args.users_file.read_text().split()
    else:
        users = st.select_users(profiles, history, 'warm', 0, None)
    features = {i: st.tokens(a) for i, a in assets.items()}
    pop = st.popularity_scores(history, assets)
    contexts, baseline = st.contexts_for(users, assets, profiles, history, features, pop,
                                         args.cutoff, 50, False)
    events = st.scan_recent_events(args.data_dir, args.cutoff, assets)
    recent = st.recency_rankings(contexts, pop, events, k=10)
    t_prep = time.perf_counter()

    eligible = sorted(assets)
    idx = {i: k for k, i in enumerate(eligible)}
    isin_arr = np.array(eligible)
    train_users = sorted(history)
    uidx = {u: k for k, u in enumerate(train_users)}
    rows, cols = [], []
    for u, items in history.items():
        for i in items:
            if i in idx:
                rows.append(uidx[u]); cols.append(idx[i])
    R = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(train_users), len(eligible)))
    R.data[:] = 1.0
    It = R.T.tocsr()
    norms = np.sqrt(np.asarray(It.multiply(It).sum(1)).ravel()); norms[norms == 0] = 1
    In = sparse.diags(1.0 / norms) @ It
    sim = (In @ In.T).toarray()
    np.fill_diagonal(sim, 0.0)
    t_train = time.perf_counter()

    team, control = {}, {}
    for u in users:
        if set(contexts[u]['eligible_asset_ids']) != set(eligible):
            raise ValueError('eligible set differs by user; unexpected for this protocol')
        owned = history.get(u, {})
        lb = recent[u]['latest_buy']
        prefix = [i for i in lb if i in owned]
        uv = np.zeros(len(eligible))
        for i, c in owned.items():
            if i in idx:
                uv[idx[i]] = c
        s = np.round(sim @ uv, 12)
        order = np.lexsort((isin_arr, -s))
        pset = set(prefix)
        fill = [eligible[j] for j in order if eligible[j] not in pset]
        team[u] = (prefix + fill)[:10]
        control[u] = lb
    t_end = time.perf_counter()

    for name, lists, fname in ((METHOD, team, 'predictions.csv'), (CONTROL, control, 'control_predictions.csv')):
        with (args.output_dir / fname).open('w', newline='') as fh:
            w = csv.writer(fh)
            w.writerow(['method', 'user_id', 'rank', 'ISIN'])
            for u in users:
                r = lists[u]
                assert len(r) == 10 and len(set(r)) == 10 and set(r) <= set(eligible)
                w.writerows((name, u, k + 1, i) for k, i in enumerate(r))

    # Diagnostic only (the course evaluator is authoritative).
    el = set(eligible)
    diag = {}
    for name, lists in ((METHOD, team), (CONTROL, control)):
        vals = [ndcg(lists[u], truth.get(u, set()) & el) for u in users]
        ne = [v for u, v in zip(users, vals) if truth.get(u, set()) & el]
        diag[name] = {'ndcg_at_10': sum(vals) / len(vals), 'ndcg_at_10_nonempty': sum(ne) / len(ne),
                      'nonempty_truth_users': len(ne), 'users': len(users)}
    users_text = '\n'.join(users) + ('\n' if args.users_file is None else '')
    meta = {
        'method': METHOD, 'matched_control': CONTROL,
        'cutoff': args.cutoff, 'end_exclusive': end, 'horizon_days': args.horizon_days,
        'users': len(users), 'users_file_sha256': sha256(args.users_file) if args.users_file else None,
        'eligible_assets': len(eligible), 'training_customers': len(train_users), 'training_pairs': int(R.nnz),
        'data_sha256': {f: sha256(args.data_dir / f) for f in DATA_FILES},
        'script_sha256': sha256(__file__),
        'course_starter_sha256': sha256(args.course_dir / 'far-trans' / 'starter.py'),
        'timing_seconds': {'data_and_latest_buy_preparation': t_prep - t_start,
                           'item_similarity_training': t_train - t_prep,
                           'recommendation_generation': t_end - t_train,
                           'end_to_end': t_end - t_start},
        'diagnostic_metrics_not_official': diag,
        'hardware': {'platform': platform.platform(), 'python': platform.python_version(),
                     'numpy': np.__version__, 'cpus': __import__('os').cpu_count()},
        'llm_used': False,
    }
    (args.output_dir / 'run_meta.json').write_text(json.dumps(meta, indent=1) + '\n')
    print(json.dumps({k: meta[k] for k in ('users', 'eligible_assets', 'timing_seconds', 'diagnostic_metrics_not_official')}, indent=1))


if __name__ == '__main__':
    main()
