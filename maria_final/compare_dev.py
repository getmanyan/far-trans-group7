#!/usr/bin/env python3
"""Small development comparisons beyond content-based filtering (Group 7 final project).

Same development protocol as HW3 (maria_hw3/PROTOCOL.md): all warm users of the course
starter, cutoff (default 2021-06-01), 30-day window, repeats allowed, 767-ish eligible assets,
labels and baselines from the unchanged course starter. Training signal for every method is
Buy transactions strictly before the cutoff of *all* customers (not only evaluated users).

Methods (all rank every eligible asset, top 10, ties broken by ISIN):
  popularity, latest_buy                  course starter
  original_text_cbf, llmrec_encoder       course encoder (LLM outputs replayed from HW2 log)
  item_knn     item-item cosine on the binary customer x asset buy matrix
  user_knn     k=50 most similar customers (cosine), sum of their purchases
  assoc_rules  sum over owned assets of confidence(owned -> candidate)
  ppr          personalized PageRank on the customer-asset purchase graph, restart 0.5
  mf_als       implicit-feedback matrix factorisation (ALS, 32 factors)
  lb+<X>       Latest-buy hybrid: the user's own assets in Latest-buy order first, the
               remaining slots filled by method X (instead of popularity)
Parameters are fixed in advance (no tuning on these labels).

  python compare_dev.py --course-dir RecSys-LLMs/project --data-dir FAR-Trans \
      --generations ../maria_hw3/inputs/hw2_generations.jsonl --output-dir out/dev_0601
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import platform
import random
import sys
import time
from pathlib import Path

import numpy as np
from scipy import sparse

HORIZON = 30  # default; --horizon-days overrides
K_USERS = 50
PPR_RESTART = 0.5
ALS = dict(factors=32, reg=0.1, alpha=10.0, iters=12, seed=42)


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def l2_rows(m):
    norms = np.sqrt(np.asarray(m.multiply(m).sum(1)).ravel())
    norms[norms == 0] = 1.0
    return sparse.diags(1.0 / norms) @ m


def implicit_als(R, factors, reg, alpha, iters, seed):
    """Hu, Koren & Volinsky (2008) implicit ALS on a binary matrix R (users x items)."""
    rng = np.random.default_rng(seed)
    n_u, n_i = R.shape
    U = rng.normal(0, 0.01, (n_u, factors))
    V = rng.normal(0, 0.01, (n_i, factors))
    R = R.tocsr()
    Rt = R.T.tocsr()
    eye = reg * np.eye(factors)

    def solve(X, Y, M):
        YtY = Y.T @ Y
        for u in range(M.shape[0]):
            idx = M.indices[M.indptr[u]:M.indptr[u + 1]]
            if len(idx) == 0:
                X[u] = 0
                continue
            Yi = Y[idx]
            A = YtY + alpha * (Yi.T @ Yi) + eye
            b = (1 + alpha) * Yi.sum(0)
            X[u] = np.linalg.solve(A, b)

    for _ in range(iters):
        solve(U, V, R)
        solve(V, U, Rt)
    return U, V


def ndcg(rank, truth):
    if not truth:
        return 0.0
    dcg = sum(1 / math.log2(k + 2) for k, i in enumerate(rank[:10]) if i in truth)
    return dcg / sum(1 / math.log2(k + 2) for k in range(min(10, len(truth))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--course-dir', type=Path, required=True)
    ap.add_argument('--data-dir', type=Path, required=True)
    ap.add_argument('--generations', type=Path, required=True)
    ap.add_argument('--output-dir', type=Path, required=True)
    ap.add_argument('--cutoff', default='2021-06-01')
    ap.add_argument('--horizon-days', type=int, default=30)
    args = ap.parse_args()
    global HORIZON
    HORIZON = args.horizon_days
    args.output_dir.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(args.course_dir / 'far-trans-llm'))
    st = load_module('st', args.course_dir / 'far-trans' / 'starter.py')
    enc = load_module('enc', args.course_dir / 'far-trans-llm' / 'encoder.py')
    run = load_module('run_hw3', Path(__file__).resolve().parent.parent / 'maria_hw3' / 'run_hw3.py')

    timing = {}
    t0 = time.perf_counter()
    assets, profiles, history, truth, end, _ = st.load_data(args.data_dir, args.cutoff, HORIZON)
    users = st.select_users(profiles, history, 'warm', 0, None)
    features = {i: st.tokens(a) for i, a in assets.items()}
    pop = st.popularity_scores(history, assets)
    contexts, baseline = st.contexts_for(users, assets, profiles, history, features, pop,
                                         args.cutoff, 50, False)
    events = st.scan_recent_events(args.data_dir, args.cutoff, assets)
    recent = st.recency_rankings(contexts, pop, events, k=10)
    for u in users:
        baseline[u].update(recent[u])
    eligible = sorted(assets)
    idx = {i: k for k, i in enumerate(eligible)}
    timing['preparation'] = time.perf_counter() - t0

    # ---- training matrix: all customers with a pre-cutoff Buy of an eligible asset ----
    t0 = time.perf_counter()
    train_users = sorted(history)
    uidx = {u: k for k, u in enumerate(train_users)}
    rows, cols = [], []
    for u, items in history.items():
        for i in items:
            if i in idx:
                rows.append(uidx[u]); cols.append(idx[i])
    R = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(train_users), len(eligible)))
    R.data[:] = 1.0
    n_items = len(eligible)
    order_isin = np.array(eligible)

    # item-kNN
    Rn = l2_rows(R.T.tocsr())                     # items x users, rows normalised
    item_sim = (Rn @ Rn.T).toarray()
    np.fill_diagonal(item_sim, 0.0)
    # association rules: confidence(a->b) = |a&b| / |a|
    co = (R.T @ R).toarray()
    support = np.diag(co).copy()
    conf = co / np.maximum(support[:, None], 1)
    np.fill_diagonal(conf, 0.0)
    # user-kNN on normalised user rows
    Un = l2_rows(R)
    # MF
    U_f, V_f = implicit_als(R, **ALS)
    timing['training'] = time.perf_counter() - t0

    # PPR on the bipartite graph (users + items), column-stochastic transitions
    t0 = time.perf_counter()
    n_u = len(train_users)
    A = sparse.bmat([[None, R], [R.T, None]]).tocsr()
    deg = np.asarray(A.sum(1)).ravel()
    deg[deg == 0] = 1
    P = (A @ sparse.diags(1.0 / deg)).tocsr()     # column-stochastic: P[:, j] = out-links of j
    eval_rows = np.array([uidx[u] for u in users])
    ppr_item = np.zeros((len(users), n_items))
    for s in range(0, len(users), 512):
        b = eval_rows[s:s + 512]
        E = np.zeros((n_u + n_items, len(b)))
        E[b, np.arange(len(b))] = 1.0
        X = E.copy()
        for _ in range(50):
            X_new = PPR_RESTART * E + (1 - PPR_RESTART) * (P @ X)
            if np.abs(X_new - X).sum(0).max() < 1e-9:
                X = X_new
                break
            X = X_new
        ppr_item[s:s + len(b)] = X[n_u:].T
    timing['ppr'] = time.perf_counter() - t0

    # ---- content views (course encoder; LLM outputs replayed from HW2) ----
    t0 = time.perf_counter()
    documents = {i: enc.source_text(assets[i]) for i in eligible}
    original = enc.tfidf(documents)
    try:
        generated, failures = enc.generate_views(documents, run.ReplayGenerator(args.generations),
                                                 on_invalid='fallback')
        combined = enc.combine_views(original, enc.tfidf(generated))
    except KeyError:
        # As-of metadata at this cutoff has prompts that the saved HW2 log does not cover;
        # no new generation is possible here, so LLM methods are skipped for this window.
        generated, failures, combined = None, [], None
    timing['content_features'] = time.perf_counter() - t0

    # ---- per-user scores ----
    def topk(score_vec, exclude=()):
        s = np.asarray(score_vec, dtype=float)
        order = np.lexsort((order_isin, -np.round(s, 12)))
        out = [eligible[j] for j in order if eligible[j] not in exclude]
        return out

    methods = ['popularity', 'latest_buy', 'original_text_cbf', 'llmrec_encoder',
               'item_knn', 'user_knn', 'assoc_rules', 'ppr', 'mf_als']
    fills = ['item_knn', 'user_knn', 'assoc_rules', 'ppr', 'mf_als',
             'original_text_cbf', 'llmrec_encoder']
    if combined is None:
        methods.remove('llmrec_encoder'); fills.remove('llmrec_encoder')
    all_methods = methods + ['lb+' + f for f in fills]
    records = []
    pred_rows = []
    t_score = {m: 0.0 for m in all_methods}
    pop_vec = np.array([pop.get(i, 0.0) for i in eligible])
    for k, u in enumerate(users):
        owned = history[u]
        uv = np.zeros(n_items)
        for i, c in owned.items():
            if i in idx:
                uv[idx[i]] = c
        rel = truth.get(u, set()) & set(eligible)
        repeat_rel = rel & set(owned)
        new_rel = rel - set(owned)
        lists = {}
        t = time.perf_counter(); lists['popularity'] = baseline[u]['popularity']; t_score['popularity'] += time.perf_counter() - t
        t = time.perf_counter(); lists['latest_buy'] = baseline[u]['latest_buy']; t_score['latest_buy'] += time.perf_counter() - t
        scores = {}
        for name, vecs in (('original_text_cbf', original), ('llmrec_encoder', combined)):
            if vecs is None:
                continue
            t = time.perf_counter()
            s = enc.history_scores(owned, vecs)
            scores[name] = np.array([s.get(i, 0.0) for i in eligible]) if any(s.values()) else pop_vec
            lists[name] = topk(scores[name])[:10]
            t_score[name] += time.perf_counter() - t
        t = time.perf_counter(); scores['item_knn'] = item_sim @ uv; lists['item_knn'] = topk(scores['item_knn'])[:10]; t_score['item_knn'] += time.perf_counter() - t
        t = time.perf_counter()
        sims = np.asarray((Un @ Un[uidx[u]].T).todense()).ravel()
        sims[uidx[u]] = 0
        nb = np.argpartition(-sims, K_USERS)[:K_USERS]
        scores['user_knn'] = np.asarray(sims[nb] @ R[nb].toarray()).ravel()
        lists['user_knn'] = topk(scores['user_knn'])[:10]; t_score['user_knn'] += time.perf_counter() - t
        t = time.perf_counter(); scores['assoc_rules'] = (uv > 0).astype(float) @ conf; lists['assoc_rules'] = topk(scores['assoc_rules'])[:10]; t_score['assoc_rules'] += time.perf_counter() - t
        t = time.perf_counter(); scores['ppr'] = ppr_item[k]; lists['ppr'] = topk(scores['ppr'])[:10]; t_score['ppr'] += time.perf_counter() - t
        t = time.perf_counter(); scores['mf_als'] = V_f @ U_f[uidx[u]]; lists['mf_als'] = topk(scores['mf_als'])[:10]; t_score['mf_als'] += time.perf_counter() - t
        # Latest-buy hybrids: own assets in Latest-buy order, then fill
        lb = baseline[u]['latest_buy']
        own_prefix = [i for i in lb if i in owned]
        for f in fills:
            t = time.perf_counter()
            fill = [i for i in topk(scores[f], exclude=set(own_prefix))]
            lists['lb+' + f] = (own_prefix + fill)[:10]
            t_score['lb+' + f] += time.perf_counter() - t
        for m in all_methods:
            r = lists[m]
            assert len(r) == 10 and len(set(r)) == 10
            records.append({'user_id': u, 'method': m, 'ndcg': ndcg(r, rel),
                            'ndcg_repeat': ndcg(r, repeat_rel), 'ndcg_new': ndcg(r, new_rel),
                            'new_hits': len(set(r) & new_rel), 'repeat_hits': len(set(r) & repeat_rel),
                            'nonempty': bool(rel), 'has_new': bool(new_rel), 'has_repeat': bool(repeat_rel)})
            pred_rows.extend((m, u, j + 1, i) for j, i in enumerate(r))

    # ---- aggregate ----
    by = {}
    for r in records:
        by.setdefault(r['method'], []).append(r)
    summary = {}
    for m, rs in by.items():
        ne = [r for r in rs if r['nonempty']]
        nn = [r for r in rs if r['has_new']]
        rp = [r for r in rs if r['has_repeat']]
        summary[m] = {
            'ndcg_all': sum(r['ndcg'] for r in rs) / len(rs),
            'ndcg_nonempty': sum(r['ndcg'] for r in ne) / len(ne),
            'nonempty_users': len(ne),
            'ndcg_new_only_users_with_new': sum(r['ndcg_new'] for r in nn) / len(nn),
            'users_with_new': len(nn),
            'ndcg_repeat_users_with_repeat': sum(r['ndcg_repeat'] for r in rp) / len(rp),
            'users_with_repeat': len(rp),
            'new_hits_total': sum(r['new_hits'] for r in rs),
            'repeat_hits_total': sum(r['repeat_hits'] for r in rs),
            'scoring_seconds': t_score[m],
        }
    # paired bootstrap vs latest_buy for hybrids and standalone methods
    base = {r['user_id']: r['ndcg'] for r in by['latest_buy']}
    rng = random.Random(42)
    n = len(users)
    boot_idx = [[rng.randrange(n) for _ in range(n)] for _ in range(1000)]
    for m in all_methods:
        cur = {r['user_id']: r['ndcg'] for r in by[m]}
        d = [cur[u] - base[u] for u in users]
        stats = sorted(sum(d[j] for j in b) / n for b in boot_idx)
        summary[m]['diff_vs_latest_buy'] = sum(d) / n
        summary[m]['ci95_vs_latest_buy'] = [stats[24], stats[974]]
        summary[m]['users_up_down_vs_latest_buy'] = [sum(x > 1e-12 for x in d), sum(x < -1e-12 for x in d)]
    # LLM-vs-control inside the hybrid
    a = {r['user_id']: r['ndcg'] for r in by.get('lb+llmrec_encoder', by['lb+original_text_cbf'])}
    c = {r['user_id']: r['ndcg'] for r in by['lb+original_text_cbf']}
    d = [a[u] - c[u] for u in users]
    stats = sorted(sum(d[j] for j in b) / n for b in boot_idx)
    llm_in_hybrid = {'mean_diff': sum(d) / n, 'ci95': [stats[24], stats[974]],
                     'up_down': [sum(x > 1e-12 for x in d), sum(x < -1e-12 for x in d)]}

    with (args.output_dir / 'predictions.csv').open('w', newline='') as fh:
        w = csv.writer(fh); w.writerow(['method', 'user_id', 'rank', 'ISIN']); w.writerows(pred_rows)
    (args.output_dir / 'per_user.json').write_text(json.dumps(records))
    users_text = '\n'.join(users) + '\n'
    manifest = {
        'development_results_not_official_benchmark': True,
        'cutoff': args.cutoff, 'end_exclusive': end, 'horizon_days': HORIZON,
        'users': len(users), 'users_sha256': hashlib.sha256(users_text.encode()).hexdigest(),
        'eligible_assets': n_items, 'training_customers': n_u,
        'training_pairs': int(R.nnz), 'params': {'k_users': K_USERS, 'ppr_restart': PPR_RESTART, 'als': ALS},
        'llm_invalid_outputs': len(failures), 'llm_methods_available': combined is not None,
        'timing_seconds': timing, 'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'hardware': {'platform': platform.platform(), 'python': platform.python_version()},
    }
    out = {'summary': summary, 'llm_vs_control_inside_hybrid': llm_in_hybrid, 'manifest': manifest}
    (args.output_dir / 'summary.json').write_text(json.dumps(out, indent=1))
    print(f"users {len(users)} nonempty {summary['latest_buy']['nonempty_users']} with_new {summary['latest_buy']['users_with_new']} with_repeat {summary['latest_buy']['users_with_repeat']} training_customers {n_u}")
    print(f"{'method':24s} {'all':>7s} {'nonempty':>8s} {'new':>7s} {'repeat':>7s} {'newhit':>6s} {'Δ vs LB [CI]':>28s}")
    for m in all_methods:
        v = summary[m]
        print(f"{m:24s} {v['ndcg_all']:.4f} {v['ndcg_nonempty']:8.4f} {v['ndcg_new_only_users_with_new']:.4f} "
              f"{v['ndcg_repeat_users_with_repeat']:.4f} {v['new_hits_total']:6d} "
              f"{v['diff_vs_latest_buy']:+.4f} [{v['ci95_vs_latest_buy'][0]:+.4f},{v['ci95_vs_latest_buy'][1]:+.4f}]")
    print('LLM vs control inside hybrid:', json.dumps(llm_in_hybrid))
    print('timing', json.dumps({k: round(v, 1) for k, v in timing.items()}))


if __name__ == '__main__':
    main()
