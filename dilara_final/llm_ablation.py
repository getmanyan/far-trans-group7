#!/usr/bin/env python3
"""Matched-control ablation: does an LLM asset view help on top of Latest Buy + item-kNN?

Development-only experiment for the Group 7 FAR-Trans final project. It reuses the course
starter/encoder functions unchanged (loaded read-only via importlib), replays the frozen
HW2 Qwen3-1.7B paraphrases, and compares three arms with identical repeat prefix, candidate
set, original metadata and metric:

  A  lb+item_knn          behavioural fill = item-item cosine weighted by buy counts
  B  lb+knn+orig          fill = standardize(item_knn) + w * standardize(content(original))
  C  lb+knn+orig+llm      fill = standardize(item_knn) + w * standardize(content(original+LLM))

Primary contrast is C vs B (only the LLM view differs); C vs A is secondary. See
ABLATION_PROTOCOL.md. The CLI refuses the official AVITO cutoff (>= 2021-09-01).

Example:
  python3 dilara_final/llm_ablation.py \
      --course-dir RecSys-LLMs/project --data-dir FAR-Trans \
      --generations maria_hw3/inputs/hw2_generations.jsonl \
      --output-dir dilara_final/out/dev_0601_ablation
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

K = 10
FUSION_W = 1.0
W_GRID = (0.5, 1.0, 2.0)
BOOTSTRAP = 1000
SEED = 42
OFFICIAL_CUTOFF = '2021-09-01'
EXPECTED_LB_ITEM_KNN = 0.053646245634848336


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def assert_development_window(cutoff, horizon_days):
    """Refuse the official AVITO evaluation; this ablation is development-only."""
    if cutoff >= OFFICIAL_CUTOFF:
        raise SystemExit('Official AVITO cutoff (>= 2021-09-01) is out of scope; '
                         'use a development cutoff such as 2021-06-01.')
    if int(horizon_days) > 60:
        raise SystemExit('Horizon above 60 days is only used by the official protocol; '
                         'keep development horizons <= 60.')


def standardize(values):
    """Per-query z-score; a constant component contributes zero."""
    values = np.asarray(values, dtype=float)
    std = values.std()
    return (values - values.mean()) / std if std > 0 else np.zeros_like(values)


def fuse(knn_scores, text_scores, weight=FUSION_W):
    """Standardise both components on the same fill candidate set, then add."""
    return standardize(knn_scores) + weight * standardize(text_scores)


def rank_indices(scores, isins):
    """Order by descending rounded score, ascending ISIN on ties (de34465 behaviour)."""
    scores = np.asarray(scores, dtype=float)
    return np.lexsort((np.asarray(isins), -np.round(scores, 12)))


def ndcg_at_10(ranking, truth):
    if not truth:
        return 0.0
    gain = sum(1 / math.log2(i + 2) for i, isin in enumerate(ranking[:K]) if isin in truth)
    ideal = sum(1 / math.log2(i + 2) for i in range(min(K, len(truth))))
    return gain / ideal


def build_prefix(latest_buy, owned):
    """Owned assets kept in Latest-Buy order (the repeat prefix)."""
    owned_set = set(owned)
    return [isin for isin in latest_buy if isin in owned_set]


def assemble_top10(prefix, ranked_fill, k=K):
    """Prefix first, then fill exclusively from ranked candidates until length k."""
    seen = set(prefix)
    result = list(prefix)
    for isin in ranked_fill:
        if len(result) >= k:
            break
        if isin not in seen:
            result.append(isin)
            seen.add(isin)
    return result[:k]


class Replay:
    """Return the saved HW2 response for an exact prompt; reject incompatible logs."""

    def __init__(self, path):
        self.responses, settings = {}, set()
        for line in Path(path).read_text(encoding='utf-8').splitlines():
            record = json.loads(line)
            if record['max_new_tokens'] != 160:
                raise ValueError('Unexpected generation budget in saved log')
            previous = self.responses.get(record['prompt'])
            if previous is not None and previous['text'] != record['response']['text']:
                raise ValueError('Same prompt with conflicting saved responses')
            self.responses[record['prompt']] = record['response']
            settings.add(json.dumps(record['settings'], sort_keys=True))
        if len(settings) != 1:
            raise ValueError('Saved generation log mixes model settings')
        self.metadata = dict(json.loads(settings.pop()), backend='replay of saved HW2 log',
                             log_sha256=sha256(path))
        self.calls = 0

    def generate(self, prompt, max_new_tokens=160):
        if max_new_tokens != 160:
            raise ValueError('Replay only covers max_new_tokens=160')
        if prompt not in self.responses:
            raise KeyError('Prompt not in saved generation log')
        self.calls += 1
        return self.responses[prompt]


def l2_rows(matrix):
    from scipy import sparse
    norms = np.sqrt(np.asarray(matrix.multiply(matrix).sum(1)).ravel())
    norms[norms == 0] = 1.0
    return sparse.diags(1.0 / norms) @ matrix


def bootstrap_ci(diffs, rng, n):
    stats = sorted(math.fsum(diffs[j] for j in draw) / n
                   for draw in ([rng.randrange(n) for _ in range(n)]
                                for _ in range(BOOTSTRAP)))
    return stats[24], stats[974]


def summarize_pair(diffs):
    mean = math.fsum(diffs) / len(diffs)
    return {'mean_diff': mean,
            'mean_diff_naive': sum(diffs) / len(diffs),
            'up_down': [sum(d > 1e-12 for d in diffs), sum(d < -1e-12 for d in diffs)]}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--course-dir', type=Path, required=True)
    ap.add_argument('--data-dir', type=Path, required=True)
    ap.add_argument('--generations', type=Path, required=True)
    ap.add_argument('--output-dir', type=Path, required=True)
    ap.add_argument('--cutoff', default='2021-06-01')
    ap.add_argument('--horizon-days', type=int, default=30)
    args = ap.parse_args()
    assert_development_window(args.cutoff, args.horizon_days)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, str(args.course_dir / 'far-trans-llm'))
    st = load_module('st', args.course_dir / 'far-trans' / 'starter.py')
    enc = load_module('enc', args.course_dir / 'far-trans-llm' / 'encoder.py')

    timing = {}
    t0 = time.perf_counter()
    assets, profiles, history, truth, end, _ = st.load_data(args.data_dir, args.cutoff,
                                                            args.horizon_days)
    users = st.select_users(profiles, history, 'warm', 0, None)
    pop = st.popularity_scores(history, assets)
    contexts, baseline = st.contexts_for(users, assets, profiles, history,
                                         {i: st.tokens(a) for i, a in assets.items()},
                                         pop, args.cutoff, 50, False)
    events = st.scan_recent_events(args.data_dir, args.cutoff, assets)
    recent = st.recency_rankings(contexts, pop, events, k=K)
    for user in users:
        baseline[user].update(recent[user])
    eligible = sorted(assets)
    idx = {i: k for k, i in enumerate(eligible)}
    isin_arr = np.asarray(eligible)
    n_items = len(eligible)
    timing['preparation'] = time.perf_counter() - t0

    t0 = time.perf_counter()
    train_users = sorted(history)
    uidx = {u: k for k, u in enumerate(train_users)}
    rows, cols = [], []
    for u, items in history.items():
        for i in items:
            if i in idx:
                rows.append(uidx[u]); cols.append(idx[i])
    from scipy import sparse
    R = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)),
                          shape=(len(train_users), n_items))
    R.data[:] = 1.0
    Rn = l2_rows(R.T.tocsr())
    item_sim = (Rn @ Rn.T).toarray()
    np.fill_diagonal(item_sim, 0.0)
    timing['training'] = time.perf_counter() - t0

    t0 = time.perf_counter()
    documents = {i: enc.source_text(assets[i]) for i in eligible}
    replay = Replay(args.generations)
    generated, failures = enc.generate_views(documents, replay, on_invalid='error')
    original = enc.tfidf(documents)
    llm_combined = enc.combine_views(original, enc.tfidf(generated))
    timing['content_features'] = time.perf_counter() - t0

    buyers = {}
    for items in history.values():
        for i in items:
            buyers[i] = buyers.get(i, 0) + 1

    def bucket(isin):
        count = buyers.get(isin, 0)
        return 'cold_0' if count == 0 else ('rare_1_4' if count < 5 else 'warm_5plus')

    records = []
    predictions = []
    sensitivity = {w: {'lb+knn+orig': [], 'lb+knn+orig+llm': []} for w in W_GRID}
    changed = 0
    overlap_sum = 0.0
    scoring = {arm: 0.0 for arm in ('lb+item_knn', 'lb+knn+orig', 'lb+knn+orig+llm')}

    for user in users:
        owned = history[user]
        uv = np.zeros(n_items)
        for i, c in owned.items():
            if i in idx:
                uv[idx[i]] = c
        t = time.perf_counter()
        knn = item_sim @ uv
        scoring['lb+item_knn'] += time.perf_counter() - t

        t = time.perf_counter()
        orig_scores = enc.history_scores(owned, original)
        llm_scores = enc.history_scores(owned, llm_combined)
        orig_arr = np.array([orig_scores.get(i, 0.0) for i in eligible])
        llm_arr = np.array([llm_scores.get(i, 0.0) for i in eligible])
        scoring['lb+knn+orig'] += time.perf_counter() - t
        scoring['lb+knn+orig+llm'] += time.perf_counter() - t

        prefix = build_prefix(baseline[user]['latest_buy'], owned)
        prefix_set = set(prefix)
        fill_pos = np.array([k for k, i in enumerate(eligible) if i not in prefix_set])
        fill_isins = isin_arr[fill_pos]

        def ranked(fill_scores):
            order = rank_indices(fill_scores, fill_isins)
            return [eligible[fill_pos[j]] for j in order]

        t = time.perf_counter()
        arm_rank = {
            'lb+item_knn': assemble_top10(prefix, ranked(knn[fill_pos])),
            'lb+knn+orig': assemble_top10(prefix, ranked(fuse(knn[fill_pos], orig_arr[fill_pos]))),
            'lb+knn+orig+llm': assemble_top10(
                prefix, ranked(fuse(knn[fill_pos], llm_arr[fill_pos]))),
        }
        scoring['lb+item_knn'] += time.perf_counter() - t

        rel = truth.get(user, set()) & set(eligible)
        repeat_rel = rel & set(owned)
        new_rel = rel - set(owned)
        for arm, ranking in arm_rank.items():
            new_hits = set(ranking) & new_rel
            bucket_hits = {'cold_0': 0, 'rare_1_4': 0, 'warm_5plus': 0}
            for isin in new_hits:
                bucket_hits[bucket(isin)] += 1
            records.append({
                'user_id': user, 'arm': arm,
                'ndcg': ndcg_at_10(ranking, rel),
                'ndcg_repeat': ndcg_at_10(ranking, repeat_rel),
                'ndcg_new': ndcg_at_10(ranking, new_rel),
                'new_hits': len(new_hits), 'repeat_hits': len(set(ranking) & repeat_rel),
                'new_hits_by_bucket': bucket_hits,
                'nonempty': bool(rel), 'has_new': bool(new_rel), 'has_repeat': bool(repeat_rel),
            })
            predictions.extend((arm, user, rank + 1, isin) for rank, isin in enumerate(ranking))

        if arm_rank['lb+knn+orig'] != arm_rank['lb+knn+orig+llm']:
            changed += 1
        overlap_sum += len(set(arm_rank['lb+knn+orig']) & set(arm_rank['lb+knn+orig+llm'])) / K

        for w in W_GRID:
            b = assemble_top10(prefix, ranked(fuse(knn[fill_pos], orig_arr[fill_pos], w)))
            c = assemble_top10(prefix, ranked(fuse(knn[fill_pos], llm_arr[fill_pos], w)))
            sensitivity[w]['lb+knn+orig'].append(ndcg_at_10(b, rel))
            sensitivity[w]['lb+knn+orig+llm'].append(ndcg_at_10(c, rel))

    by = {}
    for record in records:
        by.setdefault(record['arm'], []).append(record)

    def arm_summary(arm):
        rs = by[arm]
        ne = [r for r in rs if r['nonempty']]
        nn = [r for r in rs if r['has_new']]
        rp = [r for r in rs if r['has_repeat']]
        buckets = {b: sum(r['new_hits_by_bucket'][b] for r in rs)
                   for b in ('cold_0', 'rare_1_4', 'warm_5plus')}
        return {
            'ndcg_all': sum(r['ndcg'] for r in rs) / len(rs),
            'ndcg_all_exact': math.fsum(r['ndcg'] for r in rs) / len(rs),
            'ndcg_nonempty': math.fsum(r['ndcg'] for r in ne) / len(ne),
            'nonempty_users': len(ne),
            'ndcg_new_only_users_with_new': math.fsum(r['ndcg_new'] for r in nn) / len(nn),
            'users_with_new': len(nn),
            'ndcg_repeat_users_with_repeat': math.fsum(r['ndcg_repeat'] for r in rp) / len(rp),
            'users_with_repeat': len(rp),
            'new_hits_total': sum(r['new_hits'] for r in rs),
            'repeat_hits_total': sum(r['repeat_hits'] for r in rs),
            'new_hits_by_bucket': buckets,
            'scoring_seconds': scoring[arm],
        }

    summary = {arm: arm_summary(arm) for arm in by}

    n = len(users)
    rng = random.Random(SEED)
    draws = [[rng.randrange(n) for _ in range(n)] for _ in range(BOOTSTRAP)]
    ndcg = {arm: [r['ndcg'] for r in by[arm]] for arm in by}

    def compare(a_arm, c_arm):
        diffs = [ndcg[c_arm][i] - ndcg[a_arm][i] for i in range(n)]
        result = summarize_pair(diffs)
        result['ci95'] = [
            sorted(math.fsum(diffs[j] for j in draw) / n for draw in draws)[24],
            sorted(math.fsum(diffs[j] for j in draw) / n for draw in draws)[974],
        ]
        result['from'] = a_arm
        result['to'] = c_arm
        return result

    comparisons = {
        'C_vs_B_primary': compare('lb+knn+orig', 'lb+knn+orig+llm'),
        'C_vs_A_secondary': compare('lb+item_knn', 'lb+knn+orig+llm'),
        'B_vs_A_context': compare('lb+item_knn', 'lb+knn+orig'),
    }

    sensitivity_out = {}
    for w, arms in sensitivity.items():
        diffs = [arms['lb+knn+orig+llm'][i] - arms['lb+knn+orig'][i] for i in range(n)]
        sensitivity_out[str(w)] = {
            'C_vs_B_mean_diff': math.fsum(diffs) / n,
            'C_ndcg_all': math.fsum(arms['lb+knn+orig+llm']) / n,
            'B_ndcg_all': math.fsum(arms['lb+knn+orig']) / n,
        }

    mechanism = {
        'users_with_different_C_B_top10': changed,
        'share_users_different_C_B_top10': changed / n,
        'mean_top10_overlap_C_B': overlap_sum / n,
    }

    with (args.output_dir / 'predictions.csv').open('w', newline='') as fh:
        writer = csv.writer(fh)
        writer.writerow(['method', 'user_id', 'rank', 'ISIN'])
        writer.writerows(predictions)
    (args.output_dir / 'per_user.json').write_text(json.dumps(records))
    users_text = '\n'.join(users) + '\n'
    manifest = {
        'development_results_not_official_benchmark': True,
        'cutoff': args.cutoff, 'end_exclusive': end, 'horizon_days': args.horizon_days,
        'users': len(users), 'users_sha256': hashlib.sha256(users_text.encode()).hexdigest(),
        'eligible_assets': n_items, 'training_customers': len(train_users),
        'training_pairs': int(R.nnz),
        'arms': ['lb+item_knn', 'lb+knn+orig', 'lb+knn+orig+llm'],
        'fusion': {'scheme': 'per-query z-score, zero-variance component contributes 0',
                   'primary_weight': FUSION_W, 'sensitivity_grid': list(W_GRID)},
        'primary_contrast': 'C_vs_B_primary',
        'generations_sha256': sha256(args.generations),
        'llm_invalid_outputs': len(failures),
        'replayed_prompts': replay.calls,
        'incl_explanations': 'C adds the LLM paraphrase view to the same original metadata',
        'timing_seconds': timing,
        'script_sha256': sha256(Path(__file__)),
        'hardware': {'platform': platform.platform(), 'python': platform.python_version(),
                     'numpy': np.__version__},
    }
    output = {'summary': summary, 'comparisons': comparisons,
              'sensitivity': sensitivity_out, 'mechanism': mechanism,
              'expected_lb_item_knn': EXPECTED_LB_ITEM_KNN,
              'baseline_matches_expected': (
                  summary['lb+item_knn']['ndcg_all_exact'] == EXPECTED_LB_ITEM_KNN),
              'manifest': manifest}
    (args.output_dir / 'summary.json').write_text(json.dumps(output, indent=1))

    print(f"users {len(users)} nonempty {summary['lb+item_knn']['nonempty_users']} "
          f"with_new {summary['lb+item_knn']['users_with_new']} assets {n_items} "
          f"training_customers {len(train_users)}")
    print(f"{'arm':20s} {'all(exact)':>12s} {'nonempty':>9s} {'new':>7s} {'repeat':>7s} "
          f"{'newhit':>7s}")
    for arm in manifest['arms']:
        v = summary[arm]
        print(f"{arm:20s} {v['ndcg_all_exact']:.9f} {v['ndcg_nonempty']:9.4f} "
              f"{v['ndcg_new_only_users_with_new']:7.4f} "
              f"{v['ndcg_repeat_users_with_repeat']:7.4f} {v['new_hits_total']:7d}")
    for name, comp in comparisons.items():
        print(f"{name:20s} Δ={comp['mean_diff']:+.6f} "
              f"CI95 [{comp['ci95'][0]:+.6f},{comp['ci95'][1]:+.6f}] up/down {comp['up_down']}")
    print('baseline matches expected:', output['baseline_matches_expected'])
    print('mechanism', json.dumps(mechanism))
    print('timing', json.dumps({k: round(v, 1) for k, v in timing.items()}))


if __name__ == '__main__':
    main()
