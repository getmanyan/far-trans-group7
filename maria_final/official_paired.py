"""Paired bootstrap on the official AVITO users: our predictions vs the supplied Encoder, its no-LLM
control and Latest buy (from the package's hybrid.py --encoder-only output). Diagnostic only."""
import csv, json, math, importlib.util, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
course, data, users_file, ours_csv, encoder_csv, out = map(Path, sys.argv[1:7])
spec = importlib.util.spec_from_file_location('st', course / 'far-trans' / 'starter.py'); st = importlib.util.module_from_spec(spec); spec.loader.exec_module(st)
assets, profiles, history, truth, end, excluded = st.load_data(data, '2021-09-01', 60)
users = users_file.read_text().split(); el = set(assets)
def load(p, m=None):
    d = defaultdict(list)
    for r in csv.DictReader(open(p)):
        if m is None or r['method'] == m: d[r['user_id']].append(r['ISIN'])
    return d
def nd(rank, t):
    if not t: return 0.0
    return sum(1/math.log2(k+2) for k, i in enumerate(rank[:10]) if i in t) / sum(1/math.log2(k+2) for k in range(min(10, len(t))))
def paired(a_lists, b_lists):
    a = np.array([nd(a_lists[u], truth.get(u, set()) & el) for u in users]); b = np.array([nd(b_lists[u], truth.get(u, set()) & el) for u in users])
    d = a - b; rng = np.random.default_rng(42); bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
    return {'a': a.mean(), 'b': b.mean(), 'diff': d.mean(), 'ci95': [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
            'users_up': int((d > 1e-12).sum()), 'users_down': int((d < -1e-12).sum())}
ours = load(ours_csv); res = {}
for m in ['latest_llm_encoder_fill', 'latest_original_text_fill', 'latest_buy']:
    res[f'ours_vs_{m}'] = paired(ours, load(encoder_csv, m))
res['latest_llm_encoder_fill_vs_latest_original_text_fill'] = paired(load(encoder_csv, 'latest_llm_encoder_fill'), load(encoder_csv, 'latest_original_text_fill'))
res['note'] = 'Bootstrap: 2000 resamples over the 1000 official users, numpy default_rng(42).'
out.write_text(json.dumps(res, indent=1) + '\n'); print(json.dumps(res, indent=1))
