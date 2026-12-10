"""Post-hoc diagnostics on the official AVITO users (method already frozen in 54edfec; nothing is tuned here)."""
import csv, importlib.util, json, math, sys
from collections import Counter, defaultdict
from pathlib import Path
course, data, users_file, outdir = map(Path, sys.argv[1:5])
spec = importlib.util.spec_from_file_location('st', course / 'far-trans' / 'starter.py'); st = importlib.util.module_from_spec(spec); spec.loader.exec_module(st)
assets, profiles, history, truth, end, excluded = st.load_data(data, '2021-09-01', 60)
users = users_file.read_text().split(); el = set(assets)
def load(p):
    d = defaultdict(list)
    for r in csv.DictReader(open(p)): d[r['user_id']].append(r['ISIN'])
    return d
team = load(outdir / 'predictions.csv'); ctrl = load(outdir / 'control_predictions.csv')
buyers = Counter(i for u, h in history.items() for i in h)
def ndcg(rank, t):
    if not t: return 0.0
    return sum(1/math.log2(k+2) for k, i in enumerate(rank[:10]) if i in t) / sum(1/math.log2(k+2) for k in range(min(10, len(t))))
res = {'buyers': 0, 'users_with_repeat': 0, 'users_with_new': 0, 'repeat_items': 0, 'new_items': 0,
       'new_items_by_prior_buyers': Counter(), 'new_hits_team': 0, 'new_hits_ctrl': 0, 'repeat_hits_team': 0, 'repeat_hits_ctrl': 0,
       'new_only_users': 0, 'new_only_users_hit_team': 0, 'new_only_users_hit_ctrl': 0, 'prefix_len_hist': Counter()}
fails = []
for u in users:
    t = truth.get(u, set()) & el; own = set(history.get(u, {}))
    pl = len([i for i in team[u] if i in own]); res['prefix_len_hist'][min(pl, 10)] += 1
    if not t: continue
    res['buyers'] += 1
    rep, new = t & own, t - own
    res['users_with_repeat'] += bool(rep); res['users_with_new'] += bool(new)
    res['repeat_items'] += len(rep); res['new_items'] += len(new)
    for i in new:
        b = buyers.get(i, 0); res['new_items_by_prior_buyers']['0' if b == 0 else '1-4' if b < 5 else '5+'] += 1
    res['new_hits_team'] += len(new & set(team[u])); res['new_hits_ctrl'] += len(new & set(ctrl[u]))
    res['repeat_hits_team'] += len(rep & set(team[u])); res['repeat_hits_ctrl'] += len(rep & set(ctrl[u]))
    if new and not rep:
        res['new_only_users'] += 1; res['new_only_users_hit_team'] += bool(new & set(team[u])); res['new_only_users_hit_ctrl'] += bool(new & set(ctrl[u]))
        if not (new & set(team[u])):
            fails.append({'user': u, 'history_assets': len(own), 'prefix_len': pl, 'new_bought': sorted(new),
                          'new_bought_prior_buyers': [buyers.get(i, 0) for i in sorted(new)],
                          'new_bought_category': [assets[i].get('assetCategory', '') + '/' + assets[i].get('assetSubCategory', '') for i in sorted(new)],
                          'held_categories': sorted({assets[i].get('assetCategory', '') + '/' + assets[i].get('assetSubCategory', '') for i in own if i in assets})})
res = {k: (dict(v) if isinstance(v, Counter) else v) for k, v in res.items()}
res['new_only_missed_examples'] = fails[:5]; res['new_only_missed_count'] = len(fails)
print(json.dumps(res, indent=1, ensure_ascii=False))
