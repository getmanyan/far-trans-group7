#!/usr/bin/env python3
"""Where could content/LLM still matter? Share of *new* future purchases that go to assets
CF cannot see well (few or no pre-cutoff buyers), and who makes new purchases.
  python where_llm_could_help.py COURSE_PROJECT DATA_DIR out/dev_0601 2021-06-01
"""
import csv, importlib.util, json, sys
from collections import Counter, defaultdict
from pathlib import Path
spec = importlib.util.spec_from_file_location('st', sys.argv[1] + '/far-trans/starter.py')
st = importlib.util.module_from_spec(spec); spec.loader.exec_module(st)
assets, profiles, history, truth, end, _ = st.load_data(Path(sys.argv[2]), sys.argv[4], 30)
users = st.select_users(profiles, history, 'warm', 0, None)
buyers = Counter(i for u, items in history.items() for i in items)
def bucket(i):
    b = buyers.get(i, 0)
    return 'cold_0' if b == 0 else ('rare_1_4' if b < 5 else 'warm_5plus')
cat_cnt = Counter(bucket(i) for i in assets)
new_pairs = Counter(); new_users = 0; len_new = Counter(); len_all = Counter()
for u in users:
    t = truth.get(u, set()) & set(assets)
    n = t - set(history[u])
    L = len(history[u]); g = '1' if L == 1 else ('2-3' if L <= 3 else '4+')
    if t: len_all[g] += 1
    if n:
        new_users += 1; len_new[g] += 1
        for i in n: new_pairs[bucket(i)] += 1
out = {'catalogue_by_prebuyers': cat_cnt, 'new_purchase_pairs_by_asset_bucket': new_pairs,
       'users_with_new_purchases': new_users, 'buyers_by_history_len': len_all,
       'buyers_with_new_by_history_len': len_new}
Path(sys.argv[3], 'where_llm_could_help.json').write_text(json.dumps(out, indent=1))
print(json.dumps(out))
