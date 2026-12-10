"""Independent re-derivation of the headline statistics of the Group 7 final paper.

Usage (run anywhere; Python 3.10+, standard library only):
  python3 verify_paper_stats.py --data-dir /path/to/FAR-Trans \
      --package-dir /path/to/FAR_Trans_AVITO_Final --predictions /path/to/predictions.csv
"""
import sys, csv, random, json, argparse
from pathlib import Path
from collections import Counter, defaultdict
ap = argparse.ArgumentParser()
ap.add_argument('--data-dir', type=Path, required=True)
ap.add_argument('--package-dir', type=Path, required=True)
ap.add_argument('--predictions', type=Path, required=True)
args = ap.parse_args()
sys.path.insert(0, str(args.package_dir))
from far_trans_starter import starter as S
D = args.data_dir; P = args.package_dir
proto=json.load(open(P/'protocol.json'))
assets,profiles,history,truth,end,exc=S.load_data(D,proto['cutoff'],proto['horizon_days'])
users=S.select_users(profiles,history,proto['cohort'],None,P/'users.txt')
pop=S.popularity_scores(history,assets)
ctx={u:{'eligible_asset_ids':sorted(assets)} for u in users}
events=S.scan_recent_events(D,proto['cutoff'],assets)
rec=S.recency_rankings(ctx,pop,events)
pred=defaultdict(dict)
for r in csv.DictReader(open(args.predictions,newline='')): pred[r['user_id']][int(r['rank'])]=r['ISIN']
ours={u:[pred[u][i] for i in range(1,11)] for u in users}
lb={u:rec[u]['latest_buy'] for u in users}
nd=lambda rk,u:S.ndcg10(rk,truth.get(u,set()))
a=[nd(ours[u],u) for u in users]; b=[nd(lb[u],u) for u in users]
print('ours mean',sum(a)/1000,' latest_buy mean',sum(b)/1000)
up=sum(x>y+1e-12 for x,y in zip(a,b)); dn=sum(x<y-1e-12 for x,y in zip(a,b)); print('ours vs LB up/down',up,dn)
d=[x-y for x,y in zip(a,b)]
print('mean diff',sum(d)/1000)
random.seed(42); bs=sorted(sum(random.choices(d,k=1000))/1000 for _ in range(2000)); print('bootstrap CI (seed42)',bs[49],bs[1949])
# prefix property
bad=0
for u in users:
    held=[i for i in lb[u] if i in history[u]]
    if ours[u][:len(held)]!=held: bad+=1
print('users whose list does not start with Latest-buy prefix',bad)
# repeat/new
rep_u=new_u=both=0; rep_a=new_a=0; rep_hit_o=new_hit_o=rep_hit_l=new_hit_l=0; newonly_missed=0
buyers=[u for u in users if truth.get(u)]
for u in buyers:
    t=truth[u]; r={i for i in t if i in history[u]}; n=t-r
    rep_u+=bool(r); new_u+=bool(n); both+=bool(r and n); rep_a+=len(r); new_a+=len(n)
    so,sl=set(ours[u]),set(lb[u])
    rep_hit_o+=len(r&so); rep_hit_l+=len(r&sl); new_hit_o+=len(n&so); new_hit_l+=len(n&sl)
    if n and not r and not (n&so): newonly_missed+=1
print('buyers',len(buyers),'repeat buyers',rep_u,'new buyers',new_u,'both',both)
print('repeat assets',rep_a,'new assets',new_a)
print('repeat hits ours/LB',rep_hit_o,rep_hit_l,' new hits ours/LB',new_hit_o,new_hit_l)
print('new-only buyers missed by hybrid',newonly_missed)
buyer_counts=Counter(i for c in history.values() for i in c)
print('new purchases to assets with >=5 earlier buyers',sum(1 for u in buyers for i in truth[u]-set(history[u]) if buyer_counts[i]>=5),'of',new_a)
big=[u for u in users if len(history[u])>=10]; print('clients with >=10 held assets',len(big))
print('new-buyers among them',sum(1 for u in big if truth.get(u,set())-set(history[u])))
nb=[u for u in users if truth.get(u,set())-set(history[u])]; print('clients with a new purchase',len(nb),'of which >=10 held',sum(1 for u in nb if len(history[u])>=10))
no_slot=sum(1 for u in buyers if (truth[u]-set(history[u])) and not (truth[u]-set(history[u])) & set(ours[u]) and not any(i in history[u] for i in truth[u]) and len(history[u])>=10)
print('new-only missed with no free slot',no_slot)
ex=[u for u in users if u.startswith('A3077B51')]
for u in ex:
    n=truth.get(u,set())-set(history[u]); print('example client held',len(history[u]),'new bought',len(n),[buyer_counts[i] for i in n], 'cat', [assets[i].get('assetCategory') for i in n])
