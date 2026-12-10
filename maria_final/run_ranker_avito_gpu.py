"""Supplied AVITO LLM Ranker on research-gpu (RTX 3080 Ti) with the local Qwen3-1.7B checkpoint.

Usage (on the server):
    cd ~ && nohup ~/qwen3-1.7b/.venv/bin/python run_ranker_avito_gpu.py > ranker.log 2>&1 &
    tail -f ranker.log          # Ctrl+C stops watching, not the run

Inputs: ~/FAR_Trans_AVITO_Final.zip (official package) if present; otherwise the package files are rebuilt from
the public course repository and checked against the package SHA-256. FAR-Trans: ~/FAR-Trans.zip if present,
otherwise downloaded from the University of Glasgow. Every file is checked against the official SHA-256 values.
"""
import hashlib, json, os, shutil, subprocess, sys, time, urllib.request, zipfile
from pathlib import Path

HOME = Path.home(); W = HOME / 'avito_ranker'; W.mkdir(exist_ok=True); os.chdir(W)
MODEL = HOME / 'qwen3-1.7b' / 'model'
REV = '70d244cc86ccca08cf5af4e1e306ecf908b1ad5e'
def log(*a): print(*a, flush=True)
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()

P = W / 'FAR_Trans_AVITO_Final'
WANT = {'far_trans_llm_baselines/ranker.py': '7c6b81794f7da10aab053074d86525b63d64aef10a08ff54ff5b6b8fa5de9f24',
        'far_trans_llm_baselines/runtime.py': 'b807167090355b342bcab54bf39fed6c5a40bf7b74ffd7f1027768490333e5fd',
        'far_trans_llm_baselines/data_adapter.py': '54bab0b40873468960b5f6dd1edd973527ef6198455382881430d3bc103c7b93',
        'far_trans_starter/starter.py': 'c19b21adeb824737d09835fb5b8818e2d310fee83e5af909eaf8897ea1705b24',
        'far_trans_starter/extensions.py': 'c80ddbe27846d2f0ca49ce4a66365f4951db2a226b141f5ce1b3b3fdc94114a9'}
USERS_SHA = '89f73dce48e55e87cc897e741ea64c7cab9bce92fffe1514626fd3494d0a5f62'
DATA_SHA = {'transactions.csv': '358871fa1311a802799df86e56c3d633513566965b01412d058e0f8fbe6cd54b',
            'asset_information.csv': '33f9897b14087068fba53a0bc9e24a0031b096bd3ad3e977e534153f29b7a590',
            'customer_information.csv': 'c4ad52ebca90e32bf3df5eb64f362b7a3437b77d978b22627cc46927fe7064af',
            'close_prices.csv': '6ba1fe8390b31dfb3ab4e3e824910f9e8da4684cb6074cdb82eb6422a323656d'}

# 1. Package
pkg_zip = HOME / 'FAR_Trans_AVITO_Final.zip'
if pkg_zip.exists():
    if P.exists(): shutil.rmtree(P)
    zipfile.ZipFile(pkg_zip).extractall(W); log('package: unpacked from', pkg_zip)
else:
    log('package zip not found: rebuilding the package files from the public course repository')
    if not (W / 'RecSys-LLMs').exists():
        subprocess.run('git clone -q https://github.com/dryjins/RecSys-LLMs && cd RecSys-LLMs && git checkout -q 97a6d453ef4de83f18ee2587e2e39b72f3663539', shell=True, check=True)
    R = W / 'RecSys-LLMs/project'
    (P / 'far_trans_llm_baselines').mkdir(parents=True, exist_ok=True); (P / 'far_trans_starter').mkdir(exist_ok=True)
    for s, t in [('far-trans-llm/ranker.py', 'far_trans_llm_baselines/ranker.py'), ('far-trans-llm/runtime.py', 'far_trans_llm_baselines/runtime.py'),
                 ('far-trans/starter.py', 'far_trans_starter/starter.py'), ('far-trans/extensions.py', 'far_trans_starter/extensions.py')]:
        shutil.copy(R / s, P / t)
    s = (R / 'far-trans-llm/data_adapter.py').read_text()
    s = s.replace("parent.parent / 'far-trans')", "parent.parent / 'far_trans_starter')")
    s = s.replace("    parser.add_argument('--max-users', type=int, default=100)\n", "    parser.add_argument('--max-users', type=int, default=100)\n    parser.add_argument('--users-file', type=Path, help='Use this ordered user list instead of --max-users')\n")
    s = s.replace("    users = starter.select_users(profiles, history, 'warm', args.max_users, None)\n", "    users = starter.select_users(profiles, history, 'warm', args.max_users,\n                                 getattr(args, 'users_file', None))\n    if not users or any(not history.get(uid) for uid in users):\n        raise ValueError('Evaluation requires a nonempty list of warm users')\n")
    (P / 'far_trans_llm_baselines/data_adapter.py').write_text(s)
for f, h in WANT.items():
    assert sha(P / f) == h, f'package file differs: {f}'
log('package files: SHA-256 identical to the AVITO package')

# 2. Data
D = W / 'FAR-Trans'
if not all((D / f).exists() for f in DATA_SHA):
    z = HOME / 'FAR-Trans.zip'
    if not z.exists():
        urllib.request.urlretrieve('https://researchdata.gla.ac.uk/1658/1/FAR-Trans.zip', W / 'FAR-Trans.zip'); z = W / 'FAR-Trans.zip'
    zipfile.ZipFile(z).extractall(W / 'raw'); D.mkdir(exist_ok=True)
    for dp, _, fs in os.walk(W / 'raw'):
        for f in fs:
            if f in DATA_SHA: shutil.copy(Path(dp) / f, D / f)
for f, h in DATA_SHA.items():
    assert sha(D / f) == h, f'data differs: {f}'
log('data: SHA-256 identical to protocol.json')

# 3. Users
if not (P / 'users.txt').exists():
    import importlib.util
    spec = importlib.util.spec_from_file_location('st', P / 'far_trans_starter/starter.py'); st = importlib.util.module_from_spec(spec); spec.loader.exec_module(st)
    _, p6, h6, *_ = st.load_data(D, '2021-06-01', 30); hw2 = set(st.select_users(p6, h6, 'warm', 100, None))
    _, p9, h9, *_ = st.load_data(D, '2021-09-01', 60); warm = st.select_users(p9, h9, 'warm', None, None)
    fkn = [u for u in warm if u not in hw2][:500]; ex = hw2 | set(fkn)
    av = sorted((u for u in warm if u not in ex), key=lambda u: (hashlib.sha256(('AVITO:42:' + u).encode()).hexdigest(), u))[:1000]
    (P / 'users.txt').write_text(''.join(u + '\n' for u in av))
assert sha(P / 'users.txt') == USERS_SHA, 'users.txt differs from the official list'
log('users.txt: official SHA-256')

# 4. Environment and model
import torch, transformers
assert torch.cuda.is_available(), 'CUDA is not available'
rev_file = MODEL / 'REVISION'
local_rev = rev_file.read_text().strip() if rev_file.exists() else None
log('GPU', torch.cuda.get_device_name(0), '| torch', torch.__version__, '| transformers', transformers.__version__, '| model revision', local_rev)
assert local_rev == REV, f'local checkpoint revision {local_rev} != {REV}'
OUT = W / 'out'; RO = OUT / 'ranker'
if RO.exists(): shutil.rmtree(RO)
RO.mkdir(parents=True)
(OUT / 'environment.json').write_text(json.dumps({'gpu': torch.cuda.get_device_name(0), 'torch': torch.__version__,
    'transformers': transformers.__version__, 'model_dir': str(MODEL), 'model_revision_file': local_rev, 'python': sys.version}, indent=1))

# 5. Supplied Ranker, package command (local checkpoint instead of a download)
cmd = [sys.executable, 'far_trans_llm_baselines/ranker.py', '--data-dir', str(D), '--output-dir', str(RO),
       '--users-file', 'users.txt', '--cutoff', '2021-09-01', '--horizon-days', '60', '--candidate-count', '50',
       '--model', str(MODEL), '--revision', REV, '--device', 'auto', '--on-invalid', 'fallback']
(OUT / 'command.txt').write_text(' '.join(cmd) + '\n')
lf = open(OUT / 'ranker_stdout.txt', 'w'); t0 = time.time()
p = subprocess.Popen(cmd, cwd=P, stdout=lf, stderr=subprocess.STDOUT); resp = RO / 'ranker_responses.jsonl'
while p.poll() is None:
    time.sleep(60); n = sum(1 for _ in open(resp)) if resp.exists() else 0; el = time.time() - t0
    log(f'RANKER {el/60:6.1f} min | users {n}/1000 | ETA ~{(el/n*(1000-n)/60) if n else -1:.0f} min')
lf.close(); wall = time.time() - t0; (OUT / 'ranker_wall_seconds.txt').write_text(f'{wall:.1f}\n')
log('RANKER_EXIT', p.returncode, 'WALL_SECONDS', round(wall, 1))
if p.returncode != 0:
    log((OUT / 'ranker_stdout.txt').read_text()[-3000:]); sys.exit(1)

# 6. Official evaluator (package zip only) and summary
if (P / 'avito_final_evaluate.py').exists():
    for m in ['llmrank', 'candidate_order_first10']:
        r = subprocess.run([sys.executable, 'avito_final_evaluate.py', '--data-dir', str(D), '--predictions', str(RO / 'predictions.csv'), '--method', m],
                           cwd=P, capture_output=True, text=True)
        (OUT / f'evaluator_{m}.txt').write_text(r.stdout + r.stderr)
m = json.loads((RO / 'metrics.json').read_text()); man = json.loads((RO / 'run_manifest.json').read_text())
summary = {k: {'ndcg_at_10': v['ndcg_at_10'], 'ndcg_at_10_nonempty': v['ndcg_at_10_nonempty']} for k, v in m.items()}
log('RESULT_JSON', json.dumps(summary))
log('RUNTIME_JSON', json.dumps(man.get('runtime', {})), 'FAILURES', len(man.get('failures', [])))
shutil.make_archive(str(HOME / 'avito_ranker_results'), 'zip', OUT)
log('DONE', HOME / 'avito_ranker_results.zip')
