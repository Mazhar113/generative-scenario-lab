# Batch evaluation runner: runs the demo pipeline repeatedly under baseline and adversarial modes,
# aggregates results, and writes CSV / JSON summaries.
import subprocess, json, os, csv, time
from pathlib import Path
import random

ROOT = Path(__file__).resolve().parents[3]
DEMO = ROOT / 'demo' / 'run_demo.py'
RESULTS = ROOT / 'results'
RESULTS.mkdir(exist_ok=True)

def run_once(scenario='drought', days=30, use_adv=False, seed=None):
    cmd = ['python', str(DEMO), '--scenario', scenario, '--days', str(days)]
    env = os.environ.copy()
    # set seed as env so demo/adversary can pick it up if needed
    if seed is not None:
        env['SCENARIO_SEED'] = str(seed)
    # If not using adversary, create dummy empty checkpoint to force skip
    if not use_adv:
        ckpt = ROOT / 'models' / 'adversary' / 'ppo_adversary.pt'
        tmp_ckpt = ROOT / 'models' / 'adversary' / 'ppo_adversary.disabled'
        if ckpt.exists():
            ckpt.rename(tmp_ckpt)
    try:
        p = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=30)
        out = p.stdout + '\n' + p.stderr
    except Exception as e:
        out = f'ERROR: {e}'
    finally:
        # restore ckpt if was moved
        if not use_adv and tmp_ckpt.exists():
            tmp_ckpt.rename(ckpt)
    # Read result file if present
    sim_dir = ROOT / 'data' / 'sims' / f"{scenario}_{days}d"
    result_file = ROOT / 'results' / f'result_{sim_dir.name}.json'
    if result_file.exists():
        res = json.load(open(result_file))
    else:
        res = {'error': 'no result', 'stdout': out[:1000]}
    return res, out

def batch_run(n=20, scenario='drought', base_days=30):
    rows = []
    for i in range(n):
        seed = random.randint(0, 2**31-1)
        # baseline
        res_base, out_base = run_once(scenario=scenario, days=base_days, use_adv=False, seed=seed)
        # adversarial (if adversary exists, demo will use it)
        res_adv, out_adv = run_once(scenario=scenario, days=base_days, use_adv=True, seed=seed)
        rows.append({'seed': seed, 'baseline': res_base, 'adversarial': res_adv})
        print(f'Iter {i+1}/{n} seed={seed} baseline_reward={res_base.get("mean_reward")} adv_reward={res_adv.get("mean_reward")}')
    # aggregate summary
    summary = {'n': n, 'scenario': scenario, 'base_days': base_days, 'rows': rows}
    summary_path = RESULTS / 'batch_summary.json'
    json.dump(summary, open(summary_path, 'w'), indent=2)
    # write CSV
    csv_path = RESULTS / 'batch_summary.csv'
    with open(csv_path, 'w', newline='') as cf:
        writer = csv.writer(cf)
        writer.writerow(['seed','baseline_mean_reward','baseline_failed','adv_mean_reward','adv_failed'])
        for r in rows:
            b = r['baseline']
            a = r['adversarial']
            writer.writerow([r['seed'], b.get('mean_reward'), b.get('failed'), a.get('mean_reward'), a.get('failed')])
    print('Wrote batch summary to', summary_path, csv_path)

if __name__ == '__main__':
    batch_run(n=10, scenario='drought', base_days=30)
