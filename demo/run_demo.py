#!/usr/bin/env python3
"""Demo script: runs a tiny end-to-end flow using toy modules."""
import argparse, os, json, shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
SIMS = DATA / 'sims'
RESULTS = ROOT / 'results'

os.makedirs(SIMS, exist_ok=True)
os.makedirs(RESULTS, exist_ok=True)

# Import local modules (toy implementations)
from services.diffusion.sample import sample as diffusion_sample
from services.llm.expand import generate_report
from services.simulator.run_eval import run_eval
from services.adversary.search import run_adversary

parser = argparse.ArgumentParser()
parser.add_argument('--scenario', default='drought')
parser.add_argument('--days', type=int, default=30)
parser.add_argument('--agent-path', default='./models/agent/demo_agent.pt')
args = parser.parse_args()

print(f"Running demo scenario={args.scenario} days={args.days}")

# 1) Diffusion sample (toy)
out_dir = SIMS / f"{args.scenario}_{args.days}d"
out_dir.mkdir(parents=True, exist_ok=True)
img_path, layers_path, meta_path = diffusion_sample({'scenario': args.scenario, 'days': args.days}, out_dir)

# 2) LLM narrative
report_path = out_dir / 'scenario_report.md'
report_text = generate_report(title=f"{args.scenario} {args.days}d", metadata=json.load(open(meta_path)))
report_path.write_text(report_text)
print(f"Wrote narrative to {report_path}")

# 3) Adversarial search (toy)
adv_path = run_adversary(base_scenario={'scenario': args.scenario, 'days': args.days}, out_dir=out_dir)
print(f"Adversary produced scenarios at {adv_path}")

# 4) Simulator / agent rollouts
results = run_eval(scenarios_dir=out_dir, agent_path=args.agent_path, out_dir=RESULTS)
print("Demo finished. Results:")
print(results)
