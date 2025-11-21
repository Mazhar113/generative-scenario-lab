# Toy simulator/agent runner. It "scores" scenarios and returns simple metrics.
import json
from pathlib import Path

def run_eval(scenarios_dir: Path, agent_path: str, out_dir: Path):
    scenarios_dir = Path(scenarios_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # find metadata.json
    meta = scenarios_dir / 'metadata.json'
    if not meta.exists():
        return {'error':'no metadata found'}
    d = json.load(open(meta))
    days = int(d.get('cond',{}).get('days',30))
    # fake reward: higher days => lower reward
    baseline = 100.0
    reward = baseline - days * 0.8
    result = {
        'scenario': str(scenarios_dir.name),
        'days': days,
        'mean_reward': reward,
        'failed': reward < 50
    }
    out_file = out_dir / f'result_{scenarios_dir.name}.json'
    json.dump(result, open(out_file,'w'))
    return result

if __name__ == '__main__':
    print(run_eval('./data/sims/demo','./models/agent/demo_agent.pt','./results'))
