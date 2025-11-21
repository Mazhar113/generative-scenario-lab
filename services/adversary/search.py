# Toy adversary: creates a small set of perturbed metadata scenarios
import json
from pathlib import Path

def run_adversary(base_scenario: dict, out_dir: Path):
    out_dir = Path(out_dir)
    adv_dir = out_dir / 'adversary'
    adv_dir.mkdir(parents=True, exist_ok=True)
    seeds = [1,2,3]
    produced = []
    for s in seeds:
        cand = dict(base_scenario)
        cand['seed'] = s
        cand['days'] = int(base_scenario.get('days',30) * (1 + 0.2*s))
        p = adv_dir / f'scenario_seed_{s}.json'
        json.dump(cand, open(p,'w'))
        produced.append(str(p))
    return adv_dir

if __name__ == '__main__':
    run_adversary({'scenario':'drought','days':30}, Path('./data/sims/demo'))
