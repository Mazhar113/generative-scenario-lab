# Generative Scenario Planning & "What-If" Synthesis — Demo Repo

This is a lightweight toy demo of a full system for generating scenarios (toy diffusion), expanding narratives (toy LLM), adversarial scenario generation, and running a simulator/agent evaluation.

## Quickstart (CPU-only)
1. Create a Python virtualenv and install requirements:
   ```bash
   python -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   ```
2. Run the demo:
   ```bash
   python demo/run_demo.py --scenario drought --days 30
   ```
3. Inspect outputs under `data/sims/` and `results/`.


See README_addendum.md for adversary training details.


Batch evaluation script added: services/evaluator/batch_eval.py
Run with: python services/evaluator/batch_eval.py
