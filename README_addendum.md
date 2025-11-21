# Adversary Training Addendum
This repo now includes a minimal PPO adversary implementation and a train script at:
- services/adversary/ppo_adversary.py
- services/adversary/train_adversary.py

Quick train (CPU-friendly toy):
```bash
python services/adversary/train_adversary.py
```

This will create a checkpoint at `models/adversary/ppo_adversary.pt`.

Use the checkpoint with your adversary service or integrate it into `demo/run_demo.py`.
