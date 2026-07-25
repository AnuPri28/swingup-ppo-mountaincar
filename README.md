# SwingUp: PPO Agent for MountainCarContinuous-v0

**ML Final Project — Deep-Learning in Robotics and Intelligent Transportation Systems**  
Alpen-Adria-Universität Klagenfurt

---

## What this project does

Trains a Proximal Policy Optimization (PPO) agent from scratch to solve the
`MountainCarContinuous-v0` environment. A car in a valley must swing back and
forth to build momentum and reach a flag on a hill.

Built entirely without Stable-Baselines3 — the neural network, PPO loss,
rollout buffer, and GAE computation are all written by hand in PyTorch.

---

## Project structure

```
final_project/
├── README.md                          ← this file
├── requirements.txt                   ← Python dependencies
├── SwingUp_PPO_MountainCar.ipynb      ← main Colab notebook (all code)
├── checkpoints/
│   ├── best_model.pth                 ← saved weights (best episode reward)
│   └── final_model.pth                ← saved weights (end of training)
├── results/
│   └── training_results.png           ← reward curve + loss plots
├── videos/
│   ├── swingup-episode-0.mp4          ← recorded episode 1
│   ├── swingup-episode-1.mp4          ← recorded episode 2
│   ├── swingup-episode-2.mp4          ← recorded episode 3
│   ├── swingup-episode-3.mp4          ← recorded episode 4
│   └── swingup-episode-4.mp4          ← recorded episode 5
└── presentation/
    └── SwingUp_PPO_Presentation.pptx  ← project slides
```

---

## Environment

| Item | Value |
|------|-------|
| Environment | `MountainCarContinuous-v0` (Gymnasium) |
| Observation | `[position, velocity]` — shape (2,) |
| Action | Engine force `[−1.0, +1.0]` — shape (1,) |
| Reward | `−0.001 × action²` per step + `+100` at flag |
| Episode ends | Flag reached OR 999 steps elapsed |
| Solved when | Mean reward ≥ 90 over last 10 episodes |

---

## Algorithm: PPO (Proximal Policy Optimization)

| Hyperparameter | Value |
|----------------|-------|
| Learning rate | 3 × 10⁻⁴ |
| Discount γ | 0.99 |
| GAE λ | 0.95 |
| PPO clip ε | 0.2 |
| Value coefficient | 0.5 |
| Entropy coefficient | 0.02 |
| Horizon (steps/rollout) | 2 048 |
| Epochs per update | 10 |
| Batch size | 64 |
| Gradient clip norm | 0.5 |
| Total timesteps | 500 000 |

**Network architecture:**

```
Input (2)
  → Linear(2 → 64) → Tanh
  → Linear(64 → 64) → Tanh
       ↓                    ↓
  Actor head           Critic head
  Linear(64 → 1)       Linear(64 → 1)
  + log_std param      → V(s)
  → Normal(μ, σ)
  → sample action
```

---

## How to run

### Option A — Google Colab (recommended)

1. Upload `SwingUp_PPO_MountainCar.ipynb` to [colab.research.google.com](https://colab.research.google.com)
2. Set runtime to **GPU** (Runtime → Change runtime type → T4 GPU)
3. Run all cells in order (Cell 1 → Cell 11)
4. After Cell 1 installs packages, go to **Runtime → Restart session**, then continue
5. Training (Cell 8) takes approximately **10–15 minutes** on a T4 GPU
6. Download `checkpoints/best_model.pth` and the `videos/` folder before closing Colab

### Option B — Local Python environment

**Step 1: Install dependencies**

```bash
pip install -r requirements.txt
```

**Step 2: Install system packages (Linux/Mac)**

```bash
# For video recording
sudo apt-get install xvfb ffmpeg        # Linux
brew install ffmpeg                      # Mac
pip install pyvirtualdisplay
```

**Step 3: Run training**

Open the notebook in JupyterLab or Jupyter Notebook and run all cells, or
extract the training code from the notebook cells into `train.py`.

```bash
jupyter notebook SwingUp_PPO_MountainCar.ipynb
```

**Step 4: Load and evaluate saved model**

The best trained model is saved at `checkpoints/best_model.pth`.
Cell 10 of the notebook loads it and runs 5 deterministic evaluation episodes.

---

## What each notebook cell does

| Cell | Purpose |
|------|---------|
| 1 | Install packages (run once, then restart runtime) |
| 2 | Explore the environment — print obs/action/reward |
| 3 | Build the Actor-Critic neural network |
| 4 | Set all hyperparameters |
| 5 | GAE (Generalised Advantage Estimation) function |
| 6 | PPO loss and update function |
| 7 | Rollout buffer — collects 2048 steps of experience |
| 8 | Main training loop — runs for 500 000 timesteps |
| 9 | Plot reward curve, losses, and entropy |
| 10 | Record 5 evaluation episodes as MP4 video |
| 11 | Live demo — render one episode frame by frame |
| 12 | Improvement suggestions |

---

## Expected results

- Training time: ~10–15 minutes on Colab T4 GPU
- Episodes to solve: typically 200–400 episodes
- Final reward: ≥ 90 (solved threshold)
- The agent learns to swing the car left and right to build momentum

---

## Dependencies

See `requirements.txt`. Main packages:

- `gymnasium[classic-control]` — the MountainCar environment
- `torch` — neural network and training
- `numpy` — numerical operations
- `matplotlib` — plotting the reward curve
- `pyvirtualdisplay` — virtual screen for video rendering in Colab

---

## Notes

- The model is **not using Stable-Baselines3** — all PPO logic is implemented
  from scratch in PyTorch
- At test time, the agent uses `dist.mean` (deterministic) rather than
  `dist.sample()` (stochastic) for more consistent results
- If training stalls near reward 0 for more than 100 updates, try increasing
  `ENT_COEF` from `0.02` to `0.05` to encourage more exploration
