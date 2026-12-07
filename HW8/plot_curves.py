import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt

run_dir = Path(sys.argv[1] if len(sys.argv) > 1 else r"runs\reference")
base = json.loads((run_dir / "history_baseline.json").read_text())
aug = json.loads((run_dir / "history_augmented.json").read_text())

n1, n2 = len(base["train_loss"]), len(aug["train_loss"])
e1 = list(range(1, n1 + 1))
e2 = list(range(n1 + 1, n1 + n2 + 1))

fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
for ax, key, title in [
    (axes[0], "loss", "Loss"),
    (axes[1], "accuracy", "Accuracy"),
]:
    ax.plot(e1, base[f"train_{key}"], "o-", color="#1f77b4", label="train (baseline)")
    ax.plot(e1, base[f"evaluation_{key}"], "o--", color="#1f77b4", alpha=0.6, label="eval (baseline)")
    ax.plot(e2, aug[f"train_{key}"], "s-", color="#d95f02", label="train (augmented)")
    ax.plot(e2, aug[f"evaluation_{key}"], "s--", color="#d95f02", alpha=0.6, label="eval (augmented)")
    ax.axvline(n1 + 0.5, color="gray", linestyle=":")
    ax.set_title(title)
    ax.set_xlabel("epoch")
    ax.grid(alpha=0.3)
axes[0].legend(fontsize=8)
fig.suptitle("Curly vs straight hair: baseline (epochs 1-10) then augmentation (11-20)")
fig.tight_layout()
fig.savefig("training_curves.png", dpi=150)
print("saved training_curves.png")