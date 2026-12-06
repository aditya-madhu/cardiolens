"""Render the README's measured evaluation figure from the frozen JSON report."""
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
report = json.loads((ROOT / "artifacts/report.json").read_text())
navy, teal, coral, blue, muted = "#10243a", "#008c82", "#e47c68", "#6c8ca5", "#687a8d"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
    "text.color": navy, "axes.labelcolor": muted, "xtick.color": muted,
    "ytick.color": muted, "axes.edgecolor": "#dce4eb", "axes.spines.top": False,
    "axes.spines.right": False, "figure.facecolor": "#f6f8fb", "axes.facecolor": "#f6f8fb"})
fig = plt.figure(figsize=(15, 8.7), dpi=150)
fig.text(.065, .94, "CARDIOLENS  /  EVALUATION", color=teal, fontsize=11, weight="bold")
fig.text(.065, .888, "Performance on synthetic data", fontsize=25, weight="bold")
fig.text(.065, .85, "10,000 untouched test records · Model selected using a separate validation set", fontsize=12, color=muted)
m = report["selected"]["test_metrics"]
for x, value, title in [(.065, f"{m['roc_auc']:.3f}", "ROC-AUC"),
                        (.29, f"{m['accuracy']:.2%}", "ACCURACY"),
                        (.515, f"{m['recall']:.2%}", "RECALL"),
                        (.74, f"{m['brier']:.4f}", "BRIER SCORE")]:
    fig.text(x, .763, value, fontsize=28, weight="bold", color=navy)
    fig.text(x, .727, title, fontsize=9, color=muted, weight="bold")
ax1 = fig.add_axes([.075, .17, .39, .46])
for row, color in zip(report["models"], [teal, blue, coral]):
    curve = row["curves"]["roc"]
    name = {"logistic": "Logistic regression", "random_forest": "Random forest", "gradient_boosting": "Gradient boosting"}[row["key"]]
    ax1.plot(curve["fpr"], curve["tpr"], color=color, lw=2.1,
             label=f"{name}  {row['test_metrics']['roc_auc']:.3f}")
ax1.plot([0, 1], [0, 1], ls="--", color="#b9c5ce", lw=1.2)
ax1.set(xlim=(0, 1), ylim=(0, 1.02), xlabel="False positive rate", ylabel="True positive rate")
ax1.set_title("Candidate models", fontsize=14, loc="left", pad=16, weight="bold")
ax1.grid(alpha=.22)
ax1.legend(loc="lower right", fontsize=9, frameon=False)
ax2 = fig.add_axes([.60, .28, .34, .34])
rows = report["feature_sets"]
labels = ["Lifestyle +\nbasic demographics", "Clinical +\nheart-rate summaries", "All 25 inputs"]
values = [r["test_metrics"]["roc_auc"] for r in rows]
bars = ax2.barh(labels, values, height=.52, color=[blue, coral, teal])
ax2.invert_yaxis()
ax2.set(xlim=(0, 1), xlabel="Test ROC-AUC")
ax2.set_title("How feature groups compare", fontsize=14, loc="left", pad=21, weight="bold")
ax2.set_axisbelow(True)
ax2.grid(axis="x", alpha=.22)
ax2.spines["left"].set_visible(False)
ax2.tick_params(axis="y", length=0, labelsize=10)
for bar, value in zip(bars, values):
    ax2.text(value+.016, bar.get_y()+bar.get_height()/2, f"{value:.3f}", va="center", fontsize=11, weight="bold")
fig.text(.60, .17, "Same model family, partitions, and calibration method.\nCombined also includes history and socioeconomic inputs.", fontsize=9, color=muted, linespacing=1.6)
fig.text(.065, .081, "Selected model: logistic regression with sigmoid calibration. Threshold: 0.50.", fontsize=10, color=navy)
fig.text(.065, .05, "These results describe the generated dataset label and do not establish accuracy on real patients.", fontsize=10, color=muted)
out = ROOT / "docs/images/evaluation.png"
out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out, facecolor=fig.get_facecolor(), dpi=150)
plt.close(fig)
print(out)
