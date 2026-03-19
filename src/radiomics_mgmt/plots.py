from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import RocCurveDisplay, roc_curve


def plot_auc_dumbbell(labels: Sequence[str], starts: Sequence[float], ends: Sequence[float], output_path: str | Path) -> None:
    labels = list(labels)
    starts = np.asarray(starts)
    ends = np.asarray(ends)
    y = np.arange(len(labels))

    plt.figure(figsize=(6.5, 3.8))
    plt.hlines(y, starts, ends, linewidth=3, alpha=0.7)
    plt.scatter(starts, y, s=140, zorder=3, label='Initial model')
    plt.scatter(ends, y, s=180, zorder=4, label='Improved model')
    for i, (a, b) in enumerate(zip(starts, ends)):
        plt.text((a + b) / 2, i + 0.06, f'+{b - a:.2f}', ha='center', va='bottom', fontsize=10)
    plt.yticks(y, labels)
    plt.xlabel('AUC (test set)')
    plt.title('Incremental AUC gains across modeling strategies')
    plt.legend(loc='lower right')
    plt.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()


def plot_roc_curves(y_true: np.ndarray, probabilities: dict[str, np.ndarray], output_path: str | Path) -> None:
    plt.figure(figsize=(6, 5))
    for name, proba in probabilities.items():
        fpr, tpr, _ = roc_curve(y_true, proba)
        RocCurveDisplay(fpr=fpr, tpr=tpr, estimator_name=name).plot(ax=plt.gca())
    plt.plot([0, 1], [0, 1], linestyle='--', linewidth=1)
    plt.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
