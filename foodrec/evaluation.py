"""Metryki i wizualizacje (matplotlib) – działają na gotowych predykcjach."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    top_k_accuracy_score,
)


def dish_metrics(y, proba, ks=(3, 5)) -> dict:
    """Metryki klasyfikacji wieloklasowej: accuracy, balanced accuracy, macro/weighted F1, top-k."""
    pred = proba.argmax(axis=1)
    out = {
        "accuracy": accuracy_score(y, pred),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "macro_f1": f1_score(y, pred, average="macro", zero_division=0),
        "weighted_f1": f1_score(y, pred, average="weighted", zero_division=0),
    }
    for k in ks:
        if k < proba.shape[1]:
            out[f"top{k}_accuracy"] = top_k_accuracy_score(
                y, proba, k=k, labels=np.arange(proba.shape[1])
            )
    return out


# ----------------------------------------------------------------------------
# Wykresy
# ----------------------------------------------------------------------------


def plot_history(history: list[dict], path: Path) -> None:
    ep = [h["epoch"] for h in history]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    ax[0].plot(ep, [h["train_loss"] for h in history], label="train")
    if "val_loss" in history[0]:
        ax[0].plot(ep, [h["val_loss"] for h in history], label="val")
    ax[0].set_xlabel("epoka")
    ax[0].set_ylabel("strata")
    ax[0].legend()
    if "val_dish_acc" in history[0]:
        ax[1].plot(ep, [h["val_dish_acc"] for h in history])
        ax[1].set_xlabel("epoka")
        ax[1].set_ylabel("accuracy dania (val)")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close(fig)


def plot_confusion(y, pred, classes, path: Path, top: int = 20) -> None:
    order = np.argsort(-np.bincount(y, minlength=len(classes)))[:top]
    cm = confusion_matrix(y, pred, labels=order, normalize="true")
    fig, ax = plt.subplots(figsize=(9, 8))
    ConfusionMatrixDisplay(cm, display_labels=[classes[i] for i in order]).plot(
        ax=ax, xticks_rotation=90, colorbar=False, values_format=".1f"
    )
    ax.set_title(f"Macierz pomyłek – {top} najczęstszych dań (znormalizowana)")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close(fig)
