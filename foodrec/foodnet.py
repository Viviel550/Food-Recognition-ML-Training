"""Własny model: sieć konwolucyjna uczona od zera (bez pretrenowanych wag) do klasyfikacji dań.

Rdzeń ResNet-podobny + jedna głowica klasyfikacyjna (softmax, entropia krzyżowa z wygładzaniem etykiet).

`FoodNetEstimator` jest estymatorem zgodnym z API scikit-learn (BaseEstimator, fit/predict/predict_proba).
"""

from __future__ import annotations

import copy
import math
import time

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.base import BaseEstimator
from torch import nn

# ----------------------------------------------------------------------------
# Architektura
# ----------------------------------------------------------------------------


class ResBlock(nn.Module):
    """Blok rezydualny: conv3x3-BN-ReLU-conv3x3-BN + połączenie skrótowe."""

    def __init__(self, c_in: int, c_out: int, stride: int):
        super().__init__()
        self.conv1 = nn.Conv2d(c_in, c_out, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(c_out)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(c_out)
        self.short = None
        if stride != 1 or c_in != c_out:
            self.short = nn.Sequential(
                nn.Conv2d(c_in, c_out, 1, stride, bias=False), nn.BatchNorm2d(c_out)
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + (x if self.short is None else self.short(x)))


class FoodNet(nn.Module):
    def __init__(self, n_dishes: int, width: int = 32, dropout: float = 0.3):
        super().__init__()
        w = width
        layers = [
            nn.Conv2d(3, w, 3, 2, 1, bias=False),
            nn.BatchNorm2d(w),
            nn.ReLU(inplace=True),
        ]
        c = w
        for c_out, stride in [(w, 1), (2 * w, 2), (4 * w, 2), (8 * w, 2)]:
            layers += [ResBlock(c, c_out, stride), ResBlock(c_out, c_out, 1)]
            c = c_out
        self.features = nn.Sequential(*layers)
        self.neck = nn.Sequential(
            nn.Linear(c, c), nn.ReLU(inplace=True), nn.Dropout(dropout)
        )
        self.dish_head = nn.Linear(c, n_dishes)

    def forward(self, x):
        h = self.neck(self.features(x).mean(dim=(2, 3)))
        return self.dish_head(h)


# ----------------------------------------------------------------------------
# Augmentacja (na tensorach, wsadowo): skala, obrót, odbicie, przesunięcie, jasność/kontrast
# ----------------------------------------------------------------------------


def augment(x: torch.Tensor) -> torch.Tensor:
    B, dev = x.shape[0], x.device
    s = torch.empty(B, device=dev).uniform_(0.7, 1.0)
    ang = torch.empty(B, device=dev).uniform_(-0.17, 0.17)
    flip = (torch.rand(B, device=dev) < 0.5).float() * 2 - 1
    tx = (torch.rand(B, device=dev) * 2 - 1) * (1 - s)
    ty = (torch.rand(B, device=dev) * 2 - 1) * (1 - s)
    cos, sin = torch.cos(ang) * s, torch.sin(ang) * s
    theta = torch.stack(
        [torch.stack([cos * flip, -sin, tx], 1), torch.stack([sin * flip, cos, ty], 1)],
        1,
    )
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    x = F.grid_sample(x, grid, padding_mode="reflection", align_corners=False)
    contrast = torch.empty(B, 1, 1, 1, device=dev).uniform_(0.8, 1.2)
    bright = torch.empty(B, 1, 1, 1, device=dev).uniform_(-0.15, 0.15)
    return x * contrast + bright


# ----------------------------------------------------------------------------
# Estymator zgodny ze scikit-learn
# ----------------------------------------------------------------------------


class FoodNetEstimator(BaseEstimator):
    """Sieć CNN trenowana od zera do klasyfikacji dań.

    fit(X, y, eval_set=None)
        X : uint8 (N, H, W, 3); może być też obiektem z `__len__` i `__getitem__` (np. data.IndexedArray)
        y : etykiety dań, liczby całkowite (N,)
        eval_set : krotka (X_val, y_val) – do wczesnego zatrzymania i wyboru najlepszej epoki.
    """

    def __init__(
        self,
        width: int = 32,
        epochs: int = 30,
        batch_size: int = 64,
        lr: float = 2e-3,
        weight_decay: float = 5e-2,
        dropout: float = 0.3,
        label_smoothing: float = 0.1,
        patience: int = 6,
        device: str | None = None,
        random_state: int = 42,
        verbose: bool = True,
    ):
        self.width = width
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.weight_decay = weight_decay
        self.dropout = dropout
        self.label_smoothing = label_smoothing
        self.patience = patience
        self.device = device
        self.random_state = random_state
        self.verbose = verbose

    # --- pomocnicze -------------------------------------------------------
    def _dev(self) -> torch.device:
        return torch.device(
            self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        )

    @staticmethod
    def _tensor(xb: np.ndarray, dev) -> torch.Tensor:
        t = (
            torch.from_numpy(np.ascontiguousarray(xb))
            .to(dev)
            .permute(0, 3, 1, 2)
            .float()
        )
        return t / 127.5 - 1.0

    @torch.no_grad()
    def _forward(self, X, batch_size: int = 128) -> torch.Tensor:
        dev = self._dev()
        self.model_.to(dev).eval()
        outs = []
        for i in range(0, len(X), batch_size):
            outs.append(
                self.model_(self._tensor(X[i : i + batch_size], dev)).float().cpu()
            )
        return torch.cat(outs) if outs else torch.empty(0, len(self.classes_))

    def __getstate__(self):
        state = self.__dict__.copy()
        if "model_" in state:
            state["model_"] = self.model_.to("cpu")
        return state

    # --- uczenie ----------------------------------------------------------
    def fit(self, X, y, eval_set=None):
        torch.manual_seed(self.random_state)
        rng = np.random.default_rng(self.random_state)
        dev = self._dev()

        y_t = torch.as_tensor(np.asarray(y), dtype=torch.long)
        n_dishes = int(y_t.max()) + 1
        self.classes_ = np.arange(n_dishes)
        self.model_ = FoodNet(n_dishes, self.width, self.dropout).to(dev)
        y_val = (
            torch.as_tensor(np.asarray(eval_set[1]), dtype=torch.long)
            if eval_set is not None
            else None
        )

        n = len(X)
        steps = math.ceil(n / self.batch_size)
        opt = torch.optim.AdamW(
            self.model_.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )
        sched = torch.optim.lr_scheduler.OneCycleLR(
            opt, max_lr=self.lr, total_steps=self.epochs * steps
        )
        use_amp = dev.type == "cuda"
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

        self.history_, best_loss, best_state, bad, best_ep = [], np.inf, None, 0, 0
        for ep in range(self.epochs):
            t0 = time.time()
            self.model_.train()
            perm = rng.permutation(n)
            run = 0.0
            for i in range(steps):
                idx = perm[i * self.batch_size : (i + 1) * self.batch_size]
                if len(idx) < 2:
                    continue
                xb = augment(self._tensor(X[idx], dev))
                yb = y_t[idx].to(dev)
                with torch.autocast(device_type=dev.type, enabled=use_amp):
                    loss = F.cross_entropy(
                        self.model_(xb), yb, label_smoothing=self.label_smoothing
                    )
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                sched.step()
                run += float(loss)
            rec = {"epoch": ep + 1, "train_loss": run / steps}

            if eval_set is not None:
                logits = self._forward(eval_set[0])
                rec["val_loss"] = float(
                    F.cross_entropy(logits, y_val)
                )  # bez wygładzania etykiet
                rec["val_dish_acc"] = float((logits.argmax(1) == y_val).float().mean())
                crit = rec["val_loss"]
            else:
                crit = rec["train_loss"]
            self.history_.append(rec)
            if self.verbose:
                print(
                    "  ".join(
                        f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
                        for k, v in rec.items()
                    )
                    + f"  ({time.time() - t0:.0f}s)",
                    flush=True,
                )

            if crit < best_loss - 1e-4:
                best_loss, bad, best_ep = crit, 0, ep + 1
                best_state = copy.deepcopy(self.model_.state_dict())
            else:
                bad += 1
                if bad >= self.patience:
                    if self.verbose:
                        print(f"Wczesne zatrzymanie po epoce {ep + 1}")
                    break

        self.best_epoch_ = best_ep if best_ep else len(self.history_)
        if best_state is not None:
            self.model_.load_state_dict(best_state)
        self.model_.to("cpu")
        return self

    # --- predykcja ---------------------------------------------------------
    def predict_proba(self, X) -> np.ndarray:
        """Prawdopodobieństwa dań (N, liczba_dań)."""
        return F.softmax(self._forward(X), dim=1).numpy()

    def predict(self, X) -> np.ndarray:
        return self.predict_proba(X).argmax(axis=1)
