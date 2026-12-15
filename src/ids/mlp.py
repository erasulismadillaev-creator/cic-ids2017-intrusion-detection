"""PyTorch residual MLP, focal / class-weighted BCE losses, and a training loop with
early stopping on validation PR-AUC + best-checkpoint restoration."""
from __future__ import annotations

import copy
import random
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class ResidualBlock(nn.Module):
    """Pre-activation residual block: x + Dropout(W2 · GELU(LN(W1 · GELU(LN(x)))))."""

    def __init__(self, dim: int, dropout: float, residual: bool = True):
        super().__init__()
        self.residual = residual
        self.norm1 = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.fc2 = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        h = self.fc1(F.gelu(self.norm1(x)))
        h = self.fc2(self.drop(F.gelu(self.norm2(h))))
        return x + self.drop(h) if self.residual else self.drop(h)


class IDSMLP(nn.Module):
    """Input projection -> N residual blocks -> bottleneck -> 1 logit.

    Hidden layers: stem (d->width), 2*n_blocks linear layers inside the residual
    blocks, and the bottleneck (width->width//4): >= 2 hidden layers for any n_blocks.
    """

    def __init__(self, n_features: int, width: int = 128, n_blocks: int = 2, dropout: float = 0.2,
                 residual: bool = True):
        super().__init__()
        self.stem = nn.Sequential(nn.Linear(n_features, width), nn.BatchNorm1d(width), nn.GELU(),
                                  nn.Dropout(dropout))
        self.blocks = nn.Sequential(*[ResidualBlock(width, dropout, residual) for _ in range(n_blocks)])
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width // 4), nn.GELU(),
                                  nn.Dropout(dropout), nn.Linear(width // 4, 1))

    def forward(self, x):
        return self.head(self.blocks(self.stem(x))).squeeze(-1)


class FocalLoss(nn.Module):
    """Binary focal loss (Lin et al., 2017) with optional positive-class weight alpha."""

    def __init__(self, gamma: float = 2.0, pos_weight: float = 1.0):
        super().__init__()
        self.gamma, self.pos_weight = gamma, pos_weight

    def forward(self, logits, y):
        bce = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
        p_t = torch.exp(-bce)
        w = torch.where(y > 0.5, torch.full_like(y, self.pos_weight), torch.ones_like(y))
        return (w * (1 - p_t) ** self.gamma * bce).mean()


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


@dataclass
class TrainConfig:
    lr: float = 1e-3
    weight_decay: float = 1e-4
    loss: str = "wbce"            # "wbce" (BCEWithLogits + pos_weight) or "focal"
    width: int = 128
    n_blocks: int = 2
    dropout: float = 0.2
    batch_size: int = 1024
    max_epochs: int = 40
    patience: int = 6
    focal_gamma: float = 2.0
    residual: bool = True         # ablation switch: skip connections on/off
    scheduler: str = "cosine"     # "cosine" (CosineAnnealingLR) or "constant"
    class_weighting: bool = True  # ablation switch: pos_weight = n_neg/n_pos vs 1


def make_loss(cfg: TrainConfig, pos_weight: float):
    if cfg.loss == "focal":
        return FocalLoss(cfg.focal_gamma, pos_weight)
    return nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight, dtype=torch.float32))


@torch.no_grad()
def predict_proba(model: nn.Module, X: np.ndarray, batch: int = 65536) -> np.ndarray:
    model.eval()
    out = []
    Xt = torch.as_tensor(X, dtype=torch.float32)
    for i in range(0, len(Xt), batch):
        out.append(torch.sigmoid(model(Xt[i:i + batch])))
    return torch.cat(out).numpy()


def train_mlp(X_tr, y_tr, X_va, y_va, cfg: TrainConfig, seed: int, verbose: bool = True):
    """Returns (best_model, history list[dict], info dict)."""
    set_seed(seed)
    Xtr = torch.as_tensor(X_tr, dtype=torch.float32)
    ytr = torch.as_tensor(y_tr, dtype=torch.float32)
    Xva = torch.as_tensor(X_va, dtype=torch.float32)
    yva_t = torch.as_tensor(y_va, dtype=torch.float32)
    pos_weight = float((len(y_tr) - y_tr.sum()) / max(y_tr.sum(), 1))  # n_neg / n_pos (train only)
    if not cfg.class_weighting:
        pos_weight = 1.0

    model = IDSMLP(X_tr.shape[1], cfg.width, cfg.n_blocks, cfg.dropout, cfg.residual)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    if cfg.scheduler == "cosine":
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.max_epochs, eta_min=cfg.lr * 0.01)
    else:
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda e: 1.0)
    loss_fn = make_loss(cfg, pos_weight)
    g = torch.Generator().manual_seed(seed)

    best_ap, best_state, best_epoch, bad = -1.0, None, -1, 0
    history = []
    t0 = time.perf_counter()
    for epoch in range(1, cfg.max_epochs + 1):
        model.train()
        perm = torch.randperm(len(Xtr), generator=g)
        tot, nb = 0.0, 0
        for i in range(0, len(perm), cfg.batch_size):
            idx = perm[i:i + cfg.batch_size]
            if len(idx) < 2:
                continue
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(Xtr[idx]), ytr[idx])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tot += loss.item(); nb += 1
        sched.step()

        model.eval()
        with torch.no_grad():
            logits_va = torch.cat([model(Xva[i:i + 65536]) for i in range(0, len(Xva), 65536)])
            va_loss = loss_fn(logits_va, yva_t).item()
            va_ap = average_precision_score(y_va, torch.sigmoid(logits_va).numpy())
        history.append({"epoch": epoch, "train_loss": tot / max(nb, 1), "val_loss": va_loss,
                        "val_pr_auc": va_ap, "lr": opt.param_groups[0]["lr"]})
        if verbose:
            print(f"  ep {epoch:02d}  train_loss {tot / max(nb, 1):.4f}  val_loss {va_loss:.4f}  "
                  f"val_PR-AUC {va_ap:.5f}")
        if va_ap > best_ap + 1e-5:
            best_ap, best_epoch, bad = va_ap, epoch, 0
            best_state = copy.deepcopy(model.state_dict())   # checkpoint
        else:
            bad += 1
            if bad >= cfg.patience:
                if verbose:
                    print(f"  early stop at epoch {epoch}; restoring best epoch {best_epoch}")
                break
    train_time = time.perf_counter() - t0
    model.load_state_dict(best_state)                       # checkpoint restoration
    info = {"best_epoch": best_epoch, "best_val_pr_auc": best_ap, "train_time_s": train_time,
            "epochs_run": len(history), "pos_weight": pos_weight, "n_params": count_params(model),
            "seed": seed, **asdict(cfg)}
    return model, history, info
