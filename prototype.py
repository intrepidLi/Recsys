import argparse
import math
import random
from dataclasses import dataclass
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class DataConfig:
    n_users: int = 2000
    n_items: int = 1000
    n_country: int = 10
    n_device: int = 5
    d_embed: int = 32
    seed: int = 42


class SyntheticCTRDataset(torch.utils.data.IterableDataset):
    """Stream synthetic CTR samples.

    Ground-truth: score = <u, i> + b_low + noise; y ~ Bernoulli(sigmoid(score)).
    """

    def __init__(self, cfg: DataConfig, steps: int, batch_size: int):
        super().__init__()
        self.cfg = cfg
        self.steps = steps
        self.batch_size = batch_size

        g = torch.Generator().manual_seed(cfg.seed)
        self.u_true = torch.randn(cfg.n_users, cfg.d_embed, generator=g) / math.sqrt(cfg.d_embed)
        self.i_true = torch.randn(cfg.n_items, cfg.d_embed, generator=g) / math.sqrt(cfg.d_embed)

        self.country_bias = torch.randn(cfg.n_country, generator=g) * 0.3
        self.device_bias = torch.randn(cfg.n_device, generator=g) * 0.2

        # Make some structure to avoid being pure noise
        self.user_bias = torch.randn(cfg.n_users, generator=g) * 0.1
        self.item_bias = torch.randn(cfg.n_items, generator=g) * 0.1

        self.g = g

    def _sample_batch(self) -> Dict[str, torch.Tensor]:
        cfg = self.cfg
        user = torch.randint(0, cfg.n_users, (self.batch_size,), generator=self.g)
        item = torch.randint(0, cfg.n_items, (self.batch_size,), generator=self.g)
        country = torch.randint(0, cfg.n_country, (self.batch_size,), generator=self.g)
        device = torch.randint(0, cfg.n_device, (self.batch_size,), generator=self.g)

        u = self.u_true[user]
        i = self.i_true[item]

        score = (u * i).sum(dim=1)
        score = score + self.user_bias[user] + self.item_bias[item]
        score = score + self.country_bias[country] + self.device_bias[device]
        score = score + 0.1 * torch.randn_like(score, generator=self.g)

        p = torch.sigmoid(score)
        y = torch.bernoulli(p, generator=self.g)

        return {
            "user": user,
            "item": item,
            "country": country,
            "device": device,
            "label": y,
        }

    def __iter__(self):
        for _ in range(self.steps):
            yield self._sample_batch()


class CTRModel(nn.Module):
    def __init__(
        self,
        n_users: int,
        n_items: int,
        n_country: int,
        n_device: int,
        d_embed: int,
        hidden: int,
        variant: str,
        dropout: float,
    ):
        super().__init__()

        self.variant = variant
        self.dropout = dropout

        self.user_emb = nn.Embedding(n_users, d_embed)
        self.item_emb = nn.Embedding(n_items, d_embed)
        self.country_emb = nn.Embedding(n_country, d_embed)
        self.device_emb = nn.Embedding(n_device, d_embed)

        # A projection after embeddings: this is where non-linearity can block gradients.
        self.proj = nn.Linear(d_embed * 4, hidden)
        self.out = nn.Linear(hidden, 1)

        # Initialize embeddings with reasonable scale
        for emb in [self.user_emb, self.item_emb, self.country_emb, self.device_emb]:
            nn.init.normal_(emb.weight, mean=0.0, std=1.0 / math.sqrt(d_embed))

    def _act(self, x: torch.Tensor) -> torch.Tensor:
        # Baseline: minimal non-linearity.
        if self.variant == "baseline":
            return x
        if self.variant == "relu":
            return F.relu(x)
        if self.variant == "sigmoid":
            return torch.sigmoid(x)
        raise ValueError(f"Unknown variant: {self.variant}")

    def forward(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        u = self.user_emb(batch["user"])
        i = self.item_emb(batch["item"])
        c = self.country_emb(batch["country"])
        d = self.device_emb(batch["device"])

        if self.dropout > 0:
            u = F.dropout(u, p=self.dropout, training=self.training)
            i = F.dropout(i, p=self.dropout, training=self.training)
            c = F.dropout(c, p=self.dropout, training=self.training)
            d = F.dropout(d, p=self.dropout, training=self.training)

        x = torch.cat([u, i, c, d], dim=1)
        h = self.proj(x)
        h = self._act(h)
        if self.dropout > 0:
            h = F.dropout(h, p=self.dropout, training=self.training)
        logits = self.out(h).squeeze(1)
        return logits


@torch.no_grad()
def embedding_collapse_metrics(emb_weight: torch.Tensor, max_rows: int = 512) -> Dict[str, float]:
    """Compute collapse metrics from a sample of embedding rows."""
    w = emb_weight
    if w.shape[0] > max_rows:
        idx = torch.randperm(w.shape[0], device=w.device)[:max_rows]
        w = w[idx]

    # Center
    w = w - w.mean(dim=0, keepdim=True)

    # Per-dimension std: many near-0 dims => collapse
    std_dim = w.std(dim=0)
    std_mean = std_dim.mean().item()
    std_min = std_dim.min().item()
    std_small_ratio = (std_dim < 1e-3).float().mean().item()

    # Effective rank via eigenvalues of covariance
    cov = (w.T @ w) / max(1, (w.shape[0] - 1))
    evals = torch.linalg.eigvalsh(cov).clamp_min(0)
    s1 = evals.sum()
    s2 = (evals * evals).sum().clamp_min(1e-12)
    eff_rank = (s1 * s1 / s2).item()

    # Anisotropy: average cosine similarity (off-diagonal)
    wn = F.normalize(w, dim=1, eps=1e-12)
    gram = wn @ wn.T
    n = gram.shape[0]
    if n > 1:
        avg_cos = ((gram.sum() - gram.diag().sum()) / (n * (n - 1))).item()
    else:
        avg_cos = 0.0

    return {
        "std_mean": std_mean,
        "std_min": std_min,
        "std_small_ratio": std_small_ratio,
        "eff_rank": eff_rank,
        "avg_cos": avg_cos,
    }


def grad_block_metrics(param: torch.nn.Parameter) -> Dict[str, float]:
    g = param.grad
    if g is None:
        return {"grad_l2": 0.0, "grad_zero_ratio": 1.0, "grad_abs_mean": 0.0}
    g = g.detach()
    grad_l2 = g.norm().item()
    grad_abs_mean = g.abs().mean().item()
    grad_zero_ratio = (g.abs() < 1e-12).float().mean().item()
    return {"grad_l2": grad_l2, "grad_zero_ratio": grad_zero_ratio, "grad_abs_mean": grad_abs_mean}


def auc_approx_from_logits(logits: torch.Tensor, labels: torch.Tensor) -> float:
    """A tiny AUC approximation by pairwise comparison on a subsample.

    Avoids extra dependencies; good enough for quick observation.
    """
    with torch.no_grad():
        logits = logits.detach().flatten()
        labels = labels.detach().flatten()
        pos = logits[labels > 0.5]
        neg = logits[labels <= 0.5]
        if pos.numel() == 0 or neg.numel() == 0:
            return float("nan")
        # subsample for speed
        k = min(256, pos.numel(), neg.numel())
        pos = pos[torch.randperm(pos.numel(), device=pos.device)[:k]]
        neg = neg[torch.randperm(neg.numel(), device=neg.device)[:k]]
        # pairwise comparisons
        cmp = (pos[:, None] > neg[None, :]).float().mean().item()
        ties = (pos[:, None] == neg[None, :]).float().mean().item()
        return cmp + 0.5 * ties


def train(args: argparse.Namespace):
    torch.manual_seed(args.seed)
    random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")

    cfg = DataConfig(
        n_users=args.n_users,
        n_items=args.n_items,
        n_country=args.n_country,
        n_device=args.n_device,
        d_embed=args.d_embed,
        seed=args.seed,
    )

    dataset = SyntheticCTRDataset(cfg=cfg, steps=args.steps, batch_size=args.batch_size)
    loader = torch.utils.data.DataLoader(dataset, batch_size=None)

    model = CTRModel(
        n_users=cfg.n_users,
        n_items=cfg.n_items,
        n_country=cfg.n_country,
        n_device=cfg.n_device,
        d_embed=cfg.d_embed,
        hidden=args.hidden,
        variant=args.variant,
        dropout=args.dropout,
    ).to(device)

    optim = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)

    ema_loss = None

    for step, batch in enumerate(loader, start=1):
        model.train()

        batch = {k: v.to(device) for k, v in batch.items()}
        logits = model(batch)
        labels = batch["label"]

        loss = F.binary_cross_entropy_with_logits(logits, labels)

        optim.zero_grad(set_to_none=True)
        loss.backward()
        optim.step()

        l = loss.item()
        ema_loss = l if ema_loss is None else (0.95 * ema_loss + 0.05 * l)

        if step % args.log_every == 0 or step == 1:
            model.eval()
            auc = auc_approx_from_logits(logits, labels)

            u_grad = grad_block_metrics(model.user_emb.weight)
            i_grad = grad_block_metrics(model.item_emb.weight)

            u_col = embedding_collapse_metrics(model.user_emb.weight)
            i_col = embedding_collapse_metrics(model.item_emb.weight)

            print(
                " | ".join(
                    [
                        f"step={step}",
                        f"loss={l:.4f}",
                        f"ema_loss={ema_loss:.4f}",
                        f"auc~={auc:.3f}",
                        f"u_grad_l2={u_grad['grad_l2']:.3e}",
                        f"u_grad_zero={u_grad['grad_zero_ratio']:.3f}",
                        f"u_eff_rank={u_col['eff_rank']:.1f}",
                        f"u_std_small={u_col['std_small_ratio']:.3f}",
                        f"u_avg_cos={u_col['avg_cos']:.3f}",
                        f"i_grad_l2={i_grad['grad_l2']:.3e}",
                        f"i_grad_zero={i_grad['grad_zero_ratio']:.3f}",
                        f"i_eff_rank={i_col['eff_rank']:.1f}",
                        f"i_std_small={i_col['std_small_ratio']:.3f}",
                        f"i_avg_cos={i_col['avg_cos']:.3f}",
                    ]
                )
            )

        if step >= args.steps:
            break


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()

    p.add_argument("--variant", type=str, default="baseline", choices=["baseline", "relu", "sigmoid"])
    p.add_argument("--dropout", type=float, default=0.0)

    p.add_argument("--n_users", type=int, default=2000)
    p.add_argument("--n_items", type=int, default=1000)
    p.add_argument("--n_country", type=int, default=10)
    p.add_argument("--n_device", type=int, default=5)
    p.add_argument("--d_embed", type=int, default=32)
    p.add_argument("--hidden", type=int, default=64)

    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--log_every", type=int, default=20)

    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--wd", type=float, default=1e-4)

    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--cpu", action="store_true")

    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(args)
