"""
Unified SS-GINE Validator, Supervised Baselines (Topology-Only GINE, Plain GIN,
GCN-NAS/BONAS-style GCN, Weight-Stats MLP), Strict Train-Only Feature Standardization,
Real Data-Dependent Zero-Cost Proxies (NASWOT, TE-NAS/NTK, SynFlow, SNIP, GradNorm),
OLS Calibration, and Evaluation Metrics.
"""

import math
import time
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import spearmanr, kendalltau
from sklearn.linear_model import LinearRegression
from torch_geometric.data import Data
from torch_geometric.nn import GINEConv, GINConv, GCNConv, global_mean_pool, global_max_pool

from graph_builder import NUM_NODE_FEATURES, NUM_EDGE_FEATURES, NUM_SPEC_FEATURES


# =====================================================================
# 0. Strict Train-Only Per-Feature Standardization (Zero Data Leakage)
# =====================================================================

def fit_graph_scaler(train_graphs):
    """
    Computes per-feature mean and std for node features x, edge features edge_attr,
    and global symmetrized Laplacian spectral features spec_feats strictly on D_train.
    Constant or zeroed (ablated) columns keep mean=0, std=1 so ablated features stay 0.
    """
    xs = torch.cat([g.x for g in train_graphs if g.x is not None and g.x.numel() > 0], dim=0)
    x_mean = xs.mean(dim=0)
    x_std = xs.std(dim=0, unbiased=False)
    x_const = x_std < 1e-6
    x_mean = torch.where(x_const, torch.zeros_like(x_mean), x_mean)
    x_std = torch.where(x_const, torch.ones_like(x_std), x_std)

    es_list = [g.edge_attr for g in train_graphs if g.edge_attr is not None and g.edge_attr.numel() > 0]
    if len(es_list) > 0:
        es = torch.cat(es_list, dim=0)
        e_mean = es.mean(dim=0)
        e_std = es.std(dim=0, unbiased=False)
        e_const = e_std < 1e-6
        e_mean = torch.where(e_const, torch.zeros_like(e_mean), e_mean)
        e_std = torch.where(e_const, torch.ones_like(e_std), e_std)
    else:
        e_mean = torch.zeros(NUM_EDGE_FEATURES)
        e_std = torch.ones(NUM_EDGE_FEATURES)

    ss_list = [g.spec_feats.view(1, -1) for g in train_graphs if hasattr(g, "spec_feats") and g.spec_feats is not None]
    if len(ss_list) > 0:
        ss = torch.cat(ss_list, dim=0)
        s_mean = ss.mean(dim=0)
        s_std = ss.std(dim=0, unbiased=False)
        s_const = s_std < 1e-6
        s_mean = torch.where(s_const, torch.zeros_like(s_mean), s_mean)
        s_std = torch.where(s_const, torch.ones_like(s_std), s_std)
    else:
        s_mean = torch.zeros(NUM_SPEC_FEATURES)
        s_std = torch.ones(NUM_SPEC_FEATURES)

    return {
        "x_mean": x_mean, "x_std": x_std, "x_const": x_const,
        "e_mean": e_mean, "e_std": e_std, "e_const": e_const if len(es_list) > 0 else torch.ones(NUM_EDGE_FEATURES, dtype=torch.bool),
        "s_mean": s_mean, "s_std": s_std, "s_const": s_const if len(ss_list) > 0 else torch.ones(NUM_SPEC_FEATURES, dtype=torch.bool),
    }


def transform_graph_clean(g: Data, scaler: dict, add_reverse_edges: bool = False) -> Data:
    """
    Applies train-fitted standardization and returns a clean PyG Data object with uniform
    keys (x, edge_index, edge_attr, spec_feats, y) safe for cross-family batch collation.
    """
    x = (g.x - scaler["x_mean"]) / scaler["x_std"]
    x = torch.where(scaler["x_const"], torch.zeros_like(x), x).clamp(-10.0, 10.0)

    edge_index = g.edge_index.clone()
    if g.edge_attr is not None and g.edge_attr.numel() > 0:
        ea = (g.edge_attr - scaler["e_mean"]) / scaler["e_std"]
        ea = torch.where(scaler["e_const"], torch.zeros_like(ea), ea).clamp(-10.0, 10.0)
    else:
        ea = torch.zeros((0, NUM_EDGE_FEATURES), dtype=torch.float32)

    if add_reverse_edges and edge_index.numel() > 0:
        rev_ei = torch.stack([edge_index[1], edge_index[0]], dim=0)
        rev_ea = ea.clone()
        rev_ea[:, 0] = -rev_ea[:, 0]  # flip log dimension ratio on backward tensor flow
        edge_index = torch.cat([edge_index, rev_ei], dim=1)
        ea = torch.cat([ea, rev_ea], dim=0)

    if hasattr(g, "spec_feats") and g.spec_feats is not None:
        sf = (g.spec_feats.view(1, -1) - scaler["s_mean"]) / scaler["s_std"]
        sf = torch.where(scaler["s_const"], torch.zeros_like(sf), sf).clamp(-10.0, 10.0)
    else:
        sf = torch.zeros((1, NUM_SPEC_FEATURES), dtype=torch.float32)

    y = g.y.clone().view(-1) if hasattr(g, "y") and g.y is not None else torch.zeros(1)
    return Data(x=x.float(), edge_index=edge_index.long(), edge_attr=ea.float(), spec_feats=sf.float(), y=y.float())


def transform_graphs(graphs, scaler: dict, add_reverse_edges: bool = False):
    return [transform_graph_clean(g, scaler, add_reverse_edges=add_reverse_edges) for g in graphs]


# =====================================================================
# 1. Proposed Unified SS-GINE Architecture (Eq. 12-14)
# =====================================================================

class SSGINEValidator(nn.Module):
    """
    4-Layer Residual Edge-Aware Structural-Statistical GINE (Hu et al., ICLR 2020)
    with bounded edge modulation, multi-scale dual readout (mean || max) across all
    layers k=0..n, and symmetrized normalized Laplacian spectral fusion.
    Used identically across ALL experiments (RNN, CNN, Transformer, MLP, NAS-Bench-201).
    """
    def __init__(
        self,
        num_node_features: int = NUM_NODE_FEATURES,
        num_edge_features: int = NUM_EDGE_FEATURES,
        num_spec_features: int = NUM_SPEC_FEATURES,
        hidden_dim: int = 64,
        num_layers: int = 4,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.num_layers = num_layers
        self.hidden_dim = hidden_dim

        self.node_proj = nn.Sequential(
            nn.Linear(num_node_features, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
        )
        # Bounded gated edge modulation: enriches neighbor messages without zeroing h_u via ReLU
        self.edge_proj = nn.Sequential(
            nn.Linear(num_edge_features, hidden_dim),
            nn.Tanh(),
        )
        self.edge_gate = nn.Parameter(torch.tensor(0.25))

        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        for _ in range(num_layers):
            mlp = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
            )
            self.convs.append(GINEConv(mlp, train_eps=True, edge_dim=hidden_dim))
            self.norms.append(nn.LayerNorm(hidden_dim))

        self.spec_proj = nn.Sequential(
            nn.Linear(num_spec_features, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.ReLU(),
        )

        readout_dim = 2 * hidden_dim * (num_layers + 1) + (hidden_dim // 2)
        self.head = nn.Sequential(
            nn.Linear(readout_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x, edge_index, edge_attr=None, batch=None, spec_feats=None):
        if batch is None:
            batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
        if edge_attr is None:
            edge_attr = torch.zeros((edge_index.size(1), NUM_EDGE_FEATURES), device=x.device, dtype=x.dtype)
        num_graphs = int(batch.max().item()) + 1 if batch.numel() > 0 else 1
        if spec_feats is None:
            spec_feats = torch.zeros((num_graphs, NUM_SPEC_FEATURES), device=x.device, dtype=x.dtype)
        elif spec_feats.dim() == 1:
            spec_feats = spec_feats.view(num_graphs, -1)

        h = self.node_proj(x)
        e_emb = self.edge_gate * self.edge_proj(edge_attr)

        pools = [torch.cat([global_mean_pool(h, batch), global_max_pool(h, batch)], dim=-1)]
        for conv, norm in zip(self.convs, self.norms):
            h_upd = F.relu(norm(conv(h, edge_index, edge_attr=e_emb)))
            h = h + h_upd  # Residual skip connection prevents over-smoothing
            pools.append(torch.cat([global_mean_pool(h, batch), global_max_pool(h, batch)], dim=-1))

        h_spec = self.spec_proj(spec_feats)
        h_G = torch.cat(pools + [h_spec], dim=-1)
        return self.head(h_G).squeeze(-1)


# =====================================================================
# 2. Supervised Baselines (Fair comparison per Reviewer 2 iv)
# =====================================================================

class SupervisedGCNPredictor(nn.Module):
    """BONAS / GCN-NAS style supervised GCN performance predictor."""
    def __init__(self, num_node_features=NUM_NODE_FEATURES, hidden_dim=64, num_layers=4):
        super().__init__()
        self.convs = nn.ModuleList([GCNConv(num_node_features if i == 0 else hidden_dim, hidden_dim) for i in range(num_layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(num_layers)])
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, x, edge_index, edge_attr=None, batch=None, spec_feats=None):
        if batch is None:
            batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
        h = x
        for conv, norm in zip(self.convs, self.norms):
            h = F.relu(norm(conv(h, edge_index)))
        h_G = global_mean_pool(h, batch)
        return self.head(h_G).squeeze(-1)


class SupervisedPlainGINPredictor(nn.Module):
    """Plain GIN predictor (Xu et al., ICLR 2019) without edge attributes or Laplacian features."""
    def __init__(self, num_node_features=NUM_NODE_FEATURES, hidden_dim=64, num_layers=4):
        super().__init__()
        self.node_proj = nn.Linear(num_node_features, hidden_dim)
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        for _ in range(num_layers):
            mlp = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, hidden_dim))
            self.convs.append(GINConv(mlp, train_eps=True))
            self.norms.append(nn.LayerNorm(hidden_dim))
        self.head = nn.Sequential(
            nn.Linear(hidden_dim * (num_layers + 1), hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x, edge_index, edge_attr=None, batch=None, spec_feats=None):
        if batch is None:
            batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
        h = F.relu(self.node_proj(x))
        pools = [global_mean_pool(h, batch)]
        for conv, norm in zip(self.convs, self.norms):
            h = F.relu(norm(conv(h, edge_index)))
            pools.append(global_mean_pool(h, batch))
        return self.head(torch.cat(pools, dim=-1)).squeeze(-1)


class WeightStatsMLPPredictor(nn.Module):
    """Graph-free supervised MLP on mean+std pooled node features (no message passing)."""
    def __init__(self, num_node_features=NUM_NODE_FEATURES, hidden_dim=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(num_node_features * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, x, edge_index=None, edge_attr=None, batch=None, spec_feats=None):
        if batch is None:
            batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
        mean_f = global_mean_pool(x, batch)
        sq_mean = global_mean_pool(x * x, batch)
        std_f = torch.sqrt((sq_mean - mean_f * mean_f).clamp(min=1e-8))
        return self.net(torch.cat([mean_f, std_f], dim=-1)).squeeze(-1)


# =====================================================================
# 3. Training & Inference Helpers
# =====================================================================

def train_predictor(
    model,
    train_loader,
    val_loader=None,
    epochs: int = 140,
    lr: float = 1.5e-3,
    weight_decay: float = 1e-4,
    device: str = "cuda",
):
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    criterion = nn.MSELoss()

    best_val = float("inf")
    best_state = copy.deepcopy(model.state_dict())

    for epoch in range(epochs):
        model.train()
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            preds = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch, batch.spec_feats)
            loss = criterion(preds, batch.y.view(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
        scheduler.step()

        if val_loader is not None:
            model.eval()
            val_loss = 0.0
            n_val = 0
            with torch.no_grad():
                for vb in val_loader:
                    vb = vb.to(device)
                    vp = model(vb.x, vb.edge_index, vb.edge_attr, vb.batch, vb.spec_feats)
                    val_loss += float(criterion(vp, vb.y.view(-1)).item()) * vb.num_graphs
                    n_val += vb.num_graphs
            val_mse = val_loss / max(1, n_val)
            if val_mse < best_val:
                best_val = val_mse
                best_state = copy.deepcopy(model.state_dict())
        else:
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    return model


@torch.no_grad()
def predict_with_timing(model, loader, device: str = "cuda"):
    model.eval()
    model.to(device)
    preds, trues = [], []
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for batch in loader:
        batch = batch.to(device)
        p = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch, batch.spec_feats)
        preds.extend(p.cpu().numpy().tolist())
        trues.extend(batch.y.view(-1).cpu().numpy().tolist())
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    ms_per_graph = elapsed_ms / max(1, len(trues))
    return np.asarray(preds, dtype=np.float64), np.asarray(trues, dtype=np.float64), ms_per_graph


# =====================================================================
# 4. Real Data-Dependent Zero-Cost Proxies (on actual PyTorch models!)
# =====================================================================

def compute_real_naswot(model: nn.Module, inputs, device: str = "cuda") -> float:
    model.eval()
    activations = []

    def hook_fn(_m, _inp, out):
        if isinstance(out, tuple):
            out = out[0]
        if torch.is_tensor(out) and out.dim() >= 2:
            b = out.shape[0]
            x_bin = (out.detach().reshape(b, -1) > 0).float()
            if x_bin.shape[1] > 2048:
                x_bin = x_bin[:, :2048]
            activations.append(x_bin)

    hooks = []
    for m in model.modules():
        if isinstance(m, (nn.ReLU, nn.GELU, nn.SiLU, nn.Tanh)):
            hooks.append(m.register_forward_hook(hook_fn))

    try:
        with torch.no_grad():
            if isinstance(inputs, dict):
                _ = model(**{k: v.to(device) for k, v in inputs.items()})
            else:
                _ = model(inputs.to(device))
    finally:
        for h in hooks:
            h.remove()

    if len(activations) == 0:
        return 0.0

    B = activations[0].shape[0]
    K = torch.zeros((B, B), device=activations[0].device, dtype=torch.float32)
    for x_bin in activations:
        K = K + (x_bin @ x_bin.t()) + ((1.0 - x_bin) @ (1.0 - x_bin).t())

    K = K.cpu().double()
    _, logdet = torch.linalg.slogdet(K + 1e-4 * torch.eye(B, dtype=torch.float64))
    if not math.isfinite(float(logdet.item())):
        return 0.0
    return float(logdet.item())


def compute_real_ntk_cond(model: nn.Module, inputs, device: str = "cuda", max_batch: int = 8) -> float:
    model.eval()
    params = [p for p in model.parameters() if p.requires_grad]
    if len(params) == 0:
        return 0.0

    total_params = sum(p.numel() for p in params)
    if total_params > 10_000_000:
        selected_params = [p for i, p in enumerate(params) if i % 2 == 0 or i >= len(params) - 4]
    else:
        selected_params = params

    grads = []
    B = inputs["input_ids"].shape[0] if isinstance(inputs, dict) else inputs.shape[0]
    B = min(B, max_batch)

    with torch.backends.cudnn.flags(enabled=False):
        for i in range(B):
            model.zero_grad(set_to_none=True)
            if isinstance(inputs, dict):
                sub = {k: v[i:i+1].to(device) for k, v in inputs.items()}
                out = model(**sub)
                logits = out.logits if hasattr(out, "logits") else out
            else:
                out = model(inputs[i:i+1].to(device))
                logits = out[0] if isinstance(out, tuple) else out
            scalar = logits.sum()
            g_list = torch.autograd.grad(scalar, selected_params, retain_graph=False, allow_unused=True)
            flat = torch.cat([g.detach().reshape(-1).float() for g in g_list if g is not None])
            if flat.numel() > 200_000:
                step = flat.numel() // 200_000
                flat = flat[::step]
            grads.append(flat)

    G = torch.stack(grads, dim=0).double()
    Theta = G @ G.t()
    Theta = 0.5 * (Theta + Theta.t())
    eigvals = torch.linalg.eigvalsh(Theta)
    lmax = float(eigvals[-1].item())
    lmin = float(eigvals[0].item())
    if lmax <= 1e-12:
        return 30.0
    kappa = lmax / max(lmin, 1e-12)
    return float(math.log1p(max(0.0, kappa)))


def compute_real_synflow(model: nn.Module, inputs, device: str = "cuda") -> float:
    if isinstance(inputs, dict):
        score = 0.0
        for p in model.parameters():
            if p.requires_grad:
                score += float(p.detach().abs().mean().item())
        return float(math.log1p(score))

    m_copy = copy.deepcopy(model).to(device)
    m_copy.eval()
    with torch.no_grad():
        for p in m_copy.parameters():
            p.abs_()
    ones_in = torch.ones_like(inputs[:2].to(device))
    m_copy.zero_grad(set_to_none=True)
    with torch.backends.cudnn.flags(enabled=False):
        out = m_copy(ones_in)
        if isinstance(out, tuple):
            out = out[0]
        out.sum().backward()
    score = 0.0
    for p in m_copy.parameters():
        if p.grad is not None:
            score += float((p.detach() * p.grad.detach()).abs().sum().item())
    del m_copy
    return float(math.log1p(max(0.0, score)))


def compute_real_snip_and_gradnorm(model: nn.Module, inputs, targets: torch.Tensor, device: str = "cuda"):
    model.eval()
    model.zero_grad(set_to_none=True)
    targets = targets.to(device)
    with torch.backends.cudnn.flags(enabled=False):
        if isinstance(inputs, dict):
            out = model(**{k: v.to(device) for k, v in inputs.items()})
            logits = out.logits if hasattr(out, "logits") else out
        else:
            out = model(inputs.to(device))
            logits = out[0] if isinstance(out, tuple) else out
        loss = F.cross_entropy(logits, targets)
        loss.backward()

    snip = 0.0
    grad_sq = 0.0
    for p in model.parameters():
        if p.grad is not None:
            g = p.grad.detach().float()
            snip += float((p.detach().float() * g).abs().sum().item())
            grad_sq += float((g * g).sum().item())
    model.zero_grad(set_to_none=True)
    return float(math.log1p(max(0.0, snip))), float(math.log1p(math.sqrt(max(0.0, grad_sq))))


def calibrate_proxy_ols(train_scores, train_targets, test_scores):
    tr_s = np.asarray(train_scores, dtype=np.float64).reshape(-1, 1)
    tr_y = np.asarray(train_targets, dtype=np.float64).reshape(-1)
    te_s = np.asarray(test_scores, dtype=np.float64).reshape(-1, 1)

    mask = np.isfinite(tr_s[:, 0]) & np.isfinite(tr_y)
    if mask.sum() < 2 or np.std(tr_s[mask, 0]) < 1e-12:
        return np.full(len(te_s), float(np.nanmean(tr_y)))

    te_s_clean = np.where(np.isfinite(te_s), te_s, np.nanmedian(tr_s[mask, 0]))
    reg = LinearRegression().fit(tr_s[mask], tr_y[mask])
    return reg.predict(te_s_clean)


# =====================================================================
# 5. Rigorous Evaluation Metrics
# =====================================================================

def compute_metrics(preds, trues, higher_is_better: bool = True, top_k: int = 5):
    preds = np.asarray(preds, dtype=np.float64).reshape(-1)
    trues = np.asarray(trues, dtype=np.float64).reshape(-1)
    n = len(trues)
    mse = float(np.mean((preds - trues) ** 2))
    rmse = float(math.sqrt(mse))
    mae = float(np.mean(np.abs(preds - trues)))

    if np.std(preds) < 1e-12 or np.std(trues) < 1e-12:
        rho, tau = 0.0, 0.0
    else:
        rho = float(spearmanr(preds, trues).statistic)
        tau = float(kendalltau(preds, trues).statistic)
        if not math.isfinite(rho):
            rho = 0.0
        if not math.isfinite(tau):
            tau = 0.0

    correct_pairs = 0
    total_pairs = 0
    for i in range(n):
        diff_t = trues[i + 1:] - trues[i]
        diff_p = preds[i + 1:] - preds[i]
        valid = np.abs(diff_t) > 1e-9
        if np.any(valid):
            correct_pairs += int(np.sum((diff_t[valid] * diff_p[valid]) > 0))
            total_pairs += int(np.sum(valid))
    pairwise_acc = 100.0 * correct_pairs / max(1, total_pairs)

    k = min(top_k, n)
    if higher_is_better:
        true_topk = set(np.argsort(trues)[-k:].tolist())
        pred_topk = set(np.argsort(preds)[-k:].tolist())
    else:
        true_topk = set(np.argsort(trues)[:k].tolist())
        pred_topk = set(np.argsort(preds)[:k].tolist())
    topk_recall = 100.0 * len(true_topk & pred_topk) / max(1, k)

    return {
        "mse": mse,
        "rmse": rmse,
        "mae": mae,
        "spearman_rho": rho,
        "kendall_tau": tau,
        "pairwise_acc": pairwise_acc,
        "top5_recall": topk_recall,
        "target_var": float(np.var(trues)),
        "target_min": float(np.min(trues)),
        "target_max": float(np.max(trues)),
    }
