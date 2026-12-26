"""
Real Transformer Benchmarks (SEPARATELY per task: DistilBERT on GLUE SST-2,
DistilBERT on GLUE MRPC, and ViT-Tiny on CIFAR-10) +
Pure MLP Family (Fashion-MNIST) +
Cross-Distribution Leave-One-Family-Out (LOFO) OOD Generalization Study (fixing R1-1 & R2-vi!).

All experiments use the exact same unified 4-layer SSGINEValidator (Eq. 12-14).
"""

import os
import copy
import json
import math
import time
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as T
import timm
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import f1_score
from torch_geometric.loader import DataLoader
from cifar_loader import HFCifarDataset

from graph_builder import (
    build_graph_from_pytorch_model,
    apply_ablation_mask,
)
from models_and_baselines import (
    SSGINEValidator,
    SupervisedGCNPredictor,
    SupervisedPlainGINPredictor,
    WeightStatsMLPPredictor,
    train_predictor,
    predict_with_timing,
    compute_real_naswot,
    compute_real_ntk_cond,
    compute_real_synflow,
    compute_real_snip_and_gradnorm,
    calibrate_proxy_ols,
    compute_metrics,
)


# =====================================================================
# 1. Generic Perturbation Operator for Transformers & MLPs
# =====================================================================

@torch.no_grad()
def perturb_transformer_or_mlp(model, ptype, rng, is_transformer=True):
    linear_mods = [
        (n, m) for n, m in model.named_modules()
        if isinstance(m, nn.Linear) and "classifier" not in n.lower() and "head" not in n.lower()
    ]
    if len(linear_mods) == 0:
        linear_mods = [(n, m) for n, m in model.named_modules() if isinstance(m, nn.Linear)]

    info = {"perturbation": str(ptype)}
    if ptype == "head_or_attn_prune" and is_transformer:
        r = float(rng.uniform(0.10, 0.90))
        for n, m in linear_mods:
            ln = n.lower()
            if any(tok in ln for tok in ["q_lin", "k_lin", "v_lin", "out_lin", "qkv", "proj"]):
                k = int(r * m.weight.shape[0])
                if 0 < k < m.weight.shape[0]:
                    norms = m.weight.data.abs().sum(dim=1)
                    idx = torch.argsort(norms)[:k]
                    m.weight.data[idx] = 0.0
        info["ratio"] = r
    elif ptype == "unstructured_prune":
        r = float(rng.uniform(0.10, 0.92))
        all_w = torch.cat([m.weight.data.abs().reshape(-1) for _, m in linear_mods])
        k = int(r * all_w.numel())
        if 0 < k < all_w.numel():
            th = torch.kthvalue(all_w, k).values
            for _, m in linear_mods:
                m.weight.data.mul_((m.weight.data.abs() > th).to(m.weight.dtype))
        info["ratio"] = r
    elif ptype == "gaussian_noise":
        s = float(rng.uniform(0.05, 0.85))
        for _, m in linear_mods:
            std = float(m.weight.data.std().item())
            m.weight.data.add_(torch.randn_like(m.weight.data) * (s * max(std, 1e-3)))
        info["sigma"] = s
    elif ptype == "quantize":
        bits = int(rng.choice([8, 6, 5, 4, 3, 2]))
        qmax = (2 ** (bits - 1)) - 1
        for _, m in linear_mods:
            scale = m.weight.data.abs().max().clamp(min=1e-8) / qmax
            m.weight.data.copy_(torch.round(m.weight.data / scale).clamp(-qmax, qmax) * scale)
        info["bits"] = bits
    elif ptype == "svd":
        rr = float(rng.uniform(0.10, 0.85))
        for _, m in linear_mods:
            W = m.weight.data.float()
            md = min(W.shape[0], W.shape[1])
            r = max(1, int(md * rr))
            if r < md:
                U, S, Vh = torch.linalg.svd(W, full_matrices=False)
                m.weight.data.copy_(((U[:, :r] * S[:r]) @ Vh[:r, :]).to(m.weight.dtype))
        info["rank_ratio"] = rr
    else:  # combined
        r = float(rng.uniform(0.10, 0.75))
        s = float(rng.uniform(0.02, 0.40))
        all_w = torch.cat([m.weight.data.abs().reshape(-1) for _, m in linear_mods])
        k = int(r * all_w.numel())
        if 0 < k < all_w.numel():
            th = torch.kthvalue(all_w, k).values
            for _, m in linear_mods:
                m.weight.data.mul_((m.weight.data.abs() > th).to(m.weight.dtype))
        for _, m in linear_mods:
            std = float(m.weight.data.std().item())
            m.weight.data.add_(torch.randn_like(m.weight.data) * (s * max(std, 1e-3)))
        info.update({"ratio": r, "sigma": s})
    return info


def evaluate_family_suite(graphs, meta_records, target_key, seeds, device, ckpt_path=None):
    trues_all = np.array([r[target_key] for r in meta_records], dtype=np.float64)
    methods_summary = {}
    sup_specs = [
        ("SS-GINE", lambda: SSGINEValidator(), "full"),
        ("Topology-Only GINE", lambda: SSGINEValidator(), "topology_only"),
        ("Plain GIN", lambda: SupervisedPlainGINPredictor(), "no_edges"),
        ("GCN Predictor", lambda: SupervisedGCNPredictor(), "topology_only"),
        ("Weight-Stats MLP", lambda: WeightStatsMLPPredictor(), "full"),
    ]
    seed0_scatter = None

    for mname, ctor, ab_mode in sup_specs:
        mg = graphs if ab_mode == "full" else [apply_ablation_mask(g, ab_mode) for g in graphs]
        runs = []
        for seed in seeds:
            torch.manual_seed(seed)
            perm = np.random.default_rng(seed).permutation(len(mg))
            n_tr, n_va = int(0.70 * len(mg)), int(0.15 * len(mg))
            tr_l = DataLoader([mg[i] for i in perm[:n_tr]], batch_size=32, shuffle=True)
            va_l = DataLoader([mg[i] for i in perm[n_tr:n_tr + n_va]], batch_size=32, shuffle=False)
            te_l = DataLoader([mg[i] for i in perm[n_tr + n_va:]], batch_size=64, shuffle=False)

            mod = train_predictor(ctor(), tr_l, va_l, epochs=100, lr=2e-3, device=device)
            p, t, ms_g = predict_with_timing(mod, te_l, device=device)
            m = compute_metrics(p, t, higher_is_better=True)
            m["ms_per_graph"] = ms_g
            m["seed"] = seed
            runs.append(m)
            if mname == "SS-GINE" and seed == seeds[0]:
                seed0_scatter = {"preds": p.tolist(), "trues": t.tolist()}
                if ckpt_path:
                    torch.save(mod.state_dict(), ckpt_path)
        methods_summary[mname] = runs
        print(f"  {mname:<22} | MSE={np.mean([r['mse'] for r in runs]):.5f} | RMSE={np.mean([r['rmse'] for r in runs]):.4f} | rho={np.mean([r['spearman_rho'] for r in runs]):.3f}±{np.std([r['spearman_rho'] for r in runs]):.3f}")

    for pname in ["naswot", "ntk", "synflow", "snip", "gradnorm"]:
        raw = np.array([r[pname] for r in meta_records], dtype=np.float64)
        runs = []
        for seed in seeds:
            perm = np.random.default_rng(seed).permutation(len(graphs))
            n_tr, n_va = int(0.70 * len(graphs)), int(0.15 * len(graphs))
            tr_idx, te_idx = perm[:n_tr], perm[n_tr + n_va:]
            cal_p = calibrate_proxy_ols(raw[tr_idx], trues_all[tr_idx], raw[te_idx])
            m = compute_metrics(cal_p, trues_all[te_idx], higher_is_better=True)
            m["seed"] = seed
            runs.append(m)
        methods_summary[f"Proxy:{pname}"] = runs
        print(f"  Proxy:{pname:<16} | MSE={np.mean([r['mse'] for r in runs]):.5f} | rho={np.mean([r['spearman_rho'] for r in runs]):.3f}±{np.std([r['spearman_rho'] for r in runs]):.3f}")

    # Random baseline
    rnd_runs = []
    for seed in seeds:
        rng_s = np.random.default_rng(seed + 999)
        perm = np.random.default_rng(seed).permutation(len(graphs))
        n_tr, n_va = int(0.70 * len(graphs)), int(0.15 * len(graphs))
        tr_idx, te_idx = perm[:n_tr], perm[n_tr + n_va:]
        r_preds = rng_s.uniform(trues_all[tr_idx].min(), trues_all[tr_idx].max(), size=len(te_idx))
        m = compute_metrics(r_preds, trues_all[te_idx], higher_is_better=True)
        m["seed"] = seed
        rnd_runs.append(m)
    methods_summary["Random Baseline"] = rnd_runs

    return methods_summary, seed0_scatter


# =====================================================================
# 2. Real GLUE (SST-2 & MRPC) DistilBERT Benchmark
# =====================================================================

def run_glue_task(task_name, n_variants, seeds, device, out_dir):
    print(f"\n{'='*78}\n[TRANSFORMER] REAL DISTILBERT ON GLUE {task_name.upper()} ({n_variants} models)\n{'='*78}")
    tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
    ds = load_dataset("nyu-mll/glue", task_name)

    def tok_fn(batch):
        if task_name == "sst2":
            return tokenizer(batch["sentence"], padding="max_length", truncation=True, max_length=64)
        return tokenizer(batch["sentence1"], batch["sentence2"], padding="max_length", truncation=True, max_length=96)

    tr_split = ds["train"].select(range(min(12000, len(ds["train"]))))
    va_split = ds["validation"]
    tr_tok = tr_split.map(tok_fn, batched=True)
    va_tok = va_split.map(tok_fn, batched=True)

    tr_ids = torch.tensor(tr_tok["input_ids"], dtype=torch.long)
    tr_mask = torch.tensor(tr_tok["attention_mask"], dtype=torch.long)
    tr_lbl = torch.tensor(tr_tok["label"], dtype=torch.long)

    va_ids = torch.tensor(va_tok["input_ids"], dtype=torch.long)
    va_mask = torch.tensor(va_tok["attention_mask"], dtype=torch.long)
    va_lbl = torch.tensor(va_tok["label"], dtype=torch.long)

    ckpt_dir = os.path.join(out_dir, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    ckpt_path = os.path.join(ckpt_dir, f"distilbert_{task_name}.pt")

    base_model = AutoModelForSequenceClassification.from_pretrained("distilbert-base-uncased", num_labels=2).to(device)

    @torch.no_grad()
    def eval_glue(mod):
        mod.eval()
        preds_all = []
        for i in range(0, len(va_ids), 128):
            with torch.amp.autocast("cuda", enabled=device.startswith("cuda")):
                out = mod(input_ids=va_ids[i:i+128].to(device), attention_mask=va_mask[i:i+128].to(device)).logits
            preds_all.extend(out.argmax(dim=-1).cpu().numpy().tolist())
        y_true = va_lbl.numpy()
        y_pred = np.array(preds_all)
        acc = float(np.mean(y_pred == y_true))
        f1 = float(f1_score(y_true, y_pred, zero_division=0))
        return acc, f1

    if os.path.exists(ckpt_path):
        base_model.load_state_dict(torch.load(ckpt_path, map_location=device))
        base_acc, base_f1 = eval_glue(base_model)
        print(f"  Loaded cached DistilBERT/{task_name}: Acc={base_acc*100:.2f}%, F1={base_f1*100:.2f}%")
    else:
        t0 = time.time()
        opt = torch.optim.AdamW(base_model.parameters(), lr=3e-5, weight_decay=0.01)
        scaler = torch.amp.GradScaler("cuda", enabled=device.startswith("cuda"))
        epochs = 3 if task_name == "sst2" else 5
        tr_ds = torch.utils.data.TensorDataset(tr_ids, tr_mask, tr_lbl)
        tr_loader = torch.utils.data.DataLoader(tr_ds, batch_size=64, shuffle=True)
        for _ in range(epochs):
            base_model.train()
            for bi, bm, bl in tr_loader:
                bi, bm, bl = bi.to(device), bm.to(device), bl.to(device)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=device.startswith("cuda")):
                    loss = F.cross_entropy(base_model(input_ids=bi, attention_mask=bm).logits, bl)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
        base_acc, base_f1 = eval_glue(base_model)
        torch.save(base_model.state_dict(), ckpt_path)
        print(f"  Fine-tuned DistilBERT/{task_name} in {time.time()-t0:.1f}s | Acc={base_acc*100:.2f}%, F1={base_f1*100:.2f}%")

    base_state = copy.deepcopy(base_model.cpu().state_dict())
    proxy_in = {"input_ids": tr_ids[:8], "attention_mask": tr_mask[:8]}
    proxy_y = tr_lbl[:8]

    rng = np.random.default_rng(42 if task_name == "sst2" else 142)
    graphs = []
    meta_records = []
    t_gen = time.time()

    for i in range(n_variants):
        mod = copy.deepcopy(base_model)
        mod.load_state_dict(base_state)
        mod = mod.to(device)
        ptype = rng.choice(["head_or_attn_prune", "unstructured_prune", "gaussian_noise", "quantize", "svd", "combined"])
        p_info = perturb_transformer_or_mlp(mod, ptype, rng, is_transformer=True)

        acc, f1 = eval_glue(mod)
        metric_val = acc if task_name == "sst2" else f1

        g = build_graph_from_pytorch_model(mod.cpu(), y_value=metric_val, architecture_hint="transformer")
        mod = mod.to(device)
        naswot = compute_real_naswot(mod, proxy_in, device=device)
        ntk = compute_real_ntk_cond(mod, proxy_in, device=device, max_batch=6)
        synflow = compute_real_synflow(mod, proxy_in, device=device)
        snip, gradnorm = compute_real_snip_and_gradnorm(mod, proxy_in, proxy_y, device=device)

        g.family = f"transformer_{task_name}"
        graphs.append(g)
        meta_records.append({
            "idx": i, **p_info, "acc": acc, "f1": f1, "metric": metric_val,
            "naswot": naswot, "ntk": ntk, "synflow": synflow, "snip": snip, "gradnorm": gradnorm,
        })
        if (i + 1) % 50 == 0:
            print(f"  Generated {i+1}/{n_variants} DistilBERT/{task_name} variants ({time.time()-t_gen:.1f}s)")

    torch.save(graphs, os.path.join(out_dir, f"graphs_transformer_{task_name}.pt"))
    methods_summary, scatter = evaluate_family_suite(
        graphs, meta_records, "metric", seeds, device,
        ckpt_path=os.path.join(ckpt_dir, f"ssgine_transformer_{task_name}_seed{seeds[0]}.pt"),
    )

    # Feature ablation on SST-2
    ablation = {}
    if task_name == "sst2":
        print("\n[TRANSFORMER SST-2] Running 7-Mode Feature Ablation...")
        for mode in ["full", "no_srank", "no_sparsity", "no_moments", "topology_only", "no_edges", "no_laplacian"]:
            mg = graphs if mode == "full" else [apply_ablation_mask(g, mode) for g in graphs]
            runs = []
            for seed in seeds:
                torch.manual_seed(seed)
                perm = np.random.default_rng(seed).permutation(len(mg))
                n_tr, n_va = int(0.70 * len(mg)), int(0.15 * len(mg))
                tr_l = DataLoader([mg[i] for i in perm[:n_tr]], batch_size=32, shuffle=True)
                va_l = DataLoader([mg[i] for i in perm[n_tr:n_tr + n_va]], batch_size=32, shuffle=False)
                te_l = DataLoader([mg[i] for i in perm[n_tr + n_va:]], batch_size=64, shuffle=False)
                m_g = train_predictor(SSGINEValidator(), tr_l, va_l, epochs=100, lr=2e-3, device=device)
                p, t, _ = predict_with_timing(m_g, te_l, device=device)
                met = compute_metrics(p, t, higher_is_better=True)
                runs.append({"seed": seed, "mse": met["mse"], "rmse": met["rmse"], "spearman_rho": met["spearman_rho"], "kendall_tau": met["kendall_tau"]})
            ablation[mode] = runs
            print(f"  Ablation [{mode:<14}] | MSE={np.mean([r['mse'] for r in runs]):.5f} | rho={np.mean([r['spearman_rho'] for r in runs]):.3f}")

    return {
        "task": f"DistilBERT-GLUE-{task_name.upper()}",
        "metric_name": "Accuracy" if task_name == "sst2" else "F1",
        "num_variants": n_variants,
        "base_acc": base_acc,
        "base_f1": base_f1,
        "methods": methods_summary,
        "scatter_seed0": scatter,
        "ablation": ablation,
    }


# =====================================================================
# 3. Real Vision Transformer (ViT-Tiny on CIFAR-10)
# =====================================================================

def run_vit_cifar10(data_dir, n_variants, seeds, device, out_dir):
    print(f"\n{'='*78}\n[TRANSFORMER] REAL ViT-TINY ON CIFAR-10 ({n_variants} models)\n{'='*78}")
    tf_tr = T.Compose([
        T.Resize(224), T.RandomHorizontalFlip(), T.ToTensor(),
        T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])
    tf_te = T.Compose([
        T.Resize(224), T.ToTensor(),
        T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])
    tr_ds = HFCifarDataset("cifar10", split="train", transform=tf_tr)
    te_ds = HFCifarDataset("cifar10", split="test", transform=tf_te)
    # Use 2,000-image deterministic test subset for fast exact evaluation across 200 ViT variants
    te_sub = torch.utils.data.Subset(te_ds, list(range(0, 10000, 5)))
    tr_loader = torch.utils.data.DataLoader(tr_ds, batch_size=128, shuffle=True, num_workers=4, pin_memory=True)
    te_loader = torch.utils.data.DataLoader(te_sub, batch_size=256, shuffle=False, num_workers=4, pin_memory=True)

    proxy_x, proxy_y = next(iter(torch.utils.data.DataLoader(tr_ds, batch_size=8, shuffle=False)))

    ckpt_dir = os.path.join(out_dir, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    ckpt_path = os.path.join(ckpt_dir, "vit_tiny_cifar10.pt")

    base_model = timm.create_model("vit_tiny_patch16_224", pretrained=True, num_classes=10).to(device)

    @torch.no_grad()
    def eval_vit(mod):
        mod.eval()
        c, tot = 0, 0
        for x, y in te_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=device.startswith("cuda")):
                logits = mod(x)
            c += int((logits.argmax(dim=-1) == y).sum().item())
            tot += int(y.size(0))
        return c / max(1, tot)

    if os.path.exists(ckpt_path):
        base_model.load_state_dict(torch.load(ckpt_path, map_location=device))
        base_acc = eval_vit(base_model)
        print(f"  Loaded cached ViT-Tiny/CIFAR-10: Acc={base_acc*100:.2f}%")
    else:
        t0 = time.time()
        opt = torch.optim.AdamW(base_model.parameters(), lr=3e-4, weight_decay=0.01)
        scaler = torch.amp.GradScaler("cuda", enabled=device.startswith("cuda"))
        for _ in range(3):
            base_model.train()
            for x, y in tr_loader:
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=device.startswith("cuda")):
                    loss = F.cross_entropy(base_model(x), y)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
        base_acc = eval_vit(base_model)
        torch.save(base_model.state_dict(), ckpt_path)
        print(f"  Fine-tuned ViT-Tiny/CIFAR-10 in {time.time()-t0:.1f}s | Acc={base_acc*100:.2f}%")

    base_state = copy.deepcopy(base_model.cpu().state_dict())
    rng = np.random.default_rng(242)
    graphs = []
    meta_records = []
    t_gen = time.time()

    for i in range(n_variants):
        mod = copy.deepcopy(base_model)
        mod.load_state_dict(base_state)
        mod = mod.to(device)
        ptype = rng.choice(["head_or_attn_prune", "unstructured_prune", "gaussian_noise", "quantize", "svd", "combined"])
        p_info = perturb_transformer_or_mlp(mod, ptype, rng, is_transformer=True)

        acc = eval_vit(mod)
        g = build_graph_from_pytorch_model(mod.cpu(), y_value=acc, architecture_hint="transformer")
        mod = mod.to(device)
        naswot = compute_real_naswot(mod, proxy_x, device=device)
        ntk = compute_real_ntk_cond(mod, proxy_x, device=device, max_batch=6)
        synflow = compute_real_synflow(mod, proxy_x, device=device)
        snip, gradnorm = compute_real_snip_and_gradnorm(mod, proxy_x, proxy_y, device=device)

        g.family = "transformer_vit"
        graphs.append(g)
        meta_records.append({
            "idx": i, **p_info, "metric": acc,
            "naswot": naswot, "ntk": ntk, "synflow": synflow, "snip": snip, "gradnorm": gradnorm,
        })
        if (i + 1) % 50 == 0:
            print(f"  Generated {i+1}/{n_variants} ViT-Tiny/CIFAR-10 variants ({time.time()-t_gen:.1f}s)")

    torch.save(graphs, os.path.join(out_dir, "graphs_transformer_vit.pt"))
    methods_summary, scatter = evaluate_family_suite(
        graphs, meta_records, "metric", seeds, device,
        ckpt_path=os.path.join(ckpt_dir, f"ssgine_transformer_vit_seed{seeds[0]}.pt"),
    )
    return {
        "task": "ViT-Tiny-CIFAR10",
        "metric_name": "Top-1 Accuracy",
        "num_variants": n_variants,
        "base_acc": base_acc,
        "methods": methods_summary,
        "scatter_seed0": scatter,
    }


# =====================================================================
# 4. Pure MLP Family (Fashion-MNIST) + Leave-One-Family-Out OOD Test (R1-1!)
# =====================================================================

class PureMLP(nn.Module):
    def __init__(self, widths=(512, 256, 128), num_classes=10, dropout=0.1):
        super().__init__()
        layers = [nn.Flatten()]
        in_d = 28 * 28
        for w in widths:
            layers += [nn.Linear(in_d, w), nn.LayerNorm(w), nn.ReLU(), nn.Dropout(dropout)]
            in_d = w
        layers.append(nn.Linear(in_d, num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def run_mlp_and_lofo_ood(data_dir, results_root, seeds, device, out_dir):
    print(f"\n{'='*78}\n[OOD] BUILDING UNSEEN PURE MLP FAMILY (Fashion-MNIST) & LOFO OOD STUDY\n{'='*78}")
    tf = T.Compose([T.ToTensor(), T.Normalize((0.2860,), (0.3530,))])
    tr_ds = torchvision.datasets.FashionMNIST(root=data_dir, train=True, download=True, transform=tf)
    te_ds = torchvision.datasets.FashionMNIST(root=data_dir, train=False, download=True, transform=tf)
    tr_loader = torch.utils.data.DataLoader(tr_ds, batch_size=256, shuffle=True, num_workers=2)
    te_loader = torch.utils.data.DataLoader(te_ds, batch_size=512, shuffle=False, num_workers=2)

    @torch.no_grad()
    def eval_mlp(mod):
        mod.eval()
        c, tot = 0, 0
        for x, y in te_loader:
            x, y = x.to(device), y.to(device)
            c += int((mod(x).argmax(dim=-1) == y).sum().item())
            tot += int(y.size(0))
        return c / max(1, tot)

    mlp_configs = {
        "mlp_3layer": (512, 256, 128),
        "mlp_5layer": (512, 384, 256, 128, 64),
    }
    ckpts = {}
    for name, widths in mlp_configs.items():
        m = PureMLP(widths=widths).to(device)
        opt = torch.optim.AdamW(m.parameters(), lr=2e-3, weight_decay=1e-4)
        for _ in range(15):
            m.train()
            for x, y in tr_loader:
                x, y = x.to(device), y.to(device)
                opt.zero_grad(set_to_none=True)
                F.cross_entropy(m(x), y).backward()
                opt.step()
        acc = eval_mlp(m)
        print(f"  Trained {name} on Fashion-MNIST | Test Acc={acc*100:.2f}%")
        ckpts[name] = (widths, copy.deepcopy(m.cpu().state_dict()))

    rng = np.random.default_rng(777)
    mlp_graphs = []
    cnames = list(mlp_configs.keys())
    for i in range(150):
        cname = cnames[i % len(cnames)]
        widths, state = ckpts[cname]
        m = PureMLP(widths=widths)
        m.load_state_dict(state)
        m = m.to(device)
        ptype = rng.choice(["unstructured_prune", "gaussian_noise", "quantize", "svd", "combined"])
        perturb_transformer_or_mlp(m, ptype, rng, is_transformer=False)
        acc = eval_mlp(m)
        g = build_graph_from_pytorch_model(m.cpu(), y_value=acc, architecture_hint="mlp")
        g.family = "mlp_fmnist"
        mlp_graphs.append(g)

    torch.save(mlp_graphs, os.path.join(out_dir, "graphs_mlp_fmnist.pt"))

    # Load all saved real family graphs for unified Leave-One-Family-Out (LOFO) OOD test
    families = {"MLP (Fashion-MNIST)": mlp_graphs}
    candidate_paths = {
        "CNN (CIFAR-10)": os.path.join(results_root, "cnn", "graphs_cnn_cifar10.pt"),
        "RNN (SpeechCommands)": os.path.join(results_root, "rnn", "graphs_rnn_speech.pt"),
        "Transformer (SST-2)": os.path.join(out_dir, "graphs_transformer_sst2.pt"),
        "Transformer (ViT-CIFAR10)": os.path.join(out_dir, "graphs_transformer_vit.pt"),
    }
    from torch_geometric.data import Data
    def _clean_graph(g):
        return Data(x=g.x, edge_index=g.edge_index, edge_attr=g.edge_attr, spec_feats=g.spec_feats, y=g.y)

    families["MLP (Fashion-MNIST)"] = [_clean_graph(g) for g in families["MLP (Fashion-MNIST)"]]
    for fname, fpath in candidate_paths.items():
        if os.path.exists(fpath):
            families[fname] = [_clean_graph(g) for g in torch.load(fpath, weights_only=False)]
            print(f"  Loaded {len(families[fname])} real graphs for {fname}")

    # Run Leave-One-Family-Out OOD + Joint In-Distribution Multi-Family Evaluation (3 seeds)
    lofo_results = {}
    fam_names = list(families.keys())

    # 1. Joint multi-family in-distribution
    joint_runs = []
    for seed in seeds[:3]:
        torch.manual_seed(seed)
        tr_all, va_all, te_by_fam = [], [], {}
        for fn in fam_names:
            gs = families[fn]
            perm = np.random.default_rng(seed).permutation(len(gs))
            n_tr, n_va = int(0.70 * len(gs)), int(0.15 * len(gs))
            tr_all.extend([gs[i] for i in perm[:n_tr]])
            va_all.extend([gs[i] for i in perm[n_tr:n_tr + n_va]])
            te_by_fam[fn] = [gs[i] for i in perm[n_tr + n_va:]]
        mod = train_predictor(
            SSGINEValidator(),
            DataLoader(tr_all, batch_size=32, shuffle=True),
            DataLoader(va_all, batch_size=32, shuffle=False),
            epochs=100, lr=2e-3, device=device,
        )
        per_fam_m = {}
        for fn, te_gs in te_by_fam.items():
            p, t, _ = predict_with_timing(mod, DataLoader(te_gs, batch_size=64, shuffle=False), device=device)
            per_fam_m[fn] = compute_metrics(p, t, higher_is_better=True)
        joint_runs.append(per_fam_m)
    lofo_results["joint_in_distribution"] = joint_runs

    # 2. Strict Zero-Shot Leave-One-Family-Out (OOD)
    for held_out in fam_names:
        ood_runs = []
        for seed in seeds[:3]:
            torch.manual_seed(seed)
            tr_all, va_all = [], []
            for fn in fam_names:
                if fn == held_out:
                    continue
                gs = families[fn]
                perm = np.random.default_rng(seed).permutation(len(gs))
                n_tr = int(0.85 * len(gs))
                tr_all.extend([gs[i] for i in perm[:n_tr]])
                va_all.extend([gs[i] for i in perm[n_tr:]])
            mod = train_predictor(
                SSGINEValidator(),
                DataLoader(tr_all, batch_size=32, shuffle=True),
                DataLoader(va_all, batch_size=32, shuffle=False),
                epochs=100, lr=2e-3, device=device,
            )
            p, t, _ = predict_with_timing(mod, DataLoader(families[held_out], batch_size=64, shuffle=False), device=device)
            m = compute_metrics(p, t, higher_is_better=True)
            m["seed"] = seed
            ood_runs.append(m)
        lofo_results[f"OOD_heldout_{held_out}"] = ood_runs
        print(f"  [LOFO OOD Held-Out: {held_out:<26}] | MSE={np.mean([r['mse'] for r in ood_runs]):.5f} | RMSE={np.mean([r['rmse'] for r in ood_runs]):.4f} | rho={np.mean([r['spearman_rho'] for r in ood_runs]):.3f}±{np.std([r['spearman_rho'] for r in ood_runs]):.3f}")

    # 3. Few-Shot Adaptation on Unseen Pure MLP (K=15 vs K=30 labeled MLP models)
    fewshot_mlp = {}
    for k_shot in [0, 15, 30]:
        runs = []
        for seed in seeds[:3]:
            torch.manual_seed(seed)
            tr_all, va_all = [], []
            for fn in fam_names:
                if fn == "MLP (Fashion-MNIST)":
                    continue
                gs = families[fn]
                perm = np.random.default_rng(seed).permutation(len(gs))
                n_tr = int(0.85 * len(gs))
                tr_all.extend([gs[i] for i in perm[:n_tr]])
                va_all.extend([gs[i] for i in perm[n_tr:]])
            mlp_perm = np.random.default_rng(seed).permutation(len(mlp_graphs))
            if k_shot > 0:
                tr_all.extend([mlp_graphs[i] for i in mlp_perm[:k_shot]])
            te_mlp = [mlp_graphs[i] for i in mlp_perm[k_shot:]]
            mod = train_predictor(
                SSGINEValidator(),
                DataLoader(tr_all, batch_size=32, shuffle=True),
                DataLoader(va_all, batch_size=32, shuffle=False),
                epochs=100, lr=2e-3, device=device,
            )
            p, t, _ = predict_with_timing(mod, DataLoader(te_mlp, batch_size=64, shuffle=False), device=device)
            m = compute_metrics(p, t, higher_is_better=True)
            runs.append({"seed": seed, "mse": m["mse"], "rmse": m["rmse"], "spearman_rho": m["spearman_rho"], "kendall_tau": m["kendall_tau"]})
        fewshot_mlp[f"k_{k_shot}"] = runs
        print(f"  [Few-Shot Unseen MLP K={k_shot:<2}] | MSE={np.mean([r['mse'] for r in runs]):.5f} | rho={np.mean([r['spearman_rho'] for r in runs]):.3f}")

    lofo_results["few_shot_unseen_mlp"] = fewshot_mlp
    return lofo_results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="data/torchvision")
    parser.add_argument("--results_root", type=str, default="results")
    parser.add_argument("--out_dir", type=str, default="results/transformer")
    parser.add_argument("--n_variants", type=int, default=200)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    parser.add_argument("--only_ood", action="store_true")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    res_file = os.path.join(args.out_dir, "transformer_results.json")

    if not args.only_ood:
        sst2_res = run_glue_task("sst2", args.n_variants, args.seeds, args.device, args.out_dir)
        mrpc_res = run_glue_task("mrpc", args.n_variants, args.seeds, args.device, args.out_dir)
        vit_res = run_vit_cifar10(args.data_dir, args.n_variants, args.seeds, args.device, args.out_dir)
        with open(res_file, "w") as f:
            json.dump({"sst2": sst2_res, "mrpc": mrpc_res, "vit_cifar10": vit_res}, f, indent=2)
        print(f"[TRANSFORMER] Saved per-task Transformer results to {res_file}")

    ood_res = run_mlp_and_lofo_ood(args.data_dir, args.results_root, args.seeds, args.device, args.out_dir)
    ood_file = os.path.join(args.results_root, "ood_lofo_results.json")
    with open(ood_file, "w") as f:
        json.dump(ood_res, f, indent=2)
    print(f"[OOD] Saved Leave-One-Family-Out OOD results to {ood_file}")


if __name__ == "__main__":
    main()
