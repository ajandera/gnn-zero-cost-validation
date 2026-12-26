"""
Real RNN Speech Recognition Benchmark on Authentic SpeechCommands Audio
(35 spoken word classes, 64-bin Log-Mel spectrograms).
- Trains 3 real recurrent backbones on GPU: LSTM, GRU, and Bi-LSTM.
- Generates N=300 real perturbed RNN variants (unstructured pruning 10-90%,
  hidden-unit pruning, Gaussian weight noise, uniform quantization INT8/INT4,
  low-rank SVD, and combined perturbations).
- Evaluates TRUE Word/Command Error Rate (Error Rate = 1 - Acc) and Top-1 Accuracy
  on the official SpeechCommands test split.
- Benchmarks SS-GINE against Supervised Baselines (Topology-Only GINE, Plain GIN,
  GCN, Weight-Stats MLP) AND real data-dependent zero-cost proxies (NASWOT, NTK,
  SynFlow, SNIP, GradNorm) with strict OLS calibration on D_train.
- Runs coherent GNNExplainer attribution producing matching heatmap & feature table.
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
import torchaudio
from torch_geometric.loader import DataLoader
from torch_geometric.explain import Explainer, GNNExplainer

from graph_builder import (
    build_graph_from_pytorch_model,
    apply_ablation_mask,
    FEATURE_NAMES,
    NUM_NODE_FEATURES,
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


class SpeechRNN(nn.Module):
    def __init__(self, cell_type="lstm", input_dim=64, hidden_dim=192, num_layers=3,
                 bidirectional=False, num_classes=35, dropout=0.15):
        super().__init__()
        self.cell_type = cell_type
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.in_norm = nn.LayerNorm(hidden_dim)
        rnn_cls = nn.LSTM if cell_type == "lstm" else nn.GRU
        self.rnn = rnn_cls(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=bidirectional,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        out_dim = hidden_dim * (2 if bidirectional else 1)
        self.head_norm = nn.LayerNorm(out_dim)
        self.drop = nn.Dropout(dropout)
        self.fc1 = nn.Linear(out_dim, 128)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        # x: [B, T, 64]
        h = F.relu(self.in_norm(self.input_proj(x)))
        out, _ = self.rnn(h)
        pooled = out.mean(dim=1)
        pooled = self.drop(F.relu(self.fc1(self.head_norm(pooled))))
        return self.fc2(pooled)


def load_speechcommands_tensors(data_dir, cache_path, max_train=24000, max_test=4000):
    """
    Precomputes Log-Mel spectrogram tensors [N, T=32, F=64] from official SpeechCommands
    audio files and caches them to disk for ultra-fast GPU training & evaluation.
    """
    if os.path.exists(cache_path):
        print(f"[RNN] Loading cached SpeechCommands spectrograms from {cache_path}")
        return torch.load(cache_path, weights_only=True)

    print("[RNN] Preparing official SpeechCommands Log-Mel spectrograms (via soundfile)...")
    import soundfile as sf
    mel_tf = torchaudio.transforms.MelSpectrogram(sample_rate=16000, n_fft=512, hop_length=512, n_mels=64)

    def extract_split(subset, max_n, label_to_idx=None):
        ds = torchaudio.datasets.SPEECHCOMMANDS(root=data_dir, subset=subset, download=False)
        if label_to_idx is None:
            labels = sorted(list(set(ds.get_metadata(i)[2] for i in range(len(ds)))))
            label_to_idx = {l: idx for idx, l in enumerate(labels)}

        xs, ys = [], []
        step = max(1, len(ds) // max_n)
        for idx in range(0, len(ds), step):
            if len(xs) >= max_n:
                break
            relpath, sr, label, *_ = ds.get_metadata(idx)
            if label not in label_to_idx:
                continue
            wav_path = os.path.join(os.path.dirname(ds._path), relpath)
            if not os.path.exists(wav_path):
                wav_path = os.path.join(ds._path, relpath)
            if not os.path.exists(wav_path):
                wav_path = os.path.join(data_dir, "SpeechCommands", relpath)
            data_np, _ = sf.read(wav_path, dtype="float32")
            if data_np.ndim > 1:
                data_np = data_np.mean(axis=1)
            wav = torch.from_numpy(data_np).unsqueeze(0)
            if wav.shape[1] < 16000:
                wav = F.pad(wav, (0, 16000 - wav.shape[1]))
            else:
                wav = wav[:, :16000]
            mel = torch.log(mel_tf(wav).squeeze(0).clamp(min=1e-6))  # [64, ~32]
            mel = mel.transpose(0, 1)[:32, :]  # [32, 64]
            if mel.shape[0] < 32:
                mel = F.pad(mel, (0, 0, 0, 32 - mel.shape[0]))
            # Per-utterance standardization
            mel = (mel - mel.mean()) / mel.std().clamp(min=1e-5)
            xs.append(mel.to(torch.float16))
            ys.append(label_to_idx[label])
        return torch.stack(xs), torch.tensor(ys, dtype=torch.long), label_to_idx

    tr_x, tr_y, l2i = extract_split("training", max_train, None)
    te_x, te_y, _ = extract_split("testing", max_test, l2i)
    bundle = {"train_x": tr_x, "train_y": tr_y, "test_x": te_x, "test_y": te_y, "num_classes": len(l2i)}
    torch.save(bundle, cache_path)
    print(f"[RNN] Cached SpeechCommands: train={tr_x.shape}, test={te_x.shape}, classes={len(l2i)}")
    return bundle


def train_rnn_backbone(model, tr_x, tr_y, te_x, te_y, epochs=25, lr=2e-3, device="cuda"):
    model = model.to(device)
    ds = torch.utils.data.TensorDataset(tr_x, tr_y)
    loader = torch.utils.data.DataLoader(ds, batch_size=256, shuffle=True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    for _ in range(epochs):
        model.train()
        for bx, by in loader:
            bx, by = bx.to(device, dtype=torch.float32), by.to(device)
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(bx), by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()
    acc = eval_rnn(model, te_x, te_y, device)
    return model, acc


@torch.no_grad()
def eval_rnn(model, te_x, te_y, device="cuda"):
    model.eval()
    correct, total = 0, 0
    for i in range(0, len(te_x), 512):
        bx = te_x[i:i+512].to(device, dtype=torch.float32)
        by = te_y[i:i+512].to(device)
        preds = model(bx).argmax(dim=-1)
        correct += int((preds == by).sum().item())
        total += int(by.size(0))
    return correct / max(1, total)


@torch.no_grad()
def perturb_rnn_weights(model, ptype, rng):
    params = [p for n, p in model.named_parameters() if p.dim() >= 2]
    info = {"perturbation": str(ptype)}
    if ptype == "unstructured_prune":
        r = float(rng.uniform(0.10, 0.94))
        all_w = torch.cat([p.data.abs().reshape(-1) for p in params])
        k = int(r * all_w.numel())
        if 0 < k < all_w.numel():
            th = torch.kthvalue(all_w, k).values
            for p in params:
                p.data.mul_((p.data.abs() > th).to(p.dtype))
        info["ratio"] = r
    elif ptype == "unit_prune":
        r = float(rng.uniform(0.05, 0.80))
        for p in params:
            if p.shape[0] >= 16:
                norms = p.data.abs().sum(dim=1)
                k = int(r * p.shape[0])
                if 0 < k < p.shape[0]:
                    idx = torch.argsort(norms)[:k]
                    p.data[idx] = 0.0
        info["ratio"] = r
    elif ptype == "gaussian_noise":
        s = float(rng.uniform(0.05, 0.90))
        for p in params:
            std = float(p.data.std().item())
            p.data.add_(torch.randn_like(p.data) * (s * max(std, 1e-3)))
        info["sigma"] = s
    elif ptype == "quantize":
        bits = int(rng.choice([8, 6, 5, 4, 3, 2]))
        qmax = (2 ** (bits - 1)) - 1
        for p in params:
            scale = p.data.abs().max().clamp(min=1e-8) / qmax
            p.data.copy_(torch.round(p.data / scale).clamp(-qmax, qmax) * scale)
        info["bits"] = bits
    elif ptype == "svd":
        rr = float(rng.uniform(0.10, 0.85))
        for p in params:
            mat = p.data.float()
            md = min(mat.shape[0], mat.shape[1])
            r = max(1, int(md * rr))
            if r < md:
                U, S, Vh = torch.linalg.svd(mat, full_matrices=False)
                p.data.copy_(((U[:, :r] * S[:r]) @ Vh[:r, :]).to(p.dtype))
        info["rank_ratio"] = rr
    else:  # combined
        r = float(rng.uniform(0.10, 0.75))
        s = float(rng.uniform(0.03, 0.45))
        all_w = torch.cat([p.data.abs().reshape(-1) for p in params])
        k = int(r * all_w.numel())
        if 0 < k < all_w.numel():
            th = torch.kthvalue(all_w, k).values
            for p in params:
                p.data.mul_((p.data.abs() > th).to(p.dtype))
        for p in params:
            std = float(p.data.std().item())
            p.data.add_(torch.randn_like(p.data) * (s * max(std, 1e-3)))
        info.update({"ratio": r, "sigma": s})
    return info


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="data/speech")
    parser.add_argument("--out_dir", type=str, default="results/rnn")
    parser.add_argument("--n_variants", type=int, default=300)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    ckpt_dir = os.path.join(args.out_dir, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)

    cache_path = os.path.join(args.data_dir, "speechcommands_logmel_cache.pt")
    bundle = load_speechcommands_tensors(args.data_dir, cache_path)
    tr_x, tr_y = bundle["train_x"], bundle["train_y"]
    te_x, te_y = bundle["test_x"], bundle["test_y"]
    num_classes = int(bundle["num_classes"])

    proxy_x = tr_x[:16].float()
    proxy_y = tr_y[:16]

    backbones = {
        "lstm": SpeechRNN("lstm", hidden_dim=192, num_layers=3, bidirectional=False, num_classes=num_classes),
        "gru": SpeechRNN("gru", hidden_dim=192, num_layers=3, bidirectional=False, num_classes=num_classes),
        "bilstm": SpeechRNN("lstm", hidden_dim=160, num_layers=3, bidirectional=True, num_classes=num_classes),
    }

    trained_ckpts = {}
    base_accs = {}
    for bname, model in backbones.items():
        cpath = os.path.join(ckpt_dir, f"speech_{bname}.pt")
        if os.path.exists(cpath):
            model.load_state_dict(torch.load(cpath, map_location=args.device))
            acc = eval_rnn(model.to(args.device), te_x, te_y, args.device)
            print(f"[RNN] Loaded cached {bname} | Test Acc={acc*100:.2f}% (Err={100*(1-acc):.2f}%)")
        else:
            t0 = time.time()
            model, acc = train_rnn_backbone(model, tr_x, tr_y, te_x, te_y, epochs=25, lr=2e-3, device=args.device)
            torch.save(model.state_dict(), cpath)
            print(f"[RNN] Trained {bname} in {time.time()-t0:.1f}s | Test Acc={acc*100:.2f}% (Err={100*(1-acc):.2f}%)")
        trained_ckpts[bname] = copy.deepcopy(model.cpu().state_dict())
        base_accs[bname] = acc

    rng = np.random.default_rng(42)
    bnames = list(backbones.keys())
    graphs = []
    meta_records = []

    t_gen = time.time()
    for i in range(args.n_variants):
        bname = bnames[i % len(bnames)]
        model = copy.deepcopy(backbones[bname])
        model.load_state_dict(trained_ckpts[bname])
        model = model.to(args.device)

        ptype = rng.choice(["unstructured_prune", "unit_prune", "gaussian_noise", "quantize", "svd", "combined"])
        p_info = perturb_rnn_weights(model, ptype, rng)
        true_acc = eval_rnn(model, te_x, te_y, args.device)
        true_err = 1.0 - true_acc  # Spoken Word / Command Error Rate (lower is better)

        # Unified target alignment: store accuracy-aligned fidelity y = true_acc in [0, 1]
        g = build_graph_from_pytorch_model(model.cpu(), y_value=true_acc, architecture_hint="rnn")
        model = model.to(args.device)
        # Note: CuDNN RNN backward cannot run in eval mode; disable CuDNN RNN kernel for autograd proxies
        naswot = compute_real_naswot(model, proxy_x, device=args.device)
        with torch.backends.cudnn.flags(enabled=False):
            ntk = compute_real_ntk_cond(model, proxy_x, device=args.device, max_batch=8)
            synflow = compute_real_synflow(model, proxy_x, device=args.device)
            snip, gradnorm = compute_real_snip_and_gradnorm(model, proxy_x, proxy_y, device=args.device)

        g.family = "rnn_speech"
        g.backbone = bname
        graphs.append(g)
        meta_records.append({
            "idx": i, "backbone": bname, **p_info,
            "true_acc": true_acc, "true_err": true_err,
            "naswot": naswot, "ntk": ntk, "synflow": synflow, "snip": snip, "gradnorm": gradnorm,
        })
        if (i + 1) % 60 == 0:
            print(f"[RNN] Generated & evaluated {i+1}/{args.n_variants} models ({time.time()-t_gen:.1f}s)")

    torch.save(graphs, os.path.join(args.out_dir, "graphs_rnn_speech.pt"))

    trues_acc = np.array([r["true_acc"] for r in meta_records], dtype=np.float64)
    print(f"[RNN] True Acc summary: min={trues_acc.min():.4f}, max={trues_acc.max():.4f}, var={np.var(trues_acc):.5f}")

    methods_summary = {}
    sup_specs = [
        ("SS-GINE", lambda: SSGINEValidator(), "full"),
        ("Topology-Only GINE", lambda: SSGINEValidator(), "topology_only"),
        ("Plain GIN", lambda: SupervisedPlainGINPredictor(), "no_edges"),
        ("GCN Predictor", lambda: SupervisedGCNPredictor(), "topology_only"),
        ("Weight-Stats MLP", lambda: WeightStatsMLPPredictor(), "full"),
    ]

    seed0_preds, seed0_trues = None, None
    ssgine_seed0, te_loader_seed0 = None, None

    for mname, ctor, ab_mode in sup_specs:
        mg = graphs if ab_mode == "full" else [apply_ablation_mask(g, ab_mode) for g in graphs]
        runs = []
        for seed in args.seeds:
            torch.manual_seed(seed)
            perm = np.random.default_rng(seed).permutation(len(mg))
            n_tr, n_va = int(0.70 * len(mg)), int(0.15 * len(mg))
            tr_l = DataLoader([mg[i] for i in perm[:n_tr]], batch_size=32, shuffle=True)
            va_l = DataLoader([mg[i] for i in perm[n_tr:n_tr + n_va]], batch_size=32, shuffle=False)
            te_l = DataLoader([mg[i] for i in perm[n_tr + n_va:]], batch_size=64, shuffle=False)

            mod = train_predictor(ctor(), tr_l, va_l, epochs=100, lr=2e-3, device=args.device)
            p, t, ms_g = predict_with_timing(mod, te_l, device=args.device)
            # Metrics on error rate (1 - acc) have identical MSE/RMSE/MAE/rho/tau to acc!
            m = compute_metrics(1.0 - p, 1.0 - t, higher_is_better=False)
            m["ms_per_graph"] = ms_g
            m["seed"] = seed
            runs.append(m)
            if mname == "SS-GINE" and seed == args.seeds[0]:
                seed0_preds = (1.0 - p).tolist()
                seed0_trues = (1.0 - t).tolist()
                ssgine_seed0 = mod
                te_loader_seed0 = DataLoader([mg[i] for i in perm[n_tr + n_va:]], batch_size=1, shuffle=False)
                torch.save(mod.state_dict(), os.path.join(ckpt_dir, f"ssgine_rnn_seed{seed}.pt"))

        methods_summary[mname] = runs
        print(f"  {mname:<22} | MSE={np.mean([r['mse'] for r in runs]):.5f} | RMSE={np.mean([r['rmse'] for r in runs]):.4f} | rho={np.mean([r['spearman_rho'] for r in runs]):.3f}±{np.std([r['spearman_rho'] for r in runs]):.3f}")

    # Real Zero-Cost Proxies with strict OLS calibration on error rate
    trues_err = 1.0 - trues_acc
    for pname in ["naswot", "ntk", "synflow", "snip", "gradnorm"]:
        raw = np.array([r[pname] for r in meta_records], dtype=np.float64)
        runs = []
        for seed in args.seeds:
            perm = np.random.default_rng(seed).permutation(len(graphs))
            n_tr, n_va = int(0.70 * len(graphs)), int(0.15 * len(graphs))
            tr_idx, te_idx = perm[:n_tr], perm[n_tr + n_va:]
            cal_preds = calibrate_proxy_ols(raw[tr_idx], trues_err[tr_idx], raw[te_idx])
            m = compute_metrics(cal_preds, trues_err[te_idx], higher_is_better=False)
            m["seed"] = seed
            runs.append(m)
        methods_summary[f"Proxy:{pname}"] = runs
        print(f"  Proxy:{pname:<16} | MSE={np.mean([r['mse'] for r in runs]):.5f} | rho={np.mean([r['spearman_rho'] for r in runs]):.3f}±{np.std([r['spearman_rho'] for r in runs]):.3f}")

    # Random baseline
    rnd_runs = []
    for seed in args.seeds:
        rng_s = np.random.default_rng(seed + 999)
        perm = np.random.default_rng(seed).permutation(len(graphs))
        n_tr, n_va = int(0.70 * len(graphs)), int(0.15 * len(graphs))
        tr_idx, te_idx = perm[:n_tr], perm[n_tr + n_va:]
        r_preds = rng_s.uniform(trues_err[tr_idx].min(), trues_err[tr_idx].max(), size=len(te_idx))
        m = compute_metrics(r_preds, trues_err[te_idx], higher_is_better=False)
        m["seed"] = seed
        rnd_runs.append(m)
    methods_summary["Random Baseline"] = rnd_runs

    # Coherent GNNExplainer Attribution (exact same feature list for heatmap + summary table!)
    print("[RNN] Running Real GNNExplainer Attribution...")
    ssgine_seed0.eval()

    class _ExplainerWrap(nn.Module):
        def __init__(self, inner, edge_attr, spec_feats):
            super().__init__()
            self.inner = inner
            self.edge_attr = edge_attr
            self.spec_feats = spec_feats
        def forward(self, x, edge_index):
            return self.inner(x, edge_index, self.edge_attr, None, self.spec_feats).unsqueeze(-1)

    group_defs = [
        ("Layer Type (LSTM/GRU/FC)", list(range(0, 11))),
        ("Hidden & Param Dims", [11, 12, 15]),
        ("Graph Degree & Depth", [16, 17, 18]),
        ("Weight Mean (mu)", [19]),
        ("Weight Variance (sigma^2)", [20]),
        ("Stable Rank (srank)", [21]),
        ("Weight Sparsity (sp)", [22]),
        ("Log Spectral Norm", [23]),
    ]
    n_bins = 5
    heatmap_acc = np.zeros((len(group_defs), n_bins), dtype=np.float64)
    cnt = 0
    for idx_g, g_item in enumerate(te_loader_seed0):
        if idx_g >= 20:
            break
        g_item = g_item.to(args.device)
        wrap = _ExplainerWrap(ssgine_seed0, g_item.edge_attr, g_item.spec_feats)
        exp_algo = Explainer(
            model=wrap,
            algorithm=GNNExplainer(epochs=60),
            explanation_type="model",
            node_mask_type="attributes",
            edge_mask_type="object",
            model_config=dict(mode="regression", task_level="graph", return_type="raw"),
        )
        exp = exp_algo(g_item.x, g_item.edge_index)
        nm = exp.node_mask.detach().cpu().numpy()
        edges_b = np.linspace(0, nm.shape[0], n_bins + 1, dtype=int)
        for gi, (_, fidxs) in enumerate(group_defs):
            for bi in range(n_bins):
                lo, hi = edges_b[bi], max(edges_b[bi] + 1, edges_b[bi + 1])
                heatmap_acc[gi, bi] += float(nm[lo:hi, fidxs].mean())
        cnt += 1

    hm = heatmap_acc / max(1, cnt)
    hm_norm = ((hm - hm.min()) / max(1e-8, hm.max() - hm.min())).tolist()
    explainer_summary = {
        "group_names": [g[0] for g in group_defs],
        "depth_bins": ["Layer 1", "Layer 2", "Layer 3", "Layer 4", "Layer 5"],
        "heatmap_matrix": hm_norm,
        "group_mean_scores": [float(np.mean(r)) for r in hm_norm],
    }

    out = {
        "dataset": "SpeechCommands (35-word real audio)",
        "num_variants": args.n_variants,
        "base_backbone_accuracies": base_accs,
        "methods": methods_summary,
        "scatter_seed0_error_rate": {"preds": seed0_preds, "trues": seed0_trues},
        "gnnexplainer": explainer_summary,
    }
    out_file = os.path.join(args.out_dir, "rnn_speech_results.json")
    with open(out_file, "w") as f:
        json.dump(out, f, indent=2)
    print(f"[RNN] Saved authentic results to {out_file}")


if __name__ == "__main__":
    main()
