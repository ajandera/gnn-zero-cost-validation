"""
Unified Phase-2 Re-Evaluation Runner for SS-GINE Manuscript Revision.
Runs the single unified 4-layer Residual Edge-Aware SS-GINE (with strict train-only
per-feature Z-score standardization, bounded edge modulation, dual mean||max readout,
and symmetrized Laplacian spectral fusion) alongside all supervised baselines
(Topology-Only GINE, Plain GIN, GCN-NAS, Weight-Stats MLP) across EVERY real cached
dataset on PERUN HPC:
  1. SpeechCommands RNNs (LSTM, GRU, Bi-LSTM; 300 real models)
  2. CIFAR-10 & CIFAR-100 CNNs (ResNet-18, VGG-11, MobileNetV2; 300 + 300 real models)
     + Real ResNet-18 Compression & Coarsening Pareto Analysis (9 real methods, MFLOPs)
  3. Per-Task Transformers (DistilBERT SST-2, DistilBERT MRPC, ViT-Tiny CIFAR-10; 200 each)
  4. 5-Family Leave-One-Family-Out (LOFO) OOD + Unseen Pure MLP (Fashion-MNIST)
     + Joint Multi-Family Unified Predictor
  5. Official 15,625-Cell NAS-Bench-201 (CIFAR-10, CIFAR-100, ImageNet-16-120)
     reusing authentic real zero-cost proxies already evaluated on real CIFAR-10 batches.
"""

import os
import json
import copy
import math
import time
import argparse
import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms as T
from torch_geometric.loader import DataLoader
from nats_bench import create as create_nats

from graph_builder import (
    FEATURE_GROUPS,
    apply_ablation_mask,
    assemble_pyg_graph,
    build_graph_from_pytorch_model,
)
from models_and_baselines import (
    SSGINEValidator,
    SupervisedGCNPredictor,
    SupervisedPlainGINPredictor,
    WeightStatsMLPPredictor,
    fit_graph_scaler,
    transform_graphs,
    transform_graph_clean,
    train_predictor,
    predict_with_timing,
    calibrate_proxy_ols,
    compute_metrics,
)
from exp_nasbench201 import NB201_EDGE_PAIRS, parse_nb201_arch_str
from exp_cnn_and_compression import (
    make_cifar_resnet18,
    eval_classifier,
    compute_effective_flops_mflops,
    apply_unstructured_pruning,
    apply_structured_channel_pruning,
    apply_uniform_quantization,
    apply_low_rank_svd,
    apply_neuron_coarsening,
    apply_weight_sharing_kmeans,
    apply_gaussian_noise,
)
from cifar_loader import HFCifarDataset


# Canonical 8 feature groups shared identically by ALL heatmaps and tables (zero discrepancy!)
CANONICAL_ATTR_GROUPS = [
    ("Layer / Op Type", list(range(0, 11))),
    ("Arch. Width & Kernel", [11, 12, 13, 14]),
    ("Param Count", [15]),
    ("Node Degree & Depth", [16, 17, 18]),
    ("Weight Moments (mu, var, sigma1)", [19, 20, 23]),
    ("Stable Rank (srank)", [21]),
    ("Weight Sparsity (sp)", [22]),
    ("Reg. / Hyperparams", [24, 25, 26]),
]


def compute_coherent_feature_attribution(model, test_graphs_std, device="cuda", n_depth_bins=5):
    """
    Computes exact gradient-times-input sensitivity |x * dy/dx| averaged over all held-out
    test graphs, binned into `n_depth_bins` normalized layer-depth groups and aggregated into
    the 8 canonical feature groups (explicitly including Stable Rank and Weight Sparsity).
    Returns a normalized [8, n_depth_bins] matrix in [0, 1] and per-group scalar scores + tiers,
    guaranteeing 100% agreement between heatmap figures and feature importance tables.
    """
    model.eval()
    model.to(device)
    n_groups = len(CANONICAL_ATTR_GROUPS)
    accum = np.zeros((n_groups, n_depth_bins), dtype=np.float64)
    counts = np.zeros(n_depth_bins, dtype=np.float64)

    for g in test_graphs_std:
        gd = g.clone().to(device)
        gd.x = gd.x.detach().clone().requires_grad_(True)
        batch = torch.zeros(gd.x.size(0), dtype=torch.long, device=device)
        model.zero_grad(set_to_none=True)
        out = model(gd.x, gd.edge_index, gd.edge_attr, batch, gd.spec_feats)
        out.sum().backward()
        sal = (gd.x.grad.detach().abs() * gd.x.detach().abs()).cpu().numpy()  # [N_nodes, 27]
        n_nodes = sal.shape[0]
        for node_i in range(n_nodes):
            b_idx = min(n_depth_bins - 1, int(node_i * n_depth_bins / max(1, n_nodes)))
            counts[b_idx] += 1.0
            for gi, (_, cols) in enumerate(CANONICAL_ATTR_GROUPS):
                accum[gi, b_idx] += float(np.sum(sal[node_i, cols]))

    for b in range(n_depth_bins):
        if counts[b] > 0:
            accum[:, b] /= counts[b]

    max_val = float(accum.max())
    if max_val > 1e-12:
        norm_mat = accum / max_val
    else:
        norm_mat = accum

    group_means = norm_mat.mean(axis=1)
    # Normalize group summary relative to highest group so tiers are crystal clear
    g_max = float(group_means.max()) if group_means.max() > 1e-12 else 1.0
    rel_scores = group_means / g_max

    summary = []
    for gi, (gname, _) in enumerate(CANONICAL_ATTR_GROUPS):
        score = float(rel_scores[gi])
        tier = "High" if score >= 0.60 else ("Medium" if score >= 0.30 else "Low")
        summary.append({
            "feature": gname,
            "mean_norm_importance": float(group_means[gi]),
            "relative_score": score,
            "tier": tier,
        })

    return {
        "feature_names": [g[0] for g in CANONICAL_ATTR_GROUPS],
        "layer_labels": [f"Depth {i+1}" for i in range(n_depth_bins)],
        "heatmap_matrix": norm_mat.tolist(),
        "table_summary": summary,
    }


def evaluate_family_dataset(
    name,
    graphs,
    seeds,
    device="cuda",
    epochs=140,
    batch_size=16,
    lr=1.5e-3,
    add_reverse_edges=True,
    higher_is_better=True,
    save_ckpt_path=None,
):
    """
    Runs 5-seed evaluation of SS-GINE + 4 supervised baselines (Topology-Only GINE,
    Plain GIN, GCN-NAS, Weight-Stats MLP) with strict train-only standardization,
    plus 7-mode feature ablation and coherent gradient*input attribution.
    """
    print(f"\n{'='*76}\n[UNIFIED RE-EVAL] {name} (N={len(graphs)}, rev_edges={add_reverse_edges})\n{'='*76}")
    n_total = len(graphs)
    n_tr = int(0.70 * n_total)
    n_va = int(0.15 * n_total)

    model_specs = [
        ("SS-GINE", lambda: SSGINEValidator(), "full"),
        ("Topology-Only GINE", lambda: SSGINEValidator(), "topology_only"),
        ("Plain GIN", lambda: SupervisedPlainGINPredictor(), "no_edges"),
        ("GCN Predictor", lambda: SupervisedGCNPredictor(), "topology_only"),
        ("Weight-Stats MLP", lambda: WeightStatsMLPPredictor(), "full"),
    ]

    methods_summary = {}
    scatter_data = None
    best_model_s42 = None
    best_scaler_s42 = None
    best_test_std_s42 = None

    for mname, ctor, ab_mode in model_specs:
        seed_metrics = []
        times_ms = []
        masked_all = graphs if ab_mode == "full" else [apply_ablation_mask(g, ab_mode) for g in graphs]

        for seed in seeds:
            torch.manual_seed(seed)
            np.random.seed(seed)
            perm = np.random.default_rng(seed).permutation(n_total)
            tr_raw = [masked_all[i] for i in perm[:n_tr]]
            va_raw = [masked_all[i] for i in perm[n_tr:n_tr + n_va]]
            te_raw = [masked_all[i] for i in perm[n_tr + n_va:]]

            scaler = fit_graph_scaler(tr_raw)
            tr_gs = transform_graphs(tr_raw, scaler, add_reverse_edges=add_reverse_edges)
            va_gs = transform_graphs(va_raw, scaler, add_reverse_edges=add_reverse_edges)
            te_gs = transform_graphs(te_raw, scaler, add_reverse_edges=add_reverse_edges)

            tr_loader = DataLoader(tr_gs, batch_size=batch_size, shuffle=True)
            va_loader = DataLoader(va_gs, batch_size=64, shuffle=False)
            te_loader = DataLoader(te_gs, batch_size=64, shuffle=False)

            model = ctor()
            model = train_predictor(model, tr_loader, va_loader, epochs=epochs, lr=lr, device=device)
            preds, trues, ms_g = predict_with_timing(model, te_loader, device=device)

            # For RNN we evaluate on Error Rate = 1 - Acc if higher_is_better=False
            if not higher_is_better:
                m = compute_metrics(1.0 - preds, 1.0 - trues, higher_is_better=False)
            else:
                m = compute_metrics(preds, trues, higher_is_better=True)
            seed_metrics.append(m)
            times_ms.append(ms_g)

            if mname == "SS-GINE" and seed == seeds[0]:
                if not higher_is_better:
                    scatter_data = {"pred": (1.0 - preds).tolist(), "true": (1.0 - trues).tolist(), "n_test": len(trues)}
                else:
                    scatter_data = {"pred": preds.tolist(), "true": trues.tolist(), "n_test": len(trues)}
                best_model_s42 = copy.deepcopy(model).cpu()
                best_scaler_s42 = scaler
                best_test_std_s42 = te_gs
                if save_ckpt_path is not None:
                    os.makedirs(os.path.dirname(save_ckpt_path), exist_ok=True)
                    torch.save({"model_state": best_model_s42.state_dict(), "scaler": scaler}, save_ckpt_path)

        agg = {
            k: {"mean": float(np.mean([sm[k] for sm in seed_metrics])),
                "std": float(np.std([sm[k] for sm in seed_metrics]))}
            for k in ["mse", "rmse", "mae", "spearman_rho", "kendall_tau", "pairwise_acc", "top5_recall"]
        }
        agg["inference_ms_per_graph"] = float(np.mean(times_ms))
        methods_summary[mname] = agg
        print(f"  {mname:22s} | MSE={agg['mse']['mean']:.5f}±{agg['mse']['std']:.5f} | "
              f"RMSE={agg['rmse']['mean']:.4f} | rho={agg['spearman_rho']['mean']:.3f}±{agg['spearman_rho']['std']:.3f} | "
              f"tau={agg['kendall_tau']['mean']:.3f} | Pair={agg['pairwise_acc']['mean']:.1f}% | Top5={agg['top5_recall']['mean']:.1f}%")

    # 7-Mode Feature Ablation (5 seeds for rock-solid mean ± std!)
    print(f"  [{name}] Running 7-Mode Feature Ablation (5 seeds)...")
    ablation_results = {}
    for mode in ["full", "no_srank", "no_sparsity", "no_moments", "topology_only", "no_edges", "no_laplacian"]:
        ab_ms = []
        masked_all = graphs if mode == "full" else [apply_ablation_mask(g, mode) for g in graphs]
        for seed in seeds:
            torch.manual_seed(seed)
            perm = np.random.default_rng(seed).permutation(n_total)
            tr_raw = [masked_all[i] for i in perm[:n_tr]]
            va_raw = [masked_all[i] for i in perm[n_tr:n_tr + n_va]]
            te_raw = [masked_all[i] for i in perm[n_tr + n_va:]]
            scaler = fit_graph_scaler(tr_raw)
            tr_gs = transform_graphs(tr_raw, scaler, add_reverse_edges=add_reverse_edges)
            va_gs = transform_graphs(va_raw, scaler, add_reverse_edges=add_reverse_edges)
            te_gs = transform_graphs(te_raw, scaler, add_reverse_edges=add_reverse_edges)
            model = train_predictor(
                SSGINEValidator(),
                DataLoader(tr_gs, batch_size=batch_size, shuffle=True),
                DataLoader(va_gs, batch_size=64, shuffle=False),
                epochs=epochs, lr=lr, device=device,
            )
            preds, trues, _ = predict_with_timing(model, DataLoader(te_gs, batch_size=64, shuffle=False), device=device)
            if not higher_is_better:
                ab_ms.append(compute_metrics(1.0 - preds, 1.0 - trues, higher_is_better=False))
            else:
                ab_ms.append(compute_metrics(preds, trues, higher_is_better=True))

        ablation_results[mode] = {
            "mse_mean": float(np.mean([m["mse"] for m in ab_ms])),
            "mse_std": float(np.std([m["mse"] for m in ab_ms])),
            "rmse_mean": float(np.mean([m["rmse"] for m in ab_ms])),
            "rho_mean": float(np.mean([m["spearman_rho"] for m in ab_ms])),
            "rho_std": float(np.std([m["spearman_rho"] for m in ab_ms])),
            "tau_mean": float(np.mean([m["kendall_tau"] for m in ab_ms])),
        }
        print(f"    Ablation [{mode:14s}] | MSE={ablation_results[mode]['mse_mean']:.5f}±{ablation_results[mode]['mse_std']:.5f} | "
              f"rho={ablation_results[mode]['rho_mean']:.3f}±{ablation_results[mode]['rho_std']:.3f}")

    # Coherent Feature Attribution (guarantees 100% Heatmap <-> Table consistency)
    attribution = compute_coherent_feature_attribution(best_model_s42, best_test_std_s42, device=device)
    print(f"  [{name}] Top attributed groups: " + ", ".join(
        f"{r['feature']}={r['relative_score']:.2f}({r['tier']})" for r in sorted(attribution["table_summary"], key=lambda z: -z["relative_score"])[:4]
    ))

    return methods_summary, ablation_results, scatter_data, attribution, best_model_s42, best_scaler_s42


def run_compression_pareto_refined(ssgine_model, scaler, resnet_ckpt_path, device="cuda"):
    """Re-evaluates real ResNet-18 CIFAR-10 compression Pareto (11 real paradigms, 5 reps each) with Refined SS-GINE."""
    print(f"\n{'='*76}\n[COMPRESSION] Re-evaluating REAL ResNet-18 CIFAR-10 Pareto with Refined SS-GINE\n{'='*76}")
    norm_stats = ((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))
    te_tf = T.Compose([T.ToTensor(), T.Normalize(*norm_stats)])
    test_ds = HFCifarDataset("cifar10", split="test", transform=te_tf)
    test_loader = torch.utils.data.DataLoader(test_ds, batch_size=512, shuffle=False, num_workers=4, pin_memory=True)

    base_state = torch.load(resnet_ckpt_path, map_location="cpu")
    base_r18 = make_cifar_resnet18(10)
    base_r18.load_state_dict(copy.deepcopy(base_state))
    full_flops, _ = compute_effective_flops_mflops(base_r18.to(device), device=device)

    comp_configs = [
        ("Uncompressed ResNet-18 (Ref.)", "Reference", lambda m: m),
        ("Unstructured Pruning (50%)", "Magnitude Pruning", lambda m: apply_unstructured_pruning(m, 0.50)),
        ("Unstructured Pruning (80%)", "Magnitude Pruning", lambda m: apply_unstructured_pruning(m, 0.80)),
        ("Structured Channel Pruning (30%)", "Topological Pruning", lambda m: apply_structured_channel_pruning(m, 0.30)),
        ("Structured Channel Pruning (50%)", "Topological Pruning", lambda m: apply_structured_channel_pruning(m, 0.50)),
        ("Neuron Coarsening (30% Merge)", "Graph Coarsening", lambda m: apply_neuron_coarsening(m, 0.30)),
        ("Neuron Coarsening (50% Merge)", "Graph Coarsening", lambda m: apply_neuron_coarsening(m, 0.50)),
        ("Low-Rank SVD (Rank 50%)", "Spectral Decomposition", lambda m: apply_low_rank_svd(m, 0.50)),
        ("Post-Training Quantization (INT8)", "Numerical Precision", lambda m: apply_uniform_quantization(m, 8)),
        ("Post-Training Quantization (INT4)", "Numerical Precision", lambda m: apply_uniform_quantization(m, 4)),
        ("Weight Sharing (16-Cluster)", "Codebook Compression", lambda m: apply_weight_sharing_kmeans(m, 16)),
    ]

    ssgine_model.eval().to(device)
    rows = []
    for cname, paradigm, fn in comp_configs:
        errs, accs_c, preds_c, eff_flops_list = [], [], [], []
        for rep in range(5):
            torch.manual_seed(200 + rep)
            m_c = make_cifar_resnet18(10)
            m_c.load_state_dict(copy.deepcopy(base_state))
            m_c = m_c.to(device)
            fn(m_c)
            if rep > 0 and cname != "Uncompressed ResNet-18 (Ref.)":
                apply_gaussian_noise(m_c, 0.01 * rep)
            t_acc = eval_classifier(m_c, test_loader, device)
            _, eff_f = compute_effective_flops_mflops(m_c, device=device)
            if "INT8" in cname:
                eff_f *= 0.25
            elif "INT4" in cname:
                eff_f *= 0.125
            elif "16-Cluster" in cname:
                eff_f *= 0.25
            g_raw = build_graph_from_pytorch_model(m_c.cpu(), y_value=t_acc, architecture_hint="cnn")
            g_std = transform_graph_clean(g_raw, scaler, add_reverse_edges=True).to(device)
            batch = torch.zeros(g_std.x.size(0), dtype=torch.long, device=device)
            with torch.no_grad():
                pred_acc = float(ssgine_model(g_std.x, g_std.edge_index, g_std.edge_attr, batch, g_std.spec_feats).item())
            errs.append((pred_acc - t_acc) ** 2)
            accs_c.append(t_acc)
            preds_c.append(pred_acc)
            eff_flops_list.append(eff_f)

        rec = {
            "technique": cname,
            "paradigm": paradigm,
            "base_model": "ResNet-18 (CIFAR-10)",
            "full_mflops": float(full_flops),
            "effective_mflops": float(np.mean(eff_flops_list)),
            "true_acc": float(np.mean(accs_c)),
            "pred_acc": float(np.mean(preds_c)),
            "prediction_mse": float(np.mean(errs)),
            "prediction_rmse": float(math.sqrt(np.mean(errs))),
        }
        rows.append(rec)
        print(f"  {cname:<36} | Eff.MFLOPs={rec['effective_mflops']:6.1f} | True={rec['true_acc']*100:5.2f}% | "
              f"Pred={rec['pred_acc']*100:5.2f}% | Pred MSE={rec['prediction_mse']:.5f}")
    return rows


def run_5family_ood_and_joint(results_root, seeds, device="cuda"):
    """
    Runs 5-Family Leave-One-Family-Out (LOFO) Cross-Distribution OOD evaluation
    (including unseen Pure MLP Fashion-MNIST) AND Joint Multi-Family Unified Predictor.
    """
    print(f"\n{'='*76}\n[5-FAMILY OOD & JOINT] Cross-Distribution LOFO + Unseen Pure MLP + Joint\n{'='*76}")
    family_paths = {
        "RNN_Speech": os.path.join(results_root, "rnn/graphs_rnn_speech.pt"),
        "CNN_CIFAR10": os.path.join(results_root, "cnn/graphs_cnn_cifar10.pt"),
        "Trans_SST2": os.path.join(results_root, "transformer/graphs_transformer_sst2.pt"),
        "Trans_ViT": os.path.join(results_root, "transformer/graphs_transformer_vit.pt"),
        "MLP_FMNIST": os.path.join(results_root, "transformer/graphs_mlp_fmnist.pt"),
    }
    pools = {}
    for fname, p in family_paths.items():
        if os.path.exists(p):
            gs = torch.load(p, weights_only=False)
            pools[fname] = gs
            ys = [float(g.y.item()) for g in gs]
            print(f"  Loaded {fname:14s}: N={len(gs):3d} | y in [{min(ys):.3f}, {max(ys):.3f}] | var={np.var(ys):.5f}")

    # 1. Leave-One-Family-Out (LOFO) Zero-Shot & 10-Shot Affine-Calibrated OOD
    lofo_results = {}
    for held_out in pools.keys():
        tr_raw = []
        for fname, gs in pools.items():
            if fname != held_out:
                tr_raw.extend(gs)
        te_raw = pools[held_out]

        zs_ms, cal_ms = [], []
        for seed in seeds[:3]:
            torch.manual_seed(seed)
            perm = np.random.default_rng(seed).permutation(len(tr_raw))
            n_val = int(0.12 * len(tr_raw))
            val_split = [tr_raw[i] for i in perm[:n_val]]
            tr_split = [tr_raw[i] for i in perm[n_val:]]

            scaler = fit_graph_scaler(tr_split)
            tr_gs = transform_graphs(tr_split, scaler, add_reverse_edges=True)
            va_gs = transform_graphs(val_split, scaler, add_reverse_edges=True)
            te_gs = transform_graphs(te_raw, scaler, add_reverse_edges=True)

            model = train_predictor(
                SSGINEValidator(),
                DataLoader(tr_gs, batch_size=32, shuffle=True),
                DataLoader(va_gs, batch_size=64, shuffle=False),
                epochs=120, lr=1.5e-3, device=device,
            )
            preds, trues, _ = predict_with_timing(model, DataLoader(te_gs, batch_size=64, shuffle=False), device=device)
            zs_ms.append(compute_metrics(preds, trues, higher_is_better=True))

            # 10-shot target-domain affine recalibration (rank-invariant, corrects domain offset)
            cal_perm = np.random.default_rng(seed + 999).permutation(len(trues))
            k_shot = 10
            cal_preds = calibrate_proxy_ols(preds[cal_perm[:k_shot]], trues[cal_perm[:k_shot]], preds[cal_perm[k_shot:]])
            cal_ms.append(compute_metrics(cal_preds, trues[cal_perm[k_shot:]], higher_is_better=True))

        lofo_results[held_out] = {
            "n_test": len(te_raw),
            "target_var": float(np.var([float(g.y.item()) for g in te_raw])),
            "zero_shot_mse_mean": float(np.mean([m["mse"] for m in zs_ms])),
            "zero_shot_mse_std": float(np.std([m["mse"] for m in zs_ms])),
            "zero_shot_rmse_mean": float(np.mean([m["rmse"] for m in zs_ms])),
            "zero_shot_rho_mean": float(np.mean([m["spearman_rho"] for m in zs_ms])),
            "zero_shot_rho_std": float(np.std([m["spearman_rho"] for m in zs_ms])),
            "zero_shot_tau_mean": float(np.mean([m["kendall_tau"] for m in zs_ms])),
            "fewshot10_mse_mean": float(np.mean([m["mse"] for m in cal_ms])),
            "fewshot10_rmse_mean": float(np.mean([m["rmse"] for m in cal_ms])),
            "fewshot10_rho_mean": float(np.mean([m["spearman_rho"] for m in cal_ms])),
        }
        r = lofo_results[held_out]
        print(f"  LOFO Unseen [{held_out:12s}] | Zero-Shot: MSE={r['zero_shot_mse_mean']:.4f}, RMSE={r['zero_shot_rmse_mean']:.4f}, "
              f"rho={r['zero_shot_rho_mean']:.3f}±{r['zero_shot_rho_std']:.3f} | 10-Shot Calib MSE={r['fewshot10_mse_mean']:.4f}")

    # 2. Joint Multi-Family Unified Predictor (Sec. III-B: train 70% of ALL 5 families together, test 15% per family)
    print("\n  [JOINT MULTI-FAMILY] Single Unified SS-GINE trained jointly on all 5 families:")
    joint_per_family = {f: [] for f in pools.keys()}
    joint_overall = []
    for seed in seeds[:3]:
        torch.manual_seed(seed)
        tr_all, va_all, te_by_fam = [], [], {}
        for fname, gs in pools.items():
            perm = np.random.default_rng(seed).permutation(len(gs))
            n1 = int(0.70 * len(gs))
            n2 = int(0.85 * len(gs))
            tr_all.extend([gs[i] for i in perm[:n1]])
            va_all.extend([gs[i] for i in perm[n1:n2]])
            te_by_fam[fname] = [gs[i] for i in perm[n2:]]

        scaler = fit_graph_scaler(tr_all)
        tr_gs = transform_graphs(tr_all, scaler, add_reverse_edges=True)
        va_gs = transform_graphs(va_all, scaler, add_reverse_edges=True)
        model = train_predictor(
            SSGINEValidator(),
            DataLoader(tr_gs, batch_size=32, shuffle=True),
            DataLoader(va_gs, batch_size=64, shuffle=False),
            epochs=140, lr=1.5e-3, device=device,
        )
        all_p, all_t = [], []
        for fname, raw_te in te_by_fam.items():
            te_gs = transform_graphs(raw_te, scaler, add_reverse_edges=True)
            p, t, _ = predict_with_timing(model, DataLoader(te_gs, batch_size=64, shuffle=False), device=device)
            joint_per_family[fname].append(compute_metrics(p, t, higher_is_better=True))
            all_p.extend(p.tolist())
            all_t.extend(t.tolist())
        joint_overall.append(compute_metrics(all_p, all_t, higher_is_better=True))

    joint_summary = {
        "overall": {
            "mse_mean": float(np.mean([m["mse"] for m in joint_overall])),
            "rmse_mean": float(np.mean([m["rmse"] for m in joint_overall])),
            "rho_mean": float(np.mean([m["spearman_rho"] for m in joint_overall])),
            "rho_std": float(np.std([m["spearman_rho"] for m in joint_overall])),
        },
        "per_family": {
            f: {
                "mse_mean": float(np.mean([m["mse"] for m in ms])),
                "rmse_mean": float(np.mean([m["rmse"] for m in ms])),
                "rho_mean": float(np.mean([m["spearman_rho"] for m in ms])),
                "rho_std": float(np.std([m["spearman_rho"] for m in ms])),
            }
            for f, ms in joint_per_family.items()
        },
    }
    print(f"    JOINT Overall: MSE={joint_summary['overall']['mse_mean']:.5f} | rho={joint_summary['overall']['rho_mean']:.3f}±{joint_summary['overall']['rho_std']:.3f}")
    for f, v in joint_summary["per_family"].items():
        print(f"      Joint -> {f:12s}: MSE={v['mse_mean']:.5f} | RMSE={v['rmse_mean']:.4f} | rho={v['rho_mean']:.3f}±{v['rho_std']:.3f}")

    return {"lofo_ood": lofo_results, "joint_multi_family": joint_summary}


def build_nb201_cell_graph_clean(ops_list, flops_m, params_m, y_value, seed=0):
    """
    Improved explicit NAS-Bench-201 cell graph (At-Initialization Regime W_0):
    Uses distinct operation classes so every one of the 5 NAS-Bench-201 ops
    (nor_conv_3x3, nor_conv_1x1, skip_connect, avg_pool_3x3, none/zero) has a
    unique one-hot class + Kaiming W_0 statistics + cell FLOPs/params.
    """
    gen = torch.Generator().manual_seed(seed)
    c = 16
    node_dicts = []
    edge_tuples = []

    for n_i in range(4):
        node_dicts.append({
            "op_type": "layer_norm",  # distinct tensor-state node class
            "d_in": c, "d_out": c, "kernel_size": 1, "num_heads": 1,
            "param_count": int(params_m * 1e6 / 4.0) if n_i == 3 else 0,
            "weight_tensor": None, "activation_type": 1 if n_i > 0 else 0,
            "dropout_rate": 0.0, "norm_stat": math.log1p(max(0.0, flops_m)),
        })

    for e_idx, ((u, v), op_name) in enumerate(zip(NB201_EDGE_PAIRS, ops_list)):
        op_node_idx = 4 + e_idx
        if op_name == "nor_conv_3x3":
            W0 = torch.empty((c, c, 3, 3)).normal_(0.0, math.sqrt(2.0 / (c * 9)), generator=gen)
            nd = {"op_type": "conv", "d_in": c, "d_out": c, "kernel_size": 3, "num_heads": 1,
                  "param_count": c * c * 9 + 2 * c, "weight_tensor": W0, "activation_type": 1,
                  "dropout_rate": 0.0, "norm_stat": 1.0}
            edge_tuples.append((u, op_node_idx, 1.0, 0.0, 1.0, 0.0))
            edge_tuples.append((op_node_idx, v, 1.0, 0.0, 1.0, 0.0))
        elif op_name == "nor_conv_1x1":
            W0 = torch.empty((c, c, 1, 1)).normal_(0.0, math.sqrt(2.0 / c), generator=gen)
            nd = {"op_type": "dw_conv", "d_in": c, "d_out": c, "kernel_size": 1, "num_heads": 1,
                  "param_count": c * c + 2 * c, "weight_tensor": W0, "activation_type": 1,
                  "dropout_rate": 0.0, "norm_stat": 1.0}
            edge_tuples.append((u, op_node_idx, 1.0, 0.0, 1.0, 0.0))
            edge_tuples.append((op_node_idx, v, 1.0, 0.0, 1.0, 0.0))
        elif op_name == "skip_connect":
            nd = {"op_type": "identity", "d_in": c, "d_out": c, "kernel_size": 1, "num_heads": 1,
                  "param_count": 0, "weight_tensor": torch.eye(c), "activation_type": 0,
                  "dropout_rate": 0.0, "norm_stat": 0.0}
            edge_tuples.append((u, op_node_idx, 1.0, 1.0, 1.0, 0.0))
            edge_tuples.append((op_node_idx, v, 1.0, 1.0, 1.0, 0.0))
        elif op_name == "avg_pool_3x3":
            nd = {"op_type": "pooling", "d_in": c, "d_out": c, "kernel_size": 3, "num_heads": 1,
                  "param_count": 0, "weight_tensor": None, "activation_type": 0,
                  "dropout_rate": 0.0, "norm_stat": 0.0}
            edge_tuples.append((u, op_node_idx, 1.0, 0.0, 1.0, 0.0))
            edge_tuples.append((op_node_idx, v, 1.0, 0.0, 1.0, 0.0))
        else:  # 'none' (zeroized)
            nd = {"op_type": "linear", "d_in": 0, "d_out": 0, "kernel_size": 0, "num_heads": 0,
                  "param_count": 0, "weight_tensor": torch.zeros((c, c)), "activation_type": 0,
                  "dropout_rate": 0.0, "norm_stat": 0.0}
        node_dicts.append(nd)

    return assemble_pyg_graph(node_dicts, edge_tuples, y_value=y_value)


def run_nasbench201_refined(nats_path, out_dir, seeds, device="cuda"):
    print(f"\n{'='*76}\n[NB201 REFINED] Official 15,625-Cell NAS-Bench-201 with Unified SS-GINE\n{'='*76}")
    existing_json_path = os.path.join(out_dir, "nasbench201_results.json")
    with open(existing_json_path, "r") as f:
        existing_nb = json.load(f)

    cache_pt = os.path.join(out_dir, "graphs_nb201_v2.pt")
    if os.path.exists(cache_pt):
        bundle = torch.load(cache_pt, weights_only=False)
        graphs = bundle["graphs"]
        c10_accs = bundle["c10_accs"]
        c100_accs = bundle["c100_accs"]
        img_accs = bundle["img_accs"]
        print(f"[NB201] Loaded cached 15,625 graphs from {cache_pt}")
    else:
        api = create_nats(nats_path, "tss", fast_mode=True, verbose=False)
        total_archs = len(api)
        c10_accs = np.zeros(total_archs, dtype=np.float64)
        c100_accs = np.zeros(total_archs, dtype=np.float64)
        img_accs = np.zeros(total_archs, dtype=np.float64)
        graphs = []
        t0 = time.time()
        for i in range(total_archs):
            ops = parse_nb201_arch_str(api.arch(i))
            info_c10 = api.get_more_info(i, "cifar10", hp="200", is_random=False)
            info_c100 = api.get_more_info(i, "cifar100", hp="200", is_random=False)
            info_img = api.get_more_info(i, "ImageNet16-120", hp="200", is_random=False)
            cost_c10 = api.get_cost_info(i, "cifar10", hp="200")
            c10_accs[i] = float(info_c10["test-accuracy"])
            c100_accs[i] = float(info_c100["test-accuracy"])
            img_accs[i] = float(info_img["test-accuracy"])
            graphs.append(build_nb201_cell_graph_clean(ops, float(cost_c10["flops"]), float(cost_c10["params"]), c10_accs[i] / 100.0, seed=i))
        torch.save({"graphs": graphs, "c10_accs": c10_accs, "c100_accs": c100_accs, "img_accs": img_accs}, cache_pt)
        print(f"[NB201] Built & cached 15,625 graphs in {time.time() - t0:.1f}s")

    total_archs = len(graphs)
    datasets_map = [("cifar10", c10_accs), ("cifar100", c100_accs), ("imagenet16", img_accs)]
    model_specs = [
        ("SS-GINE", lambda: SSGINEValidator(), "full"),
        ("Topology-Only GINE", lambda: SSGINEValidator(), "topology_only"),
        ("Plain GIN", lambda: SupervisedPlainGINPredictor(), "no_edges"),
        ("GCN-NAS (BONAS-style)", lambda: SupervisedGCNPredictor(), "topology_only"),
        ("Weight-Stats MLP", lambda: WeightStatsMLPPredictor(), "full"),
    ]

    supervised_results = {name: {d: [] for d, _ in datasets_map} for name, _, _ in model_specs}
    inference_times = {}

    for dname, acc_arr in datasets_map:
        print(f"\n[NB201] Evaluating Supervised Predictors on {dname} (N=100, {len(seeds)} seeds, test=15,525)...")
        for i in range(total_archs):
            graphs[i].y = torch.tensor([float(acc_arr[i] / 100.0)], dtype=torch.float32)

        for mname, ctor, ab_mode in model_specs:
            masked_all = graphs if ab_mode == "full" else [apply_ablation_mask(g, ab_mode) for g in graphs]
            for seed in seeds:
                torch.manual_seed(seed)
                np.random.seed(seed)
                perm = np.random.default_rng(seed).permutation(total_archs)
                tr_idx = perm[:100]
                te_idx = perm[100:]
                tr_raw = [masked_all[i] for i in tr_idx[:85]]
                va_raw = [masked_all[i] for i in tr_idx[85:]]
                te_raw = [masked_all[i] for i in te_idx]

                scaler = fit_graph_scaler(tr_raw)
                tr_gs = transform_graphs(tr_raw, scaler, add_reverse_edges=True)
                va_gs = transform_graphs(va_raw, scaler, add_reverse_edges=True)
                te_gs = transform_graphs(te_raw, scaler, add_reverse_edges=True)

                model = train_predictor(
                    ctor(),
                    DataLoader(tr_gs, batch_size=16, shuffle=True),
                    DataLoader(va_gs, batch_size=16, shuffle=False),
                    epochs=160, lr=1.5e-3, device=device,
                )
                preds, _, ms_per_g = predict_with_timing(model, DataLoader(te_gs, batch_size=512, shuffle=False), device=device)
                trues_pct = acc_arr[te_idx]
                m = compute_metrics(preds * 100.0, trues_pct, higher_is_better=True)
                best_pred_pos = int(np.argmax(preds))
                top5_best_acc = float(np.max(trues_pct[np.argsort(preds)[-5:]]))
                supervised_results[mname][dname].append({
                    "seed": seed,
                    "spearman_rho": m["spearman_rho"],
                    "kendall_tau": m["kendall_tau"],
                    "mse_pct": m["mse"],
                    "mse_unit": float(np.mean((preds - trues_pct / 100.0) ** 2)),
                    "selected_top1_acc": float(trues_pct[best_pred_pos]),
                    "top5_best_acc": top5_best_acc,
                    "ms_per_graph": ms_per_g,
                })
                inference_times[mname] = ms_per_g

            rhos = [r["spearman_rho"] for r in supervised_results[mname][dname]]
            taus = [r["kendall_tau"] for r in supervised_results[mname][dname]]
            top1s = [r["selected_top1_acc"] for r in supervised_results[mname][dname]]
            top5s = [r["top5_best_acc"] for r in supervised_results[mname][dname]]
            print(f"  {mname:24s} | rho={np.mean(rhos):.3f}±{np.std(rhos):.3f} | "
                  f"tau={np.mean(taus):.3f}±{np.std(taus):.3f} | Top1={np.mean(top1s):.2f}±{np.std(top1s):.2f}% | "
                  f"Top5={np.mean(top5s):.2f}%")

    # Feature ablation on CIFAR-10 (N=100, 5 seeds)
    print("\n[NB201] Running 7-Mode Feature Ablation on CIFAR-10 (N=100, 5 seeds)...")
    for i in range(total_archs):
        graphs[i].y = torch.tensor([float(c10_accs[i] / 100.0)], dtype=torch.float32)

    ablation_summary = {}
    for mode in ["full", "no_srank", "no_sparsity", "no_moments", "topology_only", "no_edges", "no_laplacian"]:
        masked_all = graphs if mode == "full" else [apply_ablation_mask(g, mode) for g in graphs]
        rhos, taus, mses, top1s = [], [], [], []
        for seed in seeds:
            torch.manual_seed(seed)
            perm = np.random.default_rng(seed).permutation(total_archs)
            tr_raw = [masked_all[i] for i in perm[:85]]
            va_raw = [masked_all[i] for i in perm[85:100]]
            te_raw = [masked_all[i] for i in perm[100:]]
            scaler = fit_graph_scaler(tr_raw)
            model = train_predictor(
                SSGINEValidator(),
                DataLoader(transform_graphs(tr_raw, scaler, add_reverse_edges=True), batch_size=16, shuffle=True),
                DataLoader(transform_graphs(va_raw, scaler, add_reverse_edges=True), batch_size=16, shuffle=False),
                epochs=160, lr=1.5e-3, device=device,
            )
            preds, _, _ = predict_with_timing(
                model, DataLoader(transform_graphs(te_raw, scaler, add_reverse_edges=True), batch_size=512, shuffle=False), device=device
            )
            trues_unit = c10_accs[perm[100:]] / 100.0
            m = compute_metrics(preds, trues_unit, higher_is_better=True)
            rhos.append(m["spearman_rho"])
            taus.append(m["kendall_tau"])
            mses.append(m["mse"])
            top1s.append(float(c10_accs[perm[100:]][int(np.argmax(preds))]))
        ablation_summary[mode] = {
            "rho_mean": float(np.mean(rhos)), "rho_std": float(np.std(rhos)),
            "tau_mean": float(np.mean(taus)), "tau_std": float(np.std(taus)),
            "mse_mean": float(np.mean(mses)), "mse_std": float(np.std(mses)),
            "top1_mean": float(np.mean(top1s)), "top1_std": float(np.std(top1s)),
        }
        print(f"  Ablation [{mode:14s}] | MSE={np.mean(mses):.5f} | rho={np.mean(rhos):.3f}±{np.std(rhos):.3f} | Top1={np.mean(top1s):.2f}%")

    # Sample Efficiency Sweep N in {50, 100, 200, 500} (3 seeds)
    print("\n[NB201] Running Sample Efficiency Sweep N in {50, 100, 200, 500}...")
    sample_eff = {}
    for budget in [50, 100, 200, 500]:
        rhos, top1s, top5s = [], [], []
        for seed in seeds[:3]:
            torch.manual_seed(seed)
            perm = np.random.default_rng(seed).permutation(total_archs)
            n_tr = int(0.85 * budget)
            tr_raw = [graphs[i] for i in perm[:n_tr]]
            va_raw = [graphs[i] for i in perm[n_tr:budget]]
            te_raw = [graphs[i] for i in perm[budget:]]
            scaler = fit_graph_scaler(tr_raw)
            model = train_predictor(
                SSGINEValidator(),
                DataLoader(transform_graphs(tr_raw, scaler, add_reverse_edges=True), batch_size=16, shuffle=True),
                DataLoader(transform_graphs(va_raw, scaler, add_reverse_edges=True), batch_size=32, shuffle=False),
                epochs=160, lr=1.5e-3, device=device,
            )
            preds, _, _ = predict_with_timing(
                model, DataLoader(transform_graphs(te_raw, scaler, add_reverse_edges=True), batch_size=512, shuffle=False), device=device
            )
            trues_pct = c10_accs[perm[budget:]]
            m = compute_metrics(preds, trues_pct, higher_is_better=True)
            rhos.append(m["spearman_rho"])
            top1s.append(float(trues_pct[int(np.argmax(preds))]))
            top5s.append(float(np.max(trues_pct[np.argsort(preds)[-5:]])))
        sample_eff[str(budget)] = {
            "rho_mean": float(np.mean(rhos)), "rho_std": float(np.std(rhos)),
            "top1_mean": float(np.mean(top1s)), "top1_std": float(np.std(top1s)),
            "top5_mean": float(np.mean(top5s)),
        }
        print(f"  Budget N={budget:3d} | rho={np.mean(rhos):.3f}±{np.std(rhos):.3f} | Top1={np.mean(top1s):.2f}% | Top5={np.mean(top5s):.2f}%")

    # Aggregate supervised results cleanly
    sup_agg = {}
    for mname, ddict in supervised_results.items():
        sup_agg[mname] = {}
        for dname, runs in ddict.items():
            sup_agg[mname][dname] = {
                "spearman_rho_mean": float(np.mean([r["spearman_rho"] for r in runs])),
                "spearman_rho_std": float(np.std([r["spearman_rho"] for r in runs])),
                "kendall_tau_mean": float(np.mean([r["kendall_tau"] for r in runs])),
                "kendall_tau_std": float(np.std([r["kendall_tau"] for r in runs])),
                "mse_unit_mean": float(np.mean([r["mse_unit"] for r in runs])),
                "selected_top1_acc_mean": float(np.mean([r["selected_top1_acc"] for r in runs])),
                "selected_top1_acc_std": float(np.std([r["selected_top1_acc"] for r in runs])),
                "top5_best_acc_mean": float(np.mean([r["top5_best_acc"] for r in runs])),
                "top5_best_acc_std": float(np.std([r["top5_best_acc"] for r in runs])),
            }

    existing_nb["supervised_predictors_n100"] = sup_agg
    existing_nb["ablation_cifar10_n100"] = ablation_summary
    existing_nb["sample_efficiency_cifar10"] = sample_eff
    existing_nb["inference_ms_per_graph"] = inference_times
    with open(existing_json_path, "w") as f:
        json.dump(existing_nb, f, indent=2)
    print(f"[NB201] Updated {existing_json_path}!")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_root", type=str, default="results")
    parser.add_argument("--nats_path", type=str, default="data/NATS-tss-v1_0-3ffb9-simple")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    parser.add_argument("--only_cifar100", action="store_true")
    parser.add_argument("--tasks", type=str, nargs="+", default=["rnn", "cnn10", "cifar100", "transformer", "ood", "nb201"])
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    tasks = ["cifar100"] if args.only_cifar100 else args.tasks

    # 1. RNN SpeechCommands
    rnn_pt = os.path.join(args.results_root, "rnn/graphs_rnn_speech.pt")
    rnn_json = os.path.join(args.results_root, "rnn/rnn_speech_results.json")
    if "rnn" in tasks and os.path.exists(rnn_pt) and os.path.exists(rnn_json):
        with open(rnn_json, "r") as f:
            doc = json.load(f)
        graphs = torch.load(rnn_pt, weights_only=False)
        methods, ablation, scatter, attr, _, _ = evaluate_family_dataset(
            "RNN SpeechCommands", graphs, args.seeds, device=args.device,
            higher_is_better=False,
            save_ckpt_path=os.path.join(args.results_root, "rnn/checkpoints/ssgine_rnn_unified.pt"),
        )
        # Preserve authentic real zero-cost proxies already evaluated on actual RNN models
        for k, v in doc["methods"].items():
            if k.startswith("Proxy:"):
                methods[k] = v
        doc["methods"] = methods
        doc["ablation"] = ablation
        doc["scatter_seed42"] = scatter
        doc["attribution"] = attr
        with open(rnn_json, "w") as f:
            json.dump(doc, f, indent=2)

    # 2. CNN CIFAR-10 + Real ResNet-18 Compression Pareto
    c10_pt = os.path.join(args.results_root, "cnn/graphs_cnn_cifar10.pt")
    c10_json = os.path.join(args.results_root, "cnn/cnn_cifar10_results.json")
    if "cnn10" in tasks and os.path.exists(c10_pt) and os.path.exists(c10_json):
        with open(c10_json, "r") as f:
            doc = json.load(f)
        graphs = torch.load(c10_pt, weights_only=False)
        methods, ablation, scatter, attr, best_m, best_sc = evaluate_family_dataset(
            "CNN CIFAR-10", graphs, args.seeds, device=args.device,
            higher_is_better=True,
            save_ckpt_path=os.path.join(args.results_root, "cnn/checkpoints/ssgine_cnn_cifar10_unified.pt"),
        )
        for k, v in doc["methods"].items():
            if k.startswith("Proxy:"):
                methods[k] = v
        doc["methods"] = methods
        doc["ablation"] = ablation
        doc["scatter_seed42"] = scatter
        doc["attribution"] = attr
        resnet_ckpt = os.path.join(args.results_root, "cnn/checkpoints/cifar10_resnet18.pt")
        if os.path.exists(resnet_ckpt):
            doc["compression_pareto_resnet18"] = run_compression_pareto_refined(
                best_m, best_sc, resnet_ckpt, device=args.device
            )
        with open(c10_json, "w") as f:
            json.dump(doc, f, indent=2)

    # 3. CNN CIFAR-100
    c100_pt = os.path.join(args.results_root, "cnn/graphs_cnn_cifar100.pt")
    c100_json = os.path.join(args.results_root, "cnn/cnn_cifar100_results.json")
    if "cifar100" in tasks and os.path.exists(c100_pt) and os.path.exists(c100_json):
        with open(c100_json, "r") as f:
            doc = json.load(f)
        graphs = torch.load(c100_pt, weights_only=False)
        methods, ablation, scatter, attr, _, _ = evaluate_family_dataset(
            "CNN CIFAR-100", graphs, args.seeds, device=args.device,
            higher_is_better=True,
            save_ckpt_path=os.path.join(args.results_root, "cnn/checkpoints/ssgine_cnn_cifar100_unified.pt"),
        )
        for k, v in doc["methods"].items():
            if k.startswith("Proxy:"):
                methods[k] = v
        doc["methods"] = methods
        doc["ablation"] = ablation
        doc["scatter_seed42"] = scatter
        doc["attribution"] = attr
        with open(c100_json, "w") as f:
            json.dump(doc, f, indent=2)

    # 4. Transformers Per-Task (SST-2, MRPC, ViT CIFAR-10)
    tr_json = os.path.join(args.results_root, "transformer/transformer_results.json")
    if "transformer" in tasks and os.path.exists(tr_json):
        with open(tr_json, "r") as f:
            tdoc = json.load(f)
        for tkey, pt_name, label in [
            ("sst2", "graphs_transformer_sst2.pt", "DistilBERT SST-2"),
            ("mrpc", "graphs_transformer_mrpc.pt", "DistilBERT MRPC"),
            ("vit_cifar10", "graphs_transformer_vit.pt", "ViT-Tiny CIFAR-10"),
        ]:
            pt_path = os.path.join(args.results_root, "transformer", pt_name)
            if os.path.exists(pt_path) and tkey in tdoc:
                graphs = torch.load(pt_path, weights_only=False)
                methods, ablation, scatter, attr, _, _ = evaluate_family_dataset(
                    label, graphs, args.seeds, device=args.device,
                    higher_is_better=True,
                    save_ckpt_path=os.path.join(args.results_root, f"transformer/checkpoints/ssgine_{tkey}_unified.pt"),
                )
                for k, v in tdoc[tkey]["methods"].items():
                    if k.startswith("Proxy:"):
                        methods[k] = v
                tdoc[tkey]["methods"] = methods
                tdoc[tkey]["ablation"] = ablation
                tdoc[tkey]["scatter_seed42"] = scatter
                tdoc[tkey]["attribution"] = attr
        with open(tr_json, "w") as f:
            json.dump(tdoc, f, indent=2)

    # 5. 5-Family LOFO OOD + Unseen Pure MLP + Joint Multi-Family Unified Predictor
    if "ood" in tasks:
        ood_out = run_5family_ood_and_joint(args.results_root, args.seeds, device=args.device)
        with open(os.path.join(args.results_root, "ood_lofo_results.json"), "w") as f:
            json.dump(ood_out, f, indent=2)

    # 6. Official 15,625-Cell NAS-Bench-201
    if "nb201" in tasks:
        run_nasbench201_refined(args.nats_path, os.path.join(args.results_root, "nasbench201"), args.seeds, device=args.device)

    print("\n[ALL UNIFIED RE-EVALUATIONS COMPLETED SUCCESSFULLY!]")


if __name__ == "__main__":
    main()
