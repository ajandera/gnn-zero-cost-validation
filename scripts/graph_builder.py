"""
Unified Structural-Statistical Graph Builder for SS-GINE.
- Symmetrized Normalized Graph Laplacian L_norm = I - D^{-1/2} A_sym D^{-1/2}
  guaranteeing real eigenvalues in [0, 2] for arbitrary DAG topologies.
- Truncated Power-Iteration Stable Rank srank(W_i) in linear O(T * |W_i|) time.
- Exact Parameter Sparsity sp(W_i), empirical moments (mu, sigma^2), and log spectral norm.
- Real PyTorch nn.Module graph parser (CNN, ResNet, VGG, MobileNet, RNN/LSTM/GRU,
  Transformer/DistilBERT/ViT, MLP) and official NAS-Bench-201 cell DAG parser.
"""

import math
import numpy as np
import torch
import torch.nn as nn
from torch_geometric.data import Data

OPERATION_CLASSES = [
    "conv",        # 0: Standard Conv1d / Conv2d
    "dw_conv",     # 1: Depthwise Separable Conv
    "linear",      # 2: Dense / Linear
    "lstm",        # 3: LSTM recurrent cell
    "gru",         # 4: GRU recurrent cell
    "mha",         # 5: Multi-Head Attention / QKV projection
    "ffn",         # 6: Feed-Forward block
    "layer_norm",  # 7: LayerNorm
    "batch_norm",  # 8: BatchNorm
    "pooling",     # 9: AvgPool / MaxPool
    "identity",    # 10: Identity / Skip / Zero
]
NUM_OP_CLASSES = len(OPERATION_CLASSES)
OP_TO_IDX = {op: i for i, op in enumerate(OPERATION_CLASSES)}

FEATURE_NAMES = [
    # Operation class one-hot (0..10)
    "Op: Conv", "Op: DepthwiseConv", "Op: Linear", "Op: LSTM", "Op: GRU",
    "Op: Attention", "Op: FFN", "Op: LayerNorm", "Op: BatchNorm", "Op: Pooling", "Op: Identity",
    # Architectural dimensions & local degree (11..18)
    "d_in (norm)", "d_out (norm)", "Kernel Size", "Attention Heads",
    "Log Param Count", "In-Degree (norm)", "Out-Degree (norm)", "Normalized Depth",
    # Weight statistics (19..23)
    "Weight Mean (mu)", "Weight Variance (sigma^2)", "Stable Rank (srank)",
    "Parameter Sparsity (sp)", "Log Spectral Norm",
    # Operational / regularization attributes (24..26)
    "Activation Type", "Dropout Rate", "Norm Running Stat",
]

FEATURE_GROUPS = {
    "op_type": list(range(0, 11)),
    "arch_dims": list(range(11, 19)),
    "moments": [19, 20, 23],
    "srank": [21],
    "sparsity": [22],
    "all_weight_stats": [19, 20, 21, 22, 23],
    "reg_hparams": [24, 25, 26],
}

NUM_NODE_FEATURES = len(FEATURE_NAMES)  # 27
NUM_EDGE_FEATURES = 4                   # [log_dim_ratio, delta_skip, delta_stride, delta_recur]
NUM_SPEC_FEATURES = 5                   # [lambda_2, lambda_max, mean_lambda, std_lambda, density]


def truncated_power_iteration(weight_tensor: torch.Tensor, num_iters: int = 5) -> float:
    """Approximates spectral norm ||W||_2 = sigma_1 in O(T * |W|) time."""
    if weight_tensor is None or weight_tensor.numel() == 0:
        return 0.0
    W = weight_tensor.detach().float()
    if W.dim() > 2:
        W = W.reshape(W.shape[0], -1)
    elif W.dim() == 1:
        return float(torch.linalg.vector_norm(W).item())

    if W.shape[0] == 0 or W.shape[1] == 0:
        return 0.0
    frob = float(torch.linalg.vector_norm(W).item())
    if frob < 1e-12:
        return 0.0

    # Deterministic initial vector (all-ones normalized) for reproducibility
    v = torch.ones((W.shape[1], 1), device=W.device, dtype=W.dtype)
    v = v / torch.linalg.vector_norm(v).clamp(min=1e-12)

    for _ in range(num_iters):
        u = W @ v
        u_norm = torch.linalg.vector_norm(u)
        if u_norm < 1e-12:
            return 0.0
        u = u / u_norm
        v = W.t() @ u
        v_norm = torch.linalg.vector_norm(v)
        if v_norm < 1e-12:
            return 0.0
        v = v / v_norm

    sigma_1 = float(torch.linalg.vector_norm(W @ v).item())
    return max(sigma_1, 0.0)


def extract_weight_statistics(weight_tensor: torch.Tensor, zero_thresh: float = 1e-6):
    """
    Returns [mean, var, log1p(srank), sparsity, log1p(spectral_norm)] from a real weight tensor.
    Uses log1p scaling for srank and spectral norm so values remain well-conditioned across layers.
    """
    if weight_tensor is None or weight_tensor.numel() == 0:
        return [0.0, 0.0, 0.0, 0.0, 0.0]

    W = weight_tensor.detach().float()
    numel = W.numel()
    mean = float(W.mean().item())
    var = float(W.var(unbiased=False).item()) if numel > 1 else 0.0
    sparsity = float((W.abs() <= zero_thresh).float().mean().item())

    frob_sq = float((W * W).sum().item())
    sigma_1 = truncated_power_iteration(W, num_iters=5)
    if sigma_1 > 1e-12 and frob_sq > 1e-12:
        srank = frob_sq / (sigma_1 * sigma_1)
    else:
        srank = 0.0

    return [
        mean,
        min(var, 100.0),
        math.log1p(max(0.0, srank)),
        sparsity,
        math.log1p(max(0.0, sigma_1)),
    ]


def compute_symmetrized_laplacian_features(edge_index: torch.Tensor, num_nodes: int):
    """
    Computes the symmetrized normalized graph Laplacian:
        A_sym = max(A, A^T) with zero diagonal
        D_sym = diag(sum_j A_sym[i, j])
        L_norm = I - D_sym^{-1/2} A_sym D_sym^{-1/2}
    All eigenvalues lie in [0, 2] even for DAGs with sink/source nodes.
    Returns [lambda_2, lambda_max, mean_lambda, std_lambda, edge_density].
    """
    if num_nodes <= 1:
        return [0.0, 0.0, 0.0, 0.0, 0.0]

    adj = np.zeros((num_nodes, num_nodes), dtype=np.float64)
    if edge_index.numel() > 0:
        src = edge_index[0].cpu().numpy()
        dst = edge_index[1].cpu().numpy()
        for s, d in zip(src, dst):
            if s != d and 0 <= s < num_nodes and 0 <= d < num_nodes:
                adj[s, d] = 1.0
                adj[d, s] = 1.0

    deg = adj.sum(axis=1)
    deg_inv_sqrt = np.zeros_like(deg)
    nz = deg > 0
    deg_inv_sqrt[nz] = np.power(deg[nz], -0.5)

    L_norm = np.eye(num_nodes) - (deg_inv_sqrt[:, None] * adj * deg_inv_sqrt[None, :])
    L_norm = 0.5 * (L_norm + L_norm.T)
    eigvals = np.clip(np.linalg.eigvalsh(L_norm), 0.0, 2.0)

    lambda_2 = float(eigvals[1]) if num_nodes > 1 else 0.0
    lambda_max = float(eigvals[-1])
    mean_l = float(np.mean(eigvals))
    std_l = float(np.std(eigvals))
    max_edges = num_nodes * (num_nodes - 1)
    density = float(adj.sum() / max_edges) if max_edges > 0 else 0.0
    return [lambda_2, lambda_max, mean_l, std_l, density]


def assemble_pyg_graph(node_dicts, edge_tuples, y_value=None):
    """
    Converts structured node descriptors and edge tuples into a PyG Data object.
    node_dicts: list of dicts with keys:
      op_type, d_in, d_out, kernel_size, num_heads, param_count, weight_tensor,
      activation_type, dropout_rate, norm_stat
    edge_tuples: list of (src, dst, dim_ratio, is_skip, stride, is_recur)
    """
    num_nodes = len(node_dicts)
    if len(edge_tuples) == 0:
        edge_index = torch.zeros((2, 0), dtype=torch.long)
        edge_attr = torch.zeros((0, NUM_EDGE_FEATURES), dtype=torch.float32)
    else:
        src_list = [e[0] for e in edge_tuples]
        dst_list = [e[1] for e in edge_tuples]
        edge_index = torch.tensor([src_list, dst_list], dtype=torch.long)
        edge_attr = torch.tensor(
            [[math.log(max(float(e[2]), 1e-4)), float(e[3]), float(e[4]), float(e[5])] for e in edge_tuples],
            dtype=torch.float32,
        )

    # Compute node in-degrees and out-degrees
    in_deg = np.zeros(num_nodes, dtype=np.float32)
    out_deg = np.zeros(num_nodes, dtype=np.float32)
    for e in edge_tuples:
        if 0 <= e[0] < num_nodes and 0 <= e[1] < num_nodes:
            out_deg[e[0]] += 1.0
            in_deg[e[1]] += 1.0

    max_deg = max(1.0, float(max(in_deg.max(initial=1.0), out_deg.max(initial=1.0))))

    node_feats = []
    for idx, nd in enumerate(node_dicts):
        e_type = [0.0] * NUM_OP_CLASSES
        e_type[OP_TO_IDX.get(nd.get("op_type", "linear"), OP_TO_IDX["linear"])] = 1.0

        d_in = float(nd.get("d_in", 1))
        d_out = float(nd.get("d_out", 1))
        kernel_sz = float(nd.get("kernel_size", 1))
        num_heads = float(nd.get("num_heads", 1))
        param_cnt = float(nd.get("param_count", 0))

        arch_dims = [
            math.log1p(max(0.0, d_in)) / 10.0,
            math.log1p(max(0.0, d_out)) / 10.0,
            kernel_sz / 7.0,
            num_heads / 16.0,
            math.log10(max(1.0, param_cnt)) / 7.0,
            float(in_deg[idx]) / max_deg,
            float(out_deg[idx]) / max_deg,
            float(idx) / max(1.0, float(num_nodes - 1)),
        ]

        w_stats = extract_weight_statistics(nd.get("weight_tensor", None))

        reg_hparams = [
            float(nd.get("activation_type", 0)) / 4.0,
            float(nd.get("dropout_rate", 0.0)),
            float(nd.get("norm_stat", 0.0)),
        ]
        node_feats.append(e_type + arch_dims + w_stats + reg_hparams)

    x = torch.tensor(node_feats, dtype=torch.float32)
    spec_feats = torch.tensor(
        [compute_symmetrized_laplacian_features(edge_index, num_nodes)],
        dtype=torch.float32,
    )

    data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr, spec_feats=spec_feats)
    if y_value is not None:
        data.y = torch.tensor([float(y_value)], dtype=torch.float32)
    return data


def _infer_activation_code(model_modules_after):
    for m in model_modules_after[:3]:
        if isinstance(m, nn.ReLU):
            return 1
        if isinstance(m, nn.GELU):
            return 2
        if isinstance(m, (nn.SiLU, nn.Hardswish)):
            return 3
        if isinstance(m, (nn.Tanh, nn.Sigmoid)):
            return 4
    return 0


def build_graph_from_pytorch_model(model: nn.Module, y_value=None, architecture_hint: str = "generic") -> Data:
    """
    Converts a real PyTorch nn.Module into a structural-statistical PyG Data graph.
    Captures real weights W_i, layer types, dimensions, normalization stats,
    and structural skip/residual/recurrent edges.
    """
    leaf_modules = []
    for name, mod in model.named_modules():
        if len(list(mod.children())) == 0:
            leaf_modules.append((name, mod))

    node_dicts = []
    node_names = []
    edge_tuples = []

    current_dropout = 0.0
    for idx, (name, mod) in enumerate(leaf_modules):
        if isinstance(mod, nn.Dropout):
            current_dropout = float(mod.p)
            continue

        following = [m for _, m in leaf_modules[idx + 1: idx + 4]]
        act_code = _infer_activation_code(following)

        nd = None
        stride = 1.0
        is_recur = 0.0

        if isinstance(mod, nn.Conv2d):
            is_dw = (mod.groups == mod.in_channels and mod.in_channels > 1)
            k = mod.kernel_size[0] if isinstance(mod.kernel_size, tuple) else mod.kernel_size
            stride = float(mod.stride[0] if isinstance(mod.stride, tuple) else mod.stride)
            nd = {
                "op_type": "dw_conv" if is_dw else "conv",
                "d_in": mod.in_channels,
                "d_out": mod.out_channels,
                "kernel_size": k,
                "num_heads": 1,
                "param_count": sum(p.numel() for p in mod.parameters()),
                "weight_tensor": mod.weight.data,
                "activation_type": act_code,
                "dropout_rate": current_dropout,
                "norm_stat": 0.0,
            }
        elif isinstance(mod, nn.Conv1d):
            k = mod.kernel_size[0] if isinstance(mod.kernel_size, tuple) else mod.kernel_size
            stride = float(mod.stride[0] if isinstance(mod.stride, tuple) else mod.stride)
            nd = {
                "op_type": "conv",
                "d_in": mod.in_channels,
                "d_out": mod.out_channels,
                "kernel_size": k,
                "num_heads": 1,
                "param_count": sum(p.numel() for p in mod.parameters()),
                "weight_tensor": mod.weight.data,
                "activation_type": act_code,
                "dropout_rate": current_dropout,
                "norm_stat": 0.0,
            }
        elif isinstance(mod, nn.Linear):
            lname = name.lower()
            if any(tok in lname for tok in ["q_lin", "k_lin", "v_lin", "qkv", "attn", "query", "key", "value", "out_lin"]):
                op_t = "mha"
            elif any(tok in lname for tok in ["ffn", "mlp", "fc1", "fc2", "lin1", "lin2", "intermediate"]):
                op_t = "ffn"
            else:
                op_t = "linear"
            nd = {
                "op_type": op_t,
                "d_in": mod.in_features,
                "d_out": mod.out_features,
                "kernel_size": 1,
                "num_heads": getattr(mod, "num_heads", 1),
                "param_count": sum(p.numel() for p in mod.parameters()),
                "weight_tensor": mod.weight.data,
                "activation_type": act_code,
                "dropout_rate": current_dropout,
                "norm_stat": 0.0,
            }
        elif isinstance(mod, (nn.LSTM, nn.GRU)):
            is_lstm = isinstance(mod, nn.LSTM)
            is_recur = 1.0
            # Aggregate weights per layer inside stacked LSTM/GRU
            for l_idx in range(mod.num_layers):
                w_ih = getattr(mod, f"weight_ih_l{l_idx}")
                w_hh = getattr(mod, f"weight_hh_l{l_idx}")
                W_cat = torch.cat([w_ih.data, w_hh.data], dim=1)
                if mod.bidirectional and hasattr(mod, f"weight_ih_l{l_idx}_reverse"):
                    w_ih_r = getattr(mod, f"weight_ih_l{l_idx}_reverse")
                    w_hh_r = getattr(mod, f"weight_hh_l{l_idx}_reverse")
                    W_cat = torch.cat([W_cat, torch.cat([w_ih_r.data, w_hh_r.data], dim=1)], dim=0)
                d_in_l = mod.input_size if l_idx == 0 else mod.hidden_size * (2 if mod.bidirectional else 1)
                d_out_l = mod.hidden_size * (2 if mod.bidirectional else 1)
                nd_l = {
                    "op_type": "lstm" if is_lstm else "gru",
                    "d_in": d_in_l,
                    "d_out": d_out_l,
                    "kernel_size": 1,
                    "num_heads": 2 if mod.bidirectional else 1,
                    "param_count": W_cat.numel(),
                    "weight_tensor": W_cat,
                    "activation_type": 4,
                    "dropout_rate": float(mod.dropout) if mod.num_layers > 1 else current_dropout,
                    "norm_stat": 0.0,
                }
                curr_idx = len(node_dicts)
                node_dicts.append(nd_l)
                node_names.append(f"{name}.l{l_idx}")
                if curr_idx > 0:
                    prev_out = max(1, node_dicts[curr_idx - 1]["d_out"])
                    edge_tuples.append((curr_idx - 1, curr_idx, prev_out / max(1, d_in_l), 0.0, 1.0, 1.0))
                # Self-loop / recurrent feedback edge flag
                edge_tuples.append((curr_idx, curr_idx, 1.0, 0.0, 1.0, 1.0))
            current_dropout = 0.0
            continue
        elif isinstance(mod, (nn.BatchNorm2d, nn.BatchNorm1d)):
            rv = float(mod.running_var.mean().item()) if mod.running_var is not None else 0.0
            nd = {
                "op_type": "batch_norm",
                "d_in": mod.num_features,
                "d_out": mod.num_features,
                "kernel_size": 1,
                "num_heads": 1,
                "param_count": sum(p.numel() for p in mod.parameters()),
                "weight_tensor": mod.weight.data if mod.weight is not None else None,
                "activation_type": act_code,
                "dropout_rate": 0.0,
                "norm_stat": math.log1p(max(0.0, rv)),
            }
        elif isinstance(mod, nn.LayerNorm):
            nf = mod.normalized_shape[0] if isinstance(mod.normalized_shape, tuple) else int(mod.normalized_shape)
            nd = {
                "op_type": "layer_norm",
                "d_in": nf,
                "d_out": nf,
                "kernel_size": 1,
                "num_heads": 1,
                "param_count": sum(p.numel() for p in mod.parameters()),
                "weight_tensor": mod.weight.data if mod.weight is not None else None,
                "activation_type": act_code,
                "dropout_rate": 0.0,
                "norm_stat": float(mod.weight.data.mean().item()) if mod.weight is not None else 1.0,
            }
        elif isinstance(mod, (nn.AvgPool2d, nn.MaxPool2d, nn.AdaptiveAvgPool2d)):
            prev_c = node_dicts[-1]["d_out"] if node_dicts else 3
            nd = {
                "op_type": "pooling",
                "d_in": prev_c,
                "d_out": prev_c,
                "kernel_size": 2,
                "num_heads": 1,
                "param_count": 0,
                "weight_tensor": None,
                "activation_type": 0,
                "dropout_rate": 0.0,
                "norm_stat": 0.0,
            }

        if nd is not None:
            curr_idx = len(node_dicts)
            node_dicts.append(nd)
            node_names.append(name)
            if curr_idx > 0:
                prev_out = max(1, node_dicts[curr_idx - 1]["d_out"])
                edge_tuples.append((curr_idx - 1, curr_idx, prev_out / max(1, nd["d_in"]), 0.0, stride, is_recur))
            current_dropout = 0.0

    # Add true architectural skip / residual edges based on block naming conventions
    # (ResNet BasicBlock/Bottleneck, MobileNet inverted residual, Transformer LayerNorm residuals)
    block_starts = {}
    for idx, nname in enumerate(node_names):
        parts = nname.split(".")
        # Detect ResNet blocks (e.g. layer1.0.*, blocks.0.*, transformer.layer.0.*)
        if len(parts) >= 2:
            if parts[0].startswith("layer") and parts[1].isdigit():
                bkey = f"{parts[0]}.{parts[1]}"
                block_starts.setdefault(bkey, []).append(idx)
            elif parts[0] in ("blocks", "features") and parts[1].isdigit():
                bkey = f"{parts[0]}.{parts[1]}"
                block_starts.setdefault(bkey, []).append(idx)
            elif len(parts) >= 3 and parts[1] == "layer" and parts[2].isdigit():
                bkey = f"{parts[1]}.{parts[2]}"
                block_starts.setdefault(bkey, []).append(idx)

    for bkey, indices in block_starts.items():
        if len(indices) >= 3:
            src_i = max(0, indices[0] - 1)
            dst_i = indices[-1]
            if src_i != dst_i:
                edge_tuples.append((src_i, dst_i, 1.0, 1.0, 1.0, 0.0))

    return assemble_pyg_graph(node_dicts, edge_tuples, y_value=y_value)


def apply_ablation_mask(data: Data, mode: str = "full") -> Data:
    """
    Returns a cloned PyG Data object with specific feature groups zeroed out
    for systematic ablation studies (R1-2 & R2-v).
    Supported modes:
      - 'full': all structural + statistical + edge + spectral Laplacian features
      - 'no_srank': zeroes out stable rank
      - 'no_sparsity': zeroes out parameter sparsity
      - 'no_moments': zeroes out weight mean, variance, and log spectral norm
      - 'topology_only': zeroes out all weight statistics (weight-blind GINE)
      - 'no_edges': zeroes out edge attributes (plain GIN behavior)
      - 'no_laplacian': zeroes out global symmetrized Laplacian spectrum features
    """
    d = data.clone()
    if mode == "full":
        return d
    if mode == "no_srank":
        d.x[:, FEATURE_GROUPS["srank"]] = 0.0
    elif mode == "no_sparsity":
        d.x[:, FEATURE_GROUPS["sparsity"]] = 0.0
    elif mode == "no_moments":
        d.x[:, FEATURE_GROUPS["moments"]] = 0.0
    elif mode == "topology_only":
        d.x[:, FEATURE_GROUPS["all_weight_stats"]] = 0.0
    elif mode == "no_edges":
        d.edge_attr = torch.zeros_like(d.edge_attr)
    elif mode == "no_laplacian":
        d.spec_feats = torch.zeros_like(d.spec_feats)
    else:
        raise ValueError(f"Unknown ablation mode: {mode}")
    return d
