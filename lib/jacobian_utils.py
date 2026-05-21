"""
Model-agnostic Jacobian utilities for residual-stream layer analysis.

Ported from SparsityAndCoD/scripts/score_computation/compute_jacobian.py.
Works on any HuggingFace model that exposes:
  - model.model.layers[i]   (for forward hooks)
  - outputs.hidden_states   (with output_hidden_states=True)
"""

import math
from pathlib import Path
from typing import Dict

import matplotlib.pyplot as plt
import numpy as np
import torch
from tqdm import tqdm


# ---------------------------------------------------------------------------
# Core Jacobian math
# ---------------------------------------------------------------------------

def compute_jacobian_rowwise(
    output: torch.Tensor, input_tensor: torch.Tensor
) -> torch.Tensor:
    """
    Compute [d_model x d_model] Jacobian row-by-row via autograd.

    For each output dimension i, backprops a unit vector e_i to obtain row i
    of J = dh_out/dh_in, averaged over batch and sequence positions.
    """
    d_model = output.shape[-1]
    rows = []
    for i in range(d_model):
        grad_out = torch.zeros_like(output)
        grad_out[..., i] = 1.0
        grad = torch.autograd.grad(
            output,
            input_tensor,
            grad_outputs=grad_out,
            retain_graph=True,
            create_graph=False,
        )[0]
        rows.append(grad.mean(dim=(0, 1)).cpu())   # average over batch & seq
    return torch.stack(rows, dim=-1)               # [d_model, d_model]


def compute_layer_jacobian(
    model,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    device: str,
    layer_idx: int,
) -> Dict[str, float]:
    """
    Compute Jacobian metrics for one transformer layer's residual connection.

    Uses a forward hook to capture layer input; reads layer output from
    hidden_states[layer_idx+1]. Processes samples in micro-batches of 2 to
    stay within GPU memory.

    Returns dict with:
      jacobian_norm      : ||J - I||_F / sqrt(d^2)   (deviation from identity)
      off_diagonal_norm  : ||J_off_diag||_F / sqrt(d^2-d)
      diagonal_mean      : mean(diag(J))              (identity-mapping strength)
      diagonal_std       : std(diag(J))               (within-layer feature variance)
      frobenius_norm     : ||J||_F
      spectral_norm      : sigma_max(J)
    """
    model.eval()

    storage = {"input": None, "captured": False}

    def hook_fn(module, inp, out):
        if not storage["captured"]:
            storage["input"] = inp[0] if isinstance(inp, tuple) else inp
            storage["captured"] = True

    handle = model.model.layers[layer_idx].register_forward_hook(hook_fn)

    batch_size = input_ids.shape[0]
    micro_bs = min(2, batch_size)
    n_micro = math.ceil(batch_size / micro_bs)

    jacobian_accum = None
    total_samples = 0

    with torch.enable_grad():
        for mb in range(n_micro):
            s = mb * micro_bs
            e = min(s + micro_bs, batch_size)

            storage["captured"] = False
            outputs = model(
                input_ids=input_ids[s:e].to(device),
                attention_mask=attention_mask[s:e].to(device),
                output_hidden_states=True,
                use_cache=False,
                return_dict=True,
            )

            layer_out = outputs.hidden_states[layer_idx + 1]
            if isinstance(layer_out, tuple):
                layer_out = layer_out[0]

            layer_in = storage["input"]

            if layer_in is not None and isinstance(layer_out, torch.Tensor):
                n = (e - s) * layer_out.shape[1]
                J = compute_jacobian_rowwise(layer_out, layer_in)
                jacobian_accum = J * n if jacobian_accum is None else jacobian_accum + J * n
                total_samples += n

            del outputs
            if device == "cuda":
                torch.cuda.empty_cache()

    handle.remove()

    if total_samples == 0 or jacobian_accum is None:
        d = model.config.hidden_size
        jacobian_accum = torch.zeros(d, d)
        total_samples = 1

    J = jacobian_accum / total_samples
    d = J.shape[0]
    I = torch.eye(d, device=J.device)

    diff = J - I
    jacobian_norm = torch.norm(diff, p="fro").item() / math.sqrt(d * d)

    J_off = J.clone()
    J_off.diagonal().zero_()
    off_diagonal_norm = torch.norm(J_off, p="fro").item() / math.sqrt(d * d - d)

    diag = J.diagonal()
    return {
        "jacobian_norm":     float(jacobian_norm),
        "off_diagonal_norm": float(off_diagonal_norm),
        "diagonal_mean":     float(diag.mean().item()),
        "diagonal_std":      float(diag.std().item()),
        "frobenius_norm":    float(torch.norm(J, p="fro").item()),
        "spectral_norm":     float(torch.linalg.matrix_norm(J.float(), ord=2).item()),
    }


def compute_all_layer_jacobians(
    model,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    device: str,
) -> Dict[int, Dict[str, float]]:
    num_layers = len(model.model.layers)
    results = {}
    for i in tqdm(range(num_layers), desc="Jacobian per layer"):
        results[i] = compute_layer_jacobian(model, input_ids, attention_mask, device, i)
        tqdm.write(
            f"  Layer {i:2d} | J-norm={results[i]['jacobian_norm']:.4f} "
            f"diag_mean={results[i]['diagonal_mean']:.4f} "
            f"diag_std={results[i]['diagonal_std']:.4f}"
        )
    return results


# ---------------------------------------------------------------------------
# Variance analysis
# ---------------------------------------------------------------------------

def compute_variance_analysis(
    layer_jacobians: Dict[int, Dict[str, float]], num_layers: int
) -> Dict[str, float]:
    """
    Summarise how Jacobian statistics vary across depth.

    High CV (coefficient of variation) of jacobian_norm means the model has
    very unequal layers — the 'curse of depth' signature.
    """
    jnorms    = np.array([layer_jacobians[l]["jacobian_norm"]   for l in range(num_layers)])
    diag_m    = np.array([layer_jacobians[l]["diagonal_mean"]   for l in range(num_layers)])
    diag_s    = np.array([layer_jacobians[l]["diagonal_std"]    for l in range(num_layers)])
    spec      = np.array([layer_jacobians[l]["spectral_norm"]   for l in range(num_layers)])

    threshold = jnorms.mean() + 0.5 * jnorms.std()
    return {
        "jacobian_norm_mean":               float(jnorms.mean()),
        "jacobian_norm_std":                float(jnorms.std()),
        "jacobian_norm_cv":                 float(jnorms.std() / (jnorms.mean() + 1e-8)),
        "jacobian_norm_range":              float(jnorms.max() - jnorms.min()),
        "diagonal_mean_across_layers":      float(diag_m.mean()),
        "diagonal_mean_std_across_layers":  float(diag_m.std()),
        "within_layer_diag_std_mean":       float(diag_s.mean()),
        "within_layer_diag_std_std":        float(diag_s.std()),
        "spectral_norm_mean":               float(spec.mean()),
        "spectral_norm_std":                float(spec.std()),
        "near_identity_layer_fraction":     float((diag_m > 0.9).mean()),
        "active_layer_fraction":            float((jnorms > threshold).mean()),
    }


# ---------------------------------------------------------------------------
# Data batching helper
# ---------------------------------------------------------------------------

def build_input_batch(dataloader, num_samples: int):
    """Stack Wanda-style (inp, tar) pairs into a single [N, seqlen] batch."""
    chunks = []
    for inp, _ in dataloader:
        chunks.append(inp)
        if len(chunks) >= num_samples:
            break
    if len(chunks) < num_samples:
        print(f"  Warning: only {len(chunks)}/{num_samples} C4 samples available")
    input_ids = torch.cat(chunks, dim=0)
    return input_ids, torch.ones_like(input_ids)


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_jacobian_metrics(
    layer_jacobians: Dict[int, Dict[str, float]],
    variance_stats: Dict[str, float],
    output_dir: Path,
    label: str,
):
    """6-panel figure of per-layer Jacobian metrics."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    layers = sorted(layer_jacobians.keys())

    def _get(key):
        return [layer_jacobians[l][key] for l in layers]

    jnorms    = _get("jacobian_norm")
    off_diags = _get("off_diagonal_norm")
    diag_m    = _get("diagonal_mean")
    diag_s    = _get("diagonal_std")
    spec      = _get("spectral_norm")

    fig, axes = plt.subplots(3, 2, figsize=(14, 14))
    fig.suptitle(f"Jacobian Layer Analysis — {label}", fontsize=13, fontweight="bold")

    kw = dict(marker="o", linewidth=2, markersize=5)

    # 1. Jacobian norm
    axes[0, 0].plot(layers, jnorms, color="steelblue", **kw)
    axes[0, 0].axhline(variance_stats["jacobian_norm_mean"], color="r", linestyle="--",
                       alpha=0.6, label=f"mean={variance_stats['jacobian_norm_mean']:.3f}")
    axes[0, 0].set_ylabel("||J − I||_F (normalised)")
    axes[0, 0].set_title("Deviation from Identity")
    axes[0, 0].legend(fontsize=9); axes[0, 0].grid(True, alpha=0.3)

    # 2. Off-diagonal norm
    axes[0, 1].plot(layers, off_diags, color="orange", **kw)
    axes[0, 1].set_ylabel("||J_off_diag||_F (normalised)")
    axes[0, 1].set_title("Off-Diagonal Norm (Cross-Dim Coupling)")
    axes[0, 1].grid(True, alpha=0.3)

    # 3. Diagonal mean
    axes[1, 0].plot(layers, diag_m, color="green", **kw)
    axes[1, 0].axhline(1.0, color="r", linestyle="--", alpha=0.5, label="perfect identity")
    axes[1, 0].axhline(0.9, color="orange", linestyle="--", alpha=0.5, label="near-identity threshold")
    axes[1, 0].set_ylabel("mean(diag(J))")
    axes[1, 0].set_title("Identity-Mapping Strength")
    axes[1, 0].legend(fontsize=9); axes[1, 0].grid(True, alpha=0.3)

    # 4. Diagonal std
    axes[1, 1].plot(layers, diag_s, color="purple", **kw)
    axes[1, 1].set_ylabel("std(diag(J))")
    axes[1, 1].set_title("Within-Layer Diagonal Variance")
    axes[1, 1].grid(True, alpha=0.3)

    # 5. Spectral norm
    axes[2, 0].plot(layers, spec, color="crimson", **kw)
    axes[2, 0].axhline(1.0, color="gray", linestyle="--", alpha=0.5, label="σ_max=1")
    axes[2, 0].set_ylabel("Spectral norm σ_max(J)")
    axes[2, 0].set_xlabel("Layer index")
    axes[2, 0].set_title("Spectral Norm")
    axes[2, 0].legend(fontsize=9); axes[2, 0].grid(True, alpha=0.3)

    # 6. Activity bar chart
    jnorms_arr = np.array(jnorms)
    colors = ["tomato" if v > variance_stats["jacobian_norm_mean"] else "skyblue"
              for v in jnorms_arr]
    axes[2, 1].bar(layers, jnorms_arr, color=colors)
    axes[2, 1].axhline(variance_stats["jacobian_norm_mean"], color="k", linestyle="--",
                       linewidth=1.2, label="mean")
    axes[2, 1].set_ylabel("||J − I||_F")
    axes[2, 1].set_xlabel("Layer index")
    cv = variance_stats["jacobian_norm_cv"]
    axes[2, 1].set_title(f"Layer Activity (CV={cv:.3f})")
    axes[2, 1].legend(fontsize=9); axes[2, 1].grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    path = output_dir / "jacobian_metrics.png"
    plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")
