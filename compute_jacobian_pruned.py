"""
Wanda 50% pruning + Jacobian layer analysis for LLaMA.

Pipeline:
  1. Load dense LLaMA model (float32 for stable Jacobians)
  2. Apply Wanda unstructured pruning at --sparsity_ratio (default 0.5)
  3. Run per-layer Jacobian analysis (same as compute_jacobian_llama.py)
  4. If --dense_results is provided, generate side-by-side comparison plots

Usage:
  python compute_jacobian_pruned.py \\
    --model meta-llama/Llama-3.2-1B \\
    --sparsity_ratio 0.5 \\
    --dense_results ./out/jacobian_llama/jacobian_results.json \\
    --output_dir ./out/jacobian_pruned
"""

import argparse
import json
import sys
import types
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

sys.path.insert(0, str(Path(__file__).parent))
from lib.data import get_loaders
from lib.prune import prune_wanda, check_sparsity
from lib.jacobian_utils import (
    build_input_batch,
    compute_all_layer_jacobians,
    compute_variance_analysis,
    plot_jacobian_metrics,
)


def load_llama_model(model_name: str, cache_dir: str = "llm_weights"):
    print(f"Loading model: {model_name}")
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float32,
        low_cpu_mem_usage=True,
        device_map="auto",
        cache_dir=cache_dir,
    )
    model.seqlen = 256
    model.eval()

    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    num_layers = len(model.model.layers)
    print(f"  Layers: {num_layers}  |  Hidden size: {model.config.hidden_size}  |  Seqlen: {model.seqlen}")
    return model, tokenizer


def plot_comparison(
    dense_jacobians: dict,
    pruned_jacobians: dict,
    dense_variance: dict,
    pruned_variance: dict,
    output_dir: Path,
    model_name: str,
    sparsity_ratio: float,
):
    """
    4-panel comparison: dense vs pruned for the four most diagnostic metrics.
    A fifth panel shows the difference (pruned - dense) for jacobian_norm to
    make the layer-wise impact of pruning immediately visible.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    layers = sorted(dense_jacobians.keys())

    def _get(jd, key):
        return [jd[l][key] for l in layers]

    metrics = [
        ("jacobian_norm",   "||J − I||_F (normalised)",  "Deviation from Identity"),
        ("diagonal_mean",   "mean(diag(J))",              "Identity-Mapping Strength"),
        ("diagonal_std",    "std(diag(J))",               "Within-Layer Diagonal Variance"),
        ("spectral_norm",   "Spectral norm σ_max(J)",     "Spectral Norm"),
    ]

    short_name = model_name.split("/")[-1]
    sparsity_pct = f"{int(sparsity_ratio * 100)}%"

    fig, axes = plt.subplots(3, 2, figsize=(15, 14))
    fig.suptitle(
        f"Dense vs Wanda-Pruned ({sparsity_pct} unstructured) — {short_name}",
        fontsize=13, fontweight="bold",
    )

    dense_kw  = dict(marker="o", linewidth=2, markersize=5, color="steelblue",  label="Dense")
    pruned_kw = dict(marker="s", linewidth=2, markersize=5, color="tomato",
                     linestyle="--", label=f"Pruned ({sparsity_pct})")

    for ax, (key, ylabel, title) in zip(axes.flat[:4], metrics):
        ax.plot(layers, _get(dense_jacobians,  key), **dense_kw)
        ax.plot(layers, _get(pruned_jacobians, key), **pruned_kw)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.set_xlabel("Layer index", fontsize=10)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)

    # Panel 5: absolute difference in jacobian_norm (pruned - dense)
    dense_jn  = np.array(_get(dense_jacobians,  "jacobian_norm"))
    pruned_jn = np.array(_get(pruned_jacobians, "jacobian_norm"))
    diff = pruned_jn - dense_jn
    colors = ["tomato" if d > 0 else "steelblue" for d in diff]
    axes[2, 0].bar(layers, diff, color=colors)
    axes[2, 0].axhline(0, color="k", linewidth=0.8)
    axes[2, 0].set_ylabel("Δ||J − I||_F  (pruned − dense)", fontsize=10)
    axes[2, 0].set_xlabel("Layer index", fontsize=10)
    axes[2, 0].set_title("Jacobian Norm Change Due to Pruning\n(red=increased, blue=decreased)",
                          fontsize=11, fontweight="bold")
    axes[2, 0].grid(True, alpha=0.3, axis="y")

    # Panel 6: variance summary table as a text panel
    axes[2, 1].axis("off")
    rows = [
        ["Metric", "Dense", f"Pruned ({sparsity_pct})"],
        ["J-norm mean",
         f"{dense_variance['jacobian_norm_mean']:.4f}",
         f"{pruned_variance['jacobian_norm_mean']:.4f}"],
        ["J-norm std",
         f"{dense_variance['jacobian_norm_std']:.4f}",
         f"{pruned_variance['jacobian_norm_std']:.4f}"],
        ["J-norm CV",
         f"{dense_variance['jacobian_norm_cv']:.4f}",
         f"{pruned_variance['jacobian_norm_cv']:.4f}"],
        ["diag_mean (avg)",
         f"{dense_variance['diagonal_mean_across_layers']:.4f}",
         f"{pruned_variance['diagonal_mean_across_layers']:.4f}"],
        ["Near-identity %",
         f"{dense_variance['near_identity_layer_fraction']*100:.1f}%",
         f"{pruned_variance['near_identity_layer_fraction']*100:.1f}%"],
        ["Active layer %",
         f"{dense_variance['active_layer_fraction']*100:.1f}%",
         f"{pruned_variance['active_layer_fraction']*100:.1f}%"],
    ]
    table = axes[2, 1].table(
        cellText=rows[1:], colLabels=rows[0],
        cellLoc="center", loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.1, 1.6)
    # Header row styling
    for j in range(3):
        table[0, j].set_facecolor("#d0d8e8")
        table[0, j].set_text_props(fontweight="bold")
    axes[2, 1].set_title("Summary Statistics", fontsize=11, fontweight="bold")

    plt.tight_layout()
    path = output_dir / "comparison_dense_vs_pruned.png"
    plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Comparison plot saved: {path}")


def print_summary_table(layer_jacobians, label):
    print("\n" + "=" * 62)
    print(f"Layer-wise Jacobian Metrics ({label})")
    print("=" * 62)
    print(f"{'Layer':>5}  {'J-norm':>8}  {'diag_mean':>10}  {'diag_std':>9}  {'spectral':>9}")
    print("-" * 62)
    for l in sorted(layer_jacobians.keys()):
        m = layer_jacobians[l]
        print(f"  {l:3d}  {m['jacobian_norm']:>8.4f}  {m['diagonal_mean']:>10.4f}  "
              f"{m['diagonal_std']:>9.4f}  {m['spectral_norm']:>9.4f}")


def main():
    parser = argparse.ArgumentParser(
        description="Wanda pruning + Jacobian analysis for LLaMA"
    )
    parser.add_argument("--model", type=str, required=True,
                        help="HuggingFace model name or local path")
    parser.add_argument("--cache_dir", type=str, default="llm_weights")
    parser.add_argument("--nsamples", type=int, default=8,
                        help="C4 samples for both pruning calibration and Jacobian analysis")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--sparsity_ratio", type=float, default=0.5,
                        help="Target sparsity (0.5 = 50% weights zeroed)")
    parser.add_argument("--output_dir", type=str, default="./out/jacobian_pruned")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument(
        "--dense_results", type=str, default=None,
        help="Path to jacobian_results.json from compute_jacobian_llama.py "
             "to generate comparison plots",
    )
    args = parser.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # 1. Load model
    # ------------------------------------------------------------------
    model, tokenizer = load_llama_model(args.model, args.cache_dir)
    device = args.device
    num_layers = len(model.model.layers)

    # ------------------------------------------------------------------
    # 2. Prune with Wanda
    #    prune_wanda internally loads C4 calibration data (same seed/nsamples)
    # ------------------------------------------------------------------
    sparsity_pct = f"{int(args.sparsity_ratio * 100)}%"
    print(f"\nApplying Wanda unstructured pruning at {sparsity_pct} sparsity...")
    prune_args = types.SimpleNamespace(
        nsamples=args.nsamples,
        seed=args.seed,
        sparsity_ratio=args.sparsity_ratio,
        use_variant=False,          # standard unstructured Wanda
    )
    prune_wanda(prune_args, model, tokenizer, device=torch.device(device))

    actual_sparsity = check_sparsity(model)
    print(f"\nActual model sparsity after pruning: {actual_sparsity:.4f}")

    # ------------------------------------------------------------------
    # 3. Load C4 calibration data for Jacobian analysis
    # ------------------------------------------------------------------
    print(f"\nLoading C4 data for Jacobian analysis ({args.nsamples} samples)...")
    dataloader, _ = get_loaders(
        "c4", nsamples=args.nsamples, seed=args.seed,
        seqlen=model.seqlen, tokenizer=tokenizer,
    )
    input_ids, attention_mask = build_input_batch(dataloader, args.nsamples)
    print(f"  Batch shape: {input_ids.shape}")

    # ------------------------------------------------------------------
    # 4. Jacobian analysis on pruned model
    # ------------------------------------------------------------------
    print(f"\nComputing Jacobian metrics on pruned model ({num_layers} layers)...")
    layer_jacobians = compute_all_layer_jacobians(model, input_ids, attention_mask, device)
    variance_stats = compute_variance_analysis(layer_jacobians, num_layers)

    # ------------------------------------------------------------------
    # 5. Print results
    # ------------------------------------------------------------------
    print("\n" + "=" * 62)
    print(f"Variance Pattern Summary (Pruned {sparsity_pct})")
    print("=" * 62)
    print(f"  jacobian_norm  mean  : {variance_stats['jacobian_norm_mean']:.4f}")
    print(f"  jacobian_norm  std   : {variance_stats['jacobian_norm_std']:.4f}")
    print(f"  jacobian_norm  CV    : {variance_stats['jacobian_norm_cv']:.4f}")
    print(f"  jacobian_norm  range : {variance_stats['jacobian_norm_range']:.4f}")
    print(f"  Near-identity layers (diag_mean>0.9): "
          f"{variance_stats['near_identity_layer_fraction']*100:.1f}%")
    print(f"  Active layers (jnorm > mean+0.5σ):   "
          f"{variance_stats['active_layer_fraction']*100:.1f}%")

    print_summary_table(layer_jacobians, f"Pruned {sparsity_pct}")

    # ------------------------------------------------------------------
    # 6. Save results
    # ------------------------------------------------------------------
    results = {
        "model": args.model,
        "pruning": "wanda_unstructured",
        "sparsity_ratio": args.sparsity_ratio,
        "actual_sparsity": actual_sparsity,
        "nsamples": args.nsamples,
        "seqlen": model.seqlen,
        "num_layers": num_layers,
        "variance_analysis": variance_stats,
        "layer_jacobians": layer_jacobians,
    }
    json_path = output_dir / "jacobian_results_pruned.json"
    with open(json_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved: {json_path}")

    csv_path = output_dir / "jacobian_results_pruned.csv"
    with open(csv_path, "w") as f:
        f.write("layer,jacobian_norm,off_diagonal_norm,diagonal_mean,diagonal_std,"
                "frobenius_norm,spectral_norm\n")
        for l in sorted(layer_jacobians.keys()):
            m = layer_jacobians[l]
            f.write(f"{l},{m['jacobian_norm']},{m['off_diagonal_norm']},"
                    f"{m['diagonal_mean']},{m['diagonal_std']},"
                    f"{m['frobenius_norm']},{m['spectral_norm']}\n")
    print(f"CSV saved: {csv_path}")

    # ------------------------------------------------------------------
    # 7. Plots
    # ------------------------------------------------------------------
    # Individual metrics plot (same layout as dense script)
    short = args.model.split("/")[-1]
    plot_jacobian_metrics(layer_jacobians, variance_stats, output_dir,
                          label=f"{short} (pruned {sparsity_pct})")

    # Comparison plot (requires dense_results JSON)
    if args.dense_results:
        print(f"\nLoading dense results from: {args.dense_results}")
        with open(args.dense_results) as f:
            dense_data = json.load(f)

        # JSON serialises int keys as strings — convert back
        dense_jac  = {int(k): v for k, v in dense_data["layer_jacobians"].items()}
        pruned_jac = {int(k): v for k, v in layer_jacobians.items()}
        dense_var  = dense_data["variance_analysis"]

        plot_comparison(
            dense_jac, pruned_jac,
            dense_var, variance_stats,
            output_dir, args.model, args.sparsity_ratio,
        )
    else:
        print("\nTip: pass --dense_results ./out/jacobian_llama/jacobian_results.json "
              "to generate side-by-side comparison plots.")

    print("\nDone.")


if __name__ == "__main__":
    main()
