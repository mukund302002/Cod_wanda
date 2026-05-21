"""
Jacobian-based layer analysis for dense LLaMA models.

Computes per-layer Jacobian metrics (deviation from identity, diagonal stats,
spectral/Frobenius norms) to reveal variance patterns across depth.
Uses C4 as calibration data (same corpus as Wanda pruning calibration).
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

sys.path.insert(0, str(Path(__file__).parent))
from lib.data import get_loaders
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
        torch_dtype=torch.float32,   # float32 for numerically stable Jacobians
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


def main():
    parser = argparse.ArgumentParser(description="Jacobian layer analysis for LLaMA (C4 calibration)")
    parser.add_argument("--model", type=str, required=True,
                        help="HuggingFace model name or local path")
    parser.add_argument("--cache_dir", type=str, default="llm_weights")
    parser.add_argument("--nsamples", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output_dir", type=str, default="./out/jacobian_llama")
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model, tokenizer = load_llama_model(args.model, args.cache_dir)
    device = args.device
    num_layers = len(model.model.layers)

    print(f"\nLoading C4 calibration data ({args.nsamples} samples, seqlen={model.seqlen})...")
    dataloader, _ = get_loaders("c4", nsamples=args.nsamples, seed=args.seed,
                                seqlen=model.seqlen, tokenizer=tokenizer)
    input_ids, attention_mask = build_input_batch(dataloader, args.nsamples)
    print(f"  Batch shape: {input_ids.shape}")

    print(f"\nComputing Jacobian metrics for {num_layers} layers...")
    print("(d_model backward passes per layer — expect 20-60 min on GPU)\n")
    layer_jacobians = compute_all_layer_jacobians(model, input_ids, attention_mask, device)

    variance_stats = compute_variance_analysis(layer_jacobians, num_layers)

    print("\n" + "=" * 62)
    print("Variance Pattern Summary")
    print("=" * 62)
    print(f"  jacobian_norm  mean  : {variance_stats['jacobian_norm_mean']:.4f}")
    print(f"  jacobian_norm  std   : {variance_stats['jacobian_norm_std']:.4f}")
    print(f"  jacobian_norm  CV    : {variance_stats['jacobian_norm_cv']:.4f}")
    print(f"  jacobian_norm  range : {variance_stats['jacobian_norm_range']:.4f}")
    print(f"  Near-identity layers (diag_mean>0.9): "
          f"{variance_stats['near_identity_layer_fraction']*100:.1f}%")
    print(f"  Active layers (jnorm > mean+0.5σ):   "
          f"{variance_stats['active_layer_fraction']*100:.1f}%")

    print("\n" + "=" * 62)
    print(f"{'Layer':>5}  {'J-norm':>8}  {'diag_mean':>10}  {'diag_std':>9}  {'spectral':>9}")
    print("-" * 62)
    for l in sorted(layer_jacobians.keys()):
        m = layer_jacobians[l]
        print(f"  {l:3d}  {m['jacobian_norm']:>8.4f}  {m['diagonal_mean']:>10.4f}  "
              f"{m['diagonal_std']:>9.4f}  {m['spectral_norm']:>9.4f}")

    results = {
        "model": args.model,
        "nsamples": args.nsamples,
        "seqlen": model.seqlen,
        "num_layers": num_layers,
        "variance_analysis": variance_stats,
        "layer_jacobians": layer_jacobians,
    }
    json_path = output_dir / "jacobian_results.json"
    with open(json_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to: {json_path}")

    csv_path = output_dir / "jacobian_results.csv"
    with open(csv_path, "w") as f:
        f.write("layer,jacobian_norm,off_diagonal_norm,diagonal_mean,diagonal_std,"
                "frobenius_norm,spectral_norm\n")
        for l in sorted(layer_jacobians.keys()):
            m = layer_jacobians[l]
            f.write(f"{l},{m['jacobian_norm']},{m['off_diagonal_norm']},"
                    f"{m['diagonal_mean']},{m['diagonal_std']},"
                    f"{m['frobenius_norm']},{m['spectral_norm']}\n")
    print(f"CSV saved to: {csv_path}")

    plot_jacobian_metrics(layer_jacobians, variance_stats, output_dir,
                          label=args.model.split("/")[-1] + " (dense)")
    print("\nDone.")


if __name__ == "__main__":
    main()
