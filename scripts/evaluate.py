"""
Evaluation script for Math2LaTeX.

Evaluates trained checkpoints on CROHME benchmark splits:
- CROHME 2014 test set
- CROHME 2016 test set
- CROHME 2019 test set

Computes:
- ExpRate (Expression Recognition Rate, 0 errors)
- <= 1 error rate
- <= 2 error rate
- BLEU-4 score
- SymPy mathematical equivalence rate
Generates a markdown report summarizing performance against literature baselines.
"""

import os
import sys

# Ensure repository root is on sys.path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pickle
import logging
import argparse
from typing import Dict, Any, List

import yaml
import torch
from torch.utils.data import DataLoader

from model.math2latex import Math2LaTeX
from model.inference import LaTeXGenerator
from data.dataset import create_dataloader
from data.vocab import Vocabulary
from data.normalize_latex import normalize_latex
from utils.metrics import compute_all_metrics
from utils.validation import compute_sympy_accuracy

logging.basicConfig(
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)


LITERATURE_BASELINES = {
    "Deng et al. (ICML 2017)": {"test_2014": 38.74, "test_2016": None, "test_2019": None},
    "WAP (2017)": {"test_2014": 46.55, "test_2016": 44.55, "test_2019": None},
    "BTTR (2021)": {"test_2014": 53.96, "test_2016": 52.31, "test_2019": 52.96},
    "CoMER (2022)": {"test_2014": 59.33, "test_2016": 59.81, "test_2019": 62.97},
}


def evaluate_split(
    generator: LaTeXGenerator,
    dataloader: DataLoader,
    device: torch.device,
) -> Dict[str, Any]:
    """Runs inference on a test DataLoader and computes full evaluation metrics."""
    predictions = []
    targets = []

    logger.info(f"Running inference on {len(dataloader.dataset)} samples...")

    for step, batch in enumerate(dataloader):
        images = batch["images"].to(device, non_blocking=True)
        widths = batch["widths"].to(device, non_blocking=True)
        raw_labels = batch["labels"]

        batch_preds = generator.generate(images, widths=widths)

        # Normalize predicted and ground truth LaTeX for fair metric evaluation
        for pred, tgt in zip(batch_preds, raw_labels):
            predictions.append(normalize_latex(pred))
            targets.append(normalize_latex(tgt))

        if (step + 1) % 10 == 0:
            logger.info(f"Processed batch [{step + 1}/{len(dataloader)}]")

    metrics = compute_all_metrics(predictions, targets)
    metrics["sympy_rate"] = compute_sympy_accuracy(predictions, targets)
    return metrics


def generate_markdown_report(
    results: Dict[str, Dict[str, Any]],
    output_path: str,
    checkpoint_name: str,
) -> None:
    """Generates a comprehensive Markdown report."""
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

    lines = [
        f"# Math2LaTeX Evaluation Report",
        f"\n**Checkpoint:** `{checkpoint_name}`\n",
        "## Benchmark Results\n",
        "| Split | Samples | ExpRate (0 err) | ≤1 Error | ≤2 Errors | BLEU-4 | SymPy Rate |",
        "|---|---|---|---|---|---|---|",
    ]

    for split_name, m in results.items():
        lines.append(
            f"| **{split_name}** | {m['n_samples']} | "
            f"**{m['exprate'] * 100:.2f}%** | "
            f"{m['exprate_leq1'] * 100:.2f}% | "
            f"{m['exprate_leq2'] * 100:.2f}% | "
            f"{m['bleu'] * 100:.2f} | "
            f"{m['sympy_rate'] * 100:.2f}% |"
        )

    lines.append("\n## Comparison to Literature Baselines (ExpRate %)\n")
    lines.append("| Model | CROHME '14 | CROHME '16 | CROHME '19 |")
    lines.append("|---|---|---|---|")

    for model_name, base_scores in LITERATURE_BASELINES.items():
        c14 = f"{base_scores['test_2014']:.2f}%" if base_scores['test_2014'] else "—"
        c16 = f"{base_scores['test_2016']:.2f}%" if base_scores['test_2016'] else "—"
        c19 = f"{base_scores['test_2019']:.2f}%" if base_scores['test_2019'] else "—"
        lines.append(f"| {model_name} | {c14} | {c16} | {c19} |")

    # Add our model's scores
    our_c14 = f"{results.get('test_2014', {}).get('exprate', 0.0) * 100:.2f}%" if 'test_2014' in results else "—"
    our_c16 = f"{results.get('test_2016', {}).get('exprate', 0.0) * 100:.2f}%" if 'test_2016' in results else "—"
    our_c19 = f"{results.get('test_2019', {}).get('exprate', 0.0) * 100:.2f}%" if 'test_2019' in results else "—"
    lines.append(f"| **Math2LaTeX (Ours)** | **{our_c14}** | **{our_c16}** | **{our_c19}** |")

    with open(output_path, "w") as f:
        f.write("\n".join(lines) + "\n")

    logger.info(f"Evaluation report generated at {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate Math2LaTeX on CROHME test splits.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to model checkpoint (.pt).")
    parser.add_argument("--config", type=str, default="configs/train_config.yaml", help="Path to config file.")
    parser.add_argument("--data_dir", type=str, default="data/cached", help="Directory with cached test .pkl files.")
    parser.add_argument("--split", type=str, default="all", choices=["test_2014", "test_2016", "test_2019", "all"])
    parser.add_argument("--beam_size", type=int, default=None, help="Override beam size for decoding.")
    parser.add_argument("--report", type=str, default="reports/accuracy_report.md", help="Output path for markdown report.")
    parser.add_argument("--device", type=str, default=None, help="Compute device ('cuda', 'mps', 'cpu').")
    args = parser.parse_args()

    # Device
    if args.device:
        device = torch.device(args.device)
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    # Load Config & Vocab
    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    vocab_path = os.path.join(args.data_dir, "vocab.json")
    if not os.path.exists(vocab_path):
        raise FileNotFoundError(f"Vocabulary not found at {vocab_path}")
    vocab = Vocabulary.load(vocab_path)

    # Load Model
    model = Math2LaTeX.from_config(config, vocab_size=len(vocab)).to(device)
    logger.info(f"Loading checkpoint weights from {args.checkpoint}...")
    ckpt = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    beam_size = args.beam_size if args.beam_size is not None else config.get("inference", {}).get("beam_size", 5)
    generator = LaTeXGenerator(
        model=model,
        vocab=vocab,
        beam_size=beam_size,
        max_decode_len=config.get("inference", {}).get("max_decode_len", 200),
        length_penalty_alpha=config.get("inference", {}).get("length_penalty", 0.6),
    )

    splits_to_eval = (
        ["test_2014", "test_2016", "test_2019"]
        if args.split == "all"
        else [args.split]
    )

    results = {}
    for split in splits_to_eval:
        pkl_path = os.path.join(args.data_dir, f"{split}.pkl")
        if not os.path.exists(pkl_path):
            logger.warning(f"Split file {pkl_path} not found. Skipping {split}.")
            continue

        with open(pkl_path, "rb") as f:
            samples = pickle.load(f)

        dataloader = create_dataloader(
            samples=samples,
            vocab=vocab,
            batch_size=config["training"].get("batch_size", 32),
            height=config["data"].get("height", 128),
            max_seq_len=config["data"].get("max_seq_len", 200),
            augment=False,
            shuffle=False,
            num_workers=0,
        )

        logger.info(f"Evaluating split: {split}...")
        m = evaluate_split(generator, dataloader, device=device)
        results[split] = m
        logger.info(
            f"Results for {split}: ExpRate={m['exprate']*100:.2f}%, "
            f"<=1={m['exprate_leq1']*100:.2f}%, BLEU={m['bleu']*100:.2f}, SymPy={m['sympy_rate']*100:.2f}%"
        )

    if results:
        generate_markdown_report(results, args.report, checkpoint_name=os.path.basename(args.checkpoint))


if __name__ == "__main__":
    main()

