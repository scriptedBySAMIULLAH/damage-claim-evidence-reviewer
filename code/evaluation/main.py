"""
evaluation/main.py — Compare predictions against sample_claims.csv ground truth.

Usage:
  # Use an existing prediction CSV (skips API calls):
  python code/evaluation/main.py --prediction output_sample20_v3.csv

  # Run the pipeline fresh on sample_claims.csv, then evaluate:
  python code/evaluation/main.py --run

  # Default: looks for output_sample20_v3.csv next to repo root,
  # falls back to running the pipeline if not found.
  python code/evaluation/main.py

  # Holdout evaluation: run tune and holdout splits separately and compare
  # per-field accuracy between them (see dataset/sample_tune.csv /
  # dataset/sample_holdout.csv):
  python code/evaluation/main.py --split all --run
  python code/evaluation/main.py --split tune --run
  python code/evaluation/main.py --split holdout --run
"""
import argparse
import csv
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).parent.parent.parent
GROUND_TRUTH = REPO_ROOT / "dataset" / "sample_claims.csv"
DEFAULT_PRED  = REPO_ROOT / "output_sample20_v3.csv"

SPLIT_GROUND_TRUTH = {
    "tune":    REPO_ROOT / "dataset" / "sample_tune.csv",
    "holdout": REPO_ROOT / "dataset" / "sample_holdout.csv",
}
SPLIT_DEFAULT_PRED = {
    "tune":    REPO_ROOT / "output_sample_tune.csv",
    "holdout": REPO_ROOT / "output_sample_holdout.csv",
}

PREDICTED_FIELDS = [
    "evidence_standard_met",
    "evidence_standard_met_reason",
    "risk_flags",
    "issue_type",
    "object_part",
    "claim_status",
    "claim_status_justification",
    "supporting_image_ids",
    "valid_image",
    "severity",
]

NOTE_FREETEXT = {"evidence_standard_met_reason", "claim_status_justification"}


def load_csv(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def run_pipeline(input_path: Path, output_path: Path) -> None:
    print(f"Running pipeline on {input_path} -> {output_path} ...")
    cmd = [
        sys.executable, str(REPO_ROOT / "code" / "main.py"),
        "--input",  str(input_path),
        "--output", str(output_path),
        "--delay",  "5",
    ]
    result = subprocess.run(cmd, cwd=str(REPO_ROOT))
    if result.returncode != 0:
        sys.exit(f"Pipeline failed with exit code {result.returncode}")


def evaluate(ground_truth: list[dict], predictions: list[dict], label: str = "") -> dict[str, int]:
    if len(ground_truth) != len(predictions):
        print(
            f"WARNING: row count mismatch -- ground truth {len(ground_truth)}, "
            f"predictions {len(predictions)}"
        )

    n = min(len(ground_truth), len(predictions))
    field_wrong: dict[str, list[int]] = {f: [] for f in PREDICTED_FIELDS}
    row_any_mismatch: list[int] = []

    for i in range(n):
        exp  = ground_truth[i]
        pred = predictions[i]
        row_has_mismatch = False
        for f in PREDICTED_FIELDS:
            e_val = exp.get(f, "").strip()
            p_val = pred.get(f, "").strip()
            if e_val != p_val:
                field_wrong[f].append(i + 1)
                row_has_mismatch = True
        if row_has_mismatch:
            row_any_mismatch.append(i + 1)

    # -- per-field accuracy --------------------------------------------------
    field_correct: dict[str, int] = {}
    print()
    print("=" * 70)
    title = f"PER-FIELD ACCURACY  (n={n} rows)"
    if label:
        title = f"PER-FIELD ACCURACY  [{label}]  (n={n} rows)"
    print(title)
    print("=" * 70)
    print(f"{'Field':<38} {'Correct':>7}  {'Wrong rows'}")
    print("-" * 70)
    for f in PREDICTED_FIELDS:
        wrong_rows = field_wrong[f]
        correct    = n - len(wrong_rows)
        field_correct[f] = correct
        note       = "  [free text]" if f in NOTE_FREETEXT else ""
        rows_str   = ",".join(str(r) for r in wrong_rows) if wrong_rows else "--"
        print(f"{f:<38} {correct:>3}/{n:<3}    {rows_str}{note}")

    # -- per-row mismatch detail (structural fields only) --------------------
    print()
    print("=" * 70)
    print("PER-ROW MISMATCH DETAIL  (free-text fields excluded)")
    print("=" * 70)
    for i in range(n):
        exp  = ground_truth[i]
        pred = predictions[i]
        row_diffs = []
        for f in PREDICTED_FIELDS:
            if f in NOTE_FREETEXT:
                continue
            e_val = exp.get(f, "").strip()
            p_val = pred.get(f, "").strip()
            if e_val != p_val:
                row_diffs.append((f, e_val, p_val))
        if row_diffs:
            print(f"\nRow {i+1}  {exp['user_id']}  claim_object={exp['claim_object']}")
            print(f"  {'Field':<35} {'Expected':<28} {'Got'}")
            print(f"  {'-'*91}")
            for f, e_val, p_val in row_diffs:
                print(f"  {f:<35} {e_val[:26]:<28} {p_val[:26]}")

    # -- summary -------------------------------------------------------------
    structural_fields = [f for f in PREDICTED_FIELDS if f not in NOTE_FREETEXT]
    exact_structural = sum(
        1 for i in range(n)
        if all(
            ground_truth[i].get(f, "").strip() == predictions[i].get(f, "").strip()
            for f in structural_fields
        )
    )
    print()
    print("=" * 70)
    summary_title = "SUMMARY" if not label else f"SUMMARY  [{label}]"
    print(summary_title)
    print(f"  Rows with all structural fields correct : {exact_structural}/{n}")
    print(f"  Rows with any structural mismatch       : {n - exact_structural}/{n}")
    print("=" * 70)

    field_correct["_n"] = n
    return field_correct


def print_split_comparison(results: dict[str, dict[str, int]]) -> None:
    """Print a side-by-side per-field accuracy table for tune vs holdout."""
    print()
    print("=" * 70)
    print("TUNE vs HOLDOUT  (per-field accuracy)")
    print("=" * 70)
    tune = results.get("tune")
    holdout = results.get("holdout")
    if not tune or not holdout:
        return
    n_tune = tune["_n"]
    n_holdout = holdout["_n"]
    print(f"{'Field':<38} {'Tune':>10}  {'Holdout':>10}  {'Gap'}")
    print("-" * 70)
    for f in PREDICTED_FIELDS:
        t_correct = tune[f]
        h_correct = holdout[f]
        t_acc = t_correct / n_tune if n_tune else 0.0
        h_acc = h_correct / n_holdout if n_holdout else 0.0
        gap = t_acc - h_acc
        flag = "  <-- gap" if gap >= 0.20 else ""
        print(
            f"{f:<38} {t_correct:>3}/{n_tune:<3} {t_acc:>5.0%}  "
            f"{h_correct:>3}/{n_holdout:<3} {h_acc:>5.0%}  {gap:+.0%}{flag}"
        )
    print("=" * 70)


def run_split(split: str, run: bool, prediction: Path | None, output: Path | None) -> dict[str, int]:
    ground_truth_path = SPLIT_GROUND_TRUTH[split]
    default_pred = SPLIT_DEFAULT_PRED[split]
    pred_path = prediction or default_pred
    out_path = output or default_pred

    # Under --split, never fall back to auto-running the pipeline (real API
    # calls) just because a prediction file is missing -- that must be an
    # explicit --run. Silent fallback here previously fired the live
    # pipeline on the tune split during a smoke test with no --run flag.
    if run:
        run_pipeline(ground_truth_path, out_path)
        pred_path = out_path
    elif not pred_path.exists():
        sys.exit(
            f"No prediction file at {pred_path} for split '{split}' and --run "
            f"was not passed. Pass --run to execute the pipeline (this calls "
            f"the API), or point --prediction at an existing file."
        )

    print(f"Ground truth : {ground_truth_path}")
    print(f"Predictions  : {pred_path}")

    ground_truth = load_csv(ground_truth_path)
    predictions  = load_csv(pred_path)
    return evaluate(ground_truth, predictions, label=split)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate damage-claim predictions vs sample_claims.csv"
    )
    parser.add_argument(
        "--prediction", type=Path, default=None,
        help="Path to an existing prediction CSV. Skips running the pipeline.",
    )
    parser.add_argument(
        "--run", action="store_true",
        help="Force re-running the pipeline even if a prediction file exists.",
    )
    parser.add_argument(
        "--output", type=Path, default=DEFAULT_PRED,
        help=f"Output path when --run is used (default: {DEFAULT_PRED.name})",
    )
    parser.add_argument(
        "--split", choices=["tune", "holdout", "all"], default=None,
        help=(
            "Evaluate against the tune/holdout split instead of the full "
            "sample_claims.csv. 'all' runs both and prints a tune-vs-holdout "
            "accuracy comparison."
        ),
    )
    args = parser.parse_args()

    if args.split:
        splits = ["tune", "holdout"] if args.split == "all" else [args.split]
        # --prediction/--output only make sense pinned to a single split; with
        # "all" each split uses its own default file so they don't collide.
        prediction = args.prediction if args.split != "all" else None
        output     = args.output if (args.split != "all" and args.output != DEFAULT_PRED) else None
        results = {}
        for split in splits:
            results[split] = run_split(split, args.run, prediction, output)
        if args.split == "all":
            print_split_comparison(results)
        return

    pred_path = args.prediction or DEFAULT_PRED

    if args.run or not pred_path.exists():
        run_pipeline(GROUND_TRUTH, args.output)
        pred_path = args.output

    print(f"Ground truth : {GROUND_TRUTH}")
    print(f"Predictions  : {pred_path}")

    ground_truth = load_csv(GROUND_TRUTH)
    predictions  = load_csv(pred_path)
    evaluate(ground_truth, predictions)


if __name__ == "__main__":
    main()
