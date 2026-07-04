import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from core.arbiter import evaluate_claim
from core.decision import (
    build_justification,
    derive_claim_status,
    derive_part_visible,
    derive_supporting_image_ids,
    triggered_override,
)
from utils.image_processor import process_claim_images
from utils.logger import log_claim, log_error

DATASET = Path(__file__).parent.parent / "dataset"

OUTPUT_COLS = [
    "user_id", "image_paths", "user_claim", "claim_object",
    "evidence_standard_met", "evidence_standard_met_reason",
    "risk_flags", "issue_type", "object_part",
    "claim_status", "claim_status_justification",
    "supporting_image_ids", "valid_image", "severity",
]


def _load_history(dataset_root: Path) -> dict:
    with open(dataset_root / "user_history.csv") as f:
        return {r["user_id"]: r for r in csv.DictReader(f)}


def _load_requirements(dataset_root: Path) -> list[dict]:
    with open(dataset_root / "evidence_requirements.csv") as f:
        return list(csv.DictReader(f))


def _evidence_text(requirements: list[dict], claim_object: str) -> str:
    relevant = [r for r in requirements if r["claim_object"] in (claim_object, "all")]
    return "\n".join(
        f"- [{r['applies_to']}] {r['minimum_image_evidence']}" for r in relevant
    )


def _history_context(history: dict, user_id: str) -> str:
    row = history.get(user_id)
    if row is None:
        return "Flags: none. No prior claim history available."
    return f"Flags: {row['history_flags']}. {row['history_summary']}"


def _merge_risk_flags(gemini_flags: list, extra_flags: list) -> str:
    merged = list(gemini_flags)
    for f in extra_flags:
        if f not in merged:
            merged.append(f)
    real = [f for f in merged if f != "none"]
    return ";".join(real) if real else "none"


def _case_id_from_paths(image_paths_str: str) -> str:
    """Extract case folder name from first image path, e.g. case_001."""
    try:
        parts = image_paths_str.split(";")[0].strip().split("/")
        return parts[-2]
    except (IndexError, AttributeError):
        return "unknown"


def process_row(row: dict, history: dict, requirements: list[dict]) -> tuple[dict, dict, str]:
    """
    Run the full pipeline for one CSV row.
    Returns (output_row, token_usage, case_id).
    """
    user_id       = row["user_id"]
    image_paths   = row["image_paths"]
    user_claim    = row["user_claim"]
    claim_object  = row["claim_object"]

    history_ctx       = _history_context(history, user_id)
    evidence_req      = _evidence_text(requirements, claim_object)
    images            = process_claim_images(image_paths, dataset_root=DATASET)
    load_errors       = [img for img in images if img.get("load_error")]
    extra_risk_flags  = ["cropped_or_obstructed"] if load_errors else []

    result, usage = evaluate_claim(
        user_claim, claim_object, evidence_req, history_ctx, images
    )

    image_obs    = result.get("image_observations", [])
    part_vis     = result.get("part_visible", derive_part_visible(image_obs))
    quality      = result.get("image_quality_sufficient", False)
    damage_dpv   = result.get("damage_present_on_visible_part", "ambiguous")
    gemini_flags = result.get("risk_flags", ["manual_review_required"])

    risk_flags_str = _merge_risk_flags(gemini_flags, extra_risk_flags)
    # Parse merged flags back to list for override check
    merged_flags_list = [f for f in risk_flags_str.split(";") if f and f != "none"]

    claim_status    = derive_claim_status(part_vis, quality, damage_dpv, merged_flags_list)
    override_flag   = triggered_override(merged_flags_list)
    supporting_ids  = derive_supporting_image_ids(image_obs, claim_status, override_flag)
    justification   = build_justification(
        claim_status,
        result.get("issue_type", "unknown"),
        result.get("object_part", "unknown"),
        supporting_ids,
    )

    evidence_met    = str(result.get("evidence_standard_met", False)).lower()
    evidence_reason = result.get("evidence_standard_met_reason", "")

    output_row = {
        "user_id":                    user_id,
        "image_paths":                image_paths,
        "user_claim":                 user_claim,
        "claim_object":               claim_object,
        "evidence_standard_met":      evidence_met,
        "evidence_standard_met_reason": evidence_reason,
        "risk_flags":                 risk_flags_str,
        "issue_type":                 result.get("issue_type", "unknown"),
        "object_part":                result.get("object_part", "unknown"),
        "claim_status":               claim_status,
        "claim_status_justification": justification,
        "supporting_image_ids":       supporting_ids,
        "valid_image":                str(result.get("valid_image", False)).lower(),
        "severity":                   result.get("severity", "unknown"),
    }

    return output_row, usage, _case_id_from_paths(image_paths)


def _fallback_row(row: dict) -> dict:
    """Safe fallback for a row that raised an unhandled exception, mirroring
    the JSON-validation fallback shape (manual_review_required, NEI)."""
    return {
        "user_id":                    row.get("user_id", "unknown"),
        "image_paths":                row.get("image_paths", ""),
        "user_claim":                 row.get("user_claim", ""),
        "claim_object":               row.get("claim_object", ""),
        "evidence_standard_met":      "false",
        "evidence_standard_met_reason": "Row processing failed; manual review required.",
        "risk_flags":                 "manual_review_required",
        "issue_type":                 "unknown",
        "object_part":                "unknown",
        "claim_status":               "not_enough_information",
        "claim_status_justification": "Row processing failed; manual review required.",
        "supporting_image_ids":       "none",
        "valid_image":                "false",
        "severity":                   "unknown",
    }


def main():
    import time as _time
    parser = argparse.ArgumentParser(description="Damage claim evidence reviewer")
    parser.add_argument("--input",  default=str(DATASET / "claims.csv"))
    parser.add_argument("--output", default="output.csv")
    parser.add_argument("--limit",  type=int, default=None)
    parser.add_argument("--offset", type=int, default=0,
                        help="Skip the first N rows (for resuming a partial run)")
    parser.add_argument("--delay",  type=float, default=2.0,
                        help="Seconds to sleep between rows (default 2)")
    parser.add_argument("--append", action="store_true",
                        help="Append to existing output file instead of overwriting")
    args = parser.parse_args()

    history      = _load_history(DATASET)
    requirements = _load_requirements(DATASET)

    with open(args.input) as f:
        rows = list(csv.DictReader(f))
    rows = rows[args.offset:]
    if args.limit:
        rows = rows[:args.limit]

    output_rows = []
    for i, row in enumerate(rows):
        case_id = _case_id_from_paths(row.get("image_paths", ""))
        try:
            output_row, usage, case_id = process_row(row, history, requirements)

            log_claim(
                user_id=output_row["user_id"],
                case_id=case_id,
                claim_status=output_row["claim_status"],
                token_usage=usage,
            )

            print(
                f"[{args.offset + i + 1}] {output_row['user_id']} {case_id}: "
                f"{output_row['claim_status']}  "
                f"(tokens={usage.get('total_tokens')}, key=key_{usage.get('key_index',0)}, "
                f"retries={usage.get('retry_count')})"
            )
        except Exception as exc:
            user_id = row.get("user_id", "unknown")
            log_error(user_id=user_id, case_id=case_id, exc=exc)
            output_row = _fallback_row(row)
            print(
                f"[{args.offset + i + 1}] {user_id} {case_id}: "
                f"ROW FAILED ({type(exc).__name__}: {exc}) -- wrote fallback row"
            )

        output_rows.append(output_row)

        if i < len(rows) - 1:
            _time.sleep(args.delay)

    mode = "a" if args.append else "w"
    write_header = not args.append
    with open(args.output, mode, newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_COLS, quoting=csv.QUOTE_ALL)
        if write_header:
            writer.writeheader()
        writer.writerows(output_rows)

    print(f"\nWrote {len(output_rows)} rows to {args.output} (offset={args.offset})")


if __name__ == "__main__":
    main()
