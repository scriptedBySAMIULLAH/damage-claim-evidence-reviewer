# Damage Claim Evidence Reviewer

## What it does

Reads a CSV of damage claims (each row has a user claim conversation, submitted images, claim object, user history, and evidence requirements), calls the Gemini vision API once per claim to inspect the images and produce structured JSON findings, then applies a deterministic Python decision table to derive `claim_status`, `supporting_image_ids`, and `claim_status_justification`. Results are written to `output.csv` with 14 columns matching the required submission schema.

## Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install google-genai python-dotenv Pillow
```

Create a `.env` file in the repo root:

```
GEMINI_API_KEYS=key1,key2,key3   # comma-separated, rotates on 429/401
# or single key:
GEMINI_API_KEY=your_key_here
```

## Running the pipeline

```bash
# Full run on claims.csv:
python3 code/main.py --input dataset/claims.csv --output output.csv --delay 5

# Run on sample (for evaluation):
python3 code/main.py --input dataset/sample_claims.csv --output output_sample.csv --delay 5

# Options:
#   --limit N     process only the first N rows
#   --offset N    skip the first N rows (resume a partial run)
#   --delay N     seconds to sleep between rows (default 2; use 5 on free tier)
#   --append      append to existing output file instead of overwriting
```

## Running evaluation

```bash
# Compare an existing prediction file against sample_claims.csv ground truth (no API calls):
python3 code/evaluation/main.py --prediction output_sample20_v3.csv

# Re-run the pipeline on sample_claims.csv fresh, then evaluate:
python3 code/evaluation/main.py --run
```

Prints per-field accuracy (X/20 correct) and a row-by-row mismatch table for all structural fields. See `evaluation/evaluation_report.md` for full analysis.

## Architecture

```
dataset/claims.csv
      │
      ▼
main.py (per row)
  ├── image_processor.py   resize → JPEG Q85 → base64
  ├── arbiter.py           one Gemini 2.5 Flash call (temp=0.0, JSON mode)
  │     └── returns: image_observations[], part_visible, image_quality_sufficient,
  │                  damage_present_on_visible_part, issue_type, object_part,
  │                  severity, evidence_standard_met, risk_flags, valid_image
  └── decision.py          pure Python, no API calls
        ├── derive_claim_status()        lookup table on part_visible/quality/damage
        ├── derive_supporting_image_ids() from image_observations
        └── build_justification()        templated string
      │
      ▼
output.csv (14 columns)
```

`claim_status` is never set by the model — only the Python lookup table sets it. `possible_manipulation` in `risk_flags` is the sole flag that overrides claim_status to `not_enough_information`. All other risk flags (`wrong_object`, `claim_mismatch`, etc.) are informational only.

## Environment variables

| Variable | Description |
|---|---|
| `GEMINI_API_KEYS` | Comma-separated list of API keys. Rotates to next on 429 or 401. |
| `GEMINI_API_KEY` | Single key fallback if `GEMINI_API_KEYS` is not set. |

Keys are never logged. The log at `$HOME/hackerrank_orchestrate/log.txt` records only the key index (`key_0`, `key_1`, …).

## Known limitations

- **Severity over-prediction:** the model rates `high` more often than the labeled data expects; calibration in the prompt reduces but does not eliminate this.
- **issue_type synonyms:** semantically similar values (`crack` vs `glass_shatter`, `stain` vs `water_damage`) are confused in roughly 50% of applicable rows.
- **Free-text fields:** `evidence_standard_met_reason` and `claim_status_justification` are generated text and will not match expected wording exactly; evaluation uses exact-string comparison so these always show as wrong.
- **claim_status accuracy:** 14/20 correct on the sample set (6 wrong), driven by ambiguous images where the model's visual judgment differs from the label.

See `evaluation/evaluation_report.md` for full accuracy tables, token usage, latency, and cost analysis.
