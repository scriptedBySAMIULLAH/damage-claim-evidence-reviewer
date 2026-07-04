# Damage Claim Evidence Reviewer
Multi-modal AI system that verifies visual damage claims (car / laptop / package)
using Google Gemini's vision API and a deterministic Python decision layer.

Built in 24 hours for the [HackerRank Orchestrate hackathon](https://www.hackerrank.com/hackerrank-orchestrate-june26)
(June 2026). Post-hackathon: added generalization diagnostics, edge-case
handling, and rolled back two prompt fixes that failed holdout testing.

---

## What it does

For each claim (image(s) + user conversation + user history + evidence
requirement), the system outputs a structured verdict:

- **claim_status:** `supported` / `contradicted` / `not_enough_information`
- Plus 13 other fields: `issue_type`, `object_part`, `severity`, `risk_flags`,
  `evidence_standard_met`, `supporting_image_ids`, etc.

Processes a full 44-row claim CSV in ~17 minutes on the free-tier Gemini API.

---

## Architecture

```
CSV row
  │
  ▼
main.py
  ├── image_processor.py   resize → JPEG Q85 → base64
  ├── arbiter.py           one Gemini vision call (temp=0.0, JSON mode)
  │                        └── returns per-image observations + structured fields
  └── decision.py          pure Python — derives final claim_status
  │                        from observations via a lookup table
  ▼
output.csv (14 fields)
```

**Key design choice:** the model reports observations (`part_visible`,
`image_quality_sufficient`, `damage_present_on_visible_part`). Python decides
the final verdict via a fixed lookup table. This makes the decision
auditable, testable without API calls, and consistent — the verdict can
never contradict the observations it's derived from.

---

## What I learned

- I tuned the prompt against 20 labeled sample rows and got 70% accuracy.
- The real 44-row test scored 42%. Big generalization gap.
- I set up a proper tune/holdout split on the sample and designed 3 fixes
  targeting the failure patterns I could see.
- Two of the three fixes IMPROVED holdout accuracy but TANKED tune accuracy —
  overall the system got worse. I only caught this because I measured both
  sides.
- Real lesson: optimizing against data you can see doesn't automatically
  generalize. Rolled back the two overfit fixes, kept the one that survived
  both splits.
## Known limitations

- **Base severity accuracy is weak** (~40% on labeled data) — model
  over-predicts `high`
- **Near-synonym confusion** on `issue_type` (crack vs glass_shatter,
  stain vs water_damage)
- **Small labeled dataset** (20 rows) limits how much can be measured with
  confidence — see `code/evaluation/evaluation_report.md` for the full
  cost, latency, and accuracy breakdown
- **Not production-ready** — should be treated as a triage/first-pass
  assistant with a human reviewer, not an autonomous decision-maker


## How to run

```bash
python3 -m venv venv
source venv/bin/activate
pip install google-genai python-dotenv Pillow
```

Add a `.env`:
GEMINI_API_KEYS=key1,key2,key3...
Run:
```bash
# Full pipeline:
python3 code/main.py --input dataset/claims.csv --output output.csv --delay 5

# Evaluation with tune/holdout split:
python3 code/evaluation/main.py --split all --run
```

See `code/README.md` for full CLI flags and `code/evaluation/evaluation_report.md`
for methodology, accuracy tables, and cost analysis.

---

## Tech stack

Python · Google Gemini 2.5 Flash (vision) · Pillow (image processing) ·
deterministic Python decision layer · unit-tested with fake inputs

---

## Result

Hackathon submission: **#143 / 1773 · Final score: 59.9/100**

Post-hackathon: refactored the decision layer, added out-of-scope input
handling, added row-level crash safety, and validated one improvement
that survives held-out testing.

Full session transcript and evaluation report included in the repo.