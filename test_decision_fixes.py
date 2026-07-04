"""
Unit tests for the FIX 3 targeted decision.py fix, using fake inputs
mirroring the case_008 holdout diagnostic failure. No API calls.
"""
import sys
sys.path.insert(0, "code")

from core.decision import derive_claim_status

failures = 0


def check(desc, actual, expected):
    global failures
    ok = actual == expected
    if not ok:
        failures += 1
    status = "PASS" if ok else "FAIL"
    print(f"[{status}] {desc}")
    print(f"       expected={expected!r}  got={actual!r}")


print("=" * 70)
print("FIX 3 -- quality override does not block a confident 'no' (case_008)")
print("=" * 70)
case_008_obs = [
    {"image_id": "img_1", "shows_claimed_part": True, "shows_damage": True},
]
check(
    "derive_claim_status -> contradicted for case_008-style confident 'no' + quality=false",
    derive_claim_status(
        part_visible=True,
        image_quality_sufficient=False,
        damage_present_on_visible_part="no",
        risk_flags=["user_history_risk", "claim_mismatch", "damage_not_visible"],
        image_observations=case_008_obs,
    ),
    "contradicted",
)

print()
print("Regression guard: an uncommitted 'ambiguous' verdict must still fall")
print("back to not_enough_information when quality is insufficient.")
check(
    "derive_claim_status -> not_enough_information for ambiguous + quality=false",
    derive_claim_status(
        part_visible=True,
        image_quality_sufficient=False,
        damage_present_on_visible_part="ambiguous",
        risk_flags=["none"],
        image_observations=case_008_obs,
    ),
    "not_enough_information",
)
check(
    "derive_claim_status -> supported for confident 'yes' + quality=false (respects commitment)",
    derive_claim_status(
        part_visible=True,
        image_quality_sufficient=False,
        damage_present_on_visible_part="yes",
        risk_flags=["none"],
        image_observations=case_008_obs,
    ),
    "supported",
)

print()
print("=" * 70)
if failures:
    print(f"RESULT: {failures} check(s) FAILED")
    sys.exit(1)
else:
    print("RESULT: all checks passed")
