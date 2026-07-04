import sys
sys.path.insert(0, "code")

import csv
from core.decision import derive_part_visible, derive_claim_status, derive_supporting_image_ids, build_justification
from utils.image_processor import process_claim_images

DATASET = "dataset"

print("=" * 60)
print("CASE 1: part_visible — only ONE of many shows_claimed_part=True")
print("=" * 60)
observations_mixed = [
    {"image_id": "img_1", "shows_claimed_part": False, "shows_damage": False},
    {"image_id": "img_2", "shows_claimed_part": True,  "shows_damage": True},
    {"image_id": "img_3", "shows_claimed_part": False, "shows_damage": False},
]
pv = derive_part_visible(observations_mixed)
print(f"  derive_part_visible([False, True, False]) = {pv}  (expected: True)")
pv_all_false = derive_part_visible([
    {"image_id": "img_1", "shows_claimed_part": False},
    {"image_id": "img_2", "shows_claimed_part": False},
])
print(f"  derive_part_visible([False, False])       = {pv_all_false}  (expected: False)")

print()
print("=" * 60)
print("CASE 2: empty image_observations list")
print("=" * 60)
pv2 = derive_part_visible([])
status2 = derive_claim_status(pv2, True, "yes")
ids2 = derive_supporting_image_ids([], status2)
just2 = build_justification(status2, "unknown", "unknown", ids2)
print(f"  derive_part_visible([])      = {pv2}")
print(f"  claim_status                 = {status2}")
print(f"  supporting_image_ids         = {ids2}")
print(f"  justification                = {just2}")

print()
print("=" * 60)
print("CASE 3: user_id not in user_history.csv")
print("=" * 60)
with open(f"{DATASET}/user_history.csv") as f:
    history = {r["user_id"]: r for r in csv.DictReader(f)}

missing_uid = "user_999"
row = history.get(missing_uid)
if row is None:
    history_context = "Flags: none. No prior claim history available."
    print(f"  user_id '{missing_uid}' not found — safe default applied:")
else:
    history_context = f"Flags: {row['history_flags']}. {row['history_summary']}"
print(f"  history_context = '{history_context}'")

print()
print("=" * 60)
print("CASE 4: image path does not exist on disk")
print("=" * 60)
results = process_claim_images(
    "images/sample/case_001/DOES_NOT_EXIST.jpg;images/sample/case_001/img_1.jpg",
    dataset_root=DATASET,
)
for r in results:
    if r.get("load_error"):
        print(f"  image_id={r['image_id']}  load_error='{r['load_error'][:60]}...'  b64=None")
    else:
        print(f"  image_id={r['image_id']}  b64_len={len(r['b64'])}  (loaded OK)")

load_errors = [r for r in results if r.get("load_error")]
good_images  = [r for r in results if r.get("b64") is not None]
print(f"  load_errors={len(load_errors)}  good_images={len(good_images)}")
if load_errors:
    print("  → pipeline will add 'cropped_or_obstructed' risk flag in main.py")
