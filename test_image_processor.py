import sys
sys.path.insert(0, "code")
from utils.image_processor import process_claim_images

# Row 1 of sample_claims.csv (user_001, single image)
image_paths_row1 = "images/sample/case_001/img_1.jpg"
dataset_root = "dataset"

results = process_claim_images(image_paths_row1, dataset_root=dataset_root)
for r in results:
    print(f"image_id={r['image_id']}  b64_len={len(r['b64'])}")
