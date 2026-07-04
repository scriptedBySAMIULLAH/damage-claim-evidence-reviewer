import base64
import io
from pathlib import Path

from PIL import Image

MAX_SIDE = 1024
JPEG_QUALITY = 85


def load_and_encode(image_path: str | Path, dataset_root: str | Path) -> tuple[str, str]:
    """
    Load an image, resize so longest side <= MAX_SIDE, encode as JPEG base64.
    Returns (image_id, base64_string).
    image_path is relative to dataset_root (as stored in the CSV).
    """
    full_path = Path(dataset_root) / image_path
    image_id = Path(image_path).stem

    with Image.open(full_path) as img:
        img = img.convert("RGB")
        w, h = img.size
        if max(w, h) > MAX_SIDE:
            scale = MAX_SIDE / max(w, h)
            img = img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)

        buffer = io.BytesIO()
        img.save(buffer, format="JPEG", quality=JPEG_QUALITY)
        encoded = base64.b64encode(buffer.getvalue()).decode("utf-8")

    return image_id, encoded


def process_claim_images(image_paths_str: str, dataset_root: str | Path) -> list[dict]:
    """
    Given the semicolon-separated image_paths field from the CSV,
    return a list of dicts in order. Each dict is either:
      {"image_id": str, "b64": str}               — success
      {"image_id": str, "b64": None, "load_error": str}  — file missing / unreadable
    Callers should check for "load_error" keys and set risk flags accordingly.
    """
    paths = [p.strip() for p in image_paths_str.split(";") if p.strip()]
    results = []
    for path in paths:
        image_id = Path(path).stem
        try:
            _, b64 = load_and_encode(path, dataset_root)
            results.append({"image_id": image_id, "b64": b64})
        except (FileNotFoundError, OSError) as exc:
            results.append({"image_id": image_id, "b64": None, "load_error": str(exc)})
    return results
