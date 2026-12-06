"""
build_visual_embeddings.py — Offline FashionCLIP 512-D Image Embedding Builder
Run once (or whenever you swap photos): python build_visual_embeddings.py
"""

from __future__ import annotations

from pathlib import Path
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

from catalog_data import DATA_DIR, get_base_catalog

ROOT_DIR = Path(__file__).resolve().parent
ASSETS_DIR = ROOT_DIR / "assets" / "images"
OUT_PATH = DATA_DIR / "fashionclip_embeddings.npz"
MODEL_ID = "patrickjohncyh/fashion-clip"
SUPPORTED_EXTS = (".jpg", ".jpeg", ".png", ".webp")


def find_sku_image(sku_id: str) -> Path | None:
    for ext in SUPPORTED_EXTS:
        p = ASSETS_DIR / f"{sku_id}{ext}"
        if p.is_file():
            return p
    return None


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    catalog = get_base_catalog()

    print(f"Loading {MODEL_ID} (first run downloads ~600 MB weights once)...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = CLIPProcessor.from_pretrained(MODEL_ID)
    model = CLIPModel.from_pretrained(MODEL_ID).to(device) #type:ignore[call-arg]
    model.eval()

    skus: List[str] = []
    vectors: List[np.ndarray] = []
    missing = 0

    for idx, item in enumerate(catalog, start=1):
        sku = str(item["sku_id"])
        img_path = find_sku_image(sku)
        if img_path is None:
            print(f"[{idx:02d}/{len(catalog)}] SKIP  {sku} (no local image file)")
            missing += 1
            continue

        try:
            img = Image.open(img_path).convert("RGB")
            inputs = processor(images=img, return_tensors="pt") #type:ignore[call-arg]
            inputs = {k: v.to(device) for k, v in inputs.items()}
            with torch.no_grad():
                out = model.get_image_features(**inputs)
                if not isinstance(out, torch.Tensor):
                    out = getattr(out, "image_embeds", out[0])
                vec = out[0].detach().cpu().numpy().astype(np.float32)

            norm = float(np.linalg.norm(vec))
            if norm > 1e-8:
                vec = vec / norm

            skus.append(sku)
            vectors.append(vec)
            print(f"[{idx:02d}/{len(catalog)}] OK    {sku} ({img_path.name}) -> 512-D")
        except Exception as exc:
            print(f"[{idx:02d}/{len(catalog)}] FAIL  {sku}: {exc}")
            missing += 1

    if not vectors:
        raise RuntimeError("No SKU images were encoded. Check assets/images/ first.")

    mat = np.vstack(vectors).astype(np.float32)
    np.savez_compressed(OUT_PATH, skus=np.array(skus), embeddings=mat)

    print("\n" + "=" * 72)
    print(f"SAVED: {OUT_PATH} | Encoded: {len(skus)}/{len(catalog)} | Shape: {mat.shape} | Missing: {missing}")
    print("=" * 72)


if __name__ == "__main__":
    main()