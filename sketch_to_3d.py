#!/usr/bin/env python

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image

# Add the notebook folder so we can import the official Inference helper
sys.path.append("notebook")
from inference import Inference, load_image  # type: ignore


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Convert a simple sketch (e.g. drawn in MS Paint) into a 3D object "
            "using SAM 3D Objects."
        )
    )
    parser.add_argument(
        "image",
        type=str,
        help="Path to your sketch image (PNG/JPG) exported from Paint.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="sketch_object.ply",
        help="Output .ply file path for the 3D gaussian splat / mesh.",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="checkpoints/hf/pipeline.yaml",
        help="Path to SAM 3D Objects pipeline.yaml (default: checkpoints/hf/pipeline.yaml).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reconstruction.",
    )
    return parser.parse_args()


def build_mask_from_sketch(image: Image.Image, threshold: int = 245) -> np.ndarray:
    """
    Build a simple binary mask from a sketch on (almost) white background.

    - image: PIL Image in RGB or RGBA.
    - threshold: pixels with all channels > threshold are treated as background.

    Returns:
        np.ndarray of shape (H, W) with dtype uint8 in {0, 255}.
    """
    # Ensure no alpha for mask computation
    rgb = image.convert("RGB")
    arr = np.array(rgb)  # (H, W, 3)

    # Background = almost white pixels (all channels > threshold)
    bg = (arr[..., 0] > threshold) & (arr[..., 1] > threshold) & (arr[..., 2] > threshold)

    # Foreground = not background
    fg = ~bg

    # Convert to 0/255 mask (uint8)
    mask = np.zeros((arr.shape[0], arr.shape[1]), dtype=np.uint8)
    mask[fg] = 255
    return mask


def main() -> None:
    args = parse_args()

    image_path = Path(args.image).expanduser().resolve()
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    print(f"[SAM3D] Loading model from config: {args.config}")
    # This matches the official usage:
    # inference = Inference("checkpoints/hf/pipeline.yaml", compile=False)
    inference = Inference(args.config, compile=False)

    # Load the sketch as image
    # Docs say the official loader expects RGBA (alpha can carry mask), but for a simple
    # sketch we just go RGB/PNG and pass an explicit mask separately.
    print(f"[SAM3D] Loading sketch: {image_path}")
    pil_img = Image.open(image_path)

    # Optional: let their helper handle any expected preprocessing
    image_for_model = load_image(str(image_path))

    # Build a foreground mask from non-white pixels
    print("[SAM3D] Building mask from sketch (non-white = object)...")
    mask = build_mask_from_sketch(pil_img)

    print("[SAM3D] Running 3D reconstruction (CPU, this may take a while)...")
    output = inference(image_for_model, mask, seed=args.seed)

    # According to docs/tutorials, the gaussian splat is under "gs"
    # and has a .save_ply() method.
    # See: output['gs'].save_ply("splat.ply")
    # in the official example.
    print("[SAM3D] Saving 3D model...")
    output_path = Path(args.output).expanduser().resolve()
    output["gs"].save_ply(str(output_path))

    print(f"[SAM3D] Done. 3D model saved to: {output_path}")
    print("You can open this .ply file in Blender, MeshLab, etc.")


if __name__ == "__main__":
    main()