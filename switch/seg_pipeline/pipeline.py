"""
pipeline.py — End-to-end: image → HRNet mask → zones → OCR → switch_data.

Usage:
  # With exported model (live inference):
  python -m switch_seg_pipeline.pipeline --image_dir ./images --model_dir ./exported_model

  # With pre-computed masks:
  python -m switch_seg_pipeline.pipeline --image_dir ./images --mask_dir ./masks

  # Single image:
  python -m switch_seg_pipeline.pipeline --image path/to/img.png --mask_dir ./masks
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import yaml

from .infer import SegPredictor, infer_or_load
from .postprocess import extract_layout, draw_debug, ZoneLayout
from .ocr_zones import process_all_zones, switch_data_to_dict, SwitchData

log = logging.getLogger(__name__)


def load_config(config_path: Optional[str] = None) -> dict:
    """Load YAML config, falling back to default config.yaml in package dir."""
    if config_path is None:
        config_path = str(Path(__file__).parent / "config.yaml")
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def process_single_image(
    image_path: str,
    predictor: Optional[SegPredictor],
    cfg: dict,
    mask_dir: Optional[str] = None,
    debug_dir: Optional[str] = None,
) -> dict:
    """
    Process a single switch image through the full pipeline.

    Returns:
        dict with switch extraction results
    """
    img_name = Path(image_path).name
    log.info(f"Processing: {img_name}")

    # 1. Get segmentation mask
    mask = infer_or_load(image_path, predictor, cfg.get("model", {}), mask_dir)

    # 2. Extract layout (lines + zones)
    layout = extract_layout(mask, cfg.get("postprocess", {}))

    # 3. Run OCR on zones
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")

    switch_data = process_all_zones(img, layout, cfg.get("ocr", {}))

    # 4. Convert to output dict
    result = switch_data_to_dict(switch_data, img_name)

    # 5. Debug visualization
    if debug_dir:
        debug_path = Path(debug_dir)
        debug_path.mkdir(parents=True, exist_ok=True)

        vis = draw_debug(img, layout)
        cv2.imwrite(str(debug_path / f"debug_{img_name}"), vis)

        # Also save mask visualization
        mask_vis = (mask * 80).astype(np.uint8)  # scale for visibility
        cv2.imwrite(str(debug_path / f"mask_{img_name}"), mask_vis)

    return result


def run_pipeline(
    image_paths: list[str],
    cfg: dict,
    model_dir: Optional[str] = None,
    mask_dir: Optional[str] = None,
    output_path: Optional[str] = None,
) -> list[dict]:
    """
    Run pipeline on multiple images.

    Args:
        image_paths: List of image file paths
        cfg: Full config dict
        model_dir: Path to exported PaddleSeg model (or None)
        mask_dir: Path to pre-computed masks (or None)
        output_path: Where to write JSONL results (or None for stdout)

    Returns:
        List of result dicts
    """
    # Initialize predictor if model_dir provided
    predictor = None
    if model_dir:
        use_gpu = cfg.get("model", {}).get("use_gpu", True)
        predictor = SegPredictor(model_dir, use_gpu=use_gpu)

    # Debug output directory
    debug_dir = None
    output_cfg = cfg.get("output", {})
    if output_cfg.get("save_debug_images", False):
        debug_dir = output_cfg.get("debug_dir", "./debug_output")

    results = []
    total = len(image_paths)

    for idx, img_path in enumerate(image_paths, 1):
        try:
            t0 = time.time()
            result = process_single_image(img_path, predictor, cfg, mask_dir, debug_dir)
            elapsed = time.time() - t0
            result["_elapsed_sec"] = round(elapsed, 3)
            results.append(result)
            log.info(f"  [{idx}/{total}] Done in {elapsed:.2f}s — stages={result.get('SWITCH_STAGE', '?')}")
        except Exception as e:
            log.error(f"  [{idx}/{total}] FAILED: {img_path} — {e}")
            results.append({"image": Path(img_path).name, "_error": str(e)})

    # Write output
    if output_path:
        output_p = Path(output_path)
        output_p.parent.mkdir(parents=True, exist_ok=True)
        with open(output_p, "w", encoding="utf-8") as f:
            for r in results:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        log.info(f"Results written to {output_path}")

    return results


def main():
    parser = argparse.ArgumentParser(
        description="Switch segmentation pipeline: HRNet mask → zones → OCR"
    )
    parser.add_argument("--image", type=str, help="Single image path")
    parser.add_argument("--image_dir", type=str, help="Directory of images to process")
    parser.add_argument("--model_dir", type=str, help="PaddleSeg exported model directory")
    parser.add_argument("--mask_dir", type=str, help="Directory with pre-computed masks")
    parser.add_argument("--config", type=str, help="Config YAML path (default: package config.yaml)")
    parser.add_argument("--output", type=str, default="./switch_seg_results.jsonl", help="Output JSONL path")
    parser.add_argument("--debug", action="store_true", help="Save debug visualizations")
    parser.add_argument("--no_gpu", action="store_true", help="Disable GPU")
    parser.add_argument("-v", "--verbose", action="store_true", help="Verbose logging")

    args = parser.parse_args()

    # Logging
    level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    # Load config
    cfg = load_config(args.config)

    # Override GPU setting
    if args.no_gpu:
        cfg.setdefault("model", {})["use_gpu"] = False
        cfg.setdefault("ocr", {})["use_gpu"] = False

    # Override debug
    if args.debug:
        cfg.setdefault("output", {})["save_debug_images"] = True

    # Collect image paths
    image_paths = []
    if args.image:
        image_paths = [args.image]
    elif args.image_dir:
        img_dir = Path(args.image_dir)
        image_paths = sorted(
            str(p) for p in img_dir.glob("*")
            if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".bmp", ".tiff")
        )
    else:
        parser.error("Provide --image or --image_dir")

    if not image_paths:
        log.error("No images found.")
        sys.exit(1)

    log.info(f"Processing {len(image_paths)} images")
    log.info(f"Model dir: {args.model_dir or '(pre-computed masks)'}")
    log.info(f"Mask dir: {args.mask_dir or '(live inference)'}")

    # Run
    results = run_pipeline(
        image_paths=image_paths,
        cfg=cfg,
        model_dir=args.model_dir,
        mask_dir=args.mask_dir,
        output_path=args.output,
    )

    # Summary
    success = sum(1 for r in results if "_error" not in r)
    log.info(f"Complete: {success}/{len(results)} succeeded")


if __name__ == "__main__":
    main()
