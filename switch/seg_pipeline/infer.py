"""
infer.py — Run PaddleSeg exported model to produce segmentation masks.

Supports two modes:
  1. PaddleSeg Inference API (paddle.inference)
  2. Pre-computed mask loading (for when masks are already generated on GPU server)

Preprocessing replicates train_config_v2.yml:
  ResizeByLong(768) → Padding(768x768, pad_value=255) → Normalize
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Preprocessing (must match export transforms)
# ---------------------------------------------------------------------------

def preprocess_image(
    img: np.ndarray,
    long_size: int = 768,
    target_size: tuple[int, int] = (768, 768),
    pad_value: int = 255,
) -> tuple[np.ndarray, dict]:
    """
    Preprocess image for PaddleSeg inference.
    Returns (preprocessed_array, meta) where meta contains info needed to
    reverse the transform on the output mask.
    """
    h, w = img.shape[:2]

    # ResizeByLong
    scale = long_size / max(h, w)
    new_h, new_w = int(round(h * scale)), int(round(w * scale))
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    # Padding to target_size (bottom-right padding)
    th, tw = target_size
    pad_h = max(0, th - new_h)
    pad_w = max(0, tw - new_w)
    padded = cv2.copyMakeBorder(
        resized, 0, pad_h, 0, pad_w,
        cv2.BORDER_CONSTANT, value=(pad_value, pad_value, pad_value)
    )

    # Normalize (ImageNet mean/std, matching PaddleSeg default)
    normalized = padded.astype(np.float32) / 255.0
    mean = np.array([0.5, 0.5, 0.5], dtype=np.float32)
    std = np.array([0.5, 0.5, 0.5], dtype=np.float32)
    normalized = (normalized - mean) / std

    # CHW format, batch dim
    normalized = normalized.transpose(2, 0, 1)  # HWC → CHW

    meta = {
        "orig_h": h,
        "orig_w": w,
        "resized_h": new_h,
        "resized_w": new_w,
        "scale": scale,
    }
    return normalized, meta


def postprocess_mask(mask: np.ndarray, meta: dict) -> np.ndarray:
    """Remove padding and resize mask back to original image dimensions."""
    # Crop padding
    rh, rw = meta["resized_h"], meta["resized_w"]
    mask_cropped = mask[:rh, :rw]

    # Resize back to original (nearest neighbor to preserve class indices)
    orig_h, orig_w = meta["orig_h"], meta["orig_w"]
    mask_orig = cv2.resize(
        mask_cropped, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST
    )
    return mask_orig


# ---------------------------------------------------------------------------
# Inference with Paddle Inference Engine
# ---------------------------------------------------------------------------

class SegPredictor:
    """PaddleSeg inference using Paddle Inference API."""

    def __init__(self, model_dir: str, use_gpu: bool = True):
        """
        Args:
            model_dir: Directory containing model.pdmodel and model.pdiparams
            use_gpu: Whether to use GPU for inference
        """
        import paddle.inference as paddle_infer

        model_path = str(Path(model_dir) / "model.pdmodel")
        params_path = str(Path(model_dir) / "model.pdiparams")

        # Some PaddleSeg versions export as model.json instead of model.pdmodel
        if not Path(model_path).exists():
            alt_path = str(Path(model_dir) / "model.json")
            if Path(alt_path).exists():
                model_path = alt_path

        config = paddle_infer.Config(model_path, params_path)
        if use_gpu:
            config.enable_use_gpu(512, 0)
        else:
            config.disable_gpu()
            config.enable_mkldnn()
            config.set_cpu_math_library_num_threads(4)

        config.disable_glog_info()
        config.enable_memory_optim()

        self.predictor = paddle_infer.create_predictor(config)
        log.info(f"SegPredictor loaded from {model_dir} (GPU={use_gpu})")

    def predict(self, img: np.ndarray, cfg: dict) -> np.ndarray:
        """
        Run inference on a single image.

        Args:
            img: BGR image (H, W, 3) uint8
            cfg: model config dict with long_size, target_size, pad_value

        Returns:
            mask: (H, W) uint8 with class indices (0=bg, 1=solid, 2=dashed)
        """
        # Convert BGR to RGB
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        preprocessed, meta = preprocess_image(
            img_rgb,
            long_size=cfg.get("long_size", 768),
            target_size=tuple(cfg.get("target_size", [768, 768])),
            pad_value=cfg.get("pad_value", 255),
        )

        # Add batch dimension
        input_data = preprocessed[np.newaxis, ...]  # (1, 3, H, W)

        # Set input
        input_names = self.predictor.get_input_names()
        input_handle = self.predictor.get_input_handle(input_names[0])
        input_handle.reshape(input_data.shape)
        input_handle.copy_from_cpu(input_data.astype(np.float32))

        # Run
        self.predictor.run()

        # Get output
        output_names = self.predictor.get_output_names()
        output_handle = self.predictor.get_output_handle(output_names[0])
        mask = output_handle.copy_to_cpu()  # (1, H, W) int64

        mask = mask.squeeze(0).astype(np.uint8)  # (H, W)

        # Remove padding and resize to original
        mask = postprocess_mask(mask, meta)
        return mask


# ---------------------------------------------------------------------------
# Load pre-computed masks (alternative to live inference)
# ---------------------------------------------------------------------------

def load_mask(mask_path: str, swap_solid_dashed: bool = False) -> np.ndarray:
    """
    Load a pre-computed segmentation mask.
    Supports both:
      - Single-channel class index PNG (pixel values = class indices)
      - Pseudo-color 3-channel PNG from PaddleSeg (auto-detected)

    Args:
        mask_path: Path to mask file
        swap_solid_dashed: If True, swap class 1 and 2 (for models with reversed predictions)
    """
    mask = cv2.imread(mask_path, cv2.IMREAD_UNCHANGED)
    if mask is None:
        raise FileNotFoundError(f"Cannot load mask: {mask_path}")

    # If 3-channel (pseudo_color), convert to class indices
    if len(mask.shape) == 3 and mask.shape[2] == 3:
        mask = _pseudo_color_to_class(mask)

    # Swap solid/dashed if model has them reversed
    if swap_solid_dashed:
        swapped = mask.copy()
        swapped[mask == 1] = 2
        swapped[mask == 2] = 1
        mask = swapped

    return mask


def _pseudo_color_to_class(color_mask: np.ndarray) -> np.ndarray:
    """
    Convert PaddleSeg pseudo_color_prediction (BGR) to class index mask.
    Default PaddleSeg palette: class 0=black, class 1=green(0,128,0), class 2=blue(128,0,0)
    But observed: class 1=green(0,255,0), class 2=blue(255,0,0)
    """
    h, w = color_mask.shape[:2]
    class_mask = np.zeros((h, w), dtype=np.uint8)

    # Green channel dominant → class 1
    green_mask = (color_mask[:, :, 1] > 100) & (color_mask[:, :, 0] < 100) & (color_mask[:, :, 2] < 100)
    class_mask[green_mask] = 1

    # Blue channel dominant (BGR: B is index 0) → class 2
    blue_mask = (color_mask[:, :, 0] > 100) & (color_mask[:, :, 1] < 100) & (color_mask[:, :, 2] < 100)
    class_mask[blue_mask] = 2

    return class_mask


def infer_or_load(
    image_path: str,
    predictor: Optional[SegPredictor],
    cfg: dict,
    mask_dir: Optional[str] = None,
) -> np.ndarray:
    """
    Get mask for an image — either by loading pre-computed or running inference.

    Args:
        image_path: Path to source image
        predictor: SegPredictor instance (None if using pre-computed masks)
        cfg: model config
        mask_dir: Directory with pre-computed masks (same filename as image)

    Returns:
        mask array (H, W) uint8
    """
    img_name = Path(image_path).name
    swap = cfg.get("pseudo_color_map", {}).get("swap_solid_dashed", False)

    # Try pre-computed mask first
    if mask_dir:
        mask_path = Path(mask_dir) / img_name
        if mask_path.exists():
            log.debug(f"Loading pre-computed mask: {mask_path}")
            return load_mask(str(mask_path), swap_solid_dashed=swap)

    # Fall back to live inference
    if predictor is None:
        raise RuntimeError(
            f"No pre-computed mask found for {img_name} and no predictor available. "
            f"Provide either --model_dir or --mask_dir."
        )

    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Cannot load image: {image_path}")

    log.debug(f"Running inference: {img_name}")
    return predictor.predict(img, cfg)
