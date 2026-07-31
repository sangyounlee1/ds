"""
ocr_zones.py — Full-image OCR → coordinate-based classification into zones.

Strategy:
  1. Run PaddleOCR once on the entire image
  2. For each detected text, classify by its center coordinates:
     - Inside a zone bbox → stage H or L (split by dashed_y)
     - Left of all zones + contains "GUARD" → SWITCH GUARD (map to stage by y)
     - Right of zones (RED/YEL/GRN/ORG) → color indicator (optional)
  3. Build structured SwitchData
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from .postprocess import Zone, ZoneLayout

log = logging.getLogger(__name__)

# Singleton OCR instance
_ocr_instance = None


def get_ocr(cfg: dict):
    """Get or create PaddleOCR singleton."""
    global _ocr_instance
    if _ocr_instance is None:
        from paddleocr import PaddleOCR

        kwargs = {
            "lang": cfg.get("lang", "en"),
        }
        if cfg.get("det_model_dir"):
            kwargs["det_model_dir"] = cfg["det_model_dir"]
        if cfg.get("rec_model_dir"):
            kwargs["rec_model_dir"] = cfg["rec_model_dir"]

        try:
            _ocr_instance = PaddleOCR(**kwargs)
        except TypeError:
            # Fallback: no kwargs at all
            _ocr_instance = PaddleOCR()
        log.info("PaddleOCR initialized")
    return _ocr_instance


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class OcrWord:
    """A single OCR detection."""
    text: str
    confidence: float
    bbox: list          # [[x1,y1],[x2,y2],[x3,y3],[x4,y4]]
    center_x: float
    center_y: float


@dataclass
class SwitchData:
    """Structured switch extraction result."""
    head: Optional[str] = None
    stages: List[dict] = field(default_factory=list)  # [{"H": "...", "L": "..."}, ...]
    num_stages: int = 0
    switch_name: Optional[str] = None
    guard_stage: Optional[list] = None  # list of 1-based stage indices, or None
    ocr_words: List[dict] = field(default_factory=list)  # raw OCR words with polygons


# ---------------------------------------------------------------------------
# OCR execution
# ---------------------------------------------------------------------------

def run_ocr_full_image(
    img: np.ndarray,
    ocr_engine,
    confidence_threshold: float = 0.4,
) -> List[OcrWord]:
    """
    Run PaddleOCR on the entire image.
    Returns list of OcrWord sorted by y then x.
    Compatible with PaddleOCR 2.x and 3.7+.
    """
    if img is None or img.size == 0:
        return []

    # PaddleOCR 3.7+: predict() returns an iterator of OCRResult
    # PaddleOCR 2.x: ocr() returns list
    try:
        result = list(ocr_engine.predict(
            img,
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
        ))
    except (TypeError, AttributeError):
        try:
            result = ocr_engine.ocr(img, cls=False)
        except TypeError:
            result = ocr_engine.ocr(img)

    if not result:
        return []

    return _parse_ocr_result(result, confidence_threshold)


def _parse_ocr_result(result, confidence_threshold: float) -> List[OcrWord]:
    """Parse OCR result from various PaddleOCR versions."""
    words = []

    for item in result:
        # PaddleOCR 3.7+: OCRResult object with rec_texts, rec_scores, dt_polys
        if hasattr(item, '__getitem__') and not isinstance(item, list):
            texts = item.get("rec_texts", []) if hasattr(item, 'get') else item["rec_texts"]
            scores = item.get("rec_scores", []) if hasattr(item, 'get') else item["rec_scores"]
            polys = item.get("dt_polys", []) if hasattr(item, 'get') else item["dt_polys"]

            for text, score, poly in zip(texts, scores, polys):
                if score < confidence_threshold:
                    continue
                poly = np.array(poly)
                cx = float(poly[:, 0].mean())
                cy = float(poly[:, 1].mean())
                words.append(OcrWord(
                    text=str(text).strip(),
                    confidence=float(score),
                    bbox=poly.tolist(),
                    center_x=cx,
                    center_y=cy,
                ))

        # PaddleOCR 2.x: list of [bbox, (text, conf)]
        elif isinstance(item, list):
            for line in item:
                if not line or not isinstance(line, list) or len(line) != 2:
                    continue
                bbox, text_conf = line
                if isinstance(text_conf, tuple) and len(text_conf) == 2:
                    text, conf = text_conf
                    if conf < confidence_threshold:
                        continue
                    bbox_arr = np.array(bbox)
                    cx = float(bbox_arr[:, 0].mean())
                    cy = float(bbox_arr[:, 1].mean())
                    words.append(OcrWord(
                        text=str(text).strip(),
                        confidence=float(conf),
                        bbox=bbox,
                        center_x=cx,
                        center_y=cy,
                    ))

    words.sort(key=lambda w: (w.center_y, w.center_x))
    return words


# ---------------------------------------------------------------------------
# Classification
# ---------------------------------------------------------------------------

def _is_inside_zone(word: OcrWord, zone: Zone, tolerance: int = 0) -> bool:
    """Check if word center is inside zone bbox (with tolerance)."""
    return (zone.x_min - tolerance <= word.center_x <= zone.x_max + tolerance and
            zone.y_min - tolerance <= word.center_y <= zone.y_max + tolerance)


def _is_guard_text(text: str) -> bool:
    """Check if text is SWITCH GUARD related."""
    t = text.upper().strip()
    return "GUARD" in t or "SWITCH GUARD" in t


def _find_stage_by_y(center_y: float, zones: List[Zone]) -> Optional[int]:
    """Find which stage (1-based) a y-coordinate falls into."""
    stage_num = 0
    for zone in zones:
        if zone.is_head or zone.is_switch_name:
            continue
        stage_num += 1
        if zone.y_min <= center_y <= zone.y_max:
            return stage_num
    # If between zones, find closest
    stage_num = 0
    min_dist = float("inf")
    closest = None
    for zone in zones:
        if zone.is_head or zone.is_switch_name:
            continue
        stage_num += 1
        zone_center = (zone.y_min + zone.y_max) / 2.0
        dist = abs(center_y - zone_center)
        if dist < min_dist:
            min_dist = dist
            closest = stage_num
    return closest


def classify_words(
    words: List[OcrWord],
    layout: ZoneLayout,
) -> SwitchData:
    """
    Classify OCR words into zones and build SwitchData.

    Classification rules:
      - Word center inside zone bbox → belongs to that zone
      - Word left of all zones + "GUARD" text → SWITCH GUARD
      - Word in zone with dashed_y: above=H, below=L
    """
    switch_data = SwitchData()

    # Separate zones by type
    head_zone = None
    stage_zones: List[Zone] = []
    sw_name_zone = None

    for zone in layout.zones:
        if zone.is_head:
            head_zone = zone
        elif zone.is_switch_name:
            sw_name_zone = zone
        else:
            stage_zones.append(zone)

    # Initialize stages
    for _ in stage_zones:
        switch_data.stages.append({"H": None, "L": None})
    switch_data.num_stages = len(stage_zones)

    # Buckets for collecting words per zone
    head_words: List[OcrWord] = []
    sw_name_words: List[OcrWord] = []
    stage_h_words: List[List[OcrWord]] = [[] for _ in stage_zones]
    stage_l_words: List[List[OcrWord]] = [[] for _ in stage_zones]
    guard_words: List[OcrWord] = []

    # Classify each word
    for word in words:
        # Check HEAD zone
        if head_zone and _is_inside_zone(word, head_zone):
            head_words.append(word)
            continue

        # Check SW_NAME zone
        if sw_name_zone and _is_inside_zone(word, sw_name_zone):
            sw_name_words.append(word)
            continue

        # Check stage zones
        placed = False
        for idx, zone in enumerate(stage_zones):
            if _is_inside_zone(word, zone):
                # Skip revision marks (digits only, e.g. "2", "13")
                if word.text.strip().isdigit():
                    placed = True
                    break
                if zone.dashed_y and word.center_y >= zone.dashed_y:
                    stage_l_words[idx].append(word)
                else:
                    stage_h_words[idx].append(word)
                placed = True
                break

        if placed:
            continue

        # Check if SWITCH GUARD text (can be left or right of zones)
        if _is_guard_text(word.text):
            guard_words.append(word)
            continue

        # Unclassified word — log for debugging
        log.debug(
            f"Unclassified: text={repr(word.text)} "
            f"center=({word.center_x:.0f},{word.center_y:.0f})"
        )

    # Build output
    switch_data.head = _join_words(head_words) or None
    switch_data.switch_name = _join_words(sw_name_words) or None

    for idx in range(len(stage_zones)):
        switch_data.stages[idx]["H"] = _join_words(stage_h_words[idx]) or None
        switch_data.stages[idx]["L"] = _join_words(stage_l_words[idx]) or None

    # SWITCH GUARD: determine which stage each guard word points to
    if guard_words:
        guard_stages = set()
        for w in guard_words:
            stage = _find_stage_by_y(w.center_y, layout.zones)
            if stage:
                guard_stages.add(stage)
        if guard_stages:
            switch_data.guard_stage = sorted(guard_stages)

    return switch_data


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _join_words(words: List[OcrWord]) -> str:
    """Join words into text with line-aware spacing."""
    if not words:
        return ""

    # Sort by y then x
    words = sorted(words, key=lambda w: (w.center_y, w.center_x))

    # Group into lines by Y proximity
    lines: List[List[OcrWord]] = []
    current_line = [words[0]]
    y_threshold = 10  # pixels

    for w in words[1:]:
        if abs(w.center_y - current_line[-1].center_y) <= y_threshold:
            current_line.append(w)
        else:
            lines.append(current_line)
            current_line = [w]
    lines.append(current_line)

    # Join words within line by space, lines by newline
    text_lines = []
    for line_words in lines:
        line_words.sort(key=lambda w: w.center_x)
        text_lines.append(" ".join(w.text for w in line_words))

    return "\n".join(text_lines)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def process_all_zones(
    img: np.ndarray,
    layout: ZoneLayout,
    ocr_cfg: dict,
) -> SwitchData:
    """
    Run OCR once on full image, classify results into zones.

    Args:
        img: Original image (BGR)
        layout: ZoneLayout from postprocess
        ocr_cfg: OCR config dict

    Returns:
        SwitchData with head, stages, switch_name, guard_stage
    """
    ocr_engine = get_ocr(ocr_cfg)
    confidence = ocr_cfg.get("confidence_threshold", 0.4)

    # Single OCR pass on full image
    words = run_ocr_full_image(img, ocr_engine, confidence)
    log.info(f"OCR detected {len(words)} words")

    # Classify into zones
    switch_data = classify_words(words, layout)

    # Store raw OCR words with polygons
    switch_data.ocr_words = [
        {"text": w.text, "polygon": w.bbox, "center": [round(w.center_x, 1), round(w.center_y, 1)]}
        for w in words
    ]

    log.info(
        f"SwitchData: head={'yes' if switch_data.head else 'no'}, "
        f"stages={switch_data.num_stages}, "
        f"guard={'stage ' + str(switch_data.guard_stage) if switch_data.guard_stage else 'no'}"
    )
    return switch_data


def switch_data_to_dict(switch_data: SwitchData, image_name: str = "") -> dict:
    """Convert SwitchData to flat dict for output."""
    # Parse PI/LM range and unit from HEAD text
    pi_range, pi_unit = _parse_head_range(switch_data.head)

    result = {
        "image": image_name,
        "SWITCH_STAGE": switch_data.num_stages,
        "HEAD": switch_data.head,
        "PI/LM_RANGE": pi_range,
        "PI/LM_UNIT": pi_unit,
        "SWITCH_NAME": switch_data.switch_name,
        "SWITCH_GUARD": switch_data.guard_stage,
    }

    for i, stage in enumerate(switch_data.stages, start=1):
        result[f"{i}STAGE_H"] = stage.get("H")
        result[f"{i}STAGE_L"] = stage.get("L")

    result["_ocr_words"] = switch_data.ocr_words

    return result


def _parse_head_range(head_text: Optional[str]) -> tuple[Optional[str], Optional[str]]:
    """
    Extract range and unit from HEAD text.

    Examples:
      "LOAD AMMETER\n(0~400A)" → ("0~400", "A")
      "POSITION INDICATOR\n(0-100%)" → ("0-100", "%")
      "(0 ~ 100%)" → ("0~100", "%")
      "OPEN" → (None, None)
    """
    if not head_text:
        return None, None

    # Find parenthesized content: (...)
    match = re.search(r'\(([^)]+)\)', head_text)
    if not match:
        return None, None

    content = match.group(1).strip()

    # Pattern: number separator number unit
    # separator: ~ or - or ~ with spaces
    range_match = re.match(
        r'([\d.]+)\s*[~\-]\s*([\d.]+)\s*([A-Za-z%]+)?',
        content
    )
    if not range_match:
        return None, None

    num1 = range_match.group(1)
    num2 = range_match.group(2)
    unit = range_match.group(3)

    # Normalize separator to ~
    pi_range = f"{num1}~{num2}"

    return pi_range, unit
