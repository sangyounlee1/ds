"""Switch 후처리: rect(박스)로 zone 분리, 점선으로 H/L 분리."""

import json
import logging
import re

from ..extract_core import join_word_text, group_words_by_line

log = logging.getLogger(__name__)

TARGET_LABELS = ("figure_switch",)
CSV_FIELDS = [
    "pdf", "page",
    "SWITCH_STAGE", "1STAGE_H", "1STAGE_L",
    "2STAGE_H", "2STAGE_L", "3STAGE_H", "3STAGE_L",
    "4STAGE_H", "4STAGE_L", "PI/LM_RANGE", "PI/LM_UNIT",
    "SWITCH_GUARD",
]

VLM_FALLBACK_DPI = 150
SEG_FALLBACK_DPI = 300  # seg pipeline crop 해상도 (학습 데이터와 동일)

# Seg pipeline singleton (lazy init)
_seg_predictor = None
_seg_config = None
_seg_ocr = None


def _init_seg_pipeline(args):
    """Lazy-initialize seg pipeline predictor and config."""
    global _seg_predictor, _seg_config, _seg_ocr

    if _seg_config is not None:
        return _seg_predictor, _seg_config

    import sys
    from pathlib import Path
    import yaml

    # Load config
    seg_config_path = getattr(args, "seg_config", None)
    if seg_config_path is None:
        # Default: cld_extract_v3/switch/seg_pipeline/config.yaml
        pkg_dir = Path(__file__).resolve().parent / "seg_pipeline"
        seg_config_path = str(pkg_dir / "config.yaml")

    with open(seg_config_path, "r", encoding="utf-8") as f:
        _seg_config = yaml.safe_load(f)

    # Init predictor if model_dir provided
    seg_model_dir = getattr(args, "seg_model_dir", None)
    if seg_model_dir:
        from .seg_pipeline.infer import SegPredictor
        use_gpu = _seg_config.get("model", {}).get("use_gpu", True)
        _seg_predictor = SegPredictor(seg_model_dir, use_gpu=use_gpu)
        log.info("seg pipeline predictor initialized: %s", seg_model_dir)
    else:
        log.warning("seg_model_dir not set, seg pipeline will not be available")

    return _seg_predictor, _seg_config


def _seg_pipeline_fallback(page, region_bbox_pdf_pt, args, plumber_page=None):
    """
    Seg pipeline fallback: crop 이미지 → HRNet segmentation → postprocess → OCR.
    Returns switch_data dict or None.
    """
    try:
        import sys
        from pathlib import Path
        import cv2
        import numpy as np

        # Init pipeline (lazy)
        predictor, cfg = _init_seg_pipeline(args)
        if predictor is None:
            log.warning("seg pipeline predictor not available, skipping")
            return None

        # Render crop image at SEG_FALLBACK_DPI (matches training data: antialias=True)
        from ..extract_core import render_page_image as _render
        seg_scale = SEG_FALLBACK_DPI / 72.0
        img, _ = _render(page, SEG_FALLBACK_DPI, plumber_page=plumber_page)

        x0, y0, x1, y1 = region_bbox_pdf_pt
        cx0 = int(round(x0 * seg_scale))
        cy0 = int(round(y0 * seg_scale))
        cx1 = int(round(x1 * seg_scale))
        cy1 = int(round(y1 * seg_scale))
        crop_pil = img.crop((cx0, cy0, cx1, cy1))

        # PIL → OpenCV BGR
        crop_np = np.array(crop_pil)[:, :, ::-1].copy()  # RGB → BGR

        # 1. Segmentation
        mask = predictor.predict(crop_np, cfg.get("model", {}))

        # 2. Postprocess: extract layout (solid/dashed lines → zones)
        from .seg_pipeline.postprocess import extract_layout
        from .seg_pipeline.ocr_zones import process_all_zones, switch_data_to_dict

        layout = extract_layout(mask, cfg.get("postprocess", {}))

        # 3. OCR on zones
        switch_data = process_all_zones(crop_np, layout, cfg.get("ocr", {}))

        # 4. Convert to cld_extract_v3 format
        result_dict = switch_data_to_dict(switch_data)
        seg_result = _seg_result_to_switch_data(result_dict)

        # 5. Normalize _ocr_words coordinates to page-level (0~1)
        oxide_doc, page_index, _page_height = page[:3]
        oxide_lock = page[3] if len(page) > 3 else None
        if oxide_lock:
            with oxide_lock:
                _page_width = oxide_doc.extract_page_text(page_index)['page_width']
        else:
            _page_width = oxide_doc.extract_page_text(page_index)['page_width']

        ocr_words_normalized = []
        for w in result_dict.get("_ocr_words", []):
            poly = w.get("polygon", [])
            if poly:
                xs = [p[0] for p in poly]
                ys = [p[1] for p in poly]
                # Convert crop pixels → page PDF points → normalized
                page_x0_pt = region_bbox_pdf_pt[0] + (min(xs) / seg_scale)
                page_y0_pt = region_bbox_pdf_pt[1] + (min(ys) / seg_scale)
                page_x1_pt = region_bbox_pdf_pt[0] + (max(xs) / seg_scale)
                page_y1_pt = region_bbox_pdf_pt[1] + (max(ys) / seg_scale)
                w["bbox_normalized"] = [
                    round(page_x0_pt / _page_width, 6),
                    round(page_y0_pt / _page_height, 6),
                    round(page_x1_pt / _page_width, 6),
                    round(page_y1_pt / _page_height, 6),
                ]
                w["bbox_pdf_pt"] = [
                    round(page_x0_pt, 3),
                    round(page_y0_pt, 3),
                    round(page_x1_pt, 3),
                    round(page_y1_pt, 3),
                ]
            ocr_words_normalized.append(w)

        seg_result["_ocr_words"] = ocr_words_normalized
        return seg_result

    except Exception as exc:
        log.warning("Seg Pipeline fallback failed: %s", exc)
        return None


def _seg_result_to_switch_data(parsed):
    """Convert seg pipeline result dict to targets_switch.py format."""
    result = {
        "SWITCH_STAGE": "-",
        "1STAGE_H": "-", "1STAGE_L": "-",
        "2STAGE_H": "-", "2STAGE_L": "-",
        "3STAGE_H": "-", "3STAGE_L": "-",
        "4STAGE_H": "-", "4STAGE_L": "-",
        "PI/LM_RANGE": "-", "PI/LM_UNIT": "-",
        "SWITCH_GUARD": "-",
    }

    num_stages = parsed.get("SWITCH_STAGE")
    if num_stages is not None:
        result["SWITCH_STAGE"] = str(num_stages)

    for i in range(1, 5):
        h = parsed.get(f"{i}STAGE_H")
        l = parsed.get(f"{i}STAGE_L")
        if h is not None:
            result[f"{i}STAGE_H"] = h if h else "-"
        if l is not None:
            result[f"{i}STAGE_L"] = l if l else "-"

    pi_range = parsed.get("PI/LM_RANGE")
    pi_unit = parsed.get("PI/LM_UNIT")
    if pi_range:
        result["PI/LM_RANGE"] = pi_range
    if pi_unit:
        result["PI/LM_UNIT"] = pi_unit

    guard = parsed.get("SWITCH_GUARD")
    if guard is not None:
        if isinstance(guard, list):
            result["SWITCH_GUARD"] = ",".join(str(g) for g in guard)
        else:
            result["SWITCH_GUARD"] = str(guard)

    switch_name = parsed.get("SWITCH_NAME")
    if switch_name:
        result["switch_name"] = switch_name.replace('\n', ' ').replace('\r', ' ').strip()

    return result


def _get_dashed_lines(plumber_page):
    """pdfplumber page에서 dash 속성이 있는 lines만 반환."""
    if plumber_page is None:
        return []
    try:
        lines = plumber_page.lines or []
    except Exception:
        return []
    return [l for l in lines if l.get("dash")]


def _get_plumber_rects(plumber_page):
    """pdfplumber page에서 rects 반환."""
    if plumber_page is None:
        return []
    try:
        return plumber_page.rects or []
    except Exception:
        return []

SWITCH_VLM_PROMPT = """
Extract switch information from this control switch module image.
Read from top to bottom. Return exactly one JSON object.

Rules:
- SOLID lines (continuous, no gaps) separate stages. Each rectangular zone between solid lines is one stage (numbered top to bottom).
- DASHED lines (with visible gaps between short segments) do NOT separate stages. A dashed line inside a stage only divides it into H (above) and L (below). Count it as ONE stage, not two.
- If a dashed line exists in a stage, text above dashed = H, text below dashed = L.
- If no dashed line in a stage, put the text in H, set L to null.
- A wider box at the top (spanning full width) is the "head" — not counted as a stage.
- If there is vertical text on the LEFT side of the box (e.g. "AMM", "LOAD", "POS"), this is the switch_note (instrument type). It is NOT a stage.
- If "SWITCH GUARD" text or curly brace appears on the left, record which stage it points to.
- Only extract text INSIDE the boxes. Ignore color indicators (RED, YEL, ORG, GRN) on the right side.

Return format:
{"head":null,"stages":[{"H":"text","L":null}],"guard_stage":null,"switch_name":null,"switch_note":null}

- head: text in the wide top box, or null if none
- stages: array of stages top to bottom
- guard_stage: integer (1-based) indicating which stage has switch guard, or null
- switch_name: text below the switch box (e.g. CONTROL SWITCH MODULE name), or null
- switch_note: vertical text on the left side (e.g. "AMM", "LOAD", "POS"), or null
""".strip()


def _vlm_fallback(page, region_bbox_pdf_pt, args, processor=None, model=None, plumber_page=None):
    """
    VLM fallback: crop 이미지 → Qwen/vLLM으로 switch 구조 추출.
    Returns switch_data dict or None.
    """
    try:
        import numpy as np
        from PIL import Image

        from ..extract_core import render_page_image as _render
        ocr_scale = VLM_FALLBACK_DPI / 72.0
        img, _ = _render(page, VLM_FALLBACK_DPI, plumber_page=plumber_page)

        x0, y0, x1, y1 = region_bbox_pdf_pt
        cx0 = int(round(x0 * ocr_scale))
        cy0 = int(round(y0 * ocr_scale))
        cx1 = int(round(x1 * ocr_scale))
        cy1 = int(round(y1 * ocr_scale))
        crop = img.crop((cx0, cy0, cx1, cy1))

        # Resize if too large
        max_side = getattr(args, "qwen_max_image_side", 1024)
        if max_side and max_side > 0:
            w, h = crop.size
            if max(w, h) > max_side:
                scale_f = max_side / max(w, h)
                crop = crop.resize((max(1, int(w * scale_f)), max(1, int(h * scale_f))), Image.LANCZOS)

        # Build VLM request
        from ..info_table.inference import post_vllm_chat_completion, image_to_data_url

        content = [
            {"type": "image_url", "image_url": {"url": image_to_data_url(crop)}},
            {"type": "text", "text": SWITCH_VLM_PROMPT},
        ]
        payload = {
            "model": getattr(args, "vllm_model", None) or getattr(args, "qwen_model", ""),
            "messages": [
                {"role": "user", "content": content},
            ],
            "temperature": 0,
            "max_tokens": max(256, getattr(args, "max_new_tokens", 256)),
            "chat_template_kwargs": {"enable_thinking": False},
        }

        data = post_vllm_chat_completion(payload, args)
        choices = data.get("choices") or []
        if not choices:
            return None

        message = choices[0].get("message") or {}
        answer = str(message.get("content", "")).strip()

        # Parse JSON from answer
        match = re.search(r"\{.*\}", answer, re.S)
        if not match:
            log.warning("Switch VLM fallback: no JSON in response: %s", answer[:200])
            return None

        try:
            parsed = json.loads(match.group(0))
        except json.JSONDecodeError as je:
            log.warning("Switch VLM fallback: JSON parse error: %s\nraw: %s", je, answer[:300])
            return None
        return _vlm_result_to_switch_data(parsed)

    except Exception as exc:
        log.warning("Switch VLM fallback failed: %s", exc)
        return None


def _vlm_result_to_switch_data(parsed):
    """Convert VLM JSON result to switch_data dict format."""
    result = {
        "SWITCH_STAGE": "-",
        "1STAGE_H": "-", "1STAGE_L": "-",
        "2STAGE_H": "-", "2STAGE_L": "-",
        "3STAGE_H": "-", "3STAGE_L": "-",
        "4STAGE_H": "-", "4STAGE_L": "-",
        "PI/LM_RANGE": "-", "PI/LM_UNIT": "-",
        "SWITCH_GUARD": "-",
    }

    stages = parsed.get("stages") or []
    result["SWITCH_STAGE"] = str(len(stages)) if stages else "-"

    for i, stage in enumerate(stages[:4], 1):
        h = stage.get("H") or "-"
        l = stage.get("L") or "-"
        result[f"{i}STAGE_H"] = h
        result[f"{i}STAGE_L"] = l if l else "-"

    guard = parsed.get("guard_stage")
    if guard is not None:
        result["SWITCH_GUARD"] = str(guard)

    if parsed.get("head"):
        # Head가 있으면 PI/LM_RANGE에 기록 (기존 호환)
        result["PI/LM_RANGE"] = str(parsed["head"])

    if parsed.get("switch_name"):
        result["switch_name"] = str(parsed["switch_name"])

    if parsed.get("switch_note"):
        result["switch_note"] = str(parsed["switch_note"])

    return result


def extract(page, bbox_coordinate_normalized, page_number, pdf_path, detect_image_size, args=None, processor=None, model=None, plumber_page=None, is_scan=False):
    """
    Entry point: extract switch from detected region.
    Args:
        page: oxide page tuple (oxide_doc, page_index, page_height[, oxide_lock])
        bbox_coordinate_normalized: [x0,y0,x1,y1] normalized bbox (0~1 range)
        page_number: int
        pdf_path: str or Path
        detect_image_size: (width, height) of detect_dpi image
        args: argparse namespace (needed for Seg Pipeline fallback)
        processor: Qwen processor (for VLM fallback, can be None)
        model: Qwen model (for VLM fallback, can be None)
        is_scan: bool - if True, skip vector and go straight to seg pipeline
    Returns:
        (region_dict, success: bool)
    """
    from ..extract_core import (
        CROP_DPI, PADDING,
        clamp_crop_bbox, normalize_bbox,
        detect_page_vector_triangles, select_triangles_for_region,
        extract_pdf_words_in_region, is_vector_broken,
    )

    crop_scale = CROP_DPI / 72.0

    # Get page dimensions (rotation 적용)
    oxide_doc, page_index, page_height = page[:3]
    oxide_lock = page[3] if len(page) > 3 else None
    if oxide_lock:
        with oxide_lock:
            _page_width = oxide_doc.extract_page_text(page_index)['page_width']
            rotation = oxide_doc.page_rotation(page_index)
    else:
        _page_width = oxide_doc.extract_page_text(page_index)['page_width']
        rotation = oxide_doc.page_rotation(page_index)

    # detect 이미지는 보이는 페이지 기준 (rotation 적용)
    if rotation in (90, 270):
        page_width = page_height
        page_height = _page_width
    else:
        page_width = _page_width

    # Normalized → PDF points
    region_bbox_pdf_pt = [
        bbox_coordinate_normalized[0] * page_width,
        bbox_coordinate_normalized[1] * page_height,
        bbox_coordinate_normalized[2] * page_width,
        bbox_coordinate_normalized[3] * page_height,
    ]

    # PDF points → crop pixels
    region_bbox_px = [round(v * crop_scale) for v in region_bbox_pdf_pt]

    # For metadata
    detected_bbox_px = [
        round(bbox_coordinate_normalized[0] * detect_image_size[0], 3),
        round(bbox_coordinate_normalized[1] * detect_image_size[1], 3),
        round(bbox_coordinate_normalized[2] * detect_image_size[0], 3),
        round(bbox_coordinate_normalized[3] * detect_image_size[1], 3),
    ]

    # Page dimensions in crop pixels
    page_width_px = int(round(page_width * crop_scale))
    page_height_px = int(round(page_height * crop_scale))

    # Clamp and validate
    region_bbox_px = clamp_crop_bbox(region_bbox_px, page_width_px, page_height_px, PADDING)
    if region_bbox_px[2] <= region_bbox_px[0] or region_bbox_px[3] <= region_bbox_px[1]:
        return None, False

    # Scan page → 벡터 스킵, 바로 seg pipeline
    if is_scan and args is not None:
        log.info("page %d Switch: scan page, using seg pipeline directly", page_number)
        region = {
            "pdf": str(pdf_path),
            "page": page_number,
            "region_index": 1,
            "label": "figure_switch",
            "detected_bbox_px": detected_bbox_px,
            "region_bbox_px": region_bbox_px,
            "region_bbox_pdf_pt": region_bbox_pdf_pt,
            "region_bbox_normalized": normalize_bbox(region_bbox_px, page_width_px, page_height_px),
            "pdf_words_in_region": [],
            "is_scan": True,
        }
        seg_data = _seg_pipeline_fallback(page, region_bbox_pdf_pt, args, plumber_page=plumber_page)
        if seg_data:
            region["switch_data"] = seg_data
            region["text_in_region"] = ""
            region["used_seg_pipeline"] = True
            return region, True
        return region, False

    page_vector_triangles = detect_page_vector_triangles(page)
    vector_triangle_regions = select_triangles_for_region(page_vector_triangles, region_bbox_pdf_pt, crop_scale)
    pdf_words, removed_triangle_chars, removed_boundary_words = extract_pdf_words_in_region(
        page, region_bbox_pdf_pt, crop_scale, region_triangles=vector_triangle_regions,
    )

    # Check if vector is broken → VLM fallback
    broken, reason = is_vector_broken(pdf_words)
    used_fallback = False

    region = {
        "pdf": str(pdf_path),
        "page": page_number,
        "region_index": 1,
        "label": "figure_switch",
        "detected_bbox_px": detected_bbox_px,
        "region_bbox_px": region_bbox_px,
        "region_bbox_pdf_pt": region_bbox_pdf_pt,
        "region_bbox_normalized": normalize_bbox(region_bbox_px, page_width_px, page_height_px),
        "pdf_words_in_region": pdf_words,
        "removed_triangle_chars": removed_triangle_chars,
        "removed_boundary_words": removed_boundary_words,
        "vector_triangle_regions": vector_triangle_regions,
        "_page_rects": _get_plumber_rects(plumber_page),
        "_page_lines": _get_dashed_lines(plumber_page),
    }

    if broken and args is not None:
        log.info("page %d Switch: vector broken (%s), trying Seg Pipeline fallback", page_number, reason)
        seg_data = _seg_pipeline_fallback(page, region_bbox_pdf_pt, args, plumber_page=plumber_page)
        if seg_data:
            region["switch_data"] = seg_data
            region["text_in_region"] = ""
            region["used_vlm_fallback"] = True
            region["used_seg_pipeline"] = True
            return region, True
        used_fallback = False  # fallback failed, proceed with what we have

    # Normal rule-based processing
    process_region(region)
    region["used_vlm_fallback"] = False
    success = region.get("switch_data", {}).get("SWITCH_STAGE", "-") != "-"

    # Rule-based 실패 시 (rect 없거나 stage 못 찾음) → Seg Pipeline fallback 시도
    if not success and args is not None:
        log.info("page %d Switch: rule-based failed (no stage), trying Seg Pipeline fallback", page_number)
        seg_data = _seg_pipeline_fallback(page, region_bbox_pdf_pt, args, plumber_page=plumber_page)
        if seg_data:
            region["switch_data"] = seg_data
            region["used_vlm_fallback"] = True
            region["used_seg_pipeline"] = True
            success = seg_data.get("SWITCH_STAGE", "-") != "-"

    # DB 매칭 (VLM fallback일 때만 — 오타 수준 보정)
    if success and region.get("used_vlm_fallback"):
        from .match import match_switch
        switch_data = region.get("switch_data", {})
        matched_entry, corrected = match_switch(switch_data)
        if corrected:
            # switch_name, guard, PI/LM은 원본 유지
            corrected["switch_name"] = switch_data.get("switch_name", "")
            corrected["SWITCH_GUARD"] = switch_data.get("SWITCH_GUARD", "-")
            corrected["PI/LM_RANGE"] = switch_data.get("PI/LM_RANGE", "-")
            corrected["PI/LM_UNIT"] = switch_data.get("PI/LM_UNIT", "-")
            region["switch_data"] = corrected
            region["db_match_type"] = matched_entry.get("type")
            log.info("page %d Switch: DB match type=%s", page_number, matched_entry.get("type"))

    return region, success


def _is_dashed(dash_value):
    """Determine if a dash value represents a dashed line."""
    if dash_value is None:
        return False
    if isinstance(dash_value, (list, tuple)) and len(dash_value) >= 1:
        pattern = dash_value[0]
        if isinstance(pattern, (list, tuple)) and len(pattern) > 0:
            return True
    return False


def extract_switch_structure(words, page_rects, region_bbox_pdf_pt, region):
    """Extract switch box structure using rects (zones) and dashed lines (H/L split)."""
    if not words:
        return {}

    result = {
        "SWITCH_STAGE": "-",
        "1STAGE_H": "-", "1STAGE_L": "-",
        "2STAGE_H": "-", "2STAGE_L": "-",
        "3STAGE_H": "-", "3STAGE_L": "-",
        "4STAGE_H": "-", "4STAGE_L": "-",
        "PI/LM_RANGE": "-", "PI/LM_UNIT": "-",
        "SWITCH_GUARD": "-",
    }

    region_x0, region_y0, region_x1, region_y1 = region_bbox_pdf_pt
    region_width = region_x1 - region_x0
    region_height = region_y1 - region_y0
    min_rect_width = region_width * 0.3
    min_rect_height = region_height * 0.03

    # 1. Find rects within the region
    region_rects = []
    for r in page_rects:
        rx0 = float(r["x0"])
        ry0 = float(r["top"])
        rx1 = float(r["x1"])
        ry1 = float(r["bottom"])
        # Rect must be inside the region
        if rx0 < region_x0 - 5 or rx1 > region_x1 + 5:
            continue
        if ry0 < region_y0 - 5 or ry1 > region_y1 + 5:
            continue
        if (rx1 - rx0) < min_rect_width or (ry1 - ry0) < min_rect_height:
            continue
        region_rects.append({
            "x0": rx0, "y0": ry0, "x1": rx1, "y1": ry1,
            "width": rx1 - rx0, "height": ry1 - ry0,
        })

    if not region_rects:
        return result

    # Deduplicate rects (same position within 2pt)
    unique_rects = []
    for rect in sorted(region_rects, key=lambda r: (r["y0"], r["x0"])):
        is_dup = False
        for existing in unique_rects:
            if (abs(rect["y0"] - existing["y0"]) < 2 and
                abs(rect["y1"] - existing["y1"]) < 2 and
                abs(rect["x0"] - existing["x0"]) < 2 and
                abs(rect["x1"] - existing["x1"]) < 2):
                is_dup = True
                break
        if not is_dup:
            unique_rects.append(rect)

    if not unique_rects:
        return result

    # 포함 관계 제거: 다른 rect 안에 완전히 포함되는 작은 rect 제거
    non_contained = []
    for i, a in enumerate(unique_rects):
        contained = False
        for j, b in enumerate(unique_rects):
            if i == j:
                continue
            if a["y0"] >= b["y0"] - 1 and a["y1"] <= b["y1"] + 1 and (a["y1"] - a["y0"]) < (b["y1"] - b["y0"]) - 1:
                contained = True
                break
        if not contained:
            non_contained.append(a)
    unique_rects = non_contained if non_contained else unique_rects

    # Sort by y (top to bottom)
    unique_rects.sort(key=lambda r: r["y0"])

    # 2. Detect HEAD: 넓으면서 같은 폭의 rect가 1개뿐인 것
    from collections import Counter
    width_counts = Counter(round(r["width"]) for r in unique_rects)
    narrow_width = min(r["width"] for r in unique_rects)
    head_rects = []
    stage_rects = []
    for rect in unique_rects:
        rounded_w = round(rect["width"])
        if rect["width"] > narrow_width + 10 and width_counts[rounded_w] == 1:
            head_rects.append(rect)
        else:
            stage_rects.append(rect)

    # 3. Box x-range from stage rects (for filtering words inside the switch box)
    if stage_rects:
        box_x0 = min(r["x0"] for r in stage_rects)
        box_x1 = max(r["x1"] for r in stage_rects)
    else:
        box_x0 = min(r["x0"] for r in unique_rects)
        box_x1 = max(r["x1"] for r in unique_rects)
    box_y0 = unique_rects[0]["y0"]
    box_y1 = unique_rects[-1]["y1"]

    # 4. Find dashed lines in region (for H/L split) - use page.lines (not edges)
    dashed_y_list = []
    page_lines = region.get("_page_lines", [])
    for l in page_lines:
        if not l.get("dash"):
            continue
        # Must be horizontal
        ly0 = float(l["top"])
        ly1 = float(l["bottom"])
        if abs(ly0 - ly1) > 2:
            continue
        lx0 = float(l["x0"])
        lx1 = float(l["x1"])
        if ly0 < region_y0 - 5 or ly0 > region_y1 + 5:
            continue
        if lx1 < region_x0 or lx0 > region_x1:
            continue
        if lx1 - lx0 < min_rect_width:
            continue
        dashed_y_list.append(ly0)

    # Deduplicate dashed y
    dashed_y_unique = sorted(set(round(y) for y in dashed_y_list))

    # 5. Helper: get text from words within y range and box x range
    def get_zone_text(y_top, y_bottom):
        zone_words = [w for w in words
                      if w["bbox_pdf_pt"][1] >= y_top - 2
                      and w["bbox_pdf_pt"][3] <= y_bottom + 2
                      and w["bbox_pdf_pt"][0] >= box_x0 - 2
                      and w["bbox_pdf_pt"][2] <= box_x1 + 2]
        zone_words.sort(key=lambda w: (round(w["bbox_pdf_pt"][1] / 5) * 5, w["bbox_pdf_pt"][0]))
        return join_word_text(zone_words)

    # 5.5 Extract HEAD text (넓은 상단 박스) → PI/LM_RANGE, PI/LM_UNIT 파싱
    if head_rects:
        head_rect = head_rects[0]
        head_text = get_zone_text(head_rect["y0"], head_rect["y1"])
        if head_text:
            import re as _re
            paren_match = _re.search(r'\(([^)]+)\)', head_text)
            if paren_match:
                inside = paren_match.group(1).strip()
                range_match = _re.match(r'([\d.]+\s*[-~]\s*[\d.]+)\s*(.+)?', inside)
                if range_match:
                    result["PI/LM_RANGE"] = range_match.group(1).strip()
                    unit = range_match.group(2)
                    if unit:
                        result["PI/LM_UNIT"] = unit.strip()
                else:
                    result["PI/LM_RANGE"] = inside

    # 6. Assign stages
    # 텍스트 없는 rect 제거 (장식/점선 표현용)
    stage_rects = [r for r in stage_rects if get_zone_text(r["y0"], r["y1"]).strip()]

    # rect 1개 + 내부 실선 있으면 → 실선으로 stage 분리
    if len(stage_rects) == 1:
        single_rect = stage_rects[0]
        # 영역 안의 수평 실선 찾기 (점선 아닌 것, rect 내부)
        solid_lines_y = []
        for l in page_lines:
            if l.get("dash"):
                continue  # 점선 제외
            ly0 = float(l["top"])
            ly1 = float(l["bottom"])
            if abs(ly0 - ly1) > 2:
                continue  # 수평만
            lx0 = float(l["x0"])
            lx1 = float(l["x1"])
            if lx1 - lx0 < min_rect_width:
                continue  # 너무 짧은 선 제외
            # rect 내부에 있는지 (경계 아닌)
            if single_rect["y0"] + 3 < ly0 < single_rect["y1"] - 3:
                if lx0 >= single_rect["x0"] - 2 and lx1 <= single_rect["x1"] + 2:
                    solid_lines_y.append(ly0)

        if solid_lines_y:
            # 실선으로 rect를 sub-rect로 분리
            solid_lines_y = sorted(set(round(y) for y in solid_lines_y))
            sub_rects = []
            prev_y = single_rect["y0"]
            for sy in solid_lines_y:
                sub_rects.append({"x0": single_rect["x0"], "y0": prev_y, "x1": single_rect["x1"], "y1": float(sy)})
                prev_y = float(sy)
            sub_rects.append({"x0": single_rect["x0"], "y0": prev_y, "x1": single_rect["x1"], "y1": single_rect["y1"]})
            # 텍스트 있는 것만
            stage_rects = [r for r in sub_rects if get_zone_text(r["y0"], r["y1"]).strip()]

    # 점선이 rect 경계에 있으면 두 rect를 합침 (같은 stage)
    merged_stages = []
    i = 0
    while i < len(stage_rects):
        current = dict(stage_rects[i])
        while i + 1 < len(stage_rects):
            boundary_y = stage_rects[i + 1]["y0"]
            boundary_has_dash = any(abs(dy - boundary_y) <= 3 for dy in dashed_y_unique)
            if boundary_has_dash:
                current["y1"] = stage_rects[i + 1]["y1"]
                i += 1
            else:
                break
        merged_stages.append(current)
        i += 1

    result["SWITCH_STAGE"] = str(len(merged_stages)) if merged_stages else "-"

    stage_num = 1
    for rect in merged_stages:
        if stage_num > 4:
            break
        # Check if there's a dashed line inside this (possibly merged) rect
        rect_dashes = [dy for dy in dashed_y_unique if rect["y0"] + 3 < dy < rect["y1"] - 3]
        if rect_dashes:
            dash_y = rect_dashes[0]
            h_text = get_zone_text(rect["y0"], dash_y)
            l_text = get_zone_text(dash_y, rect["y1"])
            result[f"{stage_num}STAGE_H"] = h_text if h_text else "-"
            result[f"{stage_num}STAGE_L"] = l_text if l_text else "-"
        else:
            h_text = get_zone_text(rect["y0"], rect["y1"])
            result[f"{stage_num}STAGE_H"] = h_text if h_text else "-"
            result[f"{stage_num}STAGE_L"] = "-"
        stage_num += 1

    # 7. SWITCH_GUARD: "SWITCH GUARD" 또는 "GUARD" 텍스트가 왼쪽에 있을 때만
    guard_words = [w for w in words
                   if w["bbox_pdf_pt"][0] < box_x0 - 5
                   and w["bbox_pdf_pt"][1] >= box_y0 - 5
                   and w["bbox_pdf_pt"][3] <= box_y1 + 5]
    if guard_words:
        guard_text = join_word_text(guard_words).strip().upper()
        if "SWITCH GUARD" in guard_text or "GUARD" in guard_text:
            # GUARD 텍스트 단어의 y좌표 사용 (RED, GRN 같은 색상 표시 제외)
            guard_label_words = [w for w in guard_words
                                 if "GUARD" in w["text"].upper() or "SWITCH" in w["text"].upper()]
            if guard_label_words:
                ys = [w["bbox_pdf_pt"][1] for w in guard_label_words]
                ye = [w["bbox_pdf_pt"][3] for w in guard_label_words]
                guard_y_center = (min(ys) + max(ye)) / 2
            else:
                guard_y_center = (guard_words[0]["bbox_pdf_pt"][1] + guard_words[0]["bbox_pdf_pt"][3]) / 2
            for stage_idx, rect in enumerate(merged_stages, 1):
                if rect["y0"] <= guard_y_center <= rect["y1"]:
                    result["SWITCH_GUARD"] = str(stage_idx)
                    break
            else:
                result["SWITCH_GUARD"] = "-"

    # 8. switch_name: text below the box (단어 x 중앙점이 box 범위 안에 있는 것만)
    name_words = [w for w in words
                  if w["bbox_pdf_pt"][1] > box_y1 - 2
                  and (w["bbox_pdf_pt"][0] + w["bbox_pdf_pt"][2]) / 2 >= box_x0
                  and (w["bbox_pdf_pt"][0] + w["bbox_pdf_pt"][2]) / 2 <= box_x1]
    if name_words:
        name_words.sort(key=lambda w: (w["bbox_pdf_pt"][1], w["bbox_pdf_pt"][0]))
        # 같은 줄에서 이전 단어와 gap >= 10pt이면 뜬금없는 단어 → 제외
        # 줄별로 그룹핑 (글자 높이 기반) 후 x순 정렬해서 gap 체크
        from collections import defaultdict
        line_groups = defaultdict(list)
        for w in name_words:
            w_height = w["bbox_pdf_pt"][3] - w["bbox_pdf_pt"][1]
            y_tol = max(3.0, w_height * 0.5)
            matched_key = None
            for key in line_groups:
                if abs(w["bbox_pdf_pt"][1] - key) < y_tol:
                    matched_key = key
                    break
            if matched_key is None:
                matched_key = w["bbox_pdf_pt"][1]
            line_groups[matched_key].append(w)

        filtered_name = []
        for key in sorted(line_groups.keys()):
            line_words = sorted(line_groups[key], key=lambda w: w["bbox_pdf_pt"][0])
            for i, w in enumerate(line_words):
                if i == 0:
                    filtered_name.append(w)
                else:
                    prev = line_words[i - 1]
                    gap = w["bbox_pdf_pt"][0] - prev["bbox_pdf_pt"][2]
                    if gap < 10:
                        filtered_name.append(w)
                    # gap >= 10 → 다른 영역 단어 → 제외

        if filtered_name:
            filtered_name.sort(key=lambda w: (w["bbox_pdf_pt"][1], w["bbox_pdf_pt"][0]))
            result["switch_name"] = join_word_text(filtered_name)

    return result


def process_region(region):
    """Process a detected switch region."""
    words = region.get("pdf_words_in_region", [])
    page_rects = region.get("_page_rects", [])
    region_bbox_pdf_pt = region.get("region_bbox_pdf_pt", [0, 0, 0, 0])

    switch_data = extract_switch_structure(words, page_rects, region_bbox_pdf_pt, region)
    region["switch_data"] = switch_data
    region["text_in_region"] = join_word_text(words)
    return region


def write_csv_rows(writer, regions):
    """Write switch data to CSV. Only writes rows where switch_name contains 'SWITCH MODULE'."""
    for region in regions:
        data = region.get("switch_data", {})
        switch_name = data.get("switch_name", "")
        # 줄바꿈을 공백으로 normalize 후 필터
        switch_name_norm = switch_name.replace('\n', ' ').replace('\r', ' ')
        if "SWITCH MODULE" not in switch_name_norm.upper() and "SWITH MODULE" not in switch_name_norm.upper():
            continue
        writer.writerow(
            {
                "pdf": region.get("pdf", ""),
                "page": region.get("page", ""),
                "SWITCH_STAGE": data.get("SWITCH_STAGE", "-"),
                "1STAGE_H": data.get("1STAGE_H", "-"),
                "1STAGE_L": data.get("1STAGE_L", "-"),
                "2STAGE_H": data.get("2STAGE_H", "-"),
                "2STAGE_L": data.get("2STAGE_L", "-"),
                "3STAGE_H": data.get("3STAGE_H", "-"),
                "3STAGE_L": data.get("3STAGE_L", "-"),
                "4STAGE_H": data.get("4STAGE_H", "-"),
                "4STAGE_L": data.get("4STAGE_L", "-"),
                "PI/LM_RANGE": data.get("PI/LM_RANGE", "-"),
                "PI/LM_UNIT": data.get("PI/LM_UNIT", "-"),
                "SWITCH_GUARD": data.get("SWITCH_GUARD", "-"),
            }
        )
