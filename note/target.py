"""Note 후처리: 번호 기준(1. 2. 3. ...) 항목 분리."""

import json
import logging
import os
import re
from datetime import datetime
from pathlib import Path

from ..extract_core import join_word_text, word_y_center, word_height, group_words_by_line

log = logging.getLogger(__name__)

TARGET_LABELS = ("note", "notes")
CSV_FIELDS = ["pdf", "page", "text"]

OCR_FALLBACK_DPI = 300

_ocr_instance = None

def _get_ocr():
    """PaddleOCR 공유 싱글턴 사용."""
    from ..extract_core import get_ocr
    return get_ocr()


def _ocr_fallback(page, region_bbox_pdf_pt, crop_scale, plumber_page=None, page_width_pt=None, page_height_pt=None):
    """
    OCR fallback: 이미지 렌더링 → PaddleOCR → word dict 리스트 반환.
    기존 pdf_words_in_region과 같은 형식: [{"text": ..., "bbox_region_px": [...]}]
    page_width_pt, page_height_pt가 주어지면 bbox_normalized (0~1 range) 추가.
    """
    try:
        from paddleocr import PaddleOCR
    except ImportError:
        log.warning("PaddleOCR not installed, OCR fallback skipped")
        return []

    try:
        import numpy as np

        from ..extract_core import render_page_image as _render
        ocr_scale = OCR_FALLBACK_DPI / 72.0
        img, _ = _render(page, OCR_FALLBACK_DPI, plumber_page=plumber_page)

        # Crop to region
        x0, y0, x1, y1 = region_bbox_pdf_pt
        cx0 = int(round(x0 * ocr_scale))
        cy0 = int(round(y0 * ocr_scale))
        cx1 = int(round(x1 * ocr_scale))
        cy1 = int(round(y1 * ocr_scale))
        crop = img.crop((cx0, cy0, cx1, cy1))

        # Run OCR
        ocr = _get_ocr()
        results = ocr.predict(np.asarray(crop))

        if not results:
            return []

        # PaddleOCR 3.x returns list of OCRResult dicts
        item = results[0]
        rec_texts = item.get("rec_texts", [])
        rec_scores = item.get("rec_scores", [])
        dt_polys = item.get("dt_polys", [])

        if not rec_texts:
            return []

        # Convert to word dict format
        words = []
        # Scale from OCR pixel coords to crop_scale-based region_px coords
        px_scale = crop_scale / ocr_scale

        for i, text in enumerate(rec_texts):
            score = rec_scores[i] if i < len(rec_scores) else 0
            if score < 0.5 or not text.strip():
                continue
            poly = dt_polys[i] if i < len(dt_polys) else None
            if poly is None:
                continue
            xs = [p[0] for p in poly]
            ys = [p[1] for p in poly]
            word_dict = {
                "text": text.strip(),
                "bbox_region_px": [
                    round(min(xs) * px_scale, 2),
                    round(min(ys) * px_scale, 2),
                    round(max(xs) * px_scale, 2),
                    round(max(ys) * px_scale, 2),
                ],
                "bbox_pdf_pt": [
                    round(min(xs) / ocr_scale + region_bbox_pdf_pt[0], 3),
                    round(min(ys) / ocr_scale + region_bbox_pdf_pt[1], 3),
                    round(max(xs) / ocr_scale + region_bbox_pdf_pt[0], 3),
                    round(max(ys) / ocr_scale + region_bbox_pdf_pt[1], 3),
                ],
            }
            if page_width_pt and page_height_pt:
                bpt = word_dict["bbox_pdf_pt"]
                word_dict["bbox_normalized"] = [
                    round(bpt[0] / page_width_pt, 6),
                    round(bpt[1] / page_height_pt, 6),
                    round(bpt[2] / page_width_pt, 6),
                    round(bpt[3] / page_height_pt, 6),
                ]
            words.append(word_dict)

        words.sort(key=lambda w: (w["bbox_region_px"][1], w["bbox_region_px"][0]))

        # OCR은 행 단위로 반환 — word split 하지 않고 그대로 반환
        log.info("OCR fallback: got %d lines", len(words))
        return words

    except Exception as exc:
        log.warning("OCR fallback failed: %s", exc)
        return []


# ─── 스캔본 페이지 판별 ────────────────────────────────────────────────────────
def _is_scan_page(page):
    """페이지가 스캔본인지 판별.

    페이지 면적의 50% 이상을 차지하는 이미지가 있으면 스캔본으로 판단.
    """
    oxide_doc, page_index, page_height = page[:3]
    try:
        images = oxide_doc.page_images(page_index)
    except Exception:
        return False
    if not images:
        return False
    page_width = oxide_doc.extract_page_text(page_index)["page_width"]
    page_area = page_width * page_height
    for img in images:
        # pdf-oxide image bbox: (x, y, w, h) bottom-origin
        if hasattr(img, 'bbox'):
            _, _, w, h = img.bbox if isinstance(img.bbox, tuple) else (0, 0, 0, 0)
        elif isinstance(img, dict) and 'bbox' in img:
            _, _, w, h = img['bbox']
        else:
            continue
        img_area = w * h
        if img_area > page_area * 0.5:
            return True
    return False


# ─── OCR fallback 판단 로그 ──────────────────────────────────────────────────
_FALLBACK_LOG_DIR = Path(os.environ.get(
    "CLD_EXTRACT_LOG_DIR",
    Path(__file__).resolve().parent.parent / "logs"
))


def _write_fallback_log(pdf_path, page_number, broken, reason, used_fallback, word_count, is_scan=False):
    """OCR fallback 판단 내역을 JSONL 로그 파일에 기록."""
    try:
        log_dir = _FALLBACK_LOG_DIR
        log_dir.mkdir(parents=True, exist_ok=True)
        log_file = log_dir / "ocr_fallback_note.jsonl"

        entry = {
            "ts": datetime.now().isoformat(timespec="seconds"),
            "pdf": str(Path(pdf_path).name),
            "page": page_number,
            "is_scan": is_scan,
            "broken": broken,
            "reason": reason,
            "used_fallback": used_fallback,
            "word_count": word_count,
        }

        with open(log_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    except Exception as exc:
        log.debug("Failed to write fallback log: %s", exc)


def extract(page, bbox_coordinate_normalized, page_number, pdf_path, detect_image_size, plumber_page=None, is_scan=False):
    """
    Entry point: extract note from detected region.
    Args:
        page: pdfplumber page object
        bbox_coordinate_normalized: [x0,y0,x1,y1] normalized bbox (0~1)
        page_number: int
        pdf_path: str or Path
        detect_image_size: (width, height) of detect_dpi image
    Returns:
        (region_dict, success: bool)
    """
    from ..extract_core import (
        CROP_DPI, PADDING,
        clamp_crop_bbox, pixel_bbox_to_pdf_points, normalize_bbox,
        detect_page_vector_triangles, select_triangles_for_region,
        extract_pdf_words_in_region,
    )

    crop_scale = CROP_DPI / 72.0

    # page tuple에서 width/height 추출
    oxide_doc, page_index, _page_height = page[:3]
    page_info = oxide_doc.extract_page_text(page_index)
    _page_width = page_info["page_width"]
    rotation = oxide_doc.page_rotation(page_index)

    # detect 이미지는 보이는 페이지 기준 (rotation 적용)
    if rotation in (90, 270):
        page_width = _page_height
        page_height = _page_width
    else:
        page_width = _page_width
        page_height = _page_height

    # normalized → PDF pt
    pdf_pt_bbox = [
        bbox_coordinate_normalized[0] * page_width,
        bbox_coordinate_normalized[1] * page_height,
        bbox_coordinate_normalized[2] * page_width,
        bbox_coordinate_normalized[3] * page_height,
    ]

    # PDF pt → crop px
    detected_bbox_crop_px = [v * crop_scale for v in pdf_pt_bbox]

    # detected_bbox_px for metadata (normalized → detect image pixels)
    detected_bbox_px = [
        round(bbox_coordinate_normalized[0] * detect_image_size[0], 3),
        round(bbox_coordinate_normalized[1] * detect_image_size[1], 3),
        round(bbox_coordinate_normalized[2] * detect_image_size[0], 3),
        round(bbox_coordinate_normalized[3] * detect_image_size[1], 3),
    ]

    page_width_px = int(round(page_width * crop_scale))
    page_height_px = int(round(page_height * crop_scale))

    region_bbox_px = clamp_crop_bbox(detected_bbox_crop_px, page_width_px, page_height_px, PADDING)
    if region_bbox_px[2] <= region_bbox_px[0] or region_bbox_px[3] <= region_bbox_px[1]:
        return None, False

    region_bbox_pdf_pt = pixel_bbox_to_pdf_points(region_bbox_px, crop_scale)

    page_vector_triangles = detect_page_vector_triangles(page)
    vector_triangle_regions = select_triangles_for_region(page_vector_triangles, region_bbox_pdf_pt, crop_scale)
    pdf_words, removed_triangle_chars, removed_boundary_words = extract_pdf_words_in_region(
        page, region_bbox_pdf_pt, crop_scale, region_triangles=vector_triangle_regions,
    )

    # Check if scan page → 무조건 OCR fallback
    # 벡터 PDF → cid: 폰트 깨짐만 체크
    is_scan = _is_scan_page(page)
    if is_scan:
        broken = True
        reason = "scan_page"
    else:
        # cid 체크 + bad_char/y_flat만 체크 (fragmented_words는 note에서 오탐 가능)
        has_cid = any("cid:" in str(w.get("text", "")).lower() for w in pdf_words)
        if has_cid:
            broken = True
            reason = "cid_font_broken"
        else:
            from ..extract_core import is_vector_broken as _is_broken
            _broken, _reason = _is_broken(pdf_words, strict=False)
            if _broken and ("bad_char" in _reason or "y_flat" in _reason):
                broken = True
                reason = _reason
            else:
                broken = False
                reason = "vector_ok"

    used_fallback = False
    if broken:
        log.info("page %d Note: vector broken (%s), trying OCR fallback", page_number, reason)
        ocr_words = _ocr_fallback(page, region_bbox_pdf_pt, crop_scale, plumber_page=plumber_page, page_width_pt=page_width, page_height_pt=page_height)
        if ocr_words:
            pdf_words = ocr_words
            used_fallback = True
    else:
        # 헤더 깨짐 체크: 첫 단어 영문 없고 3~15자면 OCR로 note 확인
        if pdf_words:
            first_text = str(pdf_words[0].get("text", "")).strip()
            if first_text and 3 <= len(first_text) <= 15 and not any(c.isalpha() for c in first_text):
                # 첫 단어 bbox 영역만 OCR
                first_bbox = pdf_words[0].get("bbox_pdf_pt", region_bbox_pdf_pt)
                ocr_check = _ocr_fallback(page, first_bbox, crop_scale, plumber_page=plumber_page)
                ocr_check_text = " ".join(w.get("text","") for w in ocr_check).strip().upper() if ocr_check else ""
                if "NOTE" not in ocr_check_text:
                    # note 아님 → 빈 결과 반환
                    log.info("page %d Note: header OCR check failed (%s) bbox=%s, skipping",
                             page_number, repr(ocr_check_text[:20]),
                             [round(v, 3) for v in region_bbox_pdf_pt])
                    return None, False

    # OCR fallback 판단 로그 파일 기록
    _write_fallback_log(
        pdf_path=pdf_path,
        page_number=page_number,
        broken=broken,
        reason=reason,
        used_fallback=used_fallback,
        word_count=len(pdf_words),
        is_scan=is_scan,
    )

    success = len(pdf_words) > 0

    region = {
        "pdf": str(pdf_path),
        "page": page_number,
        "region_index": 1,
        "label": "note",
        "detected_bbox_px": detected_bbox_px,
        "region_bbox_px": region_bbox_px,
        "region_bbox_pdf_pt": region_bbox_pdf_pt,
        "region_bbox_normalized": normalize_bbox(region_bbox_px, page_width_px, page_height_px),
        "pdf_words_in_region": pdf_words,
        "removed_triangle_chars": removed_triangle_chars,
        "removed_boundary_words": removed_boundary_words,
        "vector_triangle_regions": vector_triangle_regions,
        "used_ocr_fallback": used_fallback,
        "_page": page,  # 부분 OCR용
        "_plumber_page": plumber_page,  # 부분 OCR 렌더링용
    }

    # Run post-processing
    if used_fallback:
        process_region_ocr(region)
    else:
        process_region(region)
    return region, success


def split_items_ocr(lines):
    """
    OCR 행 단위 결과에서 번호 기준 항목 분리.
    행의 맨 앞이 '숫자.' 또는 '숫자. '으로 시작하면 새 항목.
    """
    if not lines:
        return []

    items = []
    current = None

    for line in lines:
        text = str(line.get("text", "")).strip()
        if not text:
            continue

        # 헤더 skip
        if text.upper() in ("NOTES", "NOTE"):
            continue
        # 깨진 헤더: 영문 없고 짧은 텍스트 → skip (OCR 확인은 extract에서)
        if len(text) <= 10 and not any(c.isalpha() for c in text) and not re.match(r"^\d{1,3}\.", text):
            continue

        # 새 항목 판단: 맨 앞이 숫자. 로 시작
        if re.match(r"^\d{1,3}\.\s*", text):
            if current is not None:
                items.append(current)
            current = text
        else:
            if current is not None:
                current += " " + text
            else:
                current = text

    if current is not None:
        items.append(current)

    return items if items else [" ".join(str(l.get("text", "")).strip() for l in lines if l.get("text", "").strip())]


def process_region_ocr(region):
    """Process OCR fallback region: 행 단위 결과에서 번호 분리."""
    words = region.get("pdf_words_in_region", [])
    text_in_region = " ".join(str(w.get("text", "")).strip() for w in words if w.get("text", "").strip())
    split_text_items = split_items_ocr(words)
    region["text_in_region"] = text_in_region
    region["split_text_items"] = split_text_items
    return region


def number_dot_marker_at(words, index):
    """Check if word at index is a number-dot marker (e.g. '1.', '12.')."""
    text = str(words[index].get("text", "")).strip()
    if re.fullmatch(r"\d{1,3}\.", text):
        return 1
    if re.fullmatch(r"\d{1,3}", text) and index + 1 < len(words):
        next_text = str(words[index + 1].get("text", "")).strip()
        if next_text == ".":
            return 2
    return 0


def is_line_start(words, index):
    """Check if word at index starts a new line."""
    if index <= 0:
        return True
    heights = [word_height(word) for word in words if word_height(word) > 0]
    y_tolerance = max(5.0, (sum(heights) / len(heights)) * 0.8) if heights else 5.0

    current_bbox = words[index].get("bbox_region_px", [0, 0, 0, 0])
    previous_bbox = words[index - 1].get("bbox_region_px", [0, 0, 0, 0])
    current_y = word_y_center(words[index])
    previous_y = word_y_center(words[index - 1])

    return abs(current_y - previous_y) > y_tolerance or current_bbox[0] < previous_bbox[0]


def split_items(words):
    """Split note words into numbered items."""
    if not words:
        return []

    markers = []
    index = 0
    while index < len(words):
        marker_len = number_dot_marker_at(words, index)
        if marker_len and is_line_start(words, index):
            markers.append((index, marker_len))
            index += marker_len
            continue
        index += 1

    if not markers:
        return [join_word_text(words)]

    items = []
    for marker_index, (start, _) in enumerate(markers):
        end = markers[marker_index + 1][0] if marker_index + 1 < len(markers) else len(words)
        item_text = join_word_text(words[start:end])
        if item_text:
            items.append(item_text)
    return items


def _is_item_broken(text):
    """개별 항목 텍스트가 깨졌는지 체크. bad_char > 1% OR alpha < 10%."""
    import unicodedata
    if not text or len(text) < 3:
        return False
    body = re.sub(r'^\d+\.\s*', '', text)
    if not body:
        return False

    ALLOWED_CATEGORIES = {
        "Lu", "Ll", "Lt", "Lm", "Lo",
        "Nd", "Nl", "No",
        "Zs", "Pd",
        "Po", "Ps", "Pe", "Pi", "Pf", "Pc",
        "Sc",
    }
    ALLOWED_SYMBOL_CHARS = set("°℃℉©®™±×÷=<>~→←↑↓⌀ØøΦφΔδ○●△▲▽▼")

    bad_count = 0
    for c in body:
        cat = unicodedata.category(c)
        if c in ALLOWED_SYMBOL_CHARS:
            continue
        if cat in ALLOWED_CATEGORIES:
            continue
        bad_count += 1

    bad_ratio = bad_count / max(1, len(body))
    if bad_ratio > 0.01:
        return True

    alpha_count = sum(1 for c in body if c.isalpha())
    alpha_ratio = alpha_count / max(1, len(body))
    if alpha_ratio < 0.1:
        return True

    return False


def _split_items_with_bbox(words):
    """번호(1. 2. 3. ...) 기준 항목 분리 + y범위 추적."""
    if not words:
        return []

    lines = group_words_by_line(words)
    items = []
    current_item = None
    current_y0 = None
    current_y1 = None

    for line in lines:
        line_words = sorted(line["words"], key=lambda w: w["bbox_pdf_pt"][0])
        line_text = join_word_text(line_words).strip()
        if not line_text:
            continue
        if line_text.upper() in ("NOTES", "NOTE"):
            continue
            continue

        line_y0 = min(w["bbox_pdf_pt"][1] for w in line_words)
        line_y1 = max(w["bbox_pdf_pt"][3] for w in line_words)

        if re.match(r'^\d+\.', line_text):
            if current_item is not None:
                items.append({"text": current_item.strip(), "y0": current_y0, "y1": current_y1})
            current_item = line_text
            current_y0 = line_y0
            current_y1 = line_y1
        else:
            if current_item is not None:
                current_item += " " + line_text
                current_y1 = max(current_y1, line_y1)
            else:
                current_item = line_text
                current_y0 = line_y0
                current_y1 = line_y1

    if current_item is not None:
        items.append({"text": current_item.strip(), "y0": current_y0, "y1": current_y1})

    return items


def process_region(region):
    """Process a detected region: split into note items. 깨진 항목은 부분 OCR."""
    words = region.get("pdf_words_in_region", [])
    text_in_region = join_word_text(words)

    try:
        items_with_bbox = _split_items_with_bbox(words)

        page = region.get("_page")
        region_bbox = region.get("region_bbox_pdf_pt")
        plumber_page = region.get("_plumber_page")
        from ..extract_core import CROP_DPI
        crop_scale = CROP_DPI / 72.0
        final_items = []

        for item in items_with_bbox:
            if _is_item_broken(item["text"]):
                # 부분 OCR 시도
                if page and region_bbox:
                    try:
                        ocr_bbox = [region_bbox[0], item["y0"] - 2, region_bbox[2], item["y1"] + 2]
                        ocr_words = _ocr_fallback(page, ocr_bbox, crop_scale, plumber_page=plumber_page)
                        if ocr_words:
                            ocr_text = join_word_text(ocr_words).strip()
                            if ocr_text and not _is_item_broken(ocr_text):
                                num_match = re.match(r'^(\d+\.)\s*', item["text"])
                                num_prefix = num_match.group(1) + " " if num_match else ""
                                final_items.append(num_prefix + ocr_text)
                                log.info("page %s Note: partial OCR replaced broken='%s' → ocr='%s'",
                                         region.get("page"), item["text"][:40], ocr_text[:40])
                                continue
                    except Exception as exc:
                        log.debug("partial OCR failed: %s", exc)
                final_items.append(item["text"])
            else:
                final_items.append(item["text"])

        region["text_in_region"] = text_in_region
        region["split_text_items"] = final_items
    except Exception as exc:
        # fallback: 기존 단순 파싱
        log.debug("process_region advanced failed, using simple split: %s", exc)
        region["text_in_region"] = text_in_region
        region["split_text_items"] = split_items(words)

    return region


def write_csv_rows(writer, regions):
    """Write split note items to CSV."""
    for region in regions:
        for item_text in region.get("split_text_items", []):
            writer.writerow(
                {
                    "pdf": region.get("pdf", ""),
                    "page": region.get("page", ""),
                    "text": item_text,
                }
            )
