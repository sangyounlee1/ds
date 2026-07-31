"""Reference DWGS 후처리: 콜론 기준 key:value 분리 (x좌표 기반 key 판별)."""

import json
import logging
import os
import re
from datetime import datetime
from pathlib import Path

from ..extract_core import join_word_text, group_words_by_line

log = logging.getLogger(__name__)

TARGET_LABELS = ("reference_dwgs",)
CSV_FIELDS = ["pdf", "page", "key", "value"]

# key 시작 판별: region 왼쪽에서 이 거리 이내면 "왼쪽 정렬" (pt)
KEY_LEFT_MARGIN_PT = 20.0

OCR_FALLBACK_DPI = 300

# ─── 도면번호 후처리 ──────────────────────────────────────────────────────────

# 도면번호 패턴: 숫자-숫자-영문+숫자-숫자
_DWG_PATTERN = re.compile(r'^\d+-\d+-[A-Z]+\d*-\d+[A-Z]?$')
_PREFIX_PATTERN = re.compile(r'^(\d+-\d+-[A-Z]+\d*-)(\d+[A-Z]?)$')
_SUFFIX_PATTERN = re.compile(r'^\d+[A-Z]?$')


def _remove_internal_spaces(s):
    """도면번호 내부 공백 제거: 9-6 04-J157 -008 → 9-604-J157-008"""
    s = re.sub(r'(\d)\s+(\d)', r'\1\2', s)
    s = re.sub(r'(\d)\s*-\s*(\d)', r'\1-\2', s)
    s = re.sub(r'([A-Z])\s*-\s*(\d)', r'\1-\2', s)
    s = re.sub(r'(\d)\s*-\s*([A-Z])', r'\1-\2', s)
    s = re.sub(r'(\d)\.$', r'\1', s.strip())
    return s.strip()


def _is_na(val):
    """N/A 변형 판별"""
    v = re.sub(r'\s+', '', val).upper()
    if v in ('N/A', 'NA', ''):
        return True
    if v.startswith('N/A') or v.startswith(';N/A'):
        return True
    if re.match(r'^N/A\(', v):
        return True
    return False


def _is_valid_dwg(s):
    return bool(_DWG_PATTERN.match(s))


def _expand_thru(prefix, start, end):
    """THRU 범위 전개"""
    try:
        s = int(re.sub(r'[A-Z]', '', start))
        e = int(re.sub(r'[A-Z]', '', end))
        suffix = re.search(r'[A-Z]$', start)
        suffix = suffix.group(0) if suffix else ''
        width = len(start.rstrip('ABCDEFGHIJKLMNOPQRSTUVWXYZ'))
        return [f"{prefix}{str(i).zfill(width)}{suffix}" for i in range(min(s, e), max(s, e) + 1)]
    except Exception:
        return [f"{prefix}{start}", f"{prefix}{end}"]


def _parse_dwg_values(raw_value):
    """도면번호 값 파싱 → 도면번호 리스트 반환"""
    if not raw_value or not raw_value.strip():
        return []
    val = raw_value.strip()
    if _is_na(val):
        return []
    val = re.sub(r'^[;:\s]+', '', val).strip()
    if _is_na(val) or val.upper() in ('LATER', 'N/A-LATER', ''):
        return []
    val = re.sub(r'\s+', ' ', val)

    parts = re.split(r'[,&]', val)
    parts = [p.strip() for p in parts if p.strip()]

    result = []
    last_prefix = None

    for part in parts:
        thru_match = re.search(r'(.+?)\s+THRU\s+(\S+)', part, re.IGNORECASE)
        if thru_match:
            left = thru_match.group(1).strip()
            right = thru_match.group(2).strip()
            left_clean = _remove_internal_spaces(left)
            m = _PREFIX_PATTERN.match(left_clean)
            if not m and _SUFFIX_PATTERN.match(left_clean) and last_prefix:
                left_clean = f"{last_prefix}{left_clean}"
                m = _PREFIX_PATTERN.match(left_clean)
            if m:
                prefix = m.group(1)
                start_num = m.group(2)
                last_prefix = prefix
                end_clean = _remove_internal_spaces(right)
                if _SUFFIX_PATTERN.match(end_clean):
                    expanded = _expand_thru(prefix, start_num, end_clean)
                else:
                    em = _PREFIX_PATTERN.match(end_clean)
                    if em:
                        expanded = _expand_thru(prefix, start_num, em.group(2))
                    else:
                        expanded = [left_clean]
                result.extend([d for d in expanded if _is_valid_dwg(d)])
            else:
                if _is_valid_dwg(left_clean):
                    result.append(left_clean)
            after_thru = part[thru_match.end():].strip()
            if after_thru:
                sub = _parse_dwg_values(after_thru)
                result.extend(sub)
                if sub:
                    mm = _PREFIX_PATTERN.match(sub[-1])
                    if mm:
                        last_prefix = mm.group(1)
            continue

        space_parts = part.split()
        i = 0
        while i < len(space_parts):
            token = _remove_internal_spaces(space_parts[i])
            if _is_valid_dwg(token):
                result.append(token)
                m = _PREFIX_PATTERN.match(token)
                if m:
                    last_prefix = m.group(1)
                i += 1
            elif _SUFFIX_PATTERN.match(token) and last_prefix:
                candidate = _remove_internal_spaces(f"{last_prefix}{token}")
                if _is_valid_dwg(candidate):
                    result.append(candidate)
                i += 1
            else:
                combined = token
                j = i + 1
                found = False
                while j < len(space_parts):
                    combined_try = _remove_internal_spaces(combined + space_parts[j])
                    if _is_valid_dwg(combined_try):
                        result.append(combined_try)
                        m = _PREFIX_PATTERN.match(combined_try)
                        if m:
                            last_prefix = m.group(1)
                        i = j + 1
                        found = True
                        break
                    combined += space_parts[j]
                    j += 1
                if not found:
                    i += 1

    return result


def _is_cid_key(k):
    """C&ID 계열 key 판별 (P&ID 제외)"""
    k = k.upper().strip()
    if re.match(r'^P[\s&]', k):
        return False
    return bool(re.search(r'C[\s&]*&[\s&]*ID|C[\s&]*ID', k))


def _is_typical_logic_key(k):
    """TYPICAL LOGIC 계열 key 판별"""
    k = re.sub(r'\s+', '', k.upper())
    return ('TYPIC' in k or k.startswith('TYP')) and 'LOGIC' in k


def _extract_cid_and_logic(split_text_items):
    """split_text_items에서 C&ID, TYPICAL LOGIC 파싱"""
    cid_dwgs = []
    logic_dwgs = []
    for item in split_text_items:
        key = str(item.get('key', '')).strip()
        val = str(item.get('value', '')).strip()
        if _is_cid_key(key):
            cid_dwgs.extend(_parse_dwg_values(val))
        elif _is_typical_logic_key(key):
            logic_dwgs.extend(_parse_dwg_values(val))
    return {'cid': cid_dwgs, 'typical_logic': logic_dwgs}

_ocr_instance = None

def _get_ocr():
    """PaddleOCR 공유 싱글턴 사용."""
    from ..extract_core import get_ocr
    return get_ocr()


def _ocr_fallback(page, region_bbox_pdf_pt, crop_scale, plumber_page=None, page_width_pt=None, page_height_pt=None):
    """OCR fallback: 이미지 렌더링 → PaddleOCR → word dict 리스트.
    page_width_pt, page_height_pt가 주어지면 bbox_normalized (0~1 range) 추가."""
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

        x0, y0, x1, y1 = region_bbox_pdf_pt
        cx0 = int(round(x0 * ocr_scale))
        cy0 = int(round(y0 * ocr_scale))
        cx1 = int(round(x1 * ocr_scale))
        cy1 = int(round(y1 * ocr_scale))
        crop = img.crop((cx0, cy0, cx1, cy1))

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

        words = []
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
        log.info("OCR fallback: got %d words", len(words))
        return words

    except Exception as exc:
        log.warning("OCR fallback failed: %s", exc)
        return []


# ─── OCR fallback 판단 로그 ──────────────────────────────────────────────────
# ─── Key Registry (벡터에서 자동 수집, OCR fallback에서 참조) ─────────────────
_KEY_REGISTRY_PATH = Path(__file__).resolve().parent / "db" / "ref_keys_registry.json"

_DEFAULT_KEYS = [
    "P & ID", "P&ID", "C & ID", "C&ID",
    "TYPICAL LOGIC", "TYPICAL SCHEMATIC",
    "ELECT. SCHEMATIC", "ELECT SCHEMATIC",
    "VENDOR DWG", "V/P", "KEPCO E&C(N) FCLD",
]

_key_registry_cache = None


def _load_key_registry():
    """Key registry 로드 (파일 없으면 seed로 생성)."""
    global _key_registry_cache
    if _key_registry_cache is not None:
        return _key_registry_cache

    if _KEY_REGISTRY_PATH.exists():
        try:
            with open(_KEY_REGISTRY_PATH, encoding="utf-8") as f:
                _key_registry_cache = json.load(f)
        except Exception:
            _key_registry_cache = list(_DEFAULT_KEYS)
    else:
        _key_registry_cache = list(_DEFAULT_KEYS)
        _save_key_registry()

    return _key_registry_cache


def _save_key_registry():
    """Key registry 파일 저장."""
    global _key_registry_cache
    if _key_registry_cache is None:
        return
    try:
        _KEY_REGISTRY_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(_KEY_REGISTRY_PATH, "w", encoding="utf-8") as f:
            json.dump(_key_registry_cache, f, ensure_ascii=False, indent=2)
    except Exception as exc:
        log.debug("Failed to save key registry: %s", exc)


def _register_keys(keys):
    """새 key를 registry에 추가 (중복 무시)."""
    registry = _load_key_registry()
    added = False
    for key in keys:
        key_upper = key.strip().upper()
        if key_upper and key_upper not in [k.upper() for k in registry]:
            registry.append(key.strip())
            added = True
    if added:
        _save_key_registry()


def _match_known_key(line_text):
    """줄 텍스트에서 알려진 key 패턴 매칭. 매칭되면 (key, value) 반환, 아니면 None."""
    registry = _load_key_registry()
    line_upper = line_text.upper()

    # 긴 key부터 매칭 (TYPICAL SCHEMATIC이 TYPICAL보다 먼저)
    for key in sorted(registry, key=len, reverse=True):
        key_upper = key.upper()
        idx = line_upper.find(key_upper)
        if idx == 0 or (idx >= 0 and idx <= 3):  # 앞에 번호(1. 등) 허용
            # key 뒤의 텍스트가 value
            after = line_text[idx + len(key_upper):].strip()
            # 콜론이 있으면 제거
            if after.startswith(":"):
                after = after[1:].strip()
            return key, after

    return None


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
        log_file = log_dir / "ocr_fallback_ref_dwgs.jsonl"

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
    Entry point: extract reference_dwgs from detected region.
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

    # detect 이미지는 보이는 페이지 기준
    if rotation in (90, 270):
        visible_w = _page_height
        visible_h = _page_width
    else:
        visible_w = _page_width
        visible_h = _page_height

    page_width_px = int(round(visible_w * crop_scale))
    page_height_px = int(round(visible_h * crop_scale))

    # normalized (0~1) → PDF pt → crop px
    nx0, ny0, nx1, ny1 = [float(v) for v in bbox_coordinate_normalized]
    pdf_pt_bbox = [
        nx0 * visible_w,
        ny0 * visible_h,
        nx1 * visible_w,
        ny1 * visible_h,
    ]
    detected_bbox_crop_px = [
        round(pdf_pt_bbox[0] * crop_scale, 3),
        round(pdf_pt_bbox[1] * crop_scale, 3),
        round(pdf_pt_bbox[2] * crop_scale, 3),
        round(pdf_pt_bbox[3] * crop_scale, 3),
    ]
    # Keep detected_bbox_px for metadata (same as crop px here)
    detected_bbox_px = [round(v, 3) for v in detected_bbox_crop_px]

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
        # 벡터 PDF: cid 체크 + bad_char_ratio 체크
        has_cid = any("cid:" in str(w.get("text", "")).lower() for w in pdf_words)
        if has_cid:
            broken = True
            reason = "cid_font_broken"
        else:
            # bad_char_ratio만 체크 (fragmented_words는 ref에서 오탐 많아서 제외)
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
        log.info("page %d Reference DWGs: vector broken (%s), trying OCR fallback", page_number, reason)
        ocr_words = _ocr_fallback(page, region_bbox_pdf_pt, crop_scale, plumber_page=plumber_page, page_width_pt=visible_w, page_height_pt=visible_h)
        if ocr_words:
            pdf_words = ocr_words
            used_fallback = True
    else:
        # 헤더 깨짐 체크: 첫 단어 영문 없고 3~15자면 OCR로 ref 확인
        if pdf_words:
            first_text = str(pdf_words[0].get("text", "")).strip()
            if first_text and 3 <= len(first_text) <= 15 and not any(c.isalpha() for c in first_text):
                first_bbox = pdf_words[0].get("bbox_pdf_pt", region_bbox_pdf_pt)
                ocr_check = _ocr_fallback(page, first_bbox, crop_scale, plumber_page=plumber_page)
                ocr_check_text = " ".join(w.get("text","") for w in ocr_check).strip().upper() if ocr_check else ""
                if "REFERENCE" not in ocr_check_text:
                    log.info("page %d Reference DWGs: header OCR check failed (%s) bbox=%s, skipping",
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
        "label": "reference_dwgs",
        "detected_bbox_px": detected_bbox_px,
        "region_bbox_px": region_bbox_px,
        "region_bbox_pdf_pt": region_bbox_pdf_pt,
        "region_bbox_normalized": normalize_bbox(region_bbox_px, page_width_px, page_height_px),
        "pdf_words_in_region": pdf_words,
        "removed_triangle_chars": removed_triangle_chars,
        "removed_boundary_words": removed_boundary_words,
        "vector_triangle_regions": vector_triangle_regions,
        "used_ocr_fallback": used_fallback,
    }

    # Run post-processing
    process_region(region)
    return region, success


def is_new_key_line(line_words, region_x0):
    """줄이 새 key:value 시작인지 판별.

    조건:
    1. 줄에 ":" 이 있거나, 알려진 key 패턴으로 시작
    2. 줄의 첫 단어가 왼쪽 정렬 (region 왼쪽 + margin 이내)
    """
    if not line_words:
        return False

    line_text = join_word_text(line_words)

    # 첫 단어의 x0가 왼쪽 정렬인지
    first_word_x0 = line_words[0]["bbox_pdf_pt"][0]
    if first_word_x0 > region_x0 + KEY_LEFT_MARGIN_PT:
        return False  # 들여쓰기된 줄 → value 연속

    # 콜론이 있으면 key
    if ":" in line_text:
        return True

    # 콜론 없어도 registry에 있는 key 패턴이면 key
    if _match_known_key(line_text) is not None:
        return True

    return False


def clean_key(key):
    """Remove leading number prefix from key (e.g. '1. P & ID' -> 'P & ID')."""
    return re.sub(r'^\d+\.\s*', '', key.strip())


def split_items(words, region_bbox_pdf_pt=None):
    """Split reference dwgs words into key:value pairs.

    - key 판별: 왼쪽 정렬 + 콜론 포함
    - value: 다음 key가 나올 때까지의 모든 텍스트
    - multi-line value 지원

    Returns list of dicts: [{"key": ..., "value": ...}, ...]
    """
    if not words:
        return []

    # region 좌측 x좌표 (key 왼쪽 정렬 판단 기준)
    if region_bbox_pdf_pt:
        region_x0 = region_bbox_pdf_pt[0]
    else:
        # fallback: 전체 words 중 가장 왼쪽 x0
        region_x0 = min(w["bbox_pdf_pt"][0] for w in words) - 5

    # 줄별 그룹핑
    lines = group_words_by_line(words)

    items = []
    current_key = None
    current_value = None

    for line in lines:
        line_words = sorted(line["words"], key=lambda w: w["bbox_region_px"][0])
        line_text = join_word_text(line_words)
        line_text_stripped = line_text.strip()

        if not line_text_stripped:
            continue

        if is_new_key_line(line_words, region_x0):
            # 이전 항목 저장
            if current_key is not None:
                items.append({"key": clean_key(current_key), "value": current_value.strip()})

            # 새 key:value 파싱
            if ":" in line_text_stripped:
                # 콜론 기준 분리
                parts = line_text_stripped.split(":", 1)
                current_key = parts[0].strip()
                current_value = parts[1].strip() if len(parts) > 1 else ""
            else:
                # 콜론 없음 → registry 매칭으로 분리
                match = _match_known_key(line_text_stripped)
                if match:
                    current_key = match[0]
                    current_value = match[1]
                else:
                    current_key = line_text_stripped
                    current_value = ""
        else:
            # value 연속 (이전 key에 이어붙임)
            if current_key is not None:
                current_value += " " + line_text_stripped
            else:
                # 첫 key 이전 텍스트 (예: "REFERENCE DWGS" 헤더)
                # skip
                pass

    # Save last item
    if current_key is not None:
        items.append({"key": clean_key(current_key), "value": current_value.strip()})

    return items


def process_region(region):
    """Process a detected region: split into reference dwg items."""
    words = region.get("pdf_words_in_region", [])
    region_bbox_pdf_pt = region.get("region_bbox_pdf_pt")
    text_in_region = join_word_text(words)
    split_text_items = split_items(words, region_bbox_pdf_pt)
    region["text_in_region"] = text_in_region
    region["split_text_items"] = split_text_items

    # 벡터 추출(OCR 아닌) 성공 시 key를 registry에 자동 등록
    if not region.get("used_ocr_fallback") and split_text_items:
        new_keys = [item["key"] for item in split_text_items if item.get("key")]
        if new_keys:
            _register_keys(new_keys)

    # 후처리: C&ID, TYPICAL LOGIC 값 파싱
    extracted = _extract_cid_and_logic(split_text_items)
    region["cid"] = extracted["cid"]
    region["typical_logic"] = extracted["typical_logic"]

    return region


def write_csv_rows(writer, regions):
    """Write reference dwg items to CSV."""
    for region in regions:
        for item in region.get("split_text_items", []):
            writer.writerow(
                {
                    "pdf": region.get("pdf", ""),
                    "page": region.get("page", ""),
                    "key": item.get("key", ""),
                    "value": item.get("value", ""),
                }
            )
