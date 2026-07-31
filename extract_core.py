"""공통 추출 코어: layout detection, PDF 좌표 변환, vector text 추출, 보정 로직."""

import pdfminer.settings
pdfminer.settings.STRICT = False

import json
import logging
import math
import re
from collections import Counter

import numpy as np
from pdf_oxide import ExtractionProfile

from .info_table.geometry import point_in_bbox

# pdf-oxide conservative profile (유령 단어 제거)
_CONSERVATIVE_PROFILE = ExtractionProfile.conservative()

log = logging.getLogger(__name__)

# ─── 상수 ────────────────────────────────────────────────────────────────────
LAYOUT_MODEL_NAME = "PP-DocLayout_plus-L"
DETECT_DPI = 144.0                          # layout detection 입력 이미지 해상도
CROP_DPI = 200.0                           # 텍스트 추출용 고해상도 (switch/note/ref)
TITLEBLOCK_CROP_DPI = 100.0                # titleblock Qwen 추론용 crop DPI
SCAN_FALLBACK_DPI = 300.0                  # 스캔본 titleblock fallback DPI
PADDING = 1                                # detection bbox 확장 여백 (px)
SCAN_EDGES_THRESHOLD = 100                 # edges 이 미만이면 스캔본
SCAN_IMAGE_AREA_RATIO = 0.7                # 이미지가 페이지의 이 비율 이상이면 스캔본
TEXT_MIN_OVERLAP = 0.5                     # char/word가 region에 50% 이상 겹쳐야 포함
MAX_PDF_WORDS = 1000                       # region 당 최대 추출 단어 수
MERGE_FRAGMENT_MIN_GAP_PX = 1.5            # fragment merge 최소 gap (px, 200dpi 기준)
MERGE_FRAGMENT_MAX_GAP_PX = 5.0            # fragment merge 최대 gap (px, 200dpi 기준)
MERGE_FRAGMENT_CHAR_WIDTH_RATIO = 0.9      # gap_limit = avg_char_width * 이 비율
VECTOR_TRIANGLE_MIN_SIZE_PT = 3.0          # 삼각형 최소 폭/높이 (pt)
VECTOR_TRIANGLE_MAX_SIZE_PT = 45.0         # 삼각형 최대 폭/높이 (pt)
VECTOR_TRIANGLE_MIN_AREA_PT2 = 5.0         # 삼각형 최소 면적 (pt²)
VECTOR_TRIANGLE_POINT_TOLERANCE = 0.5      # 삼각형 꼭짓점 중복 판단 허용 오차 (pt)
VECTOR_TRIANGLE_REQUIRE_FILL = False       # True면 fill된 삼각형만 감지
BOUNDARY_MARGIN_PT = 10.0                  # bbox 경계에서 이 거리 이내면 "경계 근처" 판정 (pt)
BOUNDARY_GAP_THRESHOLD_PT = 10.0           # 경계 근처 단어가 이전 단어와 이 이상 벌어지면 제외 (pt)


# ─── 유틸리티 ─────────────────────────────────────────────────────────────────
def jsonable(value):
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def get_layout_boxes(result):
    payload = result.json
    if callable(payload):
        payload = payload()
    if isinstance(payload, str):
        payload = json.loads(payload)
    payload = jsonable(payload)
    if "res" in payload:
        payload = payload["res"]
    return payload.get("boxes", [])


def norm_label(value):
    return re.sub(r"[^a-z0-9가-힣]+", "_", str(value).strip().casefold()).strip("_")


# ─── 이미지/좌표 변환 ─────────────────────────────────────────────────────────
def render_page_image(page, dpi, plumber_page=None):
    """페이지 이미지 렌더링.

    Args:
        page: (oxide_doc, page_index, page_height, [lock]) tuple
        dpi: 렌더링 해상도
        plumber_page: pdfplumber page (있으면 이걸로 렌더링, 없으면 oxide)
    Returns:
        (PIL.Image, scale)
    """
    oxide_lock = page[3] if len(page) > 3 else None
    scale = dpi / 72.0

    if plumber_page is not None:
        if oxide_lock:
            with oxide_lock:
                image = plumber_page.to_image(resolution=int(dpi), antialias=True).original.convert("RGB")
        else:
            image = plumber_page.to_image(resolution=int(dpi), antialias=True).original.convert("RGB")
        return image, scale

    from PIL import Image as _PILImage
    import io as _io

    oxide_doc, page_index, page_height = page[:3]
    if oxide_lock:
        with oxide_lock:
            png_bytes = oxide_doc.render_page(page_index, int(dpi))
    else:
        png_bytes = oxide_doc.render_page(page_index, int(dpi))
    image = _PILImage.open(_io.BytesIO(png_bytes)).convert("RGB")
    return image, scale


def scale_bbox(bbox, scale):
    return [float(value) * scale for value in bbox]


def clamp_crop_bbox(coordinate, width, height, padding):
    x1, y1, x2, y2 = map(float, coordinate)
    left = max(0, math.floor(min(x1, x2)) - padding)
    top = max(0, math.floor(min(y1, y2)) - padding)
    right = min(width, math.ceil(max(x1, x2)) + padding)
    bottom = min(height, math.ceil(max(y1, y2)) + padding)
    return [left, top, right, bottom]


def pixel_bbox_to_pdf_points(bbox_px, scale):
    return [round(float(value) / scale, 3) for value in bbox_px]


def normalize_bbox(bbox, width, height):
    x1, y1, x2, y2 = bbox
    return [
        round(x1 / width, 6),
        round(y1 / height, 6),
        round(x2 / width, 6),
        round(y2 / height, 6),
    ]


def bbox_area(bbox):
    x0, y0, x1, y1 = bbox
    return max(0.0, x1 - x0) * max(0.0, y1 - y0)


def bbox_overlap_ratio(inner_bbox, outer_bbox):
    ix0 = max(inner_bbox[0], outer_bbox[0])
    iy0 = max(inner_bbox[1], outer_bbox[1])
    ix1 = min(inner_bbox[2], outer_bbox[2])
    iy1 = min(inner_bbox[3], outer_bbox[3])
    intersection = bbox_area([ix0, iy0, ix1, iy1])
    area = bbox_area(inner_bbox)
    if area <= 0:
        return 0.0
    return intersection / area


def bbox_intersects(a, b):
    return not (a[2] < b[0] or b[2] < a[0] or a[3] < b[1] or b[3] < a[1])


def pdf_bbox_to_crop_px(bbox_pdf_pt, crop_bbox_pdf_pt, crop_scale):
    crop_x0, crop_y0, _, _ = crop_bbox_pdf_pt
    x0, y0, x1, y1 = bbox_pdf_pt
    return [
        round((x0 - crop_x0) * crop_scale, 2),
        round((y0 - crop_y0) * crop_scale, 2),
        round((x1 - crop_x0) * crop_scale, 2),
        round((y1 - crop_y0) * crop_scale, 2),
    ]


def char_bbox_pdf(char):
    return [
        float(char["x0"]),
        float(char["top"]),
        float(char["x1"]),
        float(char["bottom"]),
    ]


# ─── 벡터 삼각형 감지 ─────────────────────────────────────────────────────────
def points_close(a, b, tol=0.5):
    return abs(float(a[0]) - float(b[0])) <= tol and abs(float(a[1]) - float(b[1])) <= tol


def normalize_curve_points(pts, tol=0.5):
    cleaned = []
    for point in pts:
        if not point or len(point) < 2:
            continue
        p = (float(point[0]), float(point[1]))
        if not cleaned or not points_close(cleaned[-1], p, tol):
            cleaned.append(p)
    if len(cleaned) >= 2 and points_close(cleaned[0], cleaned[-1], tol):
        cleaned = cleaned[:-1]
    unique = []
    for p in cleaned:
        if not any(points_close(p, q, tol) for q in unique):
            unique.append(p)
    return unique


def polygon_area(points):
    if len(points) < 3:
        return 0.0
    area = 0.0
    for idx, (x1, y1) in enumerate(points):
        x2, y2 = points[(idx + 1) % len(points)]
        area += x1 * y2 - x2 * y1
    return abs(area) / 2.0


def bbox_from_points(points):
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    return [min(xs), min(ys), max(xs), max(ys)]


def curve_is_filled(curve):
    fill = curve.get("fill")
    if isinstance(fill, str):
        return fill.strip().lower() in {"1", "true", "yes"}
    return bool(fill)


def detect_page_vector_triangles(page):
    """pdf-oxide extract_paths 기반 삼각형 탐지.

    Args:
        page: (oxide_doc, page_index, page_height) tuple
    """
    oxide_doc, page_index, page_height = page[:3]
    oxide_lock = page[3] if len(page) > 3 else None
    triangles = []

    try:
        if oxide_lock:
            with oxide_lock:
                paths = oxide_doc.extract_paths(page_index)
        else:
            paths = oxide_doc.extract_paths(page_index)
    except Exception:
        paths = []

    for index, path in enumerate(paths):
        ops = path.get("operations", [])

        # move_to 1개 + line_to 2~3개 = 삼각형 3점 (close_path 포함 가능)
        move_ops = [o for o in ops if o.get("op") == "move_to"]
        line_ops = [o for o in ops if o.get("op") == "line_to"]
        if len(move_ops) != 1 or not (2 <= len(line_ops) <= 3):
            continue

        if VECTOR_TRIANGLE_REQUIRE_FILL and not path.get("fill_color"):
            continue

        # 3점 추출 (bottom-origin → top-origin 변환)
        raw_pts = [
            (move_ops[0]["x"], move_ops[0]["y"]),
            (line_ops[0]["x"], line_ops[0]["y"]),
            (line_ops[1]["x"], line_ops[1]["y"]),
        ]
        # y 변환: top_origin_y = page_height - bottom_origin_y
        pts = [(x, page_height - y) for x, y in raw_pts]

        unique_pts = normalize_curve_points(pts, VECTOR_TRIANGLE_POINT_TOLERANCE)
        if len(unique_pts) != 3:
            continue

        bbox_pdf = bbox_from_points(unique_pts)
        width = bbox_pdf[2] - bbox_pdf[0]
        height = bbox_pdf[3] - bbox_pdf[1]
        area = polygon_area(unique_pts)
        if width < VECTOR_TRIANGLE_MIN_SIZE_PT or height < VECTOR_TRIANGLE_MIN_SIZE_PT:
            continue
        if max(width, height) > VECTOR_TRIANGLE_MAX_SIZE_PT:
            continue
        if area < VECTOR_TRIANGLE_MIN_AREA_PT2:
            continue

        triangles.append(
            {
                "object_index": index,
                "bbox_pdf_pt": [round(v, 3) for v in bbox_pdf],
                "points_pdf_pt": [
                    [round(float(x), 3), round(float(y), 3)]
                    for x, y in unique_pts
                ],
                "area_pt2": round(area, 3),
            }
        )
    return triangles


def select_triangles_for_region(page_triangles, region_bbox_pdf_pt, crop_scale):
    selected = []
    for triangle in page_triangles:
        bbox_pdf = triangle["bbox_pdf_pt"]
        if not bbox_intersects(bbox_pdf, region_bbox_pdf_pt):
            continue
        item = dict(triangle)
        item["bbox_region_px"] = pdf_bbox_to_crop_px(bbox_pdf, region_bbox_pdf_pt, crop_scale)
        selected.append(item)
    return selected


def point_in_triangle_strict(point, triangle_points, eps=1e-6):
    if len(triangle_points) != 3:
        return False
    px, py = point
    (x1, y1), (x2, y2), (x3, y3) = triangle_points
    denom = ((y2 - y3) * (x1 - x3)) + ((x3 - x2) * (y1 - y3))
    if abs(denom) <= eps:
        return False
    a = (((y2 - y3) * (px - x3)) + ((x3 - x2) * (py - y3))) / denom
    b = (((y3 - y1) * (px - x3)) + ((x1 - x3) * (py - y3))) / denom
    c = 1.0 - a - b
    return a > eps and b > eps and c > eps


def char_fully_inside_triangle(char, triangle):
    """Check if char center point is inside the triangle."""
    points = triangle.get("points_pdf_pt") or []
    if len(points) != 3:
        return False
    x0, y0, x1, y1 = char_bbox_pdf(char)
    center = ((x0 + x1) / 2, (y0 + y1) / 2)
    return point_in_triangle_strict(center, points)


def char_inside_triangles(char, triangles):
    if not triangles:
        return None
    for triangle in triangles:
        if char_fully_inside_triangle(char, triangle):
            return triangle
    return None


# ─── 단어 추출/merge/보정 ─────────────────────────────────────────────────────


def word_y_center(word):
    bbox = word.get("bbox_region_px", [0, 0, 0, 0])
    return (float(bbox[1]) + float(bbox[3])) / 2


def word_height(word):
    bbox = word.get("bbox_region_px", [0, 0, 0, 0])
    return max(0.0, float(bbox[3]) - float(bbox[1]))


def word_width(word):
    bbox = word.get("bbox_region_px", [0, 0, 0, 0])
    return max(0.0, float(bbox[2]) - float(bbox[0]))


def word_char_width(word):
    text_len = max(1, len(str(word.get("text", "")).strip()))
    return word_width(word) / text_len


def union_word_bbox(words, key):
    bboxes = [word.get(key, []) for word in words if len(word.get(key, [])) == 4]
    if not bboxes:
        return None
    return [
        round(min(float(bbox[0]) for bbox in bboxes), 3),
        round(min(float(bbox[1]) for bbox in bboxes), 3),
        round(max(float(bbox[2]) for bbox in bboxes), 3),
        round(max(float(bbox[3]) for bbox in bboxes), 3),
    ]


def merge_word_pair(left, right):
    return {
        "text": str(left.get("text", "")) + str(right.get("text", "")),
        "bbox_region_px": union_word_bbox([left, right], "bbox_region_px"),
        "bbox_pdf_pt": union_word_bbox([left, right], "bbox_pdf_pt"),
    }


def should_merge_word_fragments(left, right):
    left_bbox = left.get("bbox_region_px", [0, 0, 0, 0])
    right_bbox = right.get("bbox_region_px", [0, 0, 0, 0])
    gap = float(right_bbox[0]) - float(left_bbox[2])
    char_width = (word_char_width(left) + word_char_width(right)) / 2
    gap_limit = min(
        MERGE_FRAGMENT_MAX_GAP_PX,
        max(MERGE_FRAGMENT_MIN_GAP_PX, char_width * MERGE_FRAGMENT_CHAR_WIDTH_RATIO),
    )
    return gap <= gap_limit


def line_y_tolerance(words, min_px=5.0, height_ratio=0.8):
    heights = [word_height(word) for word in words if word_height(word) > 0]
    return max(min_px, (sum(heights) / len(heights)) * height_ratio) if heights else min_px


def group_words_by_line(words, y_tolerance=None):
    if not words:
        return []
    if y_tolerance is None:
        y_tolerance = line_y_tolerance(words)
    lines = []
    for word in sorted(words, key=lambda item: (item["bbox_region_px"][1], item["bbox_region_px"][0])):
        y_center = word_y_center(word)
        matched_line = None
        for line in lines:
            if abs(line["_y_center"] - y_center) <= y_tolerance:
                matched_line = line
                break
        if matched_line is None:
            matched_line = {"_y_center": y_center, "words": []}
            lines.append(matched_line)
        matched_line["words"].append(word)
        count = len(matched_line["words"])
        matched_line["_y_center"] = (
            (matched_line["_y_center"] * (count - 1)) + y_center
        ) / count
    return sorted(lines, key=lambda line: line["_y_center"])


def merge_close_word_fragments(words):
    merged_words = []
    for line in group_words_by_line(words):
        current = None
        line_words = sorted(line["words"], key=lambda item: item["bbox_region_px"][0])
        for word in line_words:
            if current is not None and should_merge_word_fragments(current, word):
                current = merge_word_pair(current, word)
            else:
                if current is not None:
                    merged_words.append(current)
                current = word
        if current is not None:
            merged_words.append(current)
    return sorted(merged_words, key=lambda item: (item["bbox_region_px"][1], item["bbox_region_px"][0]))


def extend_boundary_words(words, page_chars, region_bbox_pdf_pt, crop_scale, region_triangles=None):
    """Extend words that are cut off at the region boundary."""
    if not words:
        return words

    region_x1 = region_bbox_pdf_pt[2]
    margin = BOUNDARY_MARGIN_PT
    gap_threshold = BOUNDARY_GAP_THRESHOLD_PT

    lines = {}
    for word in words:
        bbox = word["bbox_pdf_pt"]
        y_center = (bbox[1] + bbox[3]) / 2
        matched_key = None
        for key in lines:
            if abs(key - y_center) < 5.0:
                matched_key = key
                break
        if matched_key is None:
            matched_key = y_center
            lines[matched_key] = []
        lines[matched_key].append(word)

    for key in lines:
        lines[key].sort(key=lambda w: w["bbox_pdf_pt"][0])

    for key, line_words in lines.items():
        for i, word in enumerate(line_words):
            bbox = word["bbox_pdf_pt"]
            word_x1 = bbox[2]
            word_y0 = bbox[1]
            word_y1 = bbox[3]

            if word_x1 < region_x1 - margin:
                continue

            if i > 0:
                prev_x1 = line_words[i - 1]["bbox_pdf_pt"][2]
                gap = bbox[0] - prev_x1
                if gap > gap_threshold:
                    continue

            extend_chars = []
            for char in page_chars:
                cx0 = float(char["x0"])
                cy0 = float(char["top"])
                cy1 = float(char["bottom"])
                char_text = str(char.get("text", "")).strip()
                if not char_text:
                    continue
                if cx0 < word_x1 - 1:
                    continue
                if cx0 > region_x1 + 50:
                    continue
                if abs((cy0 + cy1) / 2 - (word_y0 + word_y1) / 2) > 3:
                    continue
                if region_triangles and char_inside_triangles(char, region_triangles):
                    continue
                extend_chars.append(char)

            if not extend_chars:
                continue

            extend_chars.sort(key=lambda c: float(c["x0"]))
            extension_text = ""
            last_x1 = word_x1
            extended_x1 = word_x1
            for char in extend_chars:
                cx0 = float(char["x0"])
                cx1 = float(char["x1"])
                if cx0 - last_x1 > 2.0:
                    break
                if char.get("text", "").strip() == "":
                    break
                extension_text += char["text"]
                last_x1 = cx1
                extended_x1 = cx1

            if extension_text:
                word["text"] = word["text"] + extension_text
                word["bbox_pdf_pt"][2] = round(extended_x1, 3)
                word["bbox_region_px"][2] = round((extended_x1 - region_bbox_pdf_pt[0]) * crop_scale, 2)

    return words


def filter_boundary_words(words, region_bbox_pdf_pt):
    """Remove words that are near the region boundary AND far from their neighbor."""
    if not words:
        return words, []

    region_x0, region_y0, region_x1, region_y1 = region_bbox_pdf_pt
    margin = BOUNDARY_MARGIN_PT
    gap_threshold = BOUNDARY_GAP_THRESHOLD_PT

    lines = {}
    for word in words:
        bbox = word["bbox_pdf_pt"]
        y_center = (bbox[1] + bbox[3]) / 2
        matched_key = None
        for key in lines:
            if abs(key - y_center) < 5.0:
                matched_key = key
                break
        if matched_key is None:
            matched_key = y_center
            lines[matched_key] = []
        lines[matched_key].append(word)

    for key in lines:
        lines[key].sort(key=lambda w: w["bbox_pdf_pt"][0])

    keep = set(id(w) for w in words)
    removed_boundary_words = []
    for key, line_words in lines.items():
        for i, word in enumerate(line_words):
            bbox = word["bbox_pdf_pt"]
            word_x0 = bbox[0]
            word_x1 = bbox[2]
            word_y0 = bbox[1]
            word_y1 = bbox[3]

            near_right = word_x0 > region_x1 - margin
            near_left = word_x1 < region_x0 + margin
            near_top = word_y1 < region_y0 + margin
            near_bottom = word_y0 > region_y1 - margin

            if not (near_right or near_left or near_top or near_bottom):
                continue

            if near_right and i > 0:
                prev_x1 = line_words[i - 1]["bbox_pdf_pt"][2]
                gap = word_x0 - prev_x1
                if gap > gap_threshold:
                    keep.discard(id(word))
                    removed_boundary_words.append(word)
                    continue

            if near_left and i < len(line_words) - 1:
                next_x0 = line_words[i + 1]["bbox_pdf_pt"][0]
                gap = next_x0 - word_x1
                if gap > gap_threshold:
                    keep.discard(id(word))
                    removed_boundary_words.append(word)
                    continue

    return [w for w in words if id(w) in keep], removed_boundary_words


# ─── 메인 추출 함수 ───────────────────────────────────────────────────────────
def extract_pdf_words_in_region(
    page,
    region_bbox_pdf_pt,
    crop_scale,
    min_overlap=None,
    max_words=None,
    region_triangles=None,
):
    """pdf-oxide 기반 단어 추출.

    Args:
        page: (oxide_doc, page_index, page_height) tuple
        region_bbox_pdf_pt: [x0, top, x1, bottom] in pdfplumber coordinates (top-origin)
        crop_scale: CROP_DPI / 72.0
        region_triangles: 삼각형 목록 (bbox_pdf_pt in top-origin)
    """
    if min_overlap is None:
        min_overlap = TEXT_MIN_OVERLAP
    if max_words is None:
        max_words = MAX_PDF_WORDS

    oxide_doc, page_index, page_height = page[:3]
    oxide_lock = page[3] if len(page) > 3 else None

    # 회전 감지
    if oxide_lock:
        with oxide_lock:
            rotation = oxide_doc.page_rotation(page_index)
            page_info = oxide_doc.extract_page_text(page_index)
    else:
        rotation = oxide_doc.page_rotation(page_index)
        page_info = oxide_doc.extract_page_text(page_index)
    page_width = page_info["page_width"]

    # pdf-oxide로 단어 추출
    if oxide_lock:
        with oxide_lock:
            raw_words = oxide_doc.extract_words(page_index, profile=_CONSERVATIVE_PROFILE)
    else:
        raw_words = oxide_doc.extract_words(page_index, profile=_CONSERVATIVE_PROFILE)

    # 좌표 변환: pdf-oxide (x, y, w, h) → pdfplumber (x0, top, x1, bottom)
    # rotation=90: oxide bbox에 이미 회전 반영됨. 추가 회전 불필요.
    #   target_x0 = x
    #   target_x1 = x + width
    #   target_bottom = oxide_page_width - y - height
    #   top은 정확하지 않으므로 bottom 기준으로 추정 (top = bottom - font_size 수준)
    # rotation=0: 표준 bottom-origin → top-origin 변환
    #   target_x0 = x
    #   target_x1 = x + width
    #   target_top = page_height - y - height
    #   target_bottom = page_height - y

    region_x0, region_top, region_x1, region_bottom = region_bbox_pdf_pt

    # 삼각형 마커 안의 단독 문자 제거
    removed_triangle_chars = []
    extracted = []

    for word in raw_words:
        text = str(word.text).strip()
        if not text:
            continue

        # bbox 변환: oxide (x, y, w, h) → pdfplumber (x0, top, x1, bottom)
        ox, oy, ow, oh = word.bbox

        if rotation == 90:
            # rotation=90: swap(x,y) + swap(w,h)
            # plumber_x0=oy, plumber_top=ox-oh, plumber_x1=oy+ow, plumber_bot=ox
            word_x0 = oy
            word_x1 = oy + ow
            word_top = ox - oh
            word_bottom = ox
        elif rotation == 270:
            word_x0 = ox
            word_x1 = ox + ow
            word_bottom = oy + oh
            font_h = getattr(word, 'font_size', oh) or oh
            word_top = word_bottom - min(font_h, oh)
        else:
            # rotation=0: 표준 변환
            word_x0 = ox
            word_x1 = ox + ow
            word_top = page_height - oy - oh
            word_bottom = page_height - oy

        word_bbox_pdf = [word_x0, word_top, word_x1, word_bottom]

        # 중심점 기반 clip
        word_cx = (word_x0 + word_x1) / 2
        word_cy = (word_top + word_bottom) / 2
        if not (region_x0 <= word_cx <= region_x1 and region_top <= word_cy <= region_bottom):
            continue

        # 삼각형 필터: 단독 1~2글자가 삼각형 안에 있으면 제거
        if region_triangles and len(text) <= 2:
            matched_triangle = None
            for triangle in region_triangles:
                if point_in_bbox(word_cx, word_cy, triangle["bbox_pdf_pt"],
                                 VECTOR_TRIANGLE_POINT_TOLERANCE + 2.0):
                    matched_triangle = triangle
                    break
            if matched_triangle:
                removed_triangle_chars.append({
                    "text": text,
                    "bbox_region_px": pdf_bbox_to_crop_px(word_bbox_pdf, region_bbox_pdf_pt, crop_scale),
                    "bbox_pdf_pt": [round(v, 3) for v in word_bbox_pdf],
                    "matched_triangle_bbox_pdf_pt": matched_triangle["bbox_pdf_pt"],
                    "matched_triangle_bbox_region_px": matched_triangle.get("bbox_region_px"),
                })
                continue

        word_bbox_pdf_rounded = [round(v, 3) for v in word_bbox_pdf]
        extracted.append({
            "text": text,
            "bbox_region_px": pdf_bbox_to_crop_px(word_bbox_pdf, region_bbox_pdf_pt, crop_scale),
            "bbox_pdf_pt": word_bbox_pdf_rounded,
            "bbox_normalized": [
                round(word_bbox_pdf_rounded[0] / page_width, 6),
                round(word_bbox_pdf_rounded[1] / page_height, 6),
                round(word_bbox_pdf_rounded[2] / page_width, 6),
                round(word_bbox_pdf_rounded[3] / page_height, 6),
            ],
        })

    extracted.sort(key=lambda item: (item["bbox_region_px"][1], item["bbox_region_px"][0]))

    removed_boundary_words = []  # word_grouper가 이미 boundary 처리함

    if max_words and len(extracted) > max_words:
        return extracted[:max_words], removed_triangle_chars, removed_boundary_words
    return extracted, removed_triangle_chars, removed_boundary_words


# ─── Layout detector 초기화 ───────────────────────────────────────────────────
def init_layout_detector(model_dir, device="gpu:0"):
    """Initialize layout detection model."""
    from paddleocr import LayoutDetection

    detector = LayoutDetection(
        model_name=LAYOUT_MODEL_NAME,
        model_dir=model_dir,
        device=device,
    )
    return detector


# ─── 공유 OCR 싱글턴 ──────────────────────────────────────────────────────────
_shared_ocr_instance = None

def get_ocr():
    """PaddleOCR 공유 싱글턴 — 모든 모듈에서 재사용. 모델 로딩 1회만."""
    global _shared_ocr_instance
    if _shared_ocr_instance is None:
        from paddleocr import PaddleOCR
        _shared_ocr_instance = PaddleOCR(use_angle_cls=False, lang="en")
    return _shared_ocr_instance


def is_vector_broken(words, strict=True):
    """
    벡터 텍스트가 없거나 손상되었는지 판단.
 
    Returns:
        (broken: bool, reason: str)
 
    판단 순서:
        1. words가 없음 → 스캔본/이미지 PDF
        2. 텍스트가 전부 공백 → 추출 실패
        3. words < 3개 → 거의 비어있음
        4. hard bad char 1개 이상 → 확실히 깨짐
        5. bad category / format / private-use / noncharacter → 깨짐
        6. 허용 안 된 문자 비율 초과 → 깨짐
        7. 단독 한글/한자 토큰이 많음 → 폰트 매핑 깨짐 의심
    """
    import unicodedata
 
    # ─── 내부 유틸 ─────────────────────────────────────────────────────────────
    def is_noncharacter(ch):
        cp = ord(ch)
 
        # Unicode noncharacters
        if 0xFDD0 <= cp <= 0xFDEF:
            return True
 
        if cp <= 0x10FFFF and (cp & 0xFFFE) == 0xFFFE:
            return True
 
        return False
 
    def is_hangul_syllable(ch):
        cp = ord(ch)
        return 0xAC00 <= cp <= 0xD7A3
 
    def is_cjk_ideograph(ch):
        cp = ord(ch)
 
        # CJK Unified Ideographs
        if 0x4E00 <= cp <= 0x9FFF:
            return True
 
        # CJK Extension A
        if 0x3400 <= cp <= 0x4DBF:
            return True
 
        # CJK Compatibility Ideographs
        if 0xF900 <= cp <= 0xFAFF:
            return True
 
        return False
 
    def is_single_hangul_or_cjk_token(token):
        token = str(token).strip()
        if len(token) != 1:
            return False
 
        ch = token[0]
        return is_hangul_syllable(ch) or is_cjk_ideograph(ch)
 
    def safe_char_name(ch):
        return unicodedata.name(ch, "UNKNOWN")
 
    # ─── 1. 단어 없음 ─────────────────────────────────────────────────────────
    if not words:
        return True, "no_words"
 
    # token 단위 보존용
    tokens = [str(w.get("text", "")).strip() for w in words]
    tokens = [t for t in tokens if t]
 
    # 문자 검사/비율 계산용
    # 여기서는 기존처럼 붙여도 됨. 단독 한글/한자는 아래에서 token 기준으로 따로 봄.
    all_text = "".join(tokens)
 
    # ─── 2. 텍스트 전부 공백 ──────────────────────────────────────────────────
    if not all_text.strip():
        return True, "empty_text"
 
    # ─── 3. 단어 3개 미만 ─────────────────────────────────────────────────────
    # strict=True면 작은 crop도 fallback시키는 보수적 기준
    if strict and len(tokens) < 3:
        return True, "too_few_words (%d)" % len(tokens)
 
    # ─── 4. Hard bad chars ────────────────────────────────────────────────────
    HARD_BAD_CHARS = {
        "\uFFFD",  # � replacement character
        "\uFFFC",  # object replacement character
        "\u0000",  # NULL

        # invisible / formatting artifact
        "\uFEFF",  # BOM
        "\u200B",  # zero width space
        "\u200C",  # zero width non-joiner
        "\u200D",  # zero width joiner
        "\u2060",  # word joiner
 
        # bidi control chars
        "\u202A", "\u202B", "\u202C", "\u202D", "\u202E",
        "\u2066", "\u2067", "\u2068", "\u2069",
    }
 
    hard_bad_found = [c for c in all_text if c in HARD_BAD_CHARS]
    if hard_bad_found:
        sample = "".join(hard_bad_found[:5])
        return True, "hard_bad_char (%d, sample=%s)" % (
            len(hard_bad_found),
            repr(sample),
        )
 
    # ─── 5. Bad Unicode category ──────────────────────────────────────────────
    # Cs: surrogate
    # Co: private use area
    # Cn: unassigned
    # Cf: format character. strict 기준에서는 대부분 PDF 추출 artifact로 봄.
    BAD_CATEGORIES = {"Cs", "Co", "Cn"}
 
    for c in all_text:
        cat = unicodedata.category(c)
 
        if cat in BAD_CATEGORIES:
            return True, "bad_category (%s: U+%04X, %s)" % (
                cat,
                ord(c),
                safe_char_name(c),
            )
 
        if cat == "Cc" and c not in "\n\r\t":
            return True, "control_char (U+%04X, %s)" % (
                ord(c),
                safe_char_name(c),
            )
 
        if strict and cat == "Cf":
            return True, "format_char (U+%04X, %s)" % (
                ord(c),
                safe_char_name(c),
            )
 
        if is_noncharacter(c):
            return True, "noncharacter (U+%04X)" % ord(c)
 
    # ─── 6. 허용 안 된 문자 비율 검사 ────────────────────────────────────────
    # category만으로 너무 넓게 허용하지 않고,
    # 도면에서 정상적으로 나올 법한 기호만 직접 허용.
    ALLOWED_CATEGORIES = {
        "Lu", "Ll", "Lt", "Lm", "Lo",        # 문자
        "Nd", "Nl", "No",                    # 숫자
        "Zs",                                 # 일반 공백
        "Pd",                                 # dash
        "Po", "Ps", "Pe", "Pi", "Pf", "Pc",  # 구두점/괄호/connector
        "Sc",                                 # 화폐 기호
    }
 
    # 도면/titleblock에서 정상으로 볼 수 있는 symbol류.
    # 필요하면 운영하면서 여기에 하나씩 추가.
    ALLOWED_SYMBOL_CHARS = set(
        "°℃℉©®™"
        "±×÷=<>~"
        "→←↑↓"
        "⌀ØøΦφΔδ"
        "○●△▲▽▼"
    )
 
    bad_count = 0
    bad_sample = []
 
    for c in all_text:
        cat = unicodedata.category(c)
 
        if c in ALLOWED_SYMBOL_CHARS:
            continue
 
        if cat in ALLOWED_CATEGORIES:
            continue
 
        # So, Sm 등은 여기로 들어옴.
        # strict=True면 weird 문자 조금만 있어도 fallback되도록 낮은 threshold 사용.
        bad_count += 1
        if len(bad_sample) < 10:
            bad_sample.append(c)
 
    bad_ratio = bad_count / max(1, len(all_text))
 
    bad_ratio_threshold = 0.02
    if strict:
        # "조금이라도 깨지면 fallback" 목적이면 1% 추천.
        bad_ratio_threshold = 0.01
 
    if bad_ratio > bad_ratio_threshold:
        return True, "bad_char_ratio (%.2f%%, count=%d, sample=%s)" % (
            bad_ratio * 100,
            bad_count,
            repr("".join(bad_sample)),
        )
 
    # ─── 6b. 단어 분리 실패 감지 (OCR 레이어 spacing 불량) ────────────────────
    # 하나라도 20자 이상인 토큰이 있으면 단어 분리가 안 된 것으로 판단
    long_tokens = [t for t in tokens if len(t) >= 20 and t.isascii() and not t.startswith("http") and not any(c in t for c in "(),/-")]
    if long_tokens:
        return True, "words_not_separated (%d tokens, sample=%s)" % (
            len(long_tokens), repr(long_tokens[0][:30]))

    # ─── 6c. 의미 없는 짧은 토큰 비율 감지 (벡터 조각남) ─────────────────────
    # 길이 1~2인 토큰이 전체의 40% 이상이면 벡터가 깨져서 조각난 것
    if len(tokens) >= 5:
        short_fragments = [t for t in tokens if len(t) <= 2 and not re.match(r"^\d+\.$", t)]
        short_ratio = len(short_fragments) / len(tokens)
        if short_ratio >= 0.4:
            return True, "fragmented_words (%.0f%% short, sample=%s)" % (
                short_ratio * 100, repr(short_fragments[:5]))

    # ─── 6c-2. y좌표 flat 감지 (oxide 좌표 파싱 실패) ────────────────────────
    if len(words) >= 10:
        unique_ys = set(round(w.get("bbox_pdf_pt", [0,0,0,0])[1], 0) for w in words if w.get("bbox_pdf_pt"))
        if len(unique_ys) / len(words) < 0.1:
            return True, "y_flat (%d words, %d unique_y, ratio=%.0f%%)" % (len(words), len(unique_ys), len(unique_ys)/len(words)*100)

    # ─── 6d. 글자당 폭(char width) 일관성 검사 ───────────────────────────────
    # 정상 벡터: 같은 폰트라 글자당 폭이 일정 (CV < 0.3)
    # 스캔본 OCR: 인식 단위가 엉뚱해서 글자당 폭이 들쭉날쭉 (CV > 0.45)
    char_widths = []
    for i, t in enumerate(tokens):
        if len(t) < 2:
            continue
        w = words[i] if i < len(words) else None
        if w is None:
            continue
        bbox = w.get("bbox_pdf_pt") or w.get("bbox_region_px")
        if bbox and len(bbox) >= 4:
            width = bbox[2] - bbox[0]
            if width > 0:
                char_widths.append(width / len(t))

    if len(char_widths) >= 5:
        import numpy as _np
        _cw = _np.array(char_widths)
        _cw_cv = float(_cw.std() / _cw.mean()) if _cw.mean() > 0 else 0.0
        if _cw_cv > 0.45:
            return True, "char_width_inconsistent (CV=%.3f, n=%d)" % (_cw_cv, len(char_widths))

    # ─── 7. 단독 한글/한자 토큰 검사 ─────────────────────────────────────────
    # 기존 all_text 기반 정규식은 words를 붙여버려서 단독 토큰을 놓칠 수 있음.
    # 따라서 반드시 token 기준으로 검사.
    single_cjk_tokens = [t for t in tokens if is_single_hangul_or_cjk_token(t)]
    single_cjk_count = len(single_cjk_tokens)
    single_cjk_ratio = single_cjk_count / max(1, len(tokens))
 
    if strict:
        min_single_cjk_count = 5
        min_single_cjk_ratio = 0.15
    else:
        min_single_cjk_count = 8
        min_single_cjk_ratio = 0.25
 
    if (
        single_cjk_count >= min_single_cjk_count
        or single_cjk_ratio >= min_single_cjk_ratio
    ):
        return True, "scattered_cjk_tokens (%d, ratio=%.1f%%, sample=%s)" % (
            single_cjk_count,
            single_cjk_ratio * 100,
            repr(" ".join(single_cjk_tokens[:10])),
        )

    # ─── 8. alpha_ratio: 영문 알파벳이 너무 적으면 깨진 것 ───────────────────
    alpha_count = sum(1 for c in all_text if c.isalpha())
    alpha_ratio = alpha_count / max(1, len(all_text))
    if alpha_ratio < 0.1:
        return True, "low_alpha_ratio (%.1f%%)" % (alpha_ratio * 100)

    return False, "ok"


def join_word_text(words):
    """Join word dicts into a single text string with smart spacing."""
    text = ""
    no_space_before = {".", ",", ":", ";", ")", "]", "}"}
    no_space_after = {"(", "[", "{"}
    for word in words:
        token = str(word.get("text", "")).strip()
        if not token:
            continue
        if not text or token in no_space_before or text[-1] in no_space_after:
            text += token
        else:
            text += " " + token
    return text
