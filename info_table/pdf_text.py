"""
titleblock_pdf_text.py - PDF word extraction and vector triangle filtering.

Extracts text words from PDF pages within crop regions, groups them into lines,
and filters out single-character revision marker tokens found inside filled
vector triangle shapes.
"""
import logging
import re

from .geometry import (
    bbox_area,
    bbox_center,
    bbox_intersects,
    bbox_overlap_ratio,
    pdf_bbox_to_crop_px,
    point_in_bbox,
)

log = logging.getLogger(__name__)


def extract_pdf_words_in_crop(page, crop_bbox_pdf_pt, crop_scale, min_overlap, max_words):
    from pdf_oxide import ExtractionProfile
    oxide_doc, page_index, page_height = page[:3]
    page_info = oxide_doc.extract_page_text(page_index)
    page_width = page_info["page_width"]
    rotation = oxide_doc.page_rotation(page_index)
    profile = ExtractionProfile.conservative()
    raw_words = oxide_doc.extract_words(page_index, profile=profile)
    words = []
    for w in raw_words:
        ox, oy, ow, oh = w.bbox
        if rotation == 90:
            x0, top, x1, bottom = oy, ox - oh, oy + ow, ox
        else:
            x0, top, x1, bottom = ox, page_height - oy - oh, ox + ow, page_height - oy
        words.append({"text": w.text, "x0": x0, "top": top, "x1": x1, "bottom": bottom})
    extracted = []
    for word in words:
        text = str(word.get("text", "")).strip()
        if not text:
            continue
        word_bbox_pdf = [
            float(word["x0"]),
            float(word["top"]),
            float(word["x1"]),
            float(word["bottom"]),
        ]
        if bbox_overlap_ratio(word_bbox_pdf, crop_bbox_pdf_pt) < min_overlap:
            continue
        word_bbox_pdf_rounded = [round(value, 3) for value in word_bbox_pdf]
        extracted.append(
            {
                "text": text,
                "bbox_crop_px": pdf_bbox_to_crop_px(
                    word_bbox_pdf,
                    crop_bbox_pdf_pt,
                    crop_scale,
                ),
                "bbox_pdf_pt": word_bbox_pdf_rounded,
                "bbox_normalized": [
                    round(word_bbox_pdf_rounded[0] / page_width, 6),
                    round(word_bbox_pdf_rounded[1] / page_height, 6),
                    round(word_bbox_pdf_rounded[2] / page_width, 6),
                    round(word_bbox_pdf_rounded[3] / page_height, 6),
                ],
            }
        )
    extracted.sort(key=lambda item: (item["bbox_crop_px"][1], item["bbox_crop_px"][0]))
    if max_words and len(extracted) > max_words:
        return extracted[:max_words]
    return extracted


def group_words_into_lines(words, y_tolerance_px, max_lines):
    lines = []
    for word in words:
        bbox = word["bbox_crop_px"]
        y_center = (bbox[1] + bbox[3]) / 2
        matched_line = None
        for line in lines:
            if abs(line["_y_center"] - y_center) <= y_tolerance_px:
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
    output = []
    for line in lines:
        line_words = sorted(line["words"], key=lambda item: item["bbox_crop_px"][0])
        xs0 = [item["bbox_crop_px"][0] for item in line_words]
        ys0 = [item["bbox_crop_px"][1] for item in line_words]
        xs1 = [item["bbox_crop_px"][2] for item in line_words]
        ys1 = [item["bbox_crop_px"][3] for item in line_words]
        output.append(
            {
                "text": " ".join(item["text"] for item in line_words),
                "bbox_crop_px": [
                    round(min(xs0), 2),
                    round(min(ys0), 2),
                    round(max(xs1), 2),
                    round(max(ys1), 2),
                ],
            }
        )
    output.sort(key=lambda item: (item["bbox_crop_px"][1], item["bbox_crop_px"][0]))
    if max_lines and len(output) > max_lines:
        return output[:max_lines]
    return output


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


def color_values(value):
    if value is None:
        return ()
    if isinstance(value, (int, float)):
        return (float(value),)
    try:
        return tuple(float(v) for v in value)
    except TypeError:
        return ()


def is_red_color(value):
    vals = color_values(value)
    if len(vals) < 3:
        return False
    r, g, b = vals[:3]
    if max(r, g, b) > 1.0:
        r, g, b = r / 255.0, g / 255.0, b / 255.0
    return r >= 0.45 and r > g * 1.25 and r > b * 1.25 and (r - g) > 0.15 and (r - b) > 0.15


def curve_is_filled(curve):
    fill = curve.get("fill")
    if isinstance(fill, str):
        return fill.strip().lower() in {"1", "true", "yes"}
    return bool(fill)


def curve_is_red(curve):
    return is_red_color(curve.get("non_stroking_color")) or is_red_color(curve.get("stroking_color"))


def detect_page_vector_triangles(page, args):
    """
    Detect small triangle-like vector objects once per PDF page.
    pdfplumber may represent a closed triangle as pts=4 because the first point is repeated.
    Returned bboxes are in PDF point coordinates.
    """
    triangles = []
    try:
        curves = getattr(page, "curves", []) or []
    except Exception:
        curves = []
    require_fill = not args.no_vector_triangle_require_fill
    for index, curve in enumerate(curves):
        pts = curve.get("pts") or []
        if len(pts) < 3:
            continue
        if require_fill and not curve_is_filled(curve):
            continue
        if args.vector_triangle_require_red and not curve_is_red(curve):
            continue
        unique_pts = normalize_curve_points(pts, args.vector_triangle_point_tolerance)
        if len(unique_pts) != 3:
            continue
        bbox_pdf = bbox_from_points(unique_pts)
        width = bbox_pdf[2] - bbox_pdf[0]
        height = bbox_pdf[3] - bbox_pdf[1]
        area = polygon_area(unique_pts)
        if width < args.vector_triangle_min_size_pt or height < args.vector_triangle_min_size_pt:
            continue
        if max(width, height) > args.vector_triangle_max_size_pt:
            continue
        if area < args.vector_triangle_min_area_pt2:
            continue
        triangles.append({
            "object_index": index,
            "bbox_pdf_pt": [round(v, 3) for v in bbox_pdf],
            "pts_count": len(pts),
            "unique_pts_count": len(unique_pts),
            "fill": curve.get("fill"),
            "stroking_color": curve.get("stroking_color"),
            "non_stroking_color": curve.get("non_stroking_color"),
            "area_pt2": round(area, 3),
        })
    return triangles


def select_triangles_for_crop(page_triangles, crop_bbox_pdf_pt, crop_scale):
    crop_triangles = []
    for triangle in page_triangles:
        bbox_pdf = triangle["bbox_pdf_pt"]
        if not bbox_intersects(bbox_pdf, crop_bbox_pdf_pt):
            continue
        item = dict(triangle)
        item["bbox_crop_px"] = pdf_bbox_to_crop_px(bbox_pdf, crop_bbox_pdf_pt, crop_scale)
        crop_triangles.append(item)
    return crop_triangles


def filter_words_inside_vector_triangles(pdf_words, crop_triangles, args):
    if not crop_triangles:
        return pdf_words, []
    marker_pattern = re.compile(args.vector_triangle_marker_pattern)
    kept_words = []
    removed_words = []
    for word in pdf_words:
        text = str(word.get("text", "")).strip()
        bbox_pdf = word.get("bbox_pdf_pt") or []
        if len(bbox_pdf) != 4 or not marker_pattern.fullmatch(text):
            kept_words.append(word)
            continue
        cx, cy = bbox_center(bbox_pdf)
        matched_triangle = None
        for triangle in crop_triangles:
            if point_in_bbox(cx, cy, triangle["bbox_pdf_pt"], args.vector_triangle_pad_pt):
                matched_triangle = triangle
                break
        if matched_triangle is None:
            kept_words.append(word)
            continue
        removed = dict(word)
        removed["removed_reason"] = "inside_vector_triangle"
        removed["matched_triangle_bbox_pdf_pt"] = matched_triangle["bbox_pdf_pt"]
        removed["matched_triangle_bbox_crop_px"] = matched_triangle.get("bbox_crop_px")
        removed_words.append(removed)
    return kept_words, removed_words
