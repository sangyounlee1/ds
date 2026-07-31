"""Info_Table 추출: 이미지 렌더링 + 벡터 텍스트 + Qwen inference."""

import logging
import re

log = logging.getLogger(__name__)

TARGET_LABELS = ("table_info",)
CSV_FIELDS = ["image", "safety_category", "project_drawing_number", "revision", "title", "raw_answer"]


def extract(page, bbox_coordinate_normalized, page_number, pdf_path, detect_image_size, args=None, processor=None, model=None, plumber_page=None, is_scan=False):
    """
    Entry point: extract titleblock fields via image + vector + Qwen.

    Args:
        page: pdfplumber page object
        bbox_coordinate_normalized: [x0,y0,x1,y1] normalized 0~1 coordinates
        page_number: int
        pdf_path: str or Path
        detect_image_size: (width, height) of detect_dpi image
        args: argparse namespace
        processor: Qwen processor (None for vLLM backend)
        model: Qwen model (None for vLLM backend)
        is_scan: bool - if True, skip vector text extraction (use image only)

    Returns:
        (result_dict, success: bool)
    """
    from ..extract_core import render_page_image
    from .geometry import (
        clamp_crop_bbox,
        pixel_bbox_to_pdf_points,
    )
    from .pdf_text import (
        detect_page_vector_triangles,
        extract_pdf_words_in_crop,
        filter_words_inside_vector_triangles,
        group_words_into_lines,
        select_triangles_for_crop,
    )
    from .inference import infer_one
    from .layout import strip_runtime_fields

    # Render page at crop_dpi for titleblock
    from ..extract_core import TITLEBLOCK_CROP_DPI, SCAN_FALLBACK_DPI
    crop_dpi = TITLEBLOCK_CROP_DPI
    crop_scale = crop_dpi / 72.0

    # bbox_coordinate_normalized → PDF pt → crop px
    oxide_doc, page_index, page_height = page[:3]
    oxide_lock = page[3] if len(page) > 3 else None
    if oxide_lock:
        with oxide_lock:
            page_width = oxide_doc.extract_page_text(page_index)["page_width"]
            rotation = oxide_doc.page_rotation(page_index)
    else:
        page_width = oxide_doc.extract_page_text(page_index)["page_width"]
        rotation = oxide_doc.page_rotation(page_index)

    # rotation 적용: pdfplumber 렌더링 기준 visible 크기
    if rotation in (90, 270):
        visible_w = page_height
        visible_h = page_width
    else:
        visible_w = page_width
        visible_h = page_height

    # Normalized → PDF points (visible 기준)
    detected_bbox_pdf_pt = [
        bbox_coordinate_normalized[0] * visible_w,
        bbox_coordinate_normalized[1] * visible_h,
        bbox_coordinate_normalized[2] * visible_w,
        bbox_coordinate_normalized[3] * visible_h,
    ]

    # PDF points → crop pixels
    detected_bbox_crop_px = [v * crop_scale for v in detected_bbox_pdf_pt]
    detected_bbox_crop_px = [round(v, 3) for v in detected_bbox_crop_px]

    # For metadata: detect-px
    detected_bbox_px = [
        bbox_coordinate_normalized[0] * detect_image_size[0],
        bbox_coordinate_normalized[1] * detect_image_size[1],
        bbox_coordinate_normalized[2] * detect_image_size[0],
        bbox_coordinate_normalized[3] * detect_image_size[1],
    ]
    detected_bbox_px = [round(v, 3) for v in detected_bbox_px]

    # Render crop image
    crop_page_image, crop_scale = render_page_image(page, crop_dpi, plumber_page=plumber_page)

    # Recompute crop px with actual crop_scale from rendered image
    detected_bbox_crop_px = [v * crop_scale for v in detected_bbox_pdf_pt]
    detected_bbox_crop_px = [round(v, 3) for v in detected_bbox_crop_px]

    crop_bbox = clamp_crop_bbox(
        detected_bbox_crop_px,
        crop_page_image.width,
        crop_page_image.height,
        args.padding,
    )
    if crop_bbox[2] <= crop_bbox[0] or crop_bbox[3] <= crop_bbox[1]:
        log.warning("page %d Info_Table: invalid crop_bbox %s (normalized=%s page=%dx%d)",
                    page_number, crop_bbox, bbox_coordinate_normalized,
                    crop_page_image.width, crop_page_image.height)
        return None, False

    # Crop the image
    safe_label = re.sub(r"[^A-Za-z0-9_.-]+", "_", "table_info")
    from pathlib import Path
    crop_name = f"{Path(pdf_path).stem}_p{page_number:04d}_{safe_label}_00.png"
    crop_image = crop_page_image.crop(tuple(crop_bbox)).convert("RGB")

    bbox_pdf_pt = pixel_bbox_to_pdf_points(crop_bbox, crop_scale)

    # Extract vector words using titleblock_pdf_text utilities
    pdf_words = []
    pdf_lines = []
    removed_marker_words = []
    vector_triangle_regions = []
    vector_broken = False
    vector_broken_reason = ""

    if not args.no_pdf_text and not is_scan:
        try:
            pdf_words = extract_pdf_words_in_crop(
                page, bbox_pdf_pt, crop_scale, args.text_min_overlap, args.max_pdf_words,
            )
            if not args.no_vector_triangle_filter:
                page_vector_triangles = detect_page_vector_triangles(plumber_page, args)
                vector_triangle_regions = select_triangles_for_crop(
                    page_vector_triangles, bbox_pdf_pt, crop_scale,
                )
                pdf_words, removed_marker_words = filter_words_inside_vector_triangles(
                    pdf_words, vector_triangle_regions, args,
                )
            pdf_lines = group_words_into_lines(
                pdf_words, args.line_y_tolerance_px, args.max_pdf_lines,
            )
        except Exception as exc:
            log.warning("Info_Table vector text extraction failed: page=%d err=%s", page_number, exc)

    # Check if vector is broken/missing → fallback to image-only
    from ..extract_core import is_vector_broken
    if is_scan:
        vector_broken, vector_broken_reason = True, "scan_page"
    else:
        vector_broken, vector_broken_reason = is_vector_broken(pdf_words)
    if vector_broken:
        if not is_scan:
            log.info("page %d Info_Table: vector broken (%s), using image-only mode", page_number, vector_broken_reason)
        pdf_words = []
        pdf_lines = []

        # Re-render at higher DPI for better image quality (스캔 페이지는 이미 충분한 DPI)
        FALLBACK_CROP_DPI = 200
        if not is_scan and crop_dpi < FALLBACK_CROP_DPI:
            fallback_crop_scale = FALLBACK_CROP_DPI / 72.0
            fallback_bbox_crop_px = [v * fallback_crop_scale for v in detected_bbox_pdf_pt]
            crop_page_image, crop_scale = render_page_image(page, FALLBACK_CROP_DPI, plumber_page=plumber_page)
            crop_bbox = clamp_crop_bbox(
                fallback_bbox_crop_px,
                crop_page_image.width,
                crop_page_image.height,
                args.padding,
            )
            crop_image = crop_page_image.crop(tuple(crop_bbox)).convert("RGB")
            bbox_pdf_pt = pixel_bbox_to_pdf_points(crop_bbox, crop_scale)
            crop_dpi = FALLBACK_CROP_DPI
            log.info("page %d Info_Table: re-rendered at %d dpi for fallback", page_number, FALLBACK_CROP_DPI)

    # Build item dict for inference
    item = {
        "pdf": str(pdf_path),
        "page": page_number,
        "crop_image": crop_name,
        "crop_image_saved": False,
        "_crop_image_pil": crop_image,
        "label": "table_info",
        "crop_dpi": crop_dpi,
        "detect_page_size_px": list(detect_image_size),
        "page_size_px": [crop_page_image.width, crop_page_image.height],
        "detected_bbox_px": detected_bbox_px,
        "detected_bbox_crop_px": [round(v, 3) for v in detected_bbox_crop_px],
        "crop_bbox_px": crop_bbox,
        "detected_bbox_pdf_pt": detected_bbox_pdf_pt,
        "bbox_pdf_pt": bbox_pdf_pt,
        "bbox_normalized": list(bbox_coordinate_normalized),
        "pdf_text_coordinate_system": "crop_px",
        "pdf_words_in_crop": pdf_words,
        "pdf_text_lines_in_crop": pdf_lines,
        "removed_marker_words": removed_marker_words,
        "vector_triangle_regions": vector_triangle_regions,
    }

    # Run Qwen inference
    result = infer_one(item, processor, model, args)
    success = result.get("project_drawing_number") is not None or result.get("title") is not None
    return result, success


def extract_fallback_image(page, bbox_coordinate, page_number, pdf_path, detect_image_size, args,
                           processor=None, model=None):
    """Fallback for scan/broken vector. TODO."""
    pass


def write_csv_rows(writer, results):
    """Write titleblock results to CSV."""
    for result in results:
        writer.writerow(
            {
                "image": result.get("image") or result.get("crop_image"),
                "safety_category": result.get("safety_category"),
                "project_drawing_number": result.get("project_drawing_number"),
                "revision": result.get("revision"),
                "title": result.get("title"),
                "raw_answer": result.get("raw_answer"),
            }
        )
