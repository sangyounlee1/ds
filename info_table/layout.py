"""
titleblock_layout.py - Layout detection and page crop pipeline.

Handles PaddleOCR layout detection initialization, per-page detection and
cropping pipeline, and model resource cleanup.
"""
import gc
import json
import logging
import re
from collections import Counter

import numpy as np

from .geometry import (
    clamp_crop_bbox,
    get_layout_boxes,
    normalize_bbox,
    pixel_bbox_to_pdf_points,
    render_page_image,
    scale_bbox,
)
from .pdf_text import (
    detect_page_vector_triangles,
    extract_pdf_words_in_crop,
    filter_words_inside_vector_triangles,
    group_words_into_lines,
    select_triangles_for_crop,
)

log = logging.getLogger(__name__)


def norm_label(value):
    return re.sub(r"[^a-z0-9가-힣]+", "_", str(value).strip().casefold()).strip("_")


def init_layout_detector(args):
    from paddleocr import LayoutDetection
    detector = LayoutDetection(
        model_name=args.layout_model_name,
        model_dir=args.layout_model_dir,
        device=args.layout_device,
    )
    target_labels = {norm_label(label) for label in args.target_labels}
    return detector, target_labels


def detect_and_crop_page(args, pdf_path, page, page_number, detector, target_labels):
    """
    One-page pipeline step:
    page render -> layout detection -> target crop in memory -> vector text extraction.
    Returns crop item dicts for this page only.
    """
    crop_items = []
    bbox_scale = args.crop_dpi / args.detect_dpi
    detect_image, detect_scale = render_page_image(page, args.detect_dpi)
    outputs = detector.predict(
        np.asarray(detect_image),
        batch_size=1,
        threshold=args.layout_threshold,
        layout_nms=True,
    )
    boxes = []
    for output in outputs:
        boxes.extend(get_layout_boxes(output))
    label_counts = Counter(str(box.get("label", "")) for box in boxes)
    log.info("page %d labels: %s", page_number, dict(label_counts))
    for bi, box in enumerate(boxes):
        log.info(
            "  box %02d label=%r score=%.3f coord=%s",
            bi,
            box.get("label"),
            float(box.get("score", 0.0)),
            box.get("coordinate"),
        )
    targets = [box for box in boxes if norm_label(box.get("label", "")) in target_labels]
    targets.sort(key=lambda box: (-float(box.get("score", 0.0)), box["coordinate"][1]))
    log.info("page %d: all boxes=%d, target boxes=%d", page_number, len(boxes), len(targets))
    if not targets:
        return crop_items
    if float(args.crop_dpi) == float(args.detect_dpi):
        crop_page_image, crop_scale = detect_image, detect_scale
    else:
        crop_page_image, crop_scale = render_page_image(page, args.crop_dpi)
    page_vector_triangles = []
    if not args.no_pdf_text and not args.no_vector_triangle_filter:
        page_vector_triangles = detect_page_vector_triangles(page, args)
        if page_vector_triangles:
            log.info("page %d vector triangles: %d", page_number, len(page_vector_triangles))
    for target_index, box in enumerate(targets):
        detected_bbox = [round(float(v), 3) for v in box["coordinate"]]
        detected_bbox_crop_px = scale_bbox(detected_bbox, bbox_scale)
        crop_bbox = clamp_crop_bbox(
            detected_bbox_crop_px,
            crop_page_image.width,
            crop_page_image.height,
            args.padding,
        )
        if crop_bbox[2] <= crop_bbox[0] or crop_bbox[3] <= crop_bbox[1]:
            log.warning("invalid bbox skipped: page=%d bbox=%s", page_number, detected_bbox)
            continue
        label = str(box["label"])
        safe_label = re.sub(r"[^A-Za-z0-9_.-]+", "_", label)
        crop_name = f"{pdf_path.stem}_p{page_number:04d}_{safe_label}_{target_index:02d}.png"
        crop_image = crop_page_image.crop(tuple(crop_bbox)).convert("RGB")
        detected_bbox_pdf_pt = pixel_bbox_to_pdf_points(detected_bbox, detect_scale)
        bbox_pdf_pt = pixel_bbox_to_pdf_points(crop_bbox, crop_scale)
        pdf_words = []
        pdf_lines = []
        removed_marker_words = []
        vector_triangle_regions = []
        if not args.no_pdf_text:
            try:
                pdf_words = extract_pdf_words_in_crop(
                    page,
                    bbox_pdf_pt,
                    crop_scale,
                    args.text_min_overlap,
                    args.max_pdf_words,
                )
                if not args.no_vector_triangle_filter:
                    vector_triangle_regions = select_triangles_for_crop(
                        page_vector_triangles,
                        bbox_pdf_pt,
                        crop_scale,
                    )
                    pdf_words, removed_marker_words = filter_words_inside_vector_triangles(
                        pdf_words,
                        vector_triangle_regions,
                        args,
                    )
                    if removed_marker_words:
                        log.info(
                            "page %d crop %d: removed vector triangle marker words=%s",
                            page_number,
                            target_index,
                            [word.get("text") for word in removed_marker_words],
                        )
                pdf_lines = group_words_into_lines(
                    pdf_words,
                    args.line_y_tolerance_px,
                    args.max_pdf_lines,
                )
            except Exception as exc:
                log.warning(
                    "vector text extraction skipped: page=%d crop=%s error=%s",
                    page_number,
                    crop_name,
                    exc,
                )
        log.info(
            "page %d crop %d: vector words=%d lines=%d",
            page_number,
            target_index,
            len(pdf_words),
            len(pdf_lines),
        )
        item = {
            "pdf": str(pdf_path.resolve()),
            "page": page_number,
            "crop_image": crop_name,
            "crop_image_saved": False,
            "_crop_image_pil": crop_image,
            "label": label,
            "detection_score": round(float(box.get("score", 0.0)), 6),
            "detect_dpi": args.detect_dpi,
            "crop_dpi": args.crop_dpi,
            "detect_page_size_px": [detect_image.width, detect_image.height],
            "page_size_px": [crop_page_image.width, crop_page_image.height],
            "detected_bbox_px": detected_bbox,
            "detected_bbox_crop_px": [round(v, 3) for v in detected_bbox_crop_px],
            "crop_bbox_px": crop_bbox,
            "detected_bbox_pdf_pt": detected_bbox_pdf_pt,
            "bbox_pdf_pt": bbox_pdf_pt,
            "bbox_normalized": normalize_bbox(
                crop_bbox,
                crop_page_image.width,
                crop_page_image.height,
            ),
            "pdf_text_coordinate_system": "crop_px",
            "pdf_words_in_crop": pdf_words,
            "pdf_text_lines_in_crop": pdf_lines,
            "removed_marker_words": removed_marker_words,
            "vector_triangle_regions": vector_triangle_regions,
        }
        crop_items.append(item)
    return crop_items


def strip_runtime_fields(item):
    """Remove non-JSON runtime objects such as in-memory PIL images."""
    return {key: value for key, value in item.items() if not key.startswith("_")}


def release_layout_model(detector):
    del detector
    gc.collect()
    try:
        import paddle
        if paddle.device.is_compiled_with_cuda():
            paddle.device.cuda.empty_cache()
    except Exception as exc:
        log.warning("Paddle cache cleanup skipped: %s", exc)
