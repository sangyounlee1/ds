"""
titleblock_geometry.py - Bounding box and coordinate utility functions.

Provides geometric helpers for bbox manipulation, coordinate conversion
between pixel and PDF point spaces, overlap calculation, and page rendering.
"""
import json
import logging
import math

import numpy as np

log = logging.getLogger(__name__)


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


def render_page_image(page, dpi):
    from PIL import Image as _PILImage
    import io as _io
    oxide_doc, page_index, page_height = page[:3]
    scale = dpi / 72.0
    png_bytes = oxide_doc.render_page(page_index, int(dpi))
    image = _PILImage.open(_io.BytesIO(png_bytes)).convert("RGB")
    return image, scale


def scale_bbox(bbox, scale):
    return [float(value) * scale for value in bbox]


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


def pdf_bbox_to_crop_px(bbox_pdf_pt, crop_bbox_pdf_pt, crop_scale):
    crop_x0, crop_y0, _, _ = crop_bbox_pdf_pt
    x0, y0, x1, y1 = bbox_pdf_pt
    return [
        round((x0 - crop_x0) * crop_scale, 2),
        round((y0 - crop_y0) * crop_scale, 2),
        round((x1 - crop_x0) * crop_scale, 2),
        round((y1 - crop_y0) * crop_scale, 2),
    ]


def bbox_intersects(a, b):
    return not (a[2] < b[0] or b[2] < a[0] or a[3] < b[1] or b[3] < a[1])


def bbox_center(bbox):
    x0, y0, x1, y1 = bbox
    return (x0 + x1) / 2, (y0 + y1) / 2


def point_in_bbox(x, y, bbox, pad=0.0):
    x0, y0, x1, y1 = bbox
    return (x0 - pad) <= x <= (x1 + pad) and (y0 - pad) <= y <= (y1 + pad)


def fmt_bbox_int(bbox):
    return [int(round(float(v))) for v in bbox]
