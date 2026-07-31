"""
postprocess.py — Extract line coordinates from segmentation mask, compute zone bboxes.

Pipeline:
  1. Per-class binary mask → morphology close (class-specific gap bridging)
  2. Connected components → fit_center_line (polyfit regression)
  3. Merge fragments by y-proximity + horizontal gap + slope similarity
  4. Width filter on merged lines
  5. Compute zones between consecutive solid lines
  6. Mark dashed lines within each zone for H/L split
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import List, Optional

import cv2
import numpy as np

log = logging.getLogger(__name__)

# Class indices (must match training)
CLASS_BG = 0
CLASS_SOLID = 1
CLASS_DASHED = 2


# ---------------------------------------------------------------------------
# LineSegment: a single detected line with precise geometry
# ---------------------------------------------------------------------------

@dataclass
class LineSegment:
    """A detected line with start/end points from center-line fitting."""
    line_type: str       # "solid" or "dashed"
    class_id: int

    x1: float
    y1: float
    x2: float
    y2: float

    thickness: float
    pixel_count: int
    source_count: int = 1

    @property
    def center_y(self) -> float:
        return (self.y1 + self.y2) / 2.0

    @property
    def xmin(self) -> float:
        return min(self.x1, self.x2)

    @property
    def xmax(self) -> float:
        return max(self.x1, self.x2)

    @property
    def width(self) -> float:
        return self.xmax - self.xmin

    @property
    def length(self) -> float:
        return float(np.hypot(self.x2 - self.x1, self.y2 - self.y1))

    @property
    def slope(self) -> float:
        dx = self.x2 - self.x1
        if abs(dx) < 1e-6:
            return 999.0
        return (self.y2 - self.y1) / dx

    def y_at(self, x: float) -> float:
        dx = self.x2 - self.x1
        if abs(dx) < 1e-6:
            return self.center_y
        ratio = (x - self.x1) / dx
        return self.y1 + ratio * (self.y2 - self.y1)


# ---------------------------------------------------------------------------
# Zone / ZoneLayout: structured output
# ---------------------------------------------------------------------------

@dataclass
class Zone:
    """A rectangular zone between solid lines (= one stage)."""
    y_min: int
    y_max: int
    x_min: int
    x_max: int
    zone_index: int
    dashed_y: Optional[float] = None
    is_head: bool = False
    is_switch_name: bool = False


@dataclass
class ZoneLayout:
    """Complete layout extracted from one switch image."""
    image_h: int
    image_w: int
    solid_lines: List[LineSegment] = field(default_factory=list)
    dashed_lines: List[LineSegment] = field(default_factory=list)
    zones: List[Zone] = field(default_factory=list)
    head_zone: Optional[Zone] = None
    switch_name_zone: Optional[Zone] = None


# ---------------------------------------------------------------------------
# Center-line fitting
# ---------------------------------------------------------------------------

def fit_center_line(
    xs: np.ndarray,
    ys: np.ndarray,
    line_type: str,
    class_id: int,
) -> LineSegment:
    """
    Fit a center line through mask pixels using linear regression.
    Uses 1%/99% percentile x-positions to avoid edge noise.
    """
    xs = xs.astype(np.float64)
    ys = ys.astype(np.float64)

    x1 = float(np.percentile(xs, 1))
    x2 = float(np.percentile(xs, 99))

    if x2 - x1 < 1:
        x1 = float(xs.min())
        x2 = float(xs.max())

    if len(np.unique(xs)) >= 2:
        slope, intercept = np.polyfit(xs, ys, deg=1)
        y1 = float(slope * x1 + intercept)
        y2 = float(slope * x2 + intercept)

        fitted_y = slope * xs + intercept
        residual = np.abs(ys - fitted_y)
        thickness = max(1.0, float(np.percentile(residual, 90) * 2.0 + 1.0))
    else:
        y1 = float(np.median(ys))
        y2 = y1
        thickness = float(np.max(ys) - np.min(ys) + 1)

    return LineSegment(
        line_type=line_type,
        class_id=class_id,
        x1=x1, y1=y1,
        x2=x2, y2=y2,
        thickness=thickness,
        pixel_count=len(xs),
    )


# ---------------------------------------------------------------------------
# Component extraction
# ---------------------------------------------------------------------------

def extract_line_components(
    label_map: np.ndarray,
    class_id: int,
    line_type: str,
    close_gap_px: int,
    min_length_px: int,
    max_component_height_px: int,
    max_angle_deg: float = 8.0,
    edge_y_min: int = 0,
    edge_y_max: int = 99999,
) -> List[LineSegment]:
    """
    Extract line segments from one class of the mask.

    1. Morphology close (horizontal) to bridge small gaps
    2. Connected components
    3. For each component: fit center line from original mask pixels
    4. Filter by angle, length, shape
    """
    binary = (label_map == class_id).astype(np.uint8)

    if not np.any(binary):
        return []

    # Horizontal close to bridge gaps
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (close_gap_px, 1))
    connected = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

    component_count, component_map, stats, _ = cv2.connectedComponentsWithStats(
        connected, connectivity=8
    )

    segments: List[LineSegment] = []
    max_slope = float(np.tan(np.deg2rad(max_angle_deg)))

    for comp_id in range(1, component_count):
        x, y, width, height, area = stats[comp_id]

        # Too thick — not a line
        if height > max_component_height_px:
            continue

        # Not line-shaped (aspect ratio check)
        if width / max(height, 1) < 3.0:
            continue

        # Edge filter
        cy = y + height / 2.0
        if cy < edge_y_min or cy > edge_y_max:
            continue

        # Get pixels: use ORIGINAL mask pixels only (not morph-generated ones)
        component_roi = (component_map[y:y + height, x:x + width] == comp_id)
        original_roi = binary[y:y + height, x:x + width].astype(bool)
        valid_pixels = component_roi & original_roi

        local_y, local_x = np.where(valid_pixels)

        if len(local_x) < 5:
            continue

        xs = local_x + x
        ys = local_y + y

        segment = fit_center_line(xs, ys, line_type, class_id)

        # Angle filter
        if abs(segment.slope) > max_slope:
            continue

        segments.append(segment)

    return segments


# ---------------------------------------------------------------------------
# Merge fragments
# ---------------------------------------------------------------------------

def horizontal_gap(a: LineSegment, b: LineSegment) -> float:
    """Horizontal gap between two segments. 0 if overlapping."""
    if a.xmax < b.xmin:
        return b.xmin - a.xmax
    if b.xmax < a.xmin:
        return a.xmin - b.xmax
    return 0.0


def merge_two_lines(a: LineSegment, b: LineSegment) -> LineSegment:
    """Merge two line segments into one, weighted by pixel_count."""
    total_weight = a.pixel_count + b.pixel_count
    if total_weight == 0:
        total_weight = 1

    x1 = min(a.xmin, b.xmin)
    x2 = max(a.xmax, b.xmax)

    y1 = (a.y_at(x1) * a.pixel_count + b.y_at(x1) * b.pixel_count) / total_weight
    y2 = (a.y_at(x2) * a.pixel_count + b.y_at(x2) * b.pixel_count) / total_weight

    return LineSegment(
        line_type=a.line_type,
        class_id=a.class_id,
        x1=x1, y1=y1,
        x2=x2, y2=y2,
        thickness=max(a.thickness, b.thickness),
        pixel_count=total_weight,
        source_count=a.source_count + b.source_count,
    )


def merge_line_segments(
    segments: List[LineSegment],
    y_tolerance_px: float,
    max_gap_px: float,
    slope_tolerance: float = 0.03,
) -> List[LineSegment]:
    """Merge fragments at same height, within horizontal gap, similar slope."""
    if not segments:
        return []

    segments = sorted(segments, key=lambda l: (l.center_y, l.xmin))
    merged: List[LineSegment] = []

    for current in segments:
        merge_index = None

        for idx in range(len(merged) - 1, -1, -1):
            prev = merged[idx]

            # Already too far in y
            if current.center_y - prev.center_y > y_tolerance_px:
                break

            y_diff = abs(current.center_y - prev.center_y)
            gap = horizontal_gap(prev, current)
            slope_diff = abs(prev.slope - current.slope)

            if y_diff <= y_tolerance_px and gap <= max_gap_px and slope_diff <= slope_tolerance:
                merge_index = idx
                break

        if merge_index is None:
            merged.append(current)
        else:
            merged[merge_index] = merge_two_lines(merged[merge_index], current)

    return sorted(merged, key=lambda l: (l.center_y, l.xmin))


# ---------------------------------------------------------------------------
# Main extraction pipeline
# ---------------------------------------------------------------------------

def extract_lines_from_mask(
    mask: np.ndarray,
    cfg: dict,
) -> tuple[List[LineSegment], List[LineSegment]]:
    """
    Full pipeline: mask → center-line segments → merge → filter.

    Returns:
        (solid_lines, dashed_lines) sorted by center_y
    """
    img_h, img_w = mask.shape[:2]
    min_length = int(img_w * cfg.get("min_line_width_ratio", 0.15))
    max_height = cfg.get("max_line_height_px", 20)
    edge_ignore = cfg.get("edge_ignore_ratio", 0.03)
    edge_y_min = int(img_h * edge_ignore)
    edge_y_max = int(img_h * (1 - edge_ignore))

    # Class-specific parameters
    close_gap = {
        "solid": cfg.get("solid_morph_kernel", 7),
        "dashed": cfg.get("dashed_morph_kernel", 7),
    }
    max_gap = {
        "solid": cfg.get("solid_max_gap_px", 30),
        "dashed": cfg.get("dashed_max_gap_px", 60),
    }
    y_tolerance = cfg.get("merge_y_threshold", 8)

    solid_lines: List[LineSegment] = []
    dashed_lines: List[LineSegment] = []

    for class_id, line_type in [(CLASS_SOLID, "solid"), (CLASS_DASHED, "dashed")]:
        # Step 1: Extract components with center-line fitting
        segments = extract_line_components(
            label_map=mask,
            class_id=class_id,
            line_type=line_type,
            close_gap_px=close_gap[line_type],
            min_length_px=1,  # no length filter yet — merge first
            max_component_height_px=max_height,
            edge_y_min=edge_y_min,
            edge_y_max=edge_y_max,
        )

        # Step 2: Merge broken fragments
        merged = merge_line_segments(
            segments,
            y_tolerance_px=y_tolerance,
            max_gap_px=max_gap[line_type],
        )

        # Step 3: Length filter on merged results
        for seg in merged:
            if seg.width >= min_length:
                if line_type == "solid":
                    solid_lines.append(seg)
                else:
                    dashed_lines.append(seg)

    solid_lines.sort(key=lambda l: l.center_y)
    dashed_lines.sort(key=lambda l: l.center_y)

    log.info(f"Detected {len(solid_lines)} solid, {len(dashed_lines)} dashed lines")
    return solid_lines, dashed_lines


# ---------------------------------------------------------------------------
# Zone computation
# ---------------------------------------------------------------------------

def compute_zones(
    solid_lines: List[LineSegment],
    dashed_lines: List[LineSegment],
    img_h: int,
    img_w: int,
    cfg: dict,
) -> List[Zone]:
    """
    Compute rectangular zones from solid lines.

    Structure:
      - Stages exist BETWEEN consecutive solid lines
      - Area above first solid = image crop margin (ignored)
      - Area below last solid = switch name text
      - HEAD (if present): first solid line has wider x-range than internal lines
    """
    margin_y = cfg.get("zone_margin_y", 4)
    margin_x = cfg.get("zone_margin_x", 4)

    if not solid_lines:
        return []

    # Zones between consecutive solid lines
    zones: List[Zone] = []
    zone_idx = 0

    for i in range(len(solid_lines) - 1):
        y_start = int(solid_lines[i].center_y)
        y_end = int(solid_lines[i + 1].center_y)

        if y_end - y_start < 10:
            continue

        zone = Zone(
            y_min=max(0, y_start + 1),
            y_max=min(img_h, y_end - 1),
            x_min=0,  # placeholder, set below
            x_max=0,
            zone_index=zone_idx,
        )

        # Dashed line within this zone → H/L split
        for dl in dashed_lines:
            if zone.y_min < dl.center_y < zone.y_max:
                zone.dashed_y = dl.center_y
                break

        zones.append(zone)
        zone_idx += 1

    # SW_NAME zone: below last solid line
    last_solid_y = int(solid_lines[-1].center_y)
    if img_h - last_solid_y > 10:
        sw_zone = Zone(
            y_min=last_solid_y + 1,
            y_max=img_h,
            x_min=0,
            x_max=0,
            zone_index=zone_idx,
            is_switch_name=True,
        )
        zones.append(sw_zone)

    # HEAD detection: first TWO solid lines both have wider x-range than internal lines.
    # HEAD box has top and bottom borders that are both wider than stage dividers.
    # Using both lines makes it robust against revision triangles that may
    # shorten a single line.
    if len(solid_lines) >= 3 and len(zones) >= 1:
        first_solid = solid_lines[0]
        second_solid = solid_lines[1]
        internal_solids = solid_lines[2:]
        if internal_solids:
            median_x_min = float(np.median([s.xmin for s in internal_solids]))
            median_x_max = float(np.median([s.xmax for s in internal_solids]))

            first_wider = (first_solid.xmin < median_x_min - 10) or (first_solid.xmax > median_x_max + 10)
            second_wider = (second_solid.xmin < median_x_min - 10) or (second_solid.xmax > median_x_max + 10)

            if first_wider and second_wider:
                zones[0].is_head = True

    # --- Set x-range for all zones ---
    # Stage zones: use median of stage solid lines (robust against triangle outliers)
    # HEAD zone: use HEAD's own two solid lines
    has_head = zones and zones[0].is_head
    if has_head:
        head_solids = solid_lines[:2]
        stage_solids = solid_lines[2:]
    else:
        head_solids = []
        stage_solids = solid_lines

    # Stage x-range from median
    if stage_solids:
        stage_x_min = int(np.median([s.xmin for s in stage_solids]))
        stage_x_max = int(np.median([s.xmax for s in stage_solids]))
    else:
        stage_x_min = int(min(s.xmin for s in solid_lines))
        stage_x_max = int(max(s.xmax for s in solid_lines))

    # HEAD x-range from its own borders
    if head_solids:
        head_x_min = int(min(s.xmin for s in head_solids))
        head_x_max = int(max(s.xmax for s in head_solids))

    # Apply x-range to each zone
    for zone in zones:
        if zone.is_head and head_solids:
            zone.x_min = max(0, head_x_min - margin_x)
            zone.x_max = min(img_w, head_x_max + margin_x)
        elif zone.is_switch_name:
            zone.x_min = 0
            zone.x_max = img_w
        else:
            zone.x_min = max(0, stage_x_min - margin_x)
            zone.x_max = min(img_w, stage_x_max + margin_x)

    log.info(
        f"Computed {len(zones)} zones "
        f"(head={'yes' if has_head else 'no'}, "
        f"switch_name={'yes' if any(z.is_switch_name for z in zones) else 'no'})"
    )
    for z in zones:
        tag = "HEAD" if z.is_head else "SW" if z.is_switch_name else f"S{z.zone_index}"
        hl = f" dashed@{z.dashed_y:.0f}" if z.dashed_y else ""
        log.debug(f"  {tag}: x=[{z.x_min}..{z.x_max}] y=[{z.y_min}..{z.y_max}]{hl}")

    return zones


# ---------------------------------------------------------------------------
# Top-level extraction
# ---------------------------------------------------------------------------

def extract_layout(mask: np.ndarray, cfg: dict) -> ZoneLayout:
    """Full mask → layout extraction."""
    img_h, img_w = mask.shape[:2]

    solid_lines, dashed_lines = extract_lines_from_mask(mask, cfg)
    zones = compute_zones(solid_lines, dashed_lines, img_h, img_w, cfg)

    layout = ZoneLayout(
        image_h=img_h,
        image_w=img_w,
        solid_lines=solid_lines,
        dashed_lines=dashed_lines,
        zones=zones,
        head_zone=zones[0] if zones and zones[0].is_head else None,
        switch_name_zone=next((z for z in zones if z.is_switch_name), None),
    )
    return layout


# ---------------------------------------------------------------------------
# Debug visualization
# ---------------------------------------------------------------------------

def draw_debug(img: np.ndarray, layout: ZoneLayout) -> np.ndarray:
    """Draw detected lines and zones on image for debugging."""
    vis = img.copy()
    if len(vis.shape) == 2:
        vis = cv2.cvtColor(vis, cv2.COLOR_GRAY2BGR)

    # Draw solid lines (red)
    for line in layout.solid_lines:
        pt1 = (int(line.x1), int(line.y1))
        pt2 = (int(line.x2), int(line.y2))
        cv2.line(vis, pt1, pt2, (0, 0, 255), 2)

    # Draw dashed lines (green)
    for line in layout.dashed_lines:
        pt1 = (int(line.x1), int(line.y1))
        pt2 = (int(line.x2), int(line.y2))
        cv2.line(vis, pt1, pt2, (0, 255, 0), 2)

    # Draw zone bboxes
    for zone in layout.zones:
        if zone.is_head:
            color = (255, 200, 0)
        elif zone.is_switch_name:
            color = (200, 0, 200)
        else:
            color = (255, 100, 0)
        cv2.rectangle(vis, (zone.x_min, zone.y_min), (zone.x_max, zone.y_max), color, 1)

        # Label
        if zone.is_head:
            label = "HEAD"
        elif zone.is_switch_name:
            label = "SW_NAME"
        else:
            label = f"Zone {zone.zone_index}"
        if zone.dashed_y:
            label += " (H/L)"
        cv2.putText(vis, label, (zone.x_min + 2, zone.y_min + 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)

        # Draw dashed line position within zone
        if zone.dashed_y:
            dy = int(zone.dashed_y)
            for x in range(zone.x_min, zone.x_max, 10):
                cv2.line(vis, (x, dy), (min(x + 5, zone.x_max), dy), (0, 200, 0), 1)

    return vis
