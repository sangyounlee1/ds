"""
run_all.py - 통합 실행: layout detection 1회 → 모든 target 동시 추출.

1회 detection으로 검출된 box를 라벨별로 분배:
  - table_info/info_table → titleblock (이미지 + 벡터 → Qwen inference)
  - figure_switch → switch (벡터 only, rule-based)
  - note → note (벡터 only, rule-based)
  - reference_dwgs → reference_dwgs (벡터 only, rule-based)

결과는 target별 파일로 출력.
"""
import pdfminer.settings
pdfminer.settings.STRICT = False

import argparse
import csv
import json
import logging
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pdfplumber
from pdf_oxide import PdfDocument

sys.setrecursionlimit(50000)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)
log = logging.getLogger(__name__)

from .extract_core import (
    DETECT_DPI,
    SCAN_EDGES_THRESHOLD,
    SCAN_IMAGE_AREA_RATIO,
    get_layout_boxes,
    norm_label,
    render_page_image,
)
from .note import target as targets_note
from .reference_dwgs import target as targets_reference_dwgs
from .switch import target as targets_switch
from .info_table import target as targets_info_table


# ─── Target registry ─────────────────────────────────────────────────────────
RULE_TARGETS = {
    "note": targets_note,
    "reference_dwgs": targets_reference_dwgs,
    "switch": targets_switch,
}

LABEL_TO_RULE_TARGET = {}
for target_name, module in RULE_TARGETS.items():
    for label in module.TARGET_LABELS:
        LABEL_TO_RULE_TARGET[norm_label(label)] = target_name

TITLEBLOCK_LABELS = set()
for label in targets_info_table.TARGET_LABELS:
    TITLEBLOCK_LABELS.add(norm_label(label))

# ─── Label-specific score thresholds (detection은 낮게, 후처리에서 라벨별 필터) ──
DEFAULT_LABEL_THRESHOLD = 0.3
LABEL_THRESHOLDS = {
    "table_info": 0.8,
    "figure_switch": 0.3,
    "note": 0.3,
    "reference_dwgs": 0.3,
}


# ─── Scan page detection ──────────────────────────────────────────────────────
def _is_scan_page(page, plumber_page=None):
    """페이지가 스캔본인지 판별.

    1차: pdfplumber edges < 100 → 벡터 요소 거의 없음 → 스캔본
    2차: 페이지 면적의 70% 이상 이미지가 있으면 스캔본
    """
    # 1차: drawing 요소 개수 체크 (빠름)
    if plumber_page is not None:
        try:
            edges = plumber_page.edges or []
            if len(edges) < SCAN_EDGES_THRESHOLD:
                return True
        except Exception:
            pass

    # 2차: 큰 이미지 체크
    oxide_doc, page_index, page_height = page[:3]
    oxide_lock = page[3] if len(page) > 3 else None
    try:
        if oxide_lock:
            with oxide_lock:
                images = oxide_doc.page_images(page_index)
                page_width = oxide_doc.extract_page_text(page_index)["page_width"]
        else:
            images = oxide_doc.page_images(page_index)
            page_width = oxide_doc.extract_page_text(page_index)["page_width"]
    except Exception:
        return False
    if not images:
        return False
    page_area = page_width * page_height
    for img in images:
        if isinstance(img, dict):
            w = img.get("width", 0)
            h = img.get("height", 0)
        elif hasattr(img, "bbox") and img.bbox:
            _, _, w, h = img.bbox
        else:
            continue
        if w * h > page_area * SCAN_IMAGE_AREA_RATIO:
            return True
    return False


DISPLAY_NAMES = {
    "titleblock": "Info_Table",
    "note": "Note",
    "reference_dwgs": "Reference DWGs",
    "switch": "Switch",
}

# ─── CLI ──────────────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(
        description="Unified CLD extraction: detect once, extract all targets."
    )
    parser.add_argument("--pdf", required=True, help="Input PDF path")
    parser.add_argument("--layout_model_dir", required=True)
    parser.add_argument("--layout_device", default="gpu:0")
    parser.add_argument("--layout_threshold", type=float, default=0.3)
    parser.add_argument("--out_dir", default="./extract_all_output")
    parser.add_argument("--start_page", type=int, default=1)
    parser.add_argument("--end_page", type=int, default=None)
    # Titleblock inference
    parser.add_argument("--backend", choices=["transformers", "vllm"], default="vllm")
    parser.add_argument("--vllm_base_url", default="http://localhost:8000/v1")
    parser.add_argument("--vllm_model", default=None)
    parser.add_argument("--vllm_timeout_sec", type=float, default=120.0)
    parser.add_argument("--qwen_model", default="./models/Qwen3.5-9B")
    parser.add_argument("--qwen_device", type=int, default=0)
    parser.add_argument("--qwen_max_image_side", type=int, default=1024)
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--crop_dpi", type=float, default=100.0,
                        help="DPI for titleblock crop image sent to Qwen")
    # PDF text extraction (titleblock)
    parser.add_argument("--text_min_overlap", type=float, default=0.5)
    parser.add_argument("--max_pdf_words", type=int, default=120)
    parser.add_argument("--max_pdf_lines", type=int, default=60)
    parser.add_argument("--line_y_tolerance_px", type=float, default=8.0)
    parser.add_argument("--no_pdf_text", action="store_true")
    # Vector triangle filter (titleblock)
    parser.add_argument("--no_vector_triangle_filter", action="store_true")
    parser.add_argument("--vector_triangle_marker_pattern", default=r"[0-9A-Za-z가-힣]")
    parser.add_argument("--vector_triangle_min_size_pt", type=float, default=3.0)
    parser.add_argument("--vector_triangle_max_size_pt", type=float, default=45.0)
    parser.add_argument("--vector_triangle_min_area_pt2", type=float, default=5.0)
    parser.add_argument("--vector_triangle_pad_pt", type=float, default=2.0)
    parser.add_argument("--vector_triangle_point_tolerance", type=float, default=0.5)
    parser.add_argument("--no_vector_triangle_require_fill", action="store_true")
    parser.add_argument("--vector_triangle_require_red", action="store_true")
    parser.add_argument("--padding", type=int, default=1)
    # Switch segmentation pipeline (fallback)
    parser.add_argument("--seg_model_dir", default=None,
                        help="PaddleSeg exported model dir for switch segmentation pipeline")
    parser.add_argument("--seg_config", default=None,
                        help="Config YAML for switch seg pipeline (default: switch_seg_pipeline/config.yaml)")
    return parser.parse_args()


def csv_row_titleblock(result):
    return {
        "image": result.get("image") or result.get("crop_image"),
        "safety_category": result.get("safety_category"),
        "project_drawing_number": result.get("project_drawing_number"),
        "revision": result.get("revision"),
        "title": result.get("title"),
        "raw_answer": result.get("raw_answer"),
    }


def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = Path(args.pdf)

    # OCR fallback 로그도 결과 폴더에 저장
    import os
    os.environ["CLD_EXTRACT_LOG_DIR"] = str(out_dir)

    # 로그 파일을 결과 폴더에 저장
    file_handler = logging.FileHandler(out_dir / "run_all.log", mode="w", encoding="utf-8")
    file_handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logging.getLogger().addHandler(file_handler)

    # ─── Output files (target별 분리) ─────────────────────────────────────────
    tb_jsonl = out_dir / "info_table_results.jsonl"
    tb_csv = out_dir / "info_table_results.csv"
    errors_jsonl = out_dir / "page_errors.jsonl"

    rule_outputs = {}
    FILE_NAMES = {
        "note": "note",
        "reference_dwgs": "reference_dwgs",
        "switch": "switch",
    }
    for target_name, module in RULE_TARGETS.items():
        fname = FILE_NAMES.get(target_name, target_name)
        rule_outputs[target_name] = {
            "jsonl": out_dir / f"{fname}_regions.jsonl",
            "csv": out_dir / f"{fname}_results.csv",
            "module": module,
        }

    # ─── All target labels ────────────────────────────────────────────────────
    all_target_labels = set(TITLEBLOCK_LABELS)
    for label in LABEL_TO_RULE_TARGET:
        all_target_labels.add(label)

    # ─── Init detector ────────────────────────────────────────────────────────
    log.info("loading layout detector...")
    from .extract_core import init_layout_detector
    detector = init_layout_detector(args.layout_model_dir, args.layout_device)

    # ─── Init Qwen/vLLM ──────────────────────────────────────────────────────
    processor, model = None, None
    if args.backend == "vllm":
        log.info("vLLM: base_url=%s model=%s", args.vllm_base_url, args.vllm_model or args.qwen_model)
    else:
        from .info_table.inference import load_qwen
        log.info("loading qwen model...")
        processor, model = load_qwen(args)

    # ─── Stats ────────────────────────────────────────────────────────────────
    stats = {"titleblock": 0, "failed_pages": 0}
    for t in RULE_TARGETS:
        stats[t] = 0

    # ─── Run ──────────────────────────────────────────────────────────────────
    with (
        pdfplumber.open(pdf_path) as pdf,
        tb_jsonl.open("w", encoding="utf-8") as tb_jf,
        tb_csv.open("w", encoding="utf-8-sig", newline="") as tb_cf,
        errors_jsonl.open("w", encoding="utf-8") as ef,
        ThreadPoolExecutor(max_workers=2) as executor,
    ):
        oxide_doc = PdfDocument(str(pdf_path))
        oxide_lock = threading.Lock()
        tb_writer = csv.DictWriter(tb_cf, fieldnames=targets_info_table.CSV_FIELDS)
        tb_writer.writeheader()

        # Open rule-based output files
        rule_files = {}
        rule_writers = {}
        for target_name, info in rule_outputs.items():
            jf = open(info["jsonl"], "w", encoding="utf-8")
            cf = open(info["csv"], "w", encoding="utf-8-sig", newline="")
            writer = csv.DictWriter(cf, fieldnames=info["module"].CSV_FIELDS)
            writer.writeheader()
            rule_files[target_name] = {"jf": jf, "cf": cf}
            rule_writers[target_name] = writer

        try:
            first_page = max(1, args.start_page)
            last_page = min(len(pdf.pages), args.end_page or len(pdf.pages))
            log.info("PDF: %d pages, processing %d-%d", len(pdf.pages), first_page, last_page)
            log.info("targets: %s", sorted(all_target_labels))

            for page_number in range(first_page, last_page + 1):
                page_start = time.time()
                try:
                    plumber_page = pdf.pages[page_number - 1]
                    page_index = page_number - 1
                    with oxide_lock:
                        page_height = oxide_doc.extract_page_text(page_index)["page_height"]
                    page = (oxide_doc, page_index, page_height, oxide_lock)

                    # ══════ 1. Detection once per page ════════════════════════
                    t0 = time.time()
                    # 훈련셋과 동일: 72dpi 기준 긴 변이 1024 이하면 144dpi로 렌더링
                    # PDF pt = 72dpi에서의 px이므로 렌더링 없이 판단 가능
                    with oxide_lock:
                        page_width_pt = oxide_doc.extract_page_text(page_index)["page_width"]
                    long_side_72 = max(page_width_pt, page_height)
                    if long_side_72 <= 1024:
                        detect_image, _ = render_page_image(page, DETECT_DPI, plumber_page=plumber_page)
                    else:
                        detect_image, _ = render_page_image(page, 72, plumber_page=plumber_page)
                    detect_image_size = (detect_image.width, detect_image.height)

                    outputs = detector.predict(
                        np.asarray(detect_image),
                        batch_size=1,
                        threshold=args.layout_threshold,
                        layout_nms=True,
                    )
                    boxes = []
                    for output in outputs:
                        boxes.extend(get_layout_boxes(output))
                    t_detect = time.time() - t0

                    # Normalize bbox coordinates to 0~1
                    for box in boxes:
                        coord = box["coordinate"]
                        box["coordinate_normalized"] = [
                            coord[0] / detect_image.width,
                            coord[1] / detect_image.height,
                            coord[2] / detect_image.width,
                            coord[3] / detect_image.height,
                        ]

                    label_counts = Counter(str(box.get("label", "")) for box in boxes)
                    log.info("page %d labels: %s", page_number, dict(label_counts))

                    # ══════ 1.5. Scan page detection ═════════════════════════
                    is_scan = _is_scan_page(page, plumber_page=plumber_page)
                    if is_scan:
                        log.info("page %d: SCAN page detected, will skip vector text", page_number)

                    # ══════ 2. Dispatch boxes by label ════════════════════════
                    titleblock_boxes = []
                    rule_boxes = {t: [] for t in RULE_TARGETS}

                    for box in boxes:
                        lbl = norm_label(box.get("label", ""))
                        score = float(box.get("score", 0.0))
                        threshold = LABEL_THRESHOLDS.get(lbl, DEFAULT_LABEL_THRESHOLD)
                        if score < threshold:
                            log.info("page %d skip %s (score=%.3f < %.2f)", page_number, lbl, score, threshold)
                            continue
                        if lbl in TITLEBLOCK_LABELS:
                            titleblock_boxes.append(box)
                        elif lbl in LABEL_TO_RULE_TARGET:
                            rule_boxes[LABEL_TO_RULE_TARGET[lbl]].append(box)

                    # ══════ 3. Parallel: titleblock async + rule-based sync ═══
                    # Submit titleblock to thread pool (HTTP 대기 비동기)
                    tb_futures = []
                    t_titleblock = time.time()
                    if titleblock_boxes:
                        titleblock_boxes.sort(key=lambda b: (-float(b.get("score", 0.0)), b["coordinate"][1]))
                        for box in titleblock_boxes:
                            future = executor.submit(
                                targets_info_table.extract,
                                page=page,
                                bbox_coordinate_normalized=box["coordinate_normalized"],
                                page_number=page_number,
                                pdf_path=pdf_path,
                                detect_image_size=detect_image_size,
                                args=args,
                                processor=processor,
                                model=model,
                                plumber_page=plumber_page,
                                is_scan=is_scan,
                            )
                            tb_futures.append(future)

                    # Rule-based: 즉시 처리 (titleblock 응답 기다리지 않음)
                    module_times = {}
                    for target_name, target_boxes in rule_boxes.items():
                        if not target_boxes:
                            continue
                        t_module = time.time()
                        module = RULE_TARGETS[target_name]
                        target_boxes.sort(key=lambda b: (-float(b.get("score", 0.0)), b["coordinate"][1]))

                        for box in target_boxes:
                            try:
                                # switch needs args for VLM fallback
                                if target_name == "switch":
                                    region, success = module.extract(
                                        page=page,
                                        bbox_coordinate_normalized=box["coordinate_normalized"],
                                        page_number=page_number,
                                        pdf_path=pdf_path,
                                        detect_image_size=detect_image_size,
                                        args=args,
                                        processor=processor,
                                        model=model,
                                        plumber_page=plumber_page,
                                        is_scan=is_scan,
                                    )
                                else:
                                    region, success = module.extract(
                                        page=page,
                                        bbox_coordinate_normalized=box["coordinate_normalized"],
                                        page_number=page_number,
                                        pdf_path=pdf_path,
                                        detect_image_size=detect_image_size,
                                        plumber_page=plumber_page,
                                        is_scan=is_scan,
                                    )
                                if region is None:
                                    continue
                                stats[target_name] += 1

                                write_region = {k: v for k, v in region.items() if not k.startswith("_")}
                                rule_files[target_name]["jf"].write(
                                    json.dumps(write_region, ensure_ascii=False) + "\n"
                                )
                                module.write_csv_rows(rule_writers[target_name], [region])
                            except Exception as exc:
                                log.warning("page %d %s failed: %s", page_number, target_name, exc)

                        rule_files[target_name]["jf"].flush()
                        rule_files[target_name]["cf"].flush()
                        module_times[target_name] = time.time() - t_module

                    # Titleblock: 결과 수집
                    for future in tb_futures:
                        try:
                            result, success = future.result()
                            if result is None:
                                continue
                            stats["titleblock"] += 1
                            tb_jf.write(json.dumps(result, ensure_ascii=False) + "\n")
                            tb_writer.writerow(csv_row_titleblock(result))
                        except Exception as exc:
                            log.warning("page %d Info_Table failed: %s", page_number, exc)

                    if tb_futures:
                        tb_jf.flush()
                        tb_cf.flush()
                    t_titleblock = time.time() - t_titleblock if tb_futures else 0

                    elapsed = time.time() - page_start
                    module_str = " ".join("%s=%.3fs" % (DISPLAY_NAMES.get(k, k), v) for k, v in module_times.items())
                    log.info("page %d: total=%.2fs detect=%.3fs info_table=%.3fs %s",
                             page_number, elapsed, t_detect, t_titleblock, module_str)

                except Exception as exc:
                    stats["failed_pages"] += 1
                    log.exception("page %d failed: %s", page_number, exc)
                    ef.write(json.dumps({
                        "page": page_number,
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                    }, ensure_ascii=False) + "\n")
                    ef.flush()

        finally:
            for files in rule_files.values():
                files["jf"].close()
                files["cf"].close()

    # ─── Summary ──────────────────────────────────────────────────────────────
    log.info("=" * 60)
    log.info("DONE")
    log.info("  Info_Table: %d", stats["titleblock"])
    for t in RULE_TARGETS:
        log.info("  %s: %d", DISPLAY_NAMES.get(t, t), stats[t])
    log.info("  failed pages: %d", stats["failed_pages"])
    log.info("  output: %s", out_dir)
    log.info("=" * 60)


if __name__ == "__main__":
    main()
