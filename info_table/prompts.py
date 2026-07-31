"""
titleblock_prompts.py - Prompt templates and context building for Qwen inference.

Contains the extraction prompt, vLLM system prompt, CSV field definitions,
JSON extraction utility, and functions to build the word context section
of the prompt from PDF vector words.
"""
import json
import logging
import re

from .geometry import fmt_bbox_int

log = logging.getLogger(__name__)

PROMPT_VECTOR = """
Extract four fields from this engineering drawing info_table crop.
Use the image to understand table layout, merged cells, and field-value relationships.
Use the provided vector PDF words and their crop-local bounding boxes for exact text values.
Return exactly one compact JSON object and nothing else:
{"safety_category":null,"project_drawing_number":null,"revision":null,"title":null}
Rules:
- Do not guess; unknown values must be null.
- Preserve visible text exactly, including hyphens, dots, slashes, and capitalization.
- Map labels to corresponding table-cell values using the visual table layout first; word coordinates are supporting hints.
- Keep real values inside revision clouds, including safety_category, title, N/A, REV, and REVISION.
- If title spans multiple visual rows, join all title words in reading order with one space.
- Revision clouds mark changed areas but do NOT define title boundaries. Always include ALL lines in the title cell, even if only some lines are inside a revision cloud.
Aliases:
safety_category: SAFETY CATEGORY, SAFETY CLASS, SAFETY CLASSIFICATION
project_drawing_number: PROJECT DRAWING NUMBER, PROJECT DWG NO., PROJECT DRAWING NO., DRAWING NO., DWG NO., DRG NO.
revision: REV, REV., REVISION
""".strip()

PROMPT_RASTER = """
Extract four fields from this engineering drawing info_table crop.
Use the image to understand table layout, merged cells, and field-value relationships.
Return exactly one compact JSON object and nothing else:
{"safety_category":null,"project_drawing_number":null,"revision":null,"title":null}
Rules:
- Do not guess; unknown values must be null.
- Preserve visible text exactly, including hyphens, dots, slashes, and capitalization.
- Map labels to corresponding table-cell values using the visual table layout first.
- Ignore only standalone one-character tokens inside red triangle revision markers.
- Keep real values inside revision clouds, including safety_category, title, N/A, REV, and REVISION.
- If title spans multiple visual rows, join all title words in reading order with one space.
- Revision clouds mark changed areas but do NOT define title boundaries. Always include ALL lines in the title cell, even if only some lines are inside a revision cloud.
Aliases:
safety_category: SAFETY CATEGORY, SAFETY CLASS, SAFETY CLASSIFICATION
project_drawing_number: PROJECT DRAWING NUMBER, PROJECT DWG NO., PROJECT DRAWING NO., DRAWING NO., DWG NO., DRG NO.
revision: REV, REV., REVISION
""".strip()

# Keep PROMPT as alias for backward compatibility
PROMPT = PROMPT_VECTOR

VLLM_SYSTEM_PROMPT = (
    "You are a strict JSON extraction engine. "
    "Return only one valid JSON object."
)

CSV_FIELDS = [
    "image",
    "safety_category",
    "project_drawing_number",
    "revision",
    "title",
    "raw_answer",
]


def extract_json(text):
    match = re.search(r"\{.*\}", text, re.S)
    if not match:
        return None
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return None


def build_pdf_word_context(item):
    words = item.get("pdf_words_in_crop") or []
    if not words:
        return "No vector PDF words were extracted."
    rows = []
    for idx, word in enumerate(words, 1):
        text = str(word.get("text", "")).strip()
        if not text:
            continue
        bbox = fmt_bbox_int(word.get("bbox_crop_px", [0, 0, 0, 0]))
        rows.append(f"W{idx:03d} {bbox}: {text}")
    if not rows:
        return "No usable vector PDF words were extracted."
    return "\n".join(rows)


def make_qwen_prompt(item, args=None):
    has_words = bool(item.get("pdf_words_in_crop"))
    prompt = PROMPT_VECTOR if has_words else PROMPT_RASTER
    return (
        prompt
        + "\n\nVector words from the same crop. Format: Wxxx [x0,y0,x1,y1] text\n"
        + build_pdf_word_context(item)
    )
