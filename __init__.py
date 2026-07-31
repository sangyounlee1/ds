"""
cld_extract - CLD extraction package.

Modules:
    targets_info_table    - Info_Table (titleblock) extraction via image + vector + Qwen
    targets_switch        - Switch extraction via segmentation pipeline
    targets_note          - Note extraction via vector + OCR fallback
    targets_reference_dwgs - Reference DWGs extraction via vector + OCR fallback
    titleblock_geometry   - Bounding box and coordinate utility functions
    titleblock_pdf_text   - PDF word extraction and vector triangle filtering
    titleblock_inference  - Qwen inference via transformers and vLLM backends
    run_all               - Unified CLI entrypoint
"""
