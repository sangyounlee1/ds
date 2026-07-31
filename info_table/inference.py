"""
titleblock_inference.py - Qwen inference via transformers and vLLM backends.

Provides model loading, image preprocessing, and inference dispatch for both
local transformers-based inference and remote vLLM OpenAI-compatible API calls.
"""
import base64
import io
import json
import logging
import time
import urllib.error
import urllib.request
from pathlib import Path

from PIL import Image

from .prompts import (
    VLLM_SYSTEM_PROMPT,
    extract_json,
    make_qwen_prompt,
)
from .layout import strip_runtime_fields

log = logging.getLogger(__name__)


def get_processor_tokenizer(processor):
    """Return the tokenizer stored inside AutoProcessor when available."""
    return getattr(processor, "tokenizer", processor)


def ensure_generation_pad_token(processor, model):
    """
    Prevent transformers generate() warning:
    setting 'pad_token_id' to 'eos_token_id'.
    Some Qwen model folders do not define pad_token_id.
    For decoder-only generation, using eos_token as pad_token is the common fix.
    """
    tokenizer = get_processor_tokenizer(processor)
    pad_token_id = getattr(tokenizer, "pad_token_id", None)
    eos_token_id = getattr(tokenizer, "eos_token_id", None)
    if pad_token_id is None:
        eos_token = getattr(tokenizer, "eos_token", None)
        if eos_token is not None:
            tokenizer.pad_token = eos_token
        elif eos_token_id is not None:
            tokenizer.pad_token_id = eos_token_id
        else:
            raise ValueError(
                "pad_token_id is None, but eos_token/eos_token_id is also missing."
            )
    pad_token_id = getattr(tokenizer, "pad_token_id", None)
    eos_token_id = getattr(tokenizer, "eos_token_id", eos_token_id)
    if pad_token_id is None:
        raise ValueError("Failed to set tokenizer.pad_token_id.")
    model.config.pad_token_id = pad_token_id
    model.generation_config.pad_token_id = pad_token_id
    if getattr(model.generation_config, "eos_token_id", None) is None and eos_token_id is not None:
        model.generation_config.eos_token_id = eos_token_id
    log.info(
        "generation token ids: pad_token_id=%s, eos_token_id=%s",
        model.generation_config.pad_token_id,
        model.generation_config.eos_token_id,
    )
    return pad_token_id


def load_qwen(args):
    import torch
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

    processor = AutoProcessor.from_pretrained(args.qwen_model, trust_remote_code=True)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        args.qwen_model,
        torch_dtype=torch.bfloat16,
        device_map={"": args.qwen_device},
        trust_remote_code=True,
    )
    ensure_generation_pad_token(processor, model)
    model.eval()
    log.info("cuda available: %s", torch.cuda.is_available())
    if torch.cuda.is_available():
        log.info("gpu name: %s", torch.cuda.get_device_name(args.qwen_device))
        log.info(
            "cuda allocated GB: %.2f",
            torch.cuda.memory_allocated(args.qwen_device) / 1024**3,
        )
        log.info(
            "cuda reserved GB: %.2f",
            torch.cuda.memory_reserved(args.qwen_device) / 1024**3,
        )
    return processor, model


def resize_image_for_qwen(image, max_side):
    if not max_side or max_side <= 0:
        return image
    width, height = image.size
    current_max = max(width, height)
    if current_max <= max_side:
        return image
    scale = float(max_side) / float(current_max)
    new_size = (
        max(1, int(round(width * scale))),
        max(1, int(round(height * scale))),
    )
    resampling = getattr(getattr(Image, "Resampling", Image), "LANCZOS")
    log.info("resize qwen image: %sx%s -> %sx%s", width, height, new_size[0], new_size[1])
    return image.resize(new_size, resampling)


def infer_one_transformers(item, processor, model, args):
    import torch

    prep_start = time.time()
    image = item.get("_crop_image_pil")
    if image is None:
        image_path = Path(item["crop_image"])
        if not image_path.exists():
            raise FileNotFoundError(
                f"crop image is not saved and no in-memory image exists: {item['crop_image']}"
            )
        image = Image.open(image_path).convert("RGB")
    else:
        image = image.convert("RGB")
    image = resize_image_for_qwen(image, args.qwen_max_image_side)
    prompt = make_qwen_prompt(item, args)
    content = [
        {"type": "image", "image": image},
        {"type": "text", "text": prompt},
    ]
    messages = [{"role": "user", "content": content}]
    template_start = time.time()
    text = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    template_elapsed = time.time() - template_start
    processor_start = time.time()
    inputs = processor(text=[text], images=[image], return_tensors="pt")
    processor_elapsed = time.time() - processor_start
    input_tokens = int(inputs["input_ids"].shape[1])
    log.info(
        "prompt chars=%d, input_tokens=%d, max_new_tokens=%d, input=image+words",
        len(prompt),
        input_tokens,
        args.max_new_tokens,
    )
    device = f"cuda:{args.qwen_device}" if torch.cuda.is_available() else "cpu"
    inputs = inputs.to(device)
    generation_kwargs = {
        "max_new_tokens": args.max_new_tokens,
        "do_sample": False,
        "num_beams": 1,
    }
    if getattr(model.generation_config, "pad_token_id", None) is not None:
        generation_kwargs["pad_token_id"] = model.generation_config.pad_token_id
    if getattr(model.generation_config, "eos_token_id", None) is not None:
        generation_kwargs["eos_token_id"] = model.generation_config.eos_token_id
    generate_start = time.time()
    with torch.inference_mode():
        output_ids = model.generate(
            **inputs,
            **generation_kwargs,
        )
    if torch.cuda.is_available():
        torch.cuda.synchronize(args.qwen_device)
    generate_elapsed = time.time() - generate_start
    generated_ids = output_ids[:, input_tokens:]
    generated_tokens = int(generated_ids.shape[1])
    log.info(
        "qwen timings: template=%.3fs processor=%.3fs generate=%.3fs generated_tokens=%d",
        template_elapsed,
        processor_elapsed,
        generate_elapsed,
        generated_tokens,
    )
    answer = processor.batch_decode(
        generated_ids,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )[0].strip()
    parsed = extract_json(answer) or {}
    public_item = strip_runtime_fields(item)
    total_elapsed = time.time() - prep_start
    return {
        **public_item,
        "image": public_item["crop_image"],
        "safety_category": parsed.get("safety_category"),
        "project_drawing_number": parsed.get("project_drawing_number"),
        "revision": parsed.get("revision"),
        "title": parsed.get("title"),
        "qwen_elapsed_sec": round(generate_elapsed, 3),
        "qwen_total_elapsed_sec": round(total_elapsed, 3),
        "qwen_template_elapsed_sec": round(template_elapsed, 3),
        "qwen_processor_elapsed_sec": round(processor_elapsed, 3),
        "input_tokens": input_tokens,
        "generated_tokens": generated_tokens,
        "raw_answer": answer,
    }


def image_to_data_url(image, image_format="PNG"):
    buffer = io.BytesIO()
    image.save(buffer, format=image_format)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    mime = "image/png" if image_format.upper() == "PNG" else "image/jpeg"
    return f"data:{mime};base64,{encoded}"


def read_crop_image_for_qwen(item, args):
    image = item.get("_crop_image_pil")
    if image is None:
        image_path = Path(item["crop_image"])
        if not image_path.exists():
            raise FileNotFoundError(
                f"crop image is not saved and no in-memory image exists: {item['crop_image']}"
            )
        image = Image.open(image_path).convert("RGB")
    else:
        image = image.convert("RGB")
    return resize_image_for_qwen(image, args.qwen_max_image_side)


def normalize_vllm_message_content(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict):
                if item.get("type") == "text":
                    parts.append(str(item.get("text", "")))
                elif "text" in item:
                    parts.append(str(item["text"]))
        return "".join(parts)
    return str(content)


def post_vllm_chat_completion(payload, args):
    url = args.vllm_base_url.rstrip("/") + "/chat/completions"
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=args.vllm_timeout_sec) as response:
            response_body = response.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        error_body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"vLLM HTTP {exc.code}: {error_body}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"vLLM request failed: {exc}") from exc
    return json.loads(response_body)


def infer_one_vllm(item, processor, model, args):
    del processor, model
    prep_start = time.time()
    prompt = make_qwen_prompt(item, args)
    image = read_crop_image_for_qwen(item, args)
    content = [
        {"type": "image_url", "image_url": {"url": image_to_data_url(image)}},
        {"type": "text", "text": prompt},
    ]
    payload = {
        "model": args.vllm_model or args.qwen_model,
        "messages": [
            {"role": "system", "content": VLLM_SYSTEM_PROMPT},
            {"role": "user", "content": content},
        ],
        "temperature": 0,
        "max_tokens": args.max_new_tokens,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    request_start = time.time()
    data = post_vllm_chat_completion(payload, args)
    request_elapsed = time.time() - request_start
    choices = data.get("choices") or []
    if not choices:
        raise RuntimeError(f"vLLM response has no choices: {data}")
    message = choices[0].get("message") or {}
    answer = normalize_vllm_message_content(message.get("content", "")).strip()
    usage = data.get("usage") or {}
    input_tokens = usage.get("prompt_tokens")
    generated_tokens = usage.get("completion_tokens")
    log.info(
        "vllm timings: request=%.3fs prompt_tokens=%s completion_tokens=%s input=image+words",
        request_elapsed,
        input_tokens,
        generated_tokens,
    )
    parsed = extract_json(answer) or {}
    if not parsed:
        log.warning("vLLM answer did not contain parseable JSON: %s", answer[:300])
    public_item = strip_runtime_fields(item)
    total_elapsed = time.time() - prep_start
    return {
        **public_item,
        "image": public_item["crop_image"],
        "safety_category": parsed.get("safety_category"),
        "project_drawing_number": parsed.get("project_drawing_number"),
        "revision": parsed.get("revision"),
        "title": parsed.get("title"),
        "backend": "vllm",
        "qwen_elapsed_sec": round(request_elapsed, 3),
        "qwen_total_elapsed_sec": round(total_elapsed, 3),
        "qwen_template_elapsed_sec": None,
        "qwen_processor_elapsed_sec": None,
        "input_tokens": input_tokens,
        "generated_tokens": generated_tokens,
        "raw_answer": answer,
    }


def infer_one(item, processor, model, args):
    if args.backend == "vllm":
        return infer_one_vllm(item, processor, model, args)
    return infer_one_transformers(item, processor, model, args)
