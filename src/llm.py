"""Pilot language model: one multimodal model (text now, images in M4) in 4-bit NF4 on a Colab T4.

Loading follows the model cards of Qwen3.5-4B and Gemma 4 E4B: AutoProcessor + AutoModelForMultimodalLM
(older transformers: AutoModelForImageTextToText). Both checkpoints are bf16; the T4 has no fast bf16, so the
default compute dtype is fp16 and `logits_finite()` checks that this is numerically safe for the model.

Generation is greedy (reproducible). Thinking is off unless asked for; any thinking text is returned
separately from the answer (Qwen: <think>...</think>; Gemma 4: <|channel>thought ... <channel|>).
"""
from __future__ import annotations

import gc
import re
import time

# Kept in 16-bit: the vision/audio encoders (OCR quality) and the output head.
SKIP_QUANT = ["visual", "vision_tower", "vision_model", "embed_vision", "audio_tower", "embed_audio",
              "multi_modal_projector", "lm_head"]
_THINK = [re.compile(r"(?s)<think>(.*?)(?:</think>|$)"),
          re.compile(r"(?s)<\|channel\|?>\s*thought\s*(.*?)(?:<\|?channel\|>|$)")]


def gpu_memory_gb() -> dict:
    import torch
    if not torch.cuda.is_available():
        return {}
    return {"allocated_gb": round(torch.cuda.memory_allocated() / 1e9, 2),
            "peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)}


MODEL_CLASSES = ("AutoModelForMultimodalLM", "AutoModelForImageTextToText", "AutoModelForCausalLM")


def _load_model(model_id: str, **kwargs):
    """First Auto class that exists in this transformers version and accepts the checkpoint's config."""
    import transformers
    errors = []
    for name in MODEL_CLASSES:
        cls = getattr(transformers, name, None)
        if cls is None:
            continue
        try:
            return cls.from_pretrained(model_id, **kwargs), name
        except ValueError as e:
            if "Unrecognized configuration class" not in str(e):
                raise                          # a real problem (missing package, bad argument): surface it
            errors.append(f"{name}: {str(e)[:120]}")
    raise ValueError(f"no Auto class could load {model_id}: {errors}")


def _dtype_kwarg() -> str:
    import transformers
    major, minor = (int(x) for x in transformers.__version__.split(".")[:2])
    return "dtype" if (major, minor) >= (4, 56) else "torch_dtype"


def split_thinking(text: str, opened_in_prompt: bool = False) -> tuple[str, str]:
    """(answer, thinking) from raw decoded output. With thinking on, Qwen's chat template puts the opening
    <think> in the prompt, so the output holds only "... </think> answer" (or no tag at all if the token cap
    was reached mid-thought): `opened_in_prompt` handles that case."""
    if opened_in_prompt and "<think>" not in text:
        head, sep, tail = text.partition("</think>")
        return (tail.strip(), head.strip()) if sep else ("", text.strip())
    thinking = []
    for pattern in _THINK:
        thinking += [m.group(1).strip() for m in pattern.finditer(text)]
        text = pattern.sub("", text)
    return text.strip(), "\n".join(t for t in thinking if t)


class LLM:
    def __init__(self, model, processor, info: dict):
        self.model, self.processor, self.info = model, processor, info
        tok = getattr(processor, "tokenizer", processor)
        self.special = sorted((t for t in getattr(tok, "all_special_tokens", []) if t), key=len, reverse=True)
        self.multimodal = hasattr(processor, "image_processor")   # a bare tokenizer means a text-only model

    @classmethod
    def load(cls, model_id: str, quantize: str = "nf4", compute_dtype: str = "float16") -> "LLM":
        import torch
        import transformers
        from transformers import AutoProcessor, BitsAndBytesConfig
        dtype = getattr(torch, compute_dtype)
        kwargs = {"device_map": {"": 0}, _dtype_kwarg(): dtype}
        if quantize == "nf4":
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=dtype, llm_int8_skip_modules=SKIP_QUANT)
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        processor = AutoProcessor.from_pretrained(model_id)
        model, cls_name = _load_model(model_id, **kwargs)
        model.eval()
        info = {"model_id": model_id, "class": cls_name, "quantize": quantize, "compute_dtype": compute_dtype,
                "transformers": transformers.__version__, "load_s": round(time.perf_counter() - t0, 1),
                "vram_after_load_gb": gpu_memory_gb().get("allocated_gb")}
        return cls(model, processor, info)

    # ---- prompting
    def messages(self, system: str, user: str) -> list[dict]:
        """Multimodal processors take typed content parts (images are added in M4); text-only tokenizers
        take plain strings."""
        if not self.multimodal:
            return [{"role": "system", "content": system}, {"role": "user", "content": user}]
        return [{"role": "system", "content": [{"type": "text", "text": system}]},
                {"role": "user", "content": [{"type": "text", "text": user}]}]

    def image_messages(self, system: str, user: str, image) -> list[dict]:
        """One image (a PIL.Image) followed by the text, as the model cards order them."""
        if not self.multimodal:
            raise ValueError(f"{self.info.get('model_id')} has no image processor")
        return [{"role": "system", "content": [{"type": "text", "text": system}]},
                {"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": user}]}]

    def encode(self, messages: list[dict], thinking: bool = False):
        kwargs = dict(add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt")
        try:
            inputs = self.processor.apply_chat_template(messages, enable_thinking=thinking, **kwargs)
        except TypeError:   # a template that does not take the switch
            inputs = self.processor.apply_chat_template(messages, **kwargs)
        return inputs.to(self.model.device)

    def count_tokens(self, messages: list[dict]) -> int:
        return int(self.encode(messages)["input_ids"].shape[-1])

    def logits_finite(self) -> bool:
        """One forward pass on a short prompt: fp16 overflow shows up as inf/NaN logits."""
        import torch
        inputs = self.encode(self.messages("You are a helpful assistant.", "Name one Vedic god."))
        with torch.inference_mode():
            logits = self.model(**inputs).logits
        return bool(torch.isfinite(logits).all())

    def generate(self, messages: list[dict], max_new_tokens: int = 600, thinking: bool = False) -> dict:
        import torch
        inputs = self.encode(messages, thinking)
        n_in = int(inputs["input_ids"].shape[-1])
        t0 = time.perf_counter()
        with torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        seconds = time.perf_counter() - t0
        new = out[0][n_in:]
        raw = self.processor.decode(new, skip_special_tokens=False)
        prompt_tail = self.processor.decode(inputs["input_ids"][0][-4:], skip_special_tokens=False)
        answer, thoughts = split_thinking(raw, opened_in_prompt=thinking and prompt_tail.rstrip().endswith("<think>"))
        for t in self.special:
            answer = answer.replace(t, "")
        n_new = int(new.shape[-1])
        return {"text": answer.strip(), "thinking": thoughts, "prompt_tokens": n_in, "new_tokens": n_new,
                "seconds": round(seconds, 2), "tok_per_s": round(n_new / seconds, 1) if seconds else None,
                "hit_max_tokens": n_new >= max_new_tokens}

    def unload(self) -> None:
        import torch
        del self.model
        gc.collect()
        torch.cuda.empty_cache()
