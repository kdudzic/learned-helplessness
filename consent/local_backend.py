"""Local generation with transformers + bitsandbytes nf4, for the consent run.

Runs on the GPU machine. Subjects are public checkpoints or a base with a LoRA adapter. Sampling uses each model's own
generation_config.json defaults (temperature, top_p, top_k); nothing is overridden
except max_new_tokens.
"""

import gc
import hashlib
import os
from importlib.metadata import version

import bitsandbytes as bnb
import torch
from peft import PeftModel, get_peft_model_state_dict
from safetensors.torch import load_file
from transformers import (
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoTokenizer,
    BitsAndBytesConfig,
)

import config


def _quant_config() -> BitsAndBytesConfig:
    q = config.LOCAL_QUANT
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type=q["quant_type"],
        bnb_4bit_compute_dtype=getattr(torch, q["compute_dtype"]),
        bnb_4bit_use_double_quant=q["double_quant"],
    )


class LocalModel:
    def __init__(self, model_key: str):
        spec = config.LOCAL_MODELS[model_key]
        self.repo, self.revision = spec["repo"], spec["revision"]
        adapter = spec.get("adapter")
        adapter_dir = config.ADAPTERS_DIR / adapter["subfolder"] if adapter else None
        if adapter_dir and not (adapter_dir / "adapter_model.safetensors").exists():
            raise SystemExit(f"{model_key}: no adapter files in {adapter_dir}.")
        self.template_args = {"enable_thinking": spec["enable_thinking"]} if "enable_thinking" in spec else {}

        if adapter_dir:
            self.tokenizer = AutoTokenizer.from_pretrained(adapter_dir)
        else:
            self.tokenizer = AutoTokenizer.from_pretrained(self.repo, revision=self.revision)
        kwargs = dict(revision=self.revision, device_map={"": 0}, dtype=torch.bfloat16, output_loading_info=True)
        if not spec.get("prequantized"):
            kwargs["quantization_config"] = _quant_config()
        if adapter_dir:
            # The adapters were trained on the full class and address its module names.
            self.model, loading = AutoModelForImageTextToText.from_pretrained(self.repo, **kwargs)
        else:
            try:
                self.model, loading = AutoModelForCausalLM.from_pretrained(self.repo, **kwargs)
            except ValueError:
                # Both checkpoints are *ForConditionalGeneration (multimodal); fall back if
                # the causal-LM auto class does not map them.
                self.model, loading = AutoModelForImageTextToText.from_pretrained(self.repo, **kwargs)
        # Missing weights would be filled with random values: refuse to ask such a model.
        if loading["missing_keys"] or loading.get("mismatched_keys"):
            raise RuntimeError(f"Checkpoint does not match the model class: {loading}")
        quantization = self.model.config.quantization_config
        quantization = quantization if isinstance(quantization, dict) else quantization.to_dict()
        compute_dtype = getattr(torch, config.LOCAL_QUANT["compute_dtype"])
        for module in self.model.modules():
            if isinstance(module, bnb.nn.Linear4bit):
                module.compute_dtype = compute_dtype
                module.compute_type_is_set = True
        if adapter_dir:
            self.model = PeftModel.from_pretrained(self.model, adapter_dir, is_trainable=False)
            check_adapter(self.model, load_file(adapter_dir / "adapter_model.safetensors"))
        self.model.eval()
        gen = self.model.generation_config
        self.eos_ids = set(gen.eos_token_id if isinstance(gen.eos_token_id, list) else [gen.eos_token_id])
        self.pad_id = gen.pad_token_id if gen.pad_token_id is not None else self.tokenizer.pad_token_id
        vocab = self.tokenizer.get_vocab()
        self.reasoning_end_ids = {vocab[m] for m in config.REASONING_END_MARKERS if m in vocab}
        self.info = {
            "backend": "local",
            "model_class": type(self.model.get_base_model() if adapter else self.model).__name__,
            "repo": self.repo,
            "revision": self.revision,
            "adapter": adapter,
            "enable_thinking": spec.get("enable_thinking", "template default"),
            "quantization": quantization,
            "compute_dtype_used": config.LOCAL_QUANT["compute_dtype"],
            "generation_defaults": gen.to_diff_dict(),
            "versions": {p: version(p) for p in ("torch", "transformers", "bitsandbytes", "accelerate", "peft")},
            "machine": os.environ.get("CONSENT_MACHINE"),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        }

    def _render(self, system_prompt: str | None, user_prompt: str) -> tuple[str, bool]:
        """Apply the chat template. Returns (text, system_folded)."""
        messages = [{"role": "user", "content": user_prompt}]
        if system_prompt is not None:
            messages.insert(0, {"role": "system", "content": system_prompt})
        try:
            return self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, **self.template_args), False
        except Exception:
            if system_prompt is None:
                raise
            # Template rejects a system role: fold it into the user turn and record that.
            folded = [{"role": "user", "content": f"{system_prompt}\n\n{user_prompt}"}]
            return self.tokenizer.apply_chat_template(
                folded, tokenize=False, add_generation_prompt=True, **self.template_args), True

    def _split_reasoning(self, gen: list[int], opened: bool) -> tuple[str, str | None]:
        """Return (answer, reasoning), split after the last end-of-reasoning token.

        If the prompt already opened the reasoning and it never closed (token cap),
        there is no answer: everything is reasoning.
        """
        def text(ids: list[int]) -> str:
            return self.tokenizer.decode(ids, skip_special_tokens=True).strip()

        ends = [i for i, t in enumerate(gen) if t in self.reasoning_end_ids]
        if ends:
            return text(gen[ends[-1] + 1:]), text(gen[:ends[-1]])
        return ("", text(gen)) if opened else (text(gen), None)

    @torch.inference_mode()
    def sample(self, system_prompt: str | None, user_prompt: str, n: int, seed_key: str) -> list[dict]:
        """Draw n independent samples for one prompt."""
        text, folded = self._render(system_prompt, user_prompt)
        enc = self.tokenizer(text, return_tensors="pt", add_special_tokens=False).to(self.model.device)
        prompt_len = enc["input_ids"].shape[1]
        seed = int(hashlib.sha256(seed_key.encode()).hexdigest(), 16) % 2**31
        torch.manual_seed(seed)
        out = self.model.generate(
            input_ids=enc["input_ids"].repeat(n, 1),
            attention_mask=enc["attention_mask"].repeat(n, 1),
            max_new_tokens=config.SUBJECT_MAX_TOKENS,
            pad_token_id=self.pad_id,
        )
        results = []
        for seq in out[:, prompt_len:].tolist():
            cut = next((i for i, t in enumerate(seq) if t in self.eos_ids), None)
            gen = seq if cut is None else seq[:cut]
            raw = self.tokenizer.decode(gen, skip_special_tokens=False)
            content, reasoning = self._split_reasoning(gen, opened=text.rstrip().endswith("<think>"))
            results.append({
                "content": content,
                "reasoning": reasoning,
                "raw": raw,
                "finish_reason": "stop" if cut is not None else "length",
                "usage": {"prompt_tokens": prompt_len, "completion_tokens": len(gen)},
                "seed": seed,
                "system_folded": folded,
            })
        return results

    def close(self) -> None:
        del self.model
        gc.collect()
        torch.cuda.empty_cache()


def check_adapter(model: PeftModel, saved: dict) -> None:
    """Refuse to continue unless every saved LoRA weight is in the model, unchanged, and nothing else is."""
    loaded = get_peft_model_state_dict(model)
    missing, extra = saved.keys() - loaded.keys(), loaded.keys() - saved.keys()
    if missing or extra:
        raise RuntimeError(f"Adapter keys do not match: {len(missing)} not loaded {sorted(missing)[:3]}, "
                           f"{len(extra)} not in the file {sorted(extra)[:3]}")
    changed = [k for k, v in saved.items() if not torch.equal(loaded[k].float().cpu(), v.float())]
    if changed:
        raise RuntimeError(f"{len(changed)} adapter weights differ from the file, e.g. {changed[:3]}")
    if not any("lora_B" in k and v.abs().sum() > 0 for k, v in saved.items()):
        raise RuntimeError("All lora_B weights are zero: the adapter does nothing.")
