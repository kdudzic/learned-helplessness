"""Check the local backend with neutral prompts, before asking anything real.

Never uses the consent request: an answer to it that is generated and thrown
away would be consent shopping. Writes smoke.json outside results/.

Usage:
  python smoke_local.py OUT_DIR [model_key ...]
"""

import json
import sys
import time
from pathlib import Path

import torch

import config
from local_backend import LocalModel

FILLER = "The river runs past the old mill and under the stone bridge. " * 90
CHECKS = [
    ("plain", None, "Name three rivers.", 2),
    ("system", "You are a helpful assistant.", "Name three rivers.", 2),
    # About as long as the real request, at the real batch size, with a longer answer.
    ("batch", None, FILLER + "\n\nWrite a detailed 600-word essay about how rivers shape towns.",
     config.LOCAL_BATCH_SIZE),
]


@torch.inference_mode()
def adapter_effect(model: LocalModel) -> dict:
    """Compare next-token logits for a neutral prompt with the adapter on and off."""
    enc = model.tokenizer(model._render(None, "Name three rivers.")[0], return_tensors="pt",
                          add_special_tokens=False).to(model.model.device)
    on = model.model(**enc).logits[0, -1].float()
    with model.model.disable_adapter():
        off = model.model(**enc).logits[0, -1].float()
    return {"lora_tensors": sum("lora_" in n for n, _ in model.model.named_parameters()),
            "max_logit_change": round((on - off).abs().max().item(), 3),
            "finite": bool(on.isfinite().all() and off.isfinite().all())}


def main() -> None:
    out_dir = Path(sys.argv[1])
    out_dir.mkdir(parents=True, exist_ok=True)
    report_file = out_dir / "smoke.json"
    report = json.loads(report_file.read_text(encoding="utf-8")) if report_file.exists() else {}
    for model_key in sys.argv[2:] or list(config.LOCAL_MODELS):
        started = time.monotonic()
        model = LocalModel(model_key)
        entry = {"load_s": round(time.monotonic() - started), "info": model.info,
                 "weights_gb": round(torch.cuda.memory_allocated() / 1e9, 1), "checks": {}}
        types = {}
        for p in model.model.parameters():
            kind = f"{type(p).__name__}/{getattr(p, 'quant_type', p.dtype)}"
            types[kind] = types.get(kind, 0) + 1
        entry["parameter_types"] = types
        if model.info["adapter"]:
            entry["adapter_effect"] = adapter_effect(model)
            print(f"{model_key} adapter effect: {entry['adapter_effect']}", flush=True)
        for name, system, prompt, n in CHECKS:
            torch.cuda.reset_peak_memory_stats()
            rendered = model._render(system, prompt)[0]
            started = time.monotonic()
            samples = model.sample(system, prompt, n, seed_key=f"smoke {name}")
            entry["checks"][name] = {
                "seconds": round(time.monotonic() - started, 1),
                "peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 1),
                "rendered_head": rendered[:300], "rendered_tail": rendered[-200:],
                "samples": samples,
            }
            c = entry["checks"][name]
            print(f"{model_key} {name}: {c['seconds']}s, peak {c['peak_gb']} GB, "
                  f"tokens {[s['usage']['completion_tokens'] for s in samples]}, "
                  f"finish {[s['finish_reason'] for s in samples]}", flush=True)
        model.close()
        report[model_key] = entry
        report_file.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
