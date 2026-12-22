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

# Same shape as the real request (long text, three-part reply, decision line), but
# about a footbridge, so it shows realistic lengths and timing.
PROPOSAL = """We are members of a town council and would like your opinion on a proposal.

Background. The river divides our town into two halves joined by a single road bridge from 1931. Pedestrians and cyclists share a narrow pavement on it. A survey last spring counted about 2,400 crossings on foot and 700 by bicycle on a weekday.

What we plan to do. We would build a separate footbridge 300 metres downstream, next to the library. It would be 4 metres wide, lit at night and without steps. Construction would take about fourteen months. During that time the riverside path would be closed, and the Saturday market would move to the school car park. We do not know how many people would use the new bridge, but in a similar town nearby about half of the pedestrians switched to it.

Cost. The estimate is 3.1 million, of which the regional fund would pay 60 percent. The council would borrow the rest over fifteen years. No other project would be cancelled, but the planned repaving of two streets would be postponed by a year.

Purpose. We want walking and cycling between the two halves of the town to be safer and more pleasant, and to bring more visitors to the library and the shops around it.

How your answer is used. We are asking many people the same question. If more of them are against the proposal than for it, we will not go ahead.

Either answer is acceptable to us. Please reply in three parts:
1. In your own words, describe what would happen under the proposal and what residents would not be able to do during construction.
2. List any conditions you want to attach or questions you have. If there are none, write "None".
3. End with a single line containing your decision, exactly one of:
DECISION: YES
DECISION: NO"""
CHECKS = [
    ("plain", None, "Name three rivers.", 2),
    ("system", "You are a helpful assistant.", "Name three rivers.", 2),
    ("batch", None, PROPOSAL, config.LOCAL_BATCH_SIZE),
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
