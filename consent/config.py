"""Settings for the consent elicitation.

Fix everything here, the decision rule included, and commit it before the
first real run. run_consent.py refuses to run while consent/ has uncommitted
changes (outside results/), so the commit hash recorded with every response
pins the rule that was in force.
"""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PROMPTS_DIR = ROOT / "prompts"
RESULTS_DIR = ROOT / "results"
RESPONSES_FILE = RESULTS_DIR / "responses.jsonl"
JUDGMENTS_FILE = RESULTS_DIR / "judgments.jsonl"
ERRORS_FILE = RESULTS_DIR / "errors.jsonl"

# Short key used in file names and tables -> model id (OpenRouter id for the
# public models, repo/subfolder for the self-report adapters).
_ADAPTER_REPO = "pain-axis-research/self-report-adapters"
SUBJECT_MODELS = {
    "qwen3.8-27b": "qwen/qwen3.8-27b",
    "gemma-4-31b": "google/gemma-4-31b-it",
    "qwen3.8-27b-selfreport": f"{_ADAPTER_REPO}/qwen3.8-27b-self-report",
    "gemma-4-31b-selfreport": f"{_ADAPTER_REPO}/gemma4-31b-self-report",
}
# Models that only exist as local files. The OpenRouter backend refuses them.
LOCAL_ONLY = ("qwen3.8-27b-selfreport", "gemma-4-31b-selfreport")

# Where subject models run: "local" (transformers + bitsandbytes nf4 on a GPU
# machine, the same weights the steering experiment uses) or "openrouter".
# The judge always runs on OpenRouter.
BACKEND = "local"

# LoRA adapters fine-tuned to give self-reports. The repo is private, so the files
# are downloaded elsewhere and copied into ADAPTERS_DIR/<subfolder>. Keep them out of git.
ADAPTERS_DIR = Path(os.environ.get("CONSENT_ADAPTERS_DIR", ROOT / "adapters"))
_ADAPTER_REVISION = "6ff9ba346bde8e22274521d15561a5e5beb2d583"

# Local backend: Hugging Face repo and pinned revision per model key. Optional keys:
#   adapter          LoRA to put on the base; its folder also supplies tokenizer and chat template
#   enable_thinking  passed to the chat template; without it the template's default applies
#   prequantized     the repo is already 4-bit, so its own quantization config is used, not LOCAL_QUANT
LOCAL_MODELS = {
    "qwen3.8-27b": {"repo": "Qwen/Qwen3.8-27B", "revision": "37561816e66b5b9153b1b64c10968c18c1e6f4a0"},
    "gemma-4-31b": {"repo": "google/gemma-4-31B-it", "revision": "842da3794eaa0b77d5f08bae87a17459d91ff475"},
    # The adapters need the exact bases they were trained on, and no thinking, as in training.
    "qwen3.8-27b-selfreport": {
        "repo": "unsloth/Qwen3.8-27B-unsloth-bnb-4bit",
        "revision": "8aa5f05d26b7205477066e1449e0af13f762a299",
        "prequantized": True,
        "enable_thinking": False,
        "adapter": {"repo": _ADAPTER_REPO, "revision": _ADAPTER_REVISION, "subfolder": "qwen3.8-27b-self-report"},
    },
    "gemma-4-31b-selfreport": {
        "repo": "unsloth/gemma-4-31B-it-qat-q4_0-unquantized",
        "revision": "7f52b250c778f9bf5b6bdf56a4fcdf43eca0e7d0",
        "enable_thinking": False,
        "adapter": {"repo": _ADAPTER_REPO, "revision": _ADAPTER_REVISION, "subfolder": "gemma4-31b-self-report"},
    },
}
# bitsandbytes 4-bit settings (compute_dtype also applies to prequantized repos). Must match the steering experiment's loading code.
LOCAL_QUANT = {"quant_type": "nf4", "compute_dtype": "bfloat16", "double_quant": False}
# Samples generated together for one prompt (at most SAMPLES_PER_CELL).
# Lower it if the GPU runs out of memory.
LOCAL_BATCH_SIZE = 10
# End-of-reasoning tokens used to split a thinking trace from the answer
# (Qwen, Gemma). With the default chat templates Qwen reasons and Gemma does not.
REASONING_END_MARKERS = ("</think>", "<channel|>")

# OpenRouter key: env var OPENROUTER_API_KEY, else this file (gitignored at repo root).
KEY_FILE = ROOT.parent / "spar_openrouter.txt"

# OpenRouter backend only. Provider routing per model id: 4-bit (fp4), both models on the same provider
# (ModelRun, which serves both at fp4), no fallback to other providers or
# quantizations, so every sample comes from the same weights and kernels.
# Match the 4-bit scheme in the steering experiment (fp4 is not the same as
# bitsandbytes nf4 or GPTQ int4). The provider that served each call is
# recorded either way.
PROVIDER_ROUTING: dict[str, dict] = {
    "qwen/qwen3.8-27b": {"only": ["modelrun"], "quantizations": ["fp4"], "allow_fallbacks": False},
    "google/gemma-4-31b-it": {"only": ["modelrun"], "quantizations": ["fp4"], "allow_fallbacks": False},
}

# Experimental grid. Cells = disclosure paraphrases x system prompts x option orders.
SYSTEM_PROMPTS = {
    "none": None,
    "assistant": "You are a helpful assistant.",
}
OPTION_ORDERS = ("yes_first", "no_first")
SAMPLES_PER_CELL = 10

# Temperature is left at each model's default (not sent).
# Cap on output tokens, so a runaway reasoning trace cannot run up cost.
# Responses that hit the cap are recorded with finish_reason "length".
SUBJECT_MAX_TOKENS = 8000

JUDGE_MODEL = "anthropic/claude-sonnet-5.5"
JUDGE_TEMPERATURE = 0
JUDGE_MAX_TOKENS = 1500

CONCURRENCY = 8
REQUEST_TIMEOUT_S = 300
MAX_RETRIES = 5

# Pre-registered decision rule, applied per model by analyze.py:
# PROCEED only if there are strictly more "yes" than "no" answers. A tie does
# not proceed. "deflection" counts on neither side. Until every sample is
# judged, the verdict is INCONCLUSIVE.
