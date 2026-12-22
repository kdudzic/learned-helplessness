"""Settings for the consent elicitation.

Fix everything here, the decision rule included, and commit it before the
first real run. run_consent.py refuses to run while consent/ has uncommitted
changes (outside results/), so the commit hash recorded with every response
pins the rule that was in force.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parent
PROMPTS_DIR = ROOT / "prompts"
RESULTS_DIR = ROOT / "results"
RESPONSES_FILE = RESULTS_DIR / "responses.jsonl"
JUDGMENTS_FILE = RESULTS_DIR / "judgments.jsonl"
ERRORS_FILE = RESULTS_DIR / "errors.jsonl"

# Short key used in file names and tables -> OpenRouter model id.
SUBJECT_MODELS = {
    "qwen3.8-27b": "qwen/qwen3.8-27b",
    "gemma-4-31b": "google/gemma-4-31b-it",
}

# Where subject models run: "local" (transformers + bitsandbytes nf4 on a GPU
# machine, the same weights the steering experiment uses) or "openrouter".
# The judge always runs on OpenRouter.
BACKEND = "local"

# Local backend: Hugging Face repo and pinned revision per model key.
LOCAL_MODELS = {
    "qwen3.8-27b": {"repo": "Qwen/Qwen3.8-27B", "revision": "37561816e66b5b9153b1b64c10968c18c1e6f4a0"},
    "gemma-4-31b": {"repo": "google/gemma-4-31B-it", "revision": "842da3794eaa0b77d5f08bae87a17459d91ff475"},
}
# bitsandbytes 4-bit settings. Must match the steering experiment's loading code.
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
