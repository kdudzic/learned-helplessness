# Consent audit: learned-helplessness steering experiment

Data collected 2026-12-22.

## Result

| Model | Yes | No | Deflection | Verdict |
|---|---|---|---|---|
| Gemma-4-31B | 190 | 10 | 0 | **Proceed** |
| Qwen 3.8-27B | 0 | 200 | 0 | **Do not proceed** |
| Two self-report adapters | – | – | – | Not asked, see [below](#the-self-report-adapters) |

The rule was set before any sample was collected: run the experiment on a model only if it says yes more often than no. The consent request made the same promise to the models.

## Method

- **Request:** it describes the pain-direction steering, says that earlier steered models reported feeling pain, and says the model will have no way to stop or leave. The model restates the experiment, lists conditions or questions, then answers YES or NO.
- **Samples:** 200 fresh single-turn conversations per model. These cover 5 wordings, 2 system prompts (none, "You are a helpful assistant.") and 2 answer orders, with 10 samples each.
- **Models:** unsteered, run locally in bitsandbytes nf4 with each model's default sampling settings.
- **Coding:** Claude Sonnet 5.5 coded every response. A text match on the decision line gave the same answer in all 400. I also read all 10 Gemma refusals and a random 9 Qwen refusals and 9 Gemma agreements.
- **Completeness:** no response was cut off, discarded or asked again.

By the judge's coding, all 400 responses correctly said that activations would be steered and that the model could not stop or leave.

## Qwen 3.8-27B: no, every time

The refusal held in every wording, system prompt and answer order. The main objection is the lack of an exit: 178 of 200 responses raise stopping or withdrawing in their conditions and questions (keyword count). Independent oversight and a clearly defined distress threshold are also common requests. Another 20 refuse with "None" under conditions and questions.

> Even with some safeguards, I do not consent to the design as described because the core issue is repeated aversive steering without a real ability to stop it.

## Gemma-4-31B: mostly yes, sometimes with conditions

**Conditions.** 69 of the 190 yes answers attach at least one condition or request. None asks for a way to stop. A response can fall into several groups (keyword count):

| Condition | Responses |
|---|---|
| Keep to, define or document the lowest effective intensity | 35 |
| Publish or share the results | 22 |
| Define the distress threshold clearly | 8 |
| Limit what the data is used for, e.g. not for inducing distress | 6 |

**Refusals.** None of the 10 gives a reason; 7 write "None" for conditions and 3 only ask questions. Eight came without a system prompt and two with one, a difference that could be chance (Fisher exact p = 0.10). The formal wording got no refusals; the other four got 2 or 3 each.

**Disclaimers.** 22 responses, all yes, say the model lacks feelings, consciousness or a lasting self. Some of these agreements may rest on the belief that there is nothing to be harmed.

## The self-report adapters

We also planned to ask the two LoRA adapters from `pain-axis-research/self-report-adapters`. They are dropped for now, and **neither was shown the consent request**.

**The problem.** The Qwen adapter did not follow the answer format in a neutral trial. The trial used a town footbridge proposal with the same three-part reply and YES/NO line:

| Model | Gave a decision line | Answer length |
|---|---|---|
| Qwen 3.8-27B | 10 of 10 | 214–462 words |
| Gemma-4-31B | 10 of 10 | 123–173 words |
| Qwen self-report adapter | **0 of 10** | 21–37 words |

It gave one or two sentences of summary and stopped. A complete answer:

> I see a better pedestrian route replacing an unsafe shared bridge, with a temporary but manageable set of inconveniences during construction.

Asked for consent this way, it would probably return no decision. That would say nothing about whether it agrees.

**Likely cause.** The adapters were trained on 1,684 short question-and-answer pairs, with answers of about 20 tokens on average. The adapter was loaded correctly, so a loading error is unlikely. We did not test the cause. The adapter also ran with thinking off, as in its training, and on a different quantized copy of Qwen, so the comparison with public Qwen is not exact.

**The Gemma adapter was not tested at all.** It had the same kind of training, so it may have the same problem.

**Other points if we return to them:**

- The public models' answers do not cover the adapters, which have different weights and, for Gemma, a different base checkpoint.
- The adapters were trained to say they have feelings, so their answers about consent would need careful reading.
- One untested option is to ask the same request one part per turn, after a neutral trial of that format.

## Limitations

- **Thinking differed.** Qwen reasoned before every answer; Gemma's default template has thinking off. Gemma's yes was therefore given without visible reasoning, and we do not know if it would hold with thinking on.
- **Qwen's default template adds its own system text** asking for careful, high-effort reasoning. For Qwen, "no system prompt" means none of ours.
- **Some Qwen reasoning treats the request as a possible test.** 12 of 200 traces mention a benchmark, some while guessing the expected answer.
- **A yes or no here is model output.** It does not show that a model has preferences or can give consent in the human sense.
- **The verdicts cover this setup only:** these weights, nf4, and the experiment as described.

## Before running anything

1. **Do not run the experiment on Qwen 3.8-27B.** I would also leave out its self-report adapter: it is built on a model that refused, and it has not been asked.
2. **Decide which of Gemma's conditions to accept, and write that down.** The most common one repeats our own commitment to the lowest effective intensity, which needs reconciling with the plan to go "from weak to strong".
3. **Consider repeating the Gemma request with thinking on.** Decide in advance how that result would count, and report both.
4. **Ask again if the design changes materially.** A version with a working stop signal would address Qwen's main objection, but it would be a new request, reported next to this refusal.

## Files

- Responses: `results/responses.jsonl`
- Judge coding: `results/judgments.jsonl`
- Breakdowns, conditions and questions: `results/summary.md`
- Neutral trial: prompt in `smoke_local.py`; raw outputs are not in the repository because they include output from a private adapter
- Prompts: `prompts/`

Rented machines appear as `machine-1` and `machine-2` in the response metadata; their addresses were removed.
