"""
llm_layer/generate.py - Member 3: the LLM layer, plugged into the app through
integration/registry.py (see integration/contracts.py).

    MODEL_IDS                                   models offered in the sidebar (Model A = first)
    generate_answer(model_id, ctx)      -> AnswerResult   chat answer from the retrieved rows
    generate_explanation(model_id, payload) -> AnswerResult   prose for a podium prediction

ctx     = {"question", "intent", "template", "entities", "rows", "scope"}   (pipeline.answer_models)
payload = see integration.pipeline.prediction_payload

Rules:
  * the model only rewrites the retrieved rows / the prediction payload; it never answers
    from memory (grounding rules in prompts.py)
  * any failure (no key, network, provider error) -> AnswerResult(error=True, fallback=True);
    the pipeline then shows only "API connection error" and the wording taken from the rows
  * prompt, latency and tokens are filled for the turn log
"""
import sys
import time

from integration.contracts import AnswerResult

from . import prompts
from .client import chat

# Three families, three sizes (all free on Groq). Order = default order in the sidebar.
MODEL_IDS = [
    "openai/gpt-oss-120b",     # OpenAI gpt-oss, 120B - deployed default (Model A): best with prompt v2, zero-shot
    "qwen/qwen3.8-27b",        # Alibaba Qwen, 27B    - Model B
    "allam-2-7b",              # SDAIA ALLaM, 7B      - compared, not recommended (adds facts)
]
MODEL_INFO = {
    "qwen/qwen3.8-27b": "Alibaba Qwen 3.8, 27B (medium)",
    "openai/gpt-oss-120b": "OpenAI gpt-oss, 120B (large)",
    "allam-2-7b": "SDAIA ALLaM 2, 7B (small)",
}

# Deployed prompt settings, chosen from the evaluation in llm_layer/eval (results/scores_v1/v2.csv):
# gpt-oss-120b + prompt v2 + zero-shot = correctness 1.000, faithfulness 1.000, "not enough" 1.000,
# over-refusal 0.000, ~3 s per answer, ~650 input tokens (few-shot costs ~3.5x the input tokens for no gain).
PROMPT_VERSION = "v2"
FEW_SHOT = False

NO_DATA_MESSAGE = "The knowledge graph has no data for that question."


def _failed(model_id, msgs, t0, err):
    print(f"[llm_layer] {model_id} call failed: {err}", file=sys.stderr)   # detail for the developer only
    return AnswerResult(model=model_id, error=True, fallback=True,
                        latency_s=round(time.time() - t0, 3),
                        prompt=prompts.messages_as_text(msgs) if msgs else "")


def generate_answer(model_id, ctx, prompt_version=None, few_shot=None, retries=1):
    version = prompt_version or PROMPT_VERSION
    shots = FEW_SHOT if few_shot is None else few_shot
    if not ctx.get("rows"):
        # the pipeline normally stops before this; never let the model fill an empty result
        return AnswerResult(model=model_id, text=NO_DATA_MESSAGE)
    msgs = prompts.answer_messages(ctx, version, shots)
    t0 = time.time()
    try:
        text, tin, tout = chat(model_id, msgs, retries=retries)
    except Exception as e:
        return _failed(model_id, msgs, t0, e)
    if not text.strip():
        return _failed(model_id, msgs, t0, "empty reply")
    return AnswerResult(model=model_id, text=text, latency_s=round(time.time() - t0, 3),
                        tokens_in=tin, tokens_out=tout, prompt=prompts.messages_as_text(msgs))


def generate_explanation(model_id, payload, retries=1):
    msgs = prompts.explain_messages(payload)
    t0 = time.time()
    try:
        text, tin, tout = chat(model_id, msgs, max_tokens=1200, retries=retries)
    except Exception as e:
        return _failed(model_id, msgs, t0, e)
    if not text.strip():
        return _failed(model_id, msgs, t0, "empty reply")
    return AnswerResult(model=model_id, text=text, latency_s=round(time.time() - t0, 3),
                        tokens_in=tin, tokens_out=tout, prompt=prompts.messages_as_text(msgs))
