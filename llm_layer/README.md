# Member 3 - LLM layer

Plugged into the app through `integration/registry.py` (contract in `integration/contracts.py`):

| Name | What it does |
|---|---|
| `MODEL_IDS` | `openai/gpt-oss-120b` (OpenAI, 120B, default Model A), `qwen/qwen3.8-27b` (Alibaba, 27B, Model B), `allam-2-7b` (SDAIA, 7B), all on Groq |
| `generate_answer(model_id, ctx)` | rewrites the retrieved rows into 1-3 sentences (prompt: persona + context + task, `prompts.py`) |
| `generate_explanation(model_id, payload)` | explains a podium prediction from its SHAP values, without causal claims |

Deployed settings (`generate.py`): prompt **v2**, **zero-shot**, temperature 0. Any failure returns
`AnswerResult(error=True, fallback=True)`; the app then shows only "API connection error" and the wording
taken from the rows.

**Key:** add `GROQ_API_KEY=...` to `config.txt` (repository root, ignored by git), or set it as an
environment variable. Free key: console.groq.com -> API Keys.

## Files
- `prompts.py`: persona, task v1 and v2, few-shot examples, context builder, explanation prompt
- `client.py`: the Groq call (key loading, rate-limit retries, hidden reasoning removed)
- `generate.py`: the three contract functions
- `eval/`: the evaluation (Section 6)

## Evaluation (run from the repository root)
```
python -m llm_layer.eval.run_comparison --tag v1                       # 3 models x zero/few-shot, prompt v1
python -m llm_layer.eval.run_comparison --tag v2                       # same with prompt v2
python -m llm_layer.eval.run_comparison --tag explain --task explain   # 6 prediction explanations x 3 models
python -m llm_layer.eval.evaluate --tag v1 --compare v2                # scores + before/after table
python -m llm_layer.eval.evaluate --tag explain --task explain         # explanation fidelity
```
Test sets: `eval/test_cases.json` (49 items: 8 intents x 5, 4 out of scope, 2 empty results,
3 "results not enough"; rows in the exact column format of `retrieval/templates.py`, built by
`eval/build_test_cases.py` from `kg/`), `eval/explain_cases.json` (6 payloads from the real predictor,
built by `eval/build_explain_cases.py`). Results go to `eval/results/`.
