# Improvement Plan

## 1. Harden Model Selection
1. Introduce a dedicated `ModelNotAvailableError` and raise it whenever `_load_optimal_model` encounters a provider without an implementation. Update client code to surface the message instead of crashing with `NotImplementedError`.
2. Limit the registry listing to supported providers (`qwen`) until new backends ship, or mark unsupported entries with metadata so auto-selection can skip them.
3. Add regression tests that exercise manual model selection (`model="mistral-7b"`) and verify the placeholder error path.

## 2. Improve LLM Extraction Reliability
1. Expand chunk coverage
   - Increase the default number of chunks passed to the model (configurable), or implement an adaptive selection that continues pulling chunks until all required fields are filled.
   - Record `_chunks_processed` correctly once merged results are available.
2. Make JSON handling tolerant
   - Add a repair step that strips trailing text, handles repeated JSON blocks, and optionally uses `json5`-style parsing for common formatting mistakes.
   - Log the sanitized payload for observability before raising decoding errors.
3. Recover from partial answers
   - Accept partially-populated dicts from `_extract_from_chunk` and merge per-field instead of treating them as failures.
   - Honour the `extract_fields` argument by tailoring prompts/merging to the requested subset so we do not reject minimal responses.
4. Integrate `ResultCache`
   - Short-circuit repeat parses by hashing the text + model parameters. This keeps deterministic inputs from re-hitting LLM fallbacks and saves latency.

## 3. Strengthen Fallback Layers
1. Flesh out rule-based skill and budget extraction to give meaningful results when invoked.
2. Add metrics to `Metadata` (e.g., `fallback_reason`) so downstream consumers can monitor fallback frequency.
3. Provide configuration toggles to disable specific fallback tiers when a deployment only wants LLM-based results.

## 4. Testing & Tooling
1. Replace the heavy integration test with a stubbed `BaseModel` implementation that returns canned JSON, enabling deterministic unit coverage for merge/confidence logic.
2. Add scenario tests that simulate malformed JSON, partial chunk success, and fallback activation to lock in the improved behaviour.
3. Wire the new error classes and chunk-processing logic into CI, ensuring coverage thresholds capture them.

## 5. Future Model Support (Placeholder)
1. Define a template class for non-Qwen providers so when implementations arrive the registry hooks are already in place.
2. Document the acceptance criteria (quantization support, prompt format, tokenizer requirements) for each upcoming provider before enabling it in `MODEL_CONFIGS`.

**Priority**: Sections 1 and 2 unblock correctness (stop surprise fallbacks). Sections 3–5 can land incrementally once the core pipeline is stable.
