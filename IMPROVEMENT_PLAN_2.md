# Follow-up Improvement Plan

## 1. Restore and Finalise `extract_fields`
1. Update `create_extraction_prompt` (and `PromptTemplate.get_extraction_prompt`) to accept an optional `fields` argument, generating a trimmed JSON schema when provided.
2. Add regression coverage that calls `JobParser.parse(..., extract_fields=[...])` with the mocked model to ensure the prompt helper accepts the keyword and that returned payloads omit unrequested fields.
3. Guard `_extract_from_chunk` so that filtering preserves mandatory metadata keys (`_confidence`, `_strategy`) while respecting the supplied field list.

## 2. Make `ModelNotAvailableError` the public contract
1. Inside `_load_optimal_model`, translate unknown model names into `ModelNotAvailableError` instead of `ValueError` so the new exception type is consistently raised.
2. Extend the registry with a helper (e.g. `assert_model_available`) to centralise that mapping and keep error messaging uniform.
3. Update the unit test to exercise the real parse path (call `parser.parse(...)`) after patching `QwenModel` so the test is deterministic while still asserting the new error surface.

## 3. Fix result-cache serialisation & metadata freshness
1. Store cached payloads as plain serialisable dicts via `JobData.model_dump()` / `Metadata.model_dump()` to avoid pydantic internals.
2. When replaying a cached response, overwrite `processing_time` on the `Metadata` object (or dict) before rehydrating so cached calls reflect near-zero runtime.
3. Add a dedicated cache-hit test that asserts the corrected metadata field to prevent regressions.

## 4. Quality Polish (Optional but Recommended)
1. Normalise acronym handling in `_extract_skills_with_rules` (keep `SQL`, `AWS`, etc. uppercase).
2. Consider pruning duplicates in `MODEL_TIERS` when future models are enabled repeatedly (remove entries from `FUTURE_MODEL_CONFIGS` once enabled).
