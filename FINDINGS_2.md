# Implementation Review Findings

## 1. `extract_fields` still breaks parsing (Critical)
- Location: `src/job_parser_llm/parser.py:321`
- When `extract_fields` is supplied, the parser now calls `create_extraction_prompt(..., fields=extract_fields)`, but `create_extraction_prompt` in `src/job_parser_llm/extractors/prompts.py:174` still only accepts `(text, model_name)`.
- Result: Python raises `TypeError: create_extraction_prompt() got an unexpected keyword argument 'fields'`, so any caller requesting scoped fields will crash before reaching the LLM. This regresses functionality compared with the previous version.
- Related: even if the signature mismatch were fixed, `PromptTemplate.get_extraction_prompt` (`extractors/prompts.py:118`) ignores the `fields` argument, so prompts would still request all fields contrary to the new behaviour described in the report.

## 2. Unsupported model names never raise `ModelNotAvailableError` (High)
- Location: `src/job_parser_llm/parser.py:196-199`
- The new exception type is only thrown after a `ModelConfig` has been found, yet `model_registry.get_model_config` returns `None` for unknown names. The code immediately raises `ValueError("Unknown model: ...")`, so consumers cannot rely on the promised `ModelNotAvailableError`. The new test `test_model_not_available_error` will fail, and API users still receive the old ValueError path.

## 3. Cached results report stale processing metadata (Medium)
- Location: `src/job_parser_llm/parser.py:112-134`
- Cached payloads store a `Metadata` Pydantic object under the `metadata` key. On a cache hit, the code only updates `processing_time` when the cached value is a dict (`isinstance(..., dict)`), so the adjustment never runs. The cached response reuses the original (longer) processing time, defeating the point of the measurement and failing `test_result_caching`’s expectation that cached calls are faster.

## Additional Observations
- `ResultCache.set` is fed with `result.__dict__.copy()` for `JobData` instances (`parser.py:144-154`). Pydantic v2 includes internal keys such as `model_fields_set` in `__dict__`, which will trigger `TypeError` when rehydrating via `JobData(**cached_result)`. Consider using `model_dump()` instead.
- Rule-based skill extraction title-cases every match (e.g. `SQL` becomes `Sql`), which degrades fidelity for common acronyms. Not new-critical, but worth refining.
