# Code Review Findings

## Frequent Fallback to Rule-Based Extraction
- `src/job_parser_llm/parser.py:223` restricts LLM processing to the three highest-scoring chunks. Real postings often exceed that span, so essential sections (e.g., compensation blocks at the bottom) never reach the model and parsing falls through to rules.
- `_extract_from_chunk` (`src/job_parser_llm/parser.py:227`) drops the entire chunk whenever JSON decoding fails. Minor formatting issues (double preambles, trailing prose) therefore erase otherwise good extractions, amplifying fallback frequency.
- `_parse_json_response` (`src/job_parser_llm/parser.py:252`) only trims the first/last braces and retries once; any response with multiple JSON objects or stray delimiters still raises `JSONDecodeError`, triggering the rule-based path.
- Because `PromptTemplate.EXTRACTION_TEMPLATE` mandates a dense schema, partial answers (e.g., missing `budget`) are treated as failures instead of merged, again biasing the flow toward regex heuristics.

## Confidence & Metadata Reporting Bugs
- `_calculate_confidence` (`src/job_parser_llm/parser.py:408`) counts any non-null value, including internal keys like `_strategy`, which overstates completeness and reported confidence.
- `_chunks_processed` is retrieved with `getattr(result, '_chunks_processed', 1)` (`src/job_parser_llm/parser.py:103`); when `result` is a dict the fallback is always used, so metadata understates chunk coverage.

## Model Registry Inconsistency
- `_load_optimal_model` (`src/job_parser_llm/parser.py:160`) raises `NotImplementedError` for every provider except `qwen`, yet the registry advertises `mistral`, `zephyr`, `phi-3-mini`, and `tinyllama` (`src/job_parser_llm/models/registry.py:52`). Manual model selection or automatic tiering can therefore crash parsing instead of surfacing a clear "model not available" error.

## Unused API Flags
- `parse(..., extract_fields=...)` is accepted but never influences prompt contents or post-processing (`src/job_parser_llm/parser.py:65`; `extract_fields` is forwarded but ignored downstream). Callers expecting scoped extraction get full payloads regardless.

## Testing Reliability
- `tests/test_parser.py:6` instantiates `JobParser` without stubbing the model, pulling a 7B checkpoint and performing real inference. This is brittle (slow/offline) and masks unit-level defects while the heavy dependency fails to load.

## Caching Gaps
- `utils.cache.ResultCache` (`src/job_parser_llm/utils/cache.py:114`) is defined but unused. Repeated parses of identical postings still repeat chunking and model inference, which increases cost and the chance of hitting fallback conditions.
