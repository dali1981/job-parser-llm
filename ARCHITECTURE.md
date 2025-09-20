# Job Parser LLM Architecture

## Purpose
The library ingests raw job-posting text and produces a structured `JobData` payload enriched with parsing metadata. It combines large language models (LLMs), deterministic chunking, and rule-based fallbacks to stay resilient when generations fail.

## High-Level Flow
1. **JobParser.parse** receives raw text and light configuration (model name/device, chunking params).
2. **Model Resolution** uses `model_registry` to pick a `ModelConfig`, then builds a provider-specific `BaseModel` (currently `QwenModel`). Optional caching keeps the loaded model in memory.
3. **Chunking** (`chunking.strategies`) normalises the text and splits it into `Chunk` objects (token counts, semantic markers, priority scores).
4. **Extraction Loop** iterates through fallback strategies:
   - `LLM` extraction calls `_extract_with_llm`, pulls the top priority chunks, and queries the model with optimised prompts.
   - `Rules` extraction falls back to lightweight regex heuristics for title/skills/budget.
   - `Partial` extraction returns a minimal stub if all else fails.
5. **Post-processing** merges multi-chunk extractions, computes confidence, attaches metadata, and materialises a `JobData` Pydantic model.
6. **Batch Mode** simply runs `parse` in a loop while preserving individual error information.

## Core Modules
- **`parser.py`** – Orchestrates the end-to-end pipeline: validation, model loading, chunking strategy selection, fallback control flow, metadata construction, and batch handling. Provides the convenience `parse_job` entry point.
- **`models/`** – Defines abstraction for inference backends.
  - `base.py`: `BaseModel` contract plus shared utilities (device resolution, memory checks), `ModelConfig` dataclass, and domain-specific errors.
  - `qwen.py`: Concrete implementation backed by Hugging Face Transformers with optional 4-bit quantisation.
  - `registry.py`: Catalog of supported models with tiering, automatic selection logic, and heuristics for available memory/context needs.
- **`chunking/strategies.py`** – Implements `BaseChunker` alongside `SlidingWindow`, `Semantic`, and `Hybrid` strategies. Responsible for text cleaning, priority scoring, overlap bookkeeping, and sentence-aware boundaries.
- **`extractors/prompts.py`** – Prompt templates and model-aware formatting (`PromptOptimizer`). Encodes JSON schema expectations, field-specific prompts, and fallback regex patterns.
- **`schemas/job.py`** – Pydantic models describing structured output (`JobData`, nested `BudgetInfo`, `Metadata`). Supplies helper utilities (dict export, completeness checks).
- **`utils/cache.py`** – In-memory caches for models (`ModelCache`, singleton with LRU eviction) and extracted results (`ResultCache`, keying heuristics). Enables reuse across parser instances.
- **`utils/logger.py`** – Centralised logging configuration to keep consistent formatting/levels across components.
- **`examples/` & `tests/`** – Usage illustration and smoke-test harness (currently minimal).

## Data Contracts
- **Input**: Arbitrary job posting string, optionally truncated by `max_length`.
- **Chunks**: `Chunk` dataclass encapsulates raw text slices with positional metadata and priority scores used to rank relevance.
- **Model I/O**: Prompts instruct LLMs to emit exact JSON conforming to `JobData`. `_parse_json_response` sanitises markdown fences and extracts the first valid JSON object.
- **Output**: `JobData` instance with structured fields and a `Metadata` block (model used, processing time, strategy, confidence, chunking config).

## Extensibility Points
- **Model Providers**: Add new subclasses of `BaseModel` and extend `_load_optimal_model` plus prompt optimisations for each provider.
- **Chunking**: Plug in new strategies via `ChunkingStrategy` enum and `create_chunker` factory.
- **Fallbacks**: Augment `_extract_with_fallback` with additional strategies (e.g., cached results, external APIs).
- **Caching**: Tune capacity via environment variables or extend `ModelCache` policy.

## Operational Considerations
- Hugging Face models are lazily loaded and may require GPU/accelerator support; quantisation reduces memory footprint on CUDA devices.
- Logging defaults to INFO; downstream apps can pass a different level to `JobParser`.
- Batch parsing reuses the same parser instance to avoid reloading models between texts.
- Error-handling returns a `JobData` payload with an "Error:" title plus metadata describing the failure path.

## Known Limitations (as of this review)
- Only Qwen providers have an implementation; other registry entries will raise `NotImplementedError` at load time.
- `ResultCache` is defined but not yet wired into the parsing loop.
- Unit tests currently depend on real model inference, which hinders automated CI.
