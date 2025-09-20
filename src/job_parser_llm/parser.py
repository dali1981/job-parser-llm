"""Main parser interface and implementation."""

import json
import logging
import time
from typing import Dict, Any, Optional, List, Union

from .schemas.job import JobData, BudgetInfo, Metadata
from .models.registry import model_registry
from .models.base import BaseModel, ModelLoadError, GenerationError, ModelNotAvailableError
from .models.qwen import QwenModel
from .chunking.strategies import create_chunker, ChunkingStrategy, Chunk
from .extractors.prompts import create_extraction_prompt, PromptOptimizer
from .utils.cache import ModelCache
from .utils.logger import setup_logger


class JobParser:
    """Main job parser class with multi-model support and intelligent fallback."""

    def __init__(
        self,
        model: str = "auto",
        device: str = "auto",
        chunk_size: int = 800,
        overlap: int = 150,
        chunking_strategy: ChunkingStrategy = ChunkingStrategy.HYBRID,
        cache_models: bool = True,
        log_level: str = "INFO",
        max_chunks: int = 5,  # Increased from hardcoded 3
        enable_result_cache: bool = True,
        enable_rule_fallback: bool = True,
        enable_partial_fallback: bool = True,
    ):
        """
        Initialize the job parser.

        Args:
            model: Model name or "auto" for automatic selection
            device: Device to use ("auto", "cuda", "mps", "cpu")
            chunk_size: Size of text chunks in tokens
            overlap: Overlap between chunks in tokens
            chunking_strategy: Strategy for text chunking
            cache_models: Whether to cache loaded models
            log_level: Logging level
            max_chunks: Maximum number of chunks to process per text
            enable_result_cache: Whether to enable result caching
            enable_rule_fallback: Whether to enable rule-based fallback extraction
            enable_partial_fallback: Whether to enable partial fallback extraction
        """
        self.model_name = model
        self.device = device
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.chunking_strategy = chunking_strategy
        self.cache_models = cache_models
        self.max_chunks = max_chunks
        self.enable_result_cache = enable_result_cache
        self.enable_rule_fallback = enable_rule_fallback
        self.enable_partial_fallback = enable_partial_fallback

        # Set up logging
        self.logger = setup_logger(log_level)

        # Initialize components
        self.chunker = create_chunker(chunking_strategy, chunk_size, overlap)
        self.model_cache = ModelCache() if cache_models else None

        # Initialize result cache
        from .utils.cache import ResultCache
        self.result_cache = ResultCache() if enable_result_cache else None

        # Model will be loaded lazily
        self._model: Optional[BaseModel] = None
        self._model_config = None

    def parse(
        self,
        text: str,
        return_confidence: bool = True,
        extract_fields: Optional[List[str]] = None,
        max_length: Optional[int] = None,
    ) -> JobData:
        """
        Parse job text and extract structured information.

        Args:
            text: Job posting text to parse
            return_confidence: Whether to include confidence scores
            extract_fields: Specific fields to extract (None for all)
            max_length: Maximum text length to process

        Returns:
            JobData object with extracted information
        """
        start_time = time.time()

        try:
            # Validate input
            if not text or not text.strip():
                return self._create_empty_result("Empty input text")

            # Truncate if needed
            if max_length and len(text) > max_length:
                text = text[:max_length] + "..."
                self.logger.info(f"Truncated text to {max_length} characters")

            # Load model if not already loaded
            if not self._model:
                self._load_optimal_model(text)

            # Check result cache first
            if self.result_cache and self._model:
                cached_result = self.result_cache.get(
                    text, self._model.config.name, self.chunk_size
                )
                if cached_result:
                    self.logger.info("Using cached result")
                    # Update processing time and return cached result
                    processing_time = time.time() - start_time
                    cached_result = cached_result.copy()

                    # Update processing time in metadata
                    if 'metadata' in cached_result:
                        metadata_dict = cached_result['metadata']
                        if isinstance(metadata_dict, dict):
                            metadata_dict['processing_time'] = processing_time
                        else:
                            # If it's a Metadata object, convert to dict and update
                            metadata_dict = metadata_dict.model_dump() if hasattr(metadata_dict, 'model_dump') else metadata_dict.__dict__
                            metadata_dict['processing_time'] = processing_time
                            cached_result['metadata'] = metadata_dict

                    return JobData(**cached_result)

            # Process text
            result = self._extract_with_fallback(text, extract_fields)

            # Calculate processing time
            processing_time = time.time() - start_time

            # Create metadata
            if isinstance(result, dict):
                chunks_processed = result.get('_chunks_processed', 1)
                confidence = result.get('_confidence', 0.0)
                strategy = result.get('_strategy', 'llm')
                fallback_reason = result.get('_fallback_reason')
            else:
                chunks_processed = getattr(result, '_chunks_processed', 1)
                confidence = getattr(result, '_confidence', 0.8)
                strategy = getattr(result, '_strategy', 'llm')
                fallback_reason = getattr(result, '_fallback_reason', None)

            metadata = Metadata(
                model_used=self._model.config.name if self._model else "fallback",
                processing_time=processing_time,
                chunks_processed=chunks_processed,
                confidence=confidence,
                strategy=strategy,
                chunk_size=self.chunk_size,
                overlap=self.overlap,
                fallback_reason=fallback_reason,
            )

            # Convert dict result to JobData if needed
            if isinstance(result, dict):
                # Remove internal fields
                clean_result = {k: v for k, v in result.items() if not k.startswith('_')}
                clean_result['metadata'] = metadata

                # Cache the result if caching is enabled
                if self.result_cache and self._model:
                    # Convert metadata to dict for clean serialization
                    cache_data = clean_result.copy()
                    cache_data['metadata'] = metadata.model_dump()
                    self.result_cache.set(
                        text, self._model.config.name, self.chunk_size, cache_data
                    )

                return JobData(**clean_result)
            else:
                result.metadata = metadata

                # Cache the result if caching is enabled
                if self.result_cache and self._model:
                    # Use model_dump() to avoid Pydantic internals
                    result_dict = result.model_dump()
                    self.result_cache.set(
                        text, self._model.config.name, self.chunk_size, result_dict
                    )

                return result

        except ModelNotAvailableError:
            # Re-raise model availability errors - these should not be caught
            raise
        except Exception as e:
            self.logger.error(f"Parsing failed: {e}")
            processing_time = time.time() - start_time
            return self._create_error_result(str(e), processing_time)

    def _load_optimal_model(self, text: str) -> None:
        """Load the optimal model for the given text."""
        if self.model_name == "auto":
            # Automatic model selection
            model_name, model_config = model_registry.select_optimal_model(
                device=self.device,
                text_length=len(text),
                prefer_accuracy=True,
            )
        else:
            # Use specified model - this will raise ModelNotAvailableError if not found
            model_config = model_registry.assert_model_available(self.model_name)
            model_name = self.model_name

        self._model_config = model_config

        # Check cache first
        if self.model_cache:
            cached_model = self.model_cache.get(model_name)
            if cached_model:
                self._model = cached_model
                self.logger.info(f"Using cached model: {model_name}")
                return

        # Load new model
        self.logger.info(f"Loading model: {model_name}")

        try:
            # Create model instance based on provider
            if model_config.provider in ["qwen"]:
                self._model = QwenModel(model_config, self.device, quantized=True)
            else:
                # Try to use template models for future providers
                try:
                    from .models.template import create_model_instance
                    self._model = create_model_instance(model_config, self.device, quantized=True)
                    self.logger.info(f"Using template model for provider: {model_config.provider}")
                except ImportError:
                    # Template models not available, raise specific error
                    available_providers = ["qwen"]
                    raise ModelNotAvailableError(model_name, model_config.provider, available_providers)

            # Load the model
            self._model.load()

            # Cache if enabled
            if self.model_cache:
                self.model_cache.set(model_name, self._model)

        except ModelNotAvailableError:
            # Re-raise model availability errors as-is
            raise
        except Exception as e:
            self.logger.error(f"Failed to load model {model_name}: {e}")
            raise ModelLoadError(model_name, str(e))

    def _extract_with_fallback(
        self,
        text: str,
        extract_fields: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Extract information with fallback strategies."""

        # Build strategies list based on configuration
        strategies = [(self._extract_with_llm, "llm", None)]

        if self.enable_rule_fallback:
            strategies.append((self._extract_with_rules, "rules", "LLM extraction failed"))

        if self.enable_partial_fallback:
            strategies.append((self._extract_partial, "partial", "All extraction methods failed"))

        last_error = None
        for strategy_func, strategy_name, fallback_reason in strategies:
            try:
                self.logger.info(f"Attempting extraction with strategy: {strategy_name}")
                result = strategy_func(text, extract_fields)
                result['_strategy'] = strategy_name
                result['_confidence'] = self._calculate_confidence(result, strategy_name)
                result['_fallback_reason'] = fallback_reason
                return result

            except Exception as e:
                self.logger.warning(f"Strategy {strategy_name} failed: {e}")
                last_error = e
                continue

        # All strategies failed
        raise Exception(f"All extraction strategies failed. Last error: {last_error}")

    def _extract_with_llm(
        self,
        text: str,
        extract_fields: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Extract information using the loaded LLM."""
        if not self._model:
            raise RuntimeError("No model loaded")

        # Chunk text if needed
        chunks = self.chunker.chunk_text(text)
        if not chunks:
            raise ValueError("Text chunking failed")

        self.logger.info(f"Processing {len(chunks)} chunks")

        # Process chunks (use configurable number of top chunks by priority)
        top_chunks = sorted(chunks, key=lambda x: x.priority_score, reverse=True)[:self.max_chunks]

        extractions = []
        for chunk in top_chunks:
            try:
                extraction = self._extract_from_chunk(chunk, extract_fields)
                if extraction:
                    extractions.append(extraction)
            except Exception as e:
                self.logger.warning(f"Failed to extract from chunk {chunk.chunk_id}: {e}")
                # Continue processing other chunks instead of failing completely
                continue

        if not extractions:
            raise RuntimeError("Failed to extract from any chunks")

        # Merge extractions
        merged_result = self._merge_extractions(extractions)
        merged_result['_chunks_processed'] = len(top_chunks)

        return merged_result

    def _extract_from_chunk(self, chunk: Chunk, extract_fields: Optional[List[str]] = None) -> Optional[Dict[str, Any]]:
        """Extract information from a single chunk."""
        try:
            # Create optimized prompt (consider extract_fields if provided)
            if extract_fields:
                prompt = create_extraction_prompt(chunk.text, self._model.config.name, fields=extract_fields)
            else:
                prompt = create_extraction_prompt(chunk.text, self._model.config.name)

            # Generate response
            response = self._model.generate(prompt, max_tokens=1024)

            # Parse JSON response with enhanced tolerance
            result = self._parse_json_response(response)

            # Validate that we got some meaningful data
            if not result or not isinstance(result, dict):
                self.logger.warning(f"Invalid extraction result from chunk {chunk.chunk_id}")
                return None

            # Accept partial results - don't require all fields to be present
            # Filter result based on extract_fields if specified, preserving mandatory metadata
            if extract_fields:
                # Always preserve internal/metadata fields that start with '_'
                filtered_result = {}

                # Add requested fields
                for field in extract_fields:
                    if field in result:
                        filtered_result[field] = result[field]

                # Always preserve mandatory metadata keys
                for key, value in result.items():
                    if key.startswith('_'):
                        filtered_result[key] = value

                return filtered_result if any(k in extract_fields for k in result.keys()) else result

            return result

        except Exception as e:
            self.logger.error(f"Chunk extraction failed: {str(e)[:100]}...")  # Limit error message length
            self.logger.debug(f"Full error details: {e}")
            # Return None to indicate failure, but don't raise exception
            return None

    def _parse_json_response(self, response: str) -> Dict[str, Any]:
        """Parse JSON response from model, handling common issues."""
        # Clean response
        response = response.strip()

        # Remove markdown code blocks if present
        if response.startswith('```'):
            lines = response.split('\n')
            if len(lines) > 2:
                response = '\n'.join(lines[1:-1])
            elif len(lines) == 2:
                response = lines[1]
            else:
                response = ''

        # Try multiple strategies to parse JSON
        strategies = [
            self._parse_json_basic,
            self._parse_json_with_repair,
            self._parse_json_extract_first,
            self._parse_json_extract_multiple
        ]

        last_error = None
        for strategy in strategies:
            try:
                result = strategy(response)
                if result:
                    self.logger.debug(f"JSON parsed successfully using {strategy.__name__}")
                    return result
            except Exception as e:
                self.logger.debug(f"Strategy {strategy.__name__} failed: {e}")
                last_error = e
                continue

        # All strategies failed
        self.logger.error(f"All JSON parsing strategies failed. Last error: {last_error}")
        self.logger.debug(f"Original response was: {response[:200]}...")  # Truncate for readability
        raise json.JSONDecodeError(f"All parsing strategies failed: {last_error}", response, 0)

    def _parse_json_basic(self, response: str) -> Dict[str, Any]:
        """Basic JSON parsing strategy."""
        return json.loads(response)

    def _parse_json_with_repair(self, response: str) -> Dict[str, Any]:
        """JSON parsing with common repairs."""
        # Remove any text before first {
        start_idx = response.find('{')
        if start_idx > 0:
            response = response[start_idx:]

        # Remove any text after last }
        end_idx = response.rfind('}')
        if end_idx >= 0:
            response = response[:end_idx + 1]

        # Remove trailing text that might interfere
        response = response.strip()

        # Try to fix common JSON issues
        # Remove trailing commas
        import re
        response = re.sub(r',(\s*[}\]])', r'\1', response)

        return json.loads(response)

    def _parse_json_extract_first(self, response: str) -> Dict[str, Any]:
        """Extract the first valid JSON object from response."""
        import re

        # Find all potential JSON objects
        brace_count = 0
        start_pos = None

        for i, char in enumerate(response):
            if char == '{':
                if brace_count == 0:
                    start_pos = i
                brace_count += 1
            elif char == '}':
                brace_count -= 1
                if brace_count == 0 and start_pos is not None:
                    # Found complete JSON object
                    json_str = response[start_pos:i + 1]
                    try:
                        result = json.loads(json_str)
                        # Ensure we got a dict, not just any JSON
                        if isinstance(result, dict):
                            return result
                    except json.JSONDecodeError:
                        pass
                    # Continue looking
                    start_pos = None

        raise json.JSONDecodeError("No valid JSON object found", response, 0)

    def _parse_json_extract_multiple(self, response: str) -> Dict[str, Any]:
        """Extract and merge multiple JSON objects from response."""
        import re

        json_objects = []
        brace_count = 0
        start_pos = None

        for i, char in enumerate(response):
            if char == '{':
                if brace_count == 0:
                    start_pos = i
                brace_count += 1
            elif char == '}':
                brace_count -= 1
                if brace_count == 0 and start_pos is not None:
                    # Found complete JSON object
                    json_str = response[start_pos:i + 1]
                    try:
                        obj = json.loads(json_str)
                        json_objects.append(obj)
                    except json.JSONDecodeError:
                        pass
                    start_pos = None

        if not json_objects:
            raise json.JSONDecodeError("No valid JSON objects found", response, 0)

        # Merge all objects
        merged = {}
        for obj in json_objects:
            if isinstance(obj, dict):
                merged.update(obj)

        return merged if merged else json_objects[0]

    def _merge_extractions(self, extractions: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Merge multiple extractions into a single result."""
        if len(extractions) == 1:
            return extractions[0]

        merged = {}

        # Merge each field using appropriate strategy
        all_keys = set()
        for ext in extractions:
            all_keys.update(ext.keys())

        for key in all_keys:
            values = [ext.get(key) for ext in extractions if ext.get(key) is not None]

            if not values:
                merged[key] = None
            elif len(values) == 1:
                merged[key] = values[0]
            else:
                # Merge strategy based on field type
                merged[key] = self._merge_field_values(key, values)

        return merged

    def _merge_field_values(self, field: str, values: List[Any]) -> Any:
        """Merge multiple values for a specific field."""
        if field == "skills":
            # Merge skill lists
            all_skills = []
            for val in values:
                if isinstance(val, list):
                    all_skills.extend(val)
            # Remove duplicates while preserving order
            seen = set()
            unique_skills = []
            for skill in all_skills:
                if skill.lower() not in seen:
                    seen.add(skill.lower())
                    unique_skills.append(skill)
            return unique_skills[:10]  # Limit to top 10

        elif field == "description":
            # Use the longest description
            return max(values, key=len)

        elif field == "title":
            # Use the most complete title
            return max(values, key=len)

        elif field == "budget":
            # Use the most complete budget info
            complete_budgets = [v for v in values if isinstance(v, dict) and v.get('min') or v.get('max')]
            if complete_budgets:
                return complete_budgets[0]
            return values[0]

        else:
            # Default: use first non-null value
            return values[0]

    def _extract_with_rules(
        self,
        text: str,
        extract_fields: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Fallback rule-based extraction."""
        # This would implement regex-based extraction
        # For now, return basic structure
        return {
            "title": self._extract_title_with_rules(text),
            "skills": self._extract_skills_with_rules(text),
            "budget": self._extract_budget_with_rules(text),
        }

    def _extract_partial(
        self,
        text: str,
        extract_fields: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Last resort partial extraction."""
        return {
            "title": "Job Posting",  # Generic fallback
            "description": text[:200] + "..." if len(text) > 200 else text,
        }

    def _extract_title_with_rules(self, text: str) -> Optional[str]:
        """Extract title using regex patterns."""
        import re

        patterns = [
            r'^([^.\n]+(?:developer|engineer|designer|analyst|manager|specialist)[^.\n]*)',
            r'([A-Z][^.\n]*(?:needed|required|wanted)[^.\n]*)',
            r'^([^.\n]{10,80})',  # First line if reasonable length
        ]

        for pattern in patterns:
            match = re.search(pattern, text, re.IGNORECASE | re.MULTILINE)
            if match:
                title = match.group(1).strip()
                if len(title) > 10:
                    return title

        return None

    def _extract_skills_with_rules(self, text: str) -> Optional[List[str]]:
        """Extract skills using regex patterns."""
        import re

        skills = []
        text_lower = text.lower()

        # Common programming languages
        programming_langs = [
            'python', 'javascript', 'java', 'c#', 'c++', 'php', 'ruby', 'go', 'rust',
            'kotlin', 'swift', 'typescript', 'scala', 'r', 'matlab', 'perl', 'shell',
            'bash', 'powershell', 'sql', 'html', 'css'
        ]

        # Frameworks and libraries
        frameworks = [
            'react', 'angular', 'vue', 'django', 'flask', 'spring', 'express',
            'laravel', 'rails', 'next.js', 'nuxt', 'gatsby', 'svelte', 'jquery',
            'bootstrap', 'tailwind', 'material-ui', 'node.js', 'docker', 'kubernetes'
        ]

        # Technologies and platforms
        technologies = [
            'aws', 'azure', 'gcp', 'firebase', 'mongodb', 'postgresql', 'mysql',
            'redis', 'elasticsearch', 'git', 'github', 'gitlab', 'jenkins', 'ci/cd',
            'rest', 'graphql', 'api', 'microservices', 'devops', 'machine learning',
            'ai', 'data science', 'blockchain', 'web3'
        ]

        all_skills = programming_langs + frameworks + technologies

        # Define known acronyms that should stay uppercase
        acronyms = {
            'sql', 'html', 'css', 'xml', 'json', 'rest', 'soap', 'http', 'https',
            'tcp', 'udp', 'ip', 'dns', 'ssl', 'tls', 'api', 'sdk', 'ide', 'cli',
            'gui', 'url', 'uri', 'uuid', 'jwt', 'oauth', 'saml', 'ldap', 'smtp',
            'ftp', 'ssh', 'vpn', 'cdn', 'orm', 'mvc', 'mvp', 'mvvm', 'seo',
            'crm', 'erp', 'bi', 'etl', 'nosql', 'crud', 'acid', 'gdpr', 'aws',
            'gcp', 'ai', 'ml', 'nlp', 'cv', 'ar', 'vr', 'iot', 'ios', 'ui',
            'ux', 'qa', 'qc', 'ci', 'cd', 'tdd', 'bdd', 'ddd', 'pii', 'sla',
            'kpi', 'roi', 'b2b', 'b2c', 'saas', 'paas', 'iaas', 'devops'
        }

        # Look for skill mentions in text
        for skill in all_skills:
            # Use word boundaries to avoid partial matches
            pattern = r'\b' + re.escape(skill.lower()) + r'\b'
            if re.search(pattern, text_lower):
                # Preserve case for known acronyms, otherwise title case
                if skill.lower() in acronyms:
                    skills.append(skill.upper())
                elif len(skill) <= 2:
                    skills.append(skill.upper())
                else:
                    skills.append(skill.title())

        # Look for skill patterns like "experience with X" or "knowledge of Y"
        skill_patterns = [
            r'(?:experience with|knowledge of|proficient in|skilled in|expertise in)\s+([^,.;]+)',
            r'(?:must know|should know|required:)\s*([^,.;]+)',
            r'(?:technologies:|skills:|requirements:)\s*([^,.;]+)'
        ]

        for pattern in skill_patterns:
            matches = re.findall(pattern, text_lower, re.IGNORECASE)
            for match in matches:
                # Extract individual skills from the match
                extracted = re.split(r'[,&/\s]+', match.strip())
                for skill in extracted:
                    skill = skill.strip()
                    if len(skill) > 2 and skill.lower() not in [s.lower() for s in skills]:
                        # Apply same casing logic as above
                        if skill.lower() in acronyms:
                            skills.append(skill.upper())
                        elif len(skill) <= 2:
                            skills.append(skill.upper())
                        else:
                            skills.append(skill.title())

        return skills[:10] if skills else None  # Limit to top 10

    def _extract_budget_with_rules(self, text: str) -> Optional[Dict[str, Any]]:
        """Extract budget using regex patterns."""
        import re

        # Budget patterns (order matters - more specific patterns first)
        patterns = [
            # Hourly rate: $25/hr, $25 per hour, $25/hour (must come before range patterns)
            (r'\$(\d+(?:\.\d{2})?)\s*(?:/hr|/hour|per hour)', 'hourly'),
            # Range with hourly context: $25-$50/hr, $40-60 per hour
            (r'\$(\d+(?:\.\d{2})?)\s*[-–—]\s*\$?(\d+(?:\.\d{2})?)\s*(?:/hr|/hour|per hour)', 'range'),
            # Range: $1000-$2000, general ranges
            (r'\$(\d+(?:\.\d{2})?)\s*[-–—]\s*\$(\d+(?:\.\d{2})?)', 'range'),
            # Range with "to": $1000 to $2000
            (r'\$(\d+(?:,\d{3})*|\d+)\s*(?:to)\s*\$(\d+(?:,\d{3})*|\d+)', 'range'),
            # Fixed budget: $1000, $1,000, $1k, $1K (must come last as it's most general)
            (r'\$(\d{1,3}(?:,\d{3})*|\d+)\s*(?:k|K)?(?:\s*(?:fixed|total|budget))?', 'fixed'),
        ]

        for pattern, budget_type in patterns:
            matches = re.findall(pattern, text, re.IGNORECASE)
            if matches:
                match = matches[0]  # Take first match

                if budget_type == 'hourly':
                    rate = float(match) if isinstance(match, str) else float(match[0])
                    return {
                        'type': 'hourly',
                        'min': rate,
                        'max': rate,
                        'currency': 'USD'
                    }

                elif budget_type == 'range':
                    if isinstance(match, tuple) and len(match) >= 2:
                        min_val = float(str(match[0]).replace(',', ''))
                        max_val = float(str(match[1]).replace(',', ''))

                        # Determine type based on the pattern that matched
                        if '/hr' in pattern or 'per hour' in pattern:
                            result_type = 'hourly'
                        else:
                            result_type = 'range'

                        return {
                            'type': result_type,
                            'min': min_val,
                            'max': max_val,
                            'currency': 'USD'
                        }

                elif budget_type == 'fixed':
                    amount = match if isinstance(match, str) else match[0]
                    # Handle 'k' suffix
                    if str(amount).endswith(('k', 'K')):
                        amount = float(str(amount)[:-1]) * 1000
                    else:
                        amount = float(str(amount).replace(',', ''))

                    return {
                        'type': 'fixed',
                        'min': amount,
                        'max': amount,
                        'currency': 'USD'
                    }

        return None

    def _calculate_confidence(self, result: Dict[str, Any], strategy: str) -> float:
        """Calculate confidence score for the extraction."""
        confidence = 0.0

        # Base confidence by strategy
        strategy_confidence = {
            "llm": 0.9,
            "rules": 0.6,
            "partial": 0.3,
        }
        confidence = strategy_confidence.get(strategy, 0.5)

        # Adjust based on completeness (exclude internal fields starting with '_')
        non_null_fields = sum(
            1 for k, v in result.items()
            if not k.startswith('_') and v is not None and v != ''
        )
        total_fields = 10  # Expected number of fields (title, description, skills, budget, etc.)
        completeness = non_null_fields / total_fields
        confidence *= (0.5 + 0.5 * completeness)

        return min(confidence, 1.0)

    def _create_empty_result(self, reason: str) -> JobData:
        """Create an empty result with metadata."""
        metadata = Metadata(
            model_used="none",
            processing_time=0.0,
            chunks_processed=0,
            confidence=0.0,
            strategy="empty",
            chunk_size=self.chunk_size,
            overlap=self.overlap,
        )

        return JobData(metadata=metadata)

    def _create_error_result(self, error_msg: str, processing_time: float) -> JobData:
        """Create an error result with metadata."""
        metadata = Metadata(
            model_used="error",
            processing_time=processing_time,
            chunks_processed=0,
            confidence=0.0,
            strategy="error",
            chunk_size=self.chunk_size,
            overlap=self.overlap,
        )

        return JobData(
            title=f"Error: {error_msg}",
            metadata=metadata
        )

    def list_available_models(self) -> Dict[str, Any]:
        """List all available models and their configurations."""
        models = model_registry.list_models()
        return {
            name: {
                "name": config.name,
                "repository_id": config.repository_id,
                "max_tokens": config.max_tokens,
                "context_length": config.context_length,
                "memory_gb": config.quantized_memory_gb,
                "provider": config.provider,
            }
            for name, config in models.items()
        }

    def parse_batch(
        self,
        texts: List[str],
        batch_size: int = 4,
        **kwargs
    ) -> List[JobData]:
        """Parse multiple job texts in batches."""
        results = []

        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            self.logger.info(f"Processing batch {i//batch_size + 1}/{(len(texts) + batch_size - 1)//batch_size}")

            batch_results = []
            for text in batch:
                try:
                    result = self.parse(text, **kwargs)
                    batch_results.append(result)
                except Exception as e:
                    self.logger.error(f"Failed to parse text in batch: {e}")
                    batch_results.append(self._create_error_result(str(e), 0.0))

            results.extend(batch_results)

        return results


# Convenience function for simple usage
def parse_job(
    text: str,
    model: str = "auto",
    device: str = "auto",
    return_confidence: bool = True,
    max_length: Optional[int] = None,
    extract_fields: Optional[List[str]] = None,
) -> JobData:
    """
    Parse a job posting text and extract structured information.

    This is the main entry point for the library, providing a simple
    interface for job text parsing.

    Args:
        text: Job posting text to parse
        model: Model to use ("auto" for automatic selection)
        device: Device to use ("auto", "cuda", "mps", "cpu")
        return_confidence: Whether to include confidence scores
        max_length: Maximum text length to process
        extract_fields: Specific fields to extract

    Returns:
        JobData object with extracted information

    Example:
        >>> from job_parser_llm import parse_job
        >>> result = parse_job("Python Developer needed...")
        >>> print(result.title)
        "Python Developer"
    """
    parser = JobParser(model=model, device=device)
    return parser.parse(
        text=text,
        return_confidence=return_confidence,
        max_length=max_length,
        extract_fields=extract_fields,
    )