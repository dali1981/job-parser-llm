"""Optimized prompt templates for job information extraction."""

from typing import Dict, List, Optional


class PromptTemplate:
    """Template for creating extraction prompts."""

    SYSTEM_INSTRUCTION = """You are an expert at extracting structured information from job postings.
You excel at identifying key details like job titles, required skills, budget information, and project requirements.
Always return valid JSON with the exact structure requested."""

    # Core extraction prompt optimized for structured output
    EXTRACTION_TEMPLATE = """Extract the following information from this job posting and return it as valid JSON:

REQUIRED JSON FORMAT:
{
  "title": "exact job title (string or null)",
  "description": "brief project summary (string or null)",
  "skills": ["skill1", "skill2"] or null,
  "budget": {
    "type": "fixed|hourly|range",
    "min": number or null,
    "max": number or null,
    "currency": "USD"
  } or null,
  "experience_level": "Entry|Intermediate|Expert" or null,
  "duration": "project timeline (string or null)",
  "proposals_count": number or null,
  "posted_time": "when posted (string or null)",
  "location": "location/remote info (string or null)",
  "company": "company name (string or null)"
}

EXTRACTION RULES:
1. Return ONLY valid JSON - no explanations or markdown
2. Use null for any missing or unclear information
3. For skills: extract technical skills, programming languages, tools, and frameworks as separate items
4. For budget: detect fixed prices ($5000), hourly rates ($50/hour), or ranges ($1000-2000)
5. For experience: map to exactly "Entry", "Intermediate", or "Expert"
6. For title: extract the main job role, removing filler words like "needed", "required"
7. Parse numbers correctly: extract numeric values without currency symbols for min/max

JOB POSTING TEXT:
{text}

JSON OUTPUT:"""

    # Focused extraction for specific fields
    FIELD_SPECIFIC_TEMPLATES = {
        "skills": """Extract ONLY technical skills, programming languages, tools, and frameworks from this job posting.
Return as JSON array of strings, or null if no clear skills found.

Examples of skills to extract:
- Programming languages: Python, JavaScript, React, etc.
- Tools/Technologies: Docker, AWS, PostgreSQL, etc.
- Frameworks: Django, Next.js, TensorFlow, etc.
- Methodologies: Agile, CI/CD, etc.

Text: {text}

Skills JSON array:""",

        "budget": """Extract ONLY budget/compensation information from this text.
Return as JSON object with this exact structure:

{
  "type": "fixed|hourly|range",
  "min": number or null,
  "max": number or null,
  "currency": "USD"
}

Look for:
- Fixed prices: "$5000", "5000 USD", "Budget: $2500"
- Hourly rates: "$50/hour", "$25-40/hr", "40 per hour"
- Ranges: "$1000-5000", "Between $500 and $1500"

Text: {text}

Budget JSON:""",

        "title": """Extract the main job title from this text.
Return as a clean string without filler words like "needed", "required", "wanted".

Examples:
"Python Developer needed" → "Python Developer"
"Looking for UI/UX Designer" → "UI/UX Designer"

Text: {text}

Job title:"""
    }

    # Rule-based patterns for fallback extraction
    FALLBACK_PATTERNS = {
        "budget": [
            r'\$(\d{1,3}(?:,\d{3})*(?:\.\d{2})?)',  # $1,000 or $1000.00
            r'(\d{1,3}(?:,\d{3})*(?:\.\d{2})?)\s*(?:USD|dollars?)',  # 1000 USD
            r'\$(\d+)\s*-\s*\$(\d+)',  # $500-$1000
            r'(\d+)\s*-\s*(\d+)\s*(?:USD|dollars?)',  # 500-1000 USD
            r'\$(\d+)(?:\.\d{2})?\s*/\s*ho?u?r',  # $25/hr or $25/hour
        ],
        "skills": [
            r'(?i)(?:skills?|technologies|tools|languages?)(?:\s+(?:required|needed))?:\s*([^\n]+)',
            r'(?i)(?:experience\s+(?:with|in)):\s*([^\n]+)',
            r'(?i)(?:proficient\s+(?:with|in)):\s*([^\n]+)',
            r'(?i)(?:knowledge\s+of):\s*([^\n]+)',
        ],
        "experience": [
            r'(?i)(entry|junior|beginner|1-2\s+years?)',
            r'(?i)(intermediate|mid-?level|3-5\s+years?|2-4\s+years?)',
            r'(?i)(expert|senior|advanced|lead|5\+?\s+years?|6\+?\s+years?)',
        ]
    }

    @classmethod
    def get_extraction_prompt(cls, text: str, fields: Optional[List[str]] = None) -> str:
        """Get the main extraction prompt."""
        if fields:
            return cls._get_field_specific_extraction_prompt(text, fields)
        return cls.EXTRACTION_TEMPLATE.format(text=text)

    @classmethod
    def _get_field_specific_extraction_prompt(cls, text: str, fields: List[str]) -> str:
        """Generate extraction prompt for specific fields only."""

        # Define the field schemas
        field_schemas = {
            "title": '"title": "exact job title (string or null)"',
            "description": '"description": "brief project summary (string or null)"',
            "skills": '"skills": ["skill1", "skill2"] or null',
            "budget": '''\"budget\": {
    "type": "fixed|hourly|range",
    "min": number or null,
    "max": number or null,
    "currency": "USD"
  } or null''',
            "experience_level": '"experience_level": "Entry|Intermediate|Expert" or null',
            "duration": '"duration": "project timeline (string or null)"',
            "proposals_count": '"proposals_count": number or null',
            "posted_time": '"posted_time": "when posted (string or null)"',
            "location": '"location": "location/remote info (string or null)"',
            "company": '"company": "company name (string or null)"'
        }

        # Build trimmed JSON schema
        schema_lines = []
        for field in fields:
            if field in field_schemas:
                schema_lines.append(f"  {field_schemas[field]}")

        trimmed_schema = "{\n" + ",\n".join(schema_lines) + "\n}"

        # Create field-specific extraction rules
        field_rules = {
            "title": "6. For title: extract the main job role, removing filler words like \"needed\", \"required\"",
            "skills": "3. For skills: extract technical skills, programming languages, tools, and frameworks as separate items",
            "budget": "4. For budget: detect fixed prices ($5000), hourly rates ($50/hour), or ranges ($1000-2000)",
            "experience_level": "5. For experience: map to exactly \"Entry\", \"Intermediate\", or \"Expert\"",
            "description": "8. For description: provide a concise summary of the project or role",
            "duration": "9. For duration: extract project timeline or contract length",
            "proposals_count": "10. For proposals_count: extract number of bids/applications if mentioned",
            "posted_time": "11. For posted_time: extract when the job was posted",
            "location": "12. For location: extract location info or remote work preferences",
            "company": "13. For company: extract company or client name"
        }

        # Build relevant extraction rules
        relevant_rules = ["1. Return ONLY valid JSON - no explanations or markdown",
                         "2. Use null for any missing or unclear information",
                         "7. Parse numbers correctly: extract numeric values without currency symbols for min/max"]

        for field in fields:
            if field in field_rules:
                relevant_rules.append(field_rules[field])

        rules_text = "\n".join(relevant_rules)

        return f"""Extract the following information from this job posting and return it as valid JSON:

REQUIRED JSON FORMAT:
{trimmed_schema}

EXTRACTION RULES:
{rules_text}

JOB POSTING TEXT:
{text}

JSON OUTPUT:"""

    @classmethod
    def get_field_prompt(cls, field: str, text: str) -> str:
        """Get a field-specific extraction prompt."""
        template = cls.FIELD_SPECIFIC_TEMPLATES.get(field)
        if not template:
            raise ValueError(f"No template for field: {field}")

        return template.format(text=text)

    @classmethod
    def get_validation_prompt(cls, extracted_data: dict, original_text: str) -> str:
        """Get prompt for validating extracted data."""
        return f"""Review and validate this extracted job information against the original text.
Fix any obvious errors and ensure all fields are accurate.

EXTRACTED DATA:
{extracted_data}

ORIGINAL TEXT:
{original_text}

Return the corrected JSON with the same structure:"""

    @classmethod
    def get_merge_prompt(cls, extractions: List[dict]) -> str:
        """Get prompt for merging multiple extractions."""
        extractions_text = "\n\n".join([f"EXTRACTION {i+1}:\n{ext}" for i, ext in enumerate(extractions)])

        return f"""Merge these job information extractions into a single, most accurate result.
Use the most complete and accurate information from each extraction.

{extractions_text}

Return the merged result as JSON:"""


class PromptOptimizer:
    """Optimize prompts for different models."""

    # Model-specific prompt modifications
    MODEL_OPTIMIZATIONS = {
        "qwen": {
            "system_prefix": "<|im_start|>system\n",
            "system_suffix": "<|im_end|>\n",
            "user_prefix": "<|im_start|>user\n",
            "user_suffix": "<|im_end|>\n",
            "assistant_prefix": "<|im_start|>assistant\n",
            "temperature": 0.1,
            "top_p": 0.9,
        },
        "mistral": {
            "system_prefix": "<s>[INST] ",
            "system_suffix": " [/INST]",
            "user_prefix": "[INST] ",
            "user_suffix": " [/INST]",
            "assistant_prefix": "",
            "temperature": 0.1,
            "top_p": 0.9,
        },
        "zephyr": {
            "system_prefix": "<|system|>\n",
            "system_suffix": "</s>\n",
            "user_prefix": "<|user|>\n",
            "user_suffix": "</s>\n",
            "assistant_prefix": "<|assistant|>\n",
            "temperature": 0.1,
            "top_p": 0.9,
        },
        "default": {
            "system_prefix": "System: ",
            "system_suffix": "\n\n",
            "user_prefix": "User: ",
            "user_suffix": "\n\n",
            "assistant_prefix": "Assistant: ",
            "temperature": 0.1,
            "top_p": 0.9,
        }
    }

    @classmethod
    def optimize_prompt(cls, prompt: str, model_name: str) -> str:
        """Optimize prompt for specific model."""
        # Determine model type from name
        model_type = "default"
        if "qwen" in model_name.lower():
            model_type = "qwen"
        elif "mistral" in model_name.lower():
            model_type = "mistral"
        elif "zephyr" in model_name.lower():
            model_type = "zephyr"

        config = cls.MODEL_OPTIMIZATIONS[model_type]

        # Format prompt with model-specific tokens
        formatted_prompt = (
            f"{config['system_prefix']}{PromptTemplate.SYSTEM_INSTRUCTION}{config['system_suffix']}"
            f"{config['user_prefix']}{prompt}{config['user_suffix']}"
            f"{config['assistant_prefix']}"
        )

        return formatted_prompt

    @classmethod
    def get_generation_params(cls, model_name: str) -> Dict:
        """Get model-specific generation parameters."""
        model_type = "default"
        if "qwen" in model_name.lower():
            model_type = "qwen"
        elif "mistral" in model_name.lower():
            model_type = "mistral"
        elif "zephyr" in model_name.lower():
            model_type = "zephyr"

        config = cls.MODEL_OPTIMIZATIONS[model_type]
        return {
            "temperature": config["temperature"],
            "top_p": config["top_p"],
            "do_sample": config["temperature"] > 0,
        }


# Convenience functions
def create_extraction_prompt(text: str, model_name: str = "default", fields: Optional[List[str]] = None) -> str:
    """Create optimized extraction prompt for model."""
    base_prompt = PromptTemplate.get_extraction_prompt(text, fields)
    return PromptOptimizer.optimize_prompt(base_prompt, model_name)

def create_field_prompt(field: str, text: str, model_name: str = "default") -> str:
    """Create optimized field-specific prompt."""
    base_prompt = PromptTemplate.get_field_prompt(field, text)
    return PromptOptimizer.optimize_prompt(base_prompt, model_name)