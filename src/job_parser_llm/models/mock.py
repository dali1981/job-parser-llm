"""Mock model implementation for testing."""

from typing import List, Dict, Any, Optional
from .base import BaseModel, ModelConfig


class MockModel(BaseModel):
    """Mock model for testing that returns predefined responses."""

    def __init__(self, config: ModelConfig, device: str = "cpu", quantized: bool = True):
        super().__init__(config, device, quantized)
        self._responses = []
        self._response_index = 0
        self._should_fail = False
        self._fail_message = "Mock model failure"

    def set_responses(self, responses: List[str]) -> None:
        """Set predefined responses for the mock model."""
        self._responses = responses
        self._response_index = 0

    def set_failure_mode(self, should_fail: bool, message: str = "Mock model failure") -> None:
        """Configure the model to fail with specific message."""
        self._should_fail = should_fail
        self._fail_message = message

    def load(self) -> None:
        """Mock load - just set loaded flag."""
        if self._should_fail:
            from .base import ModelLoadError
            raise ModelLoadError(self.config.name, self._fail_message)
        self._is_loaded = True
        self.logger.info(f"Mock model {self.config.name} loaded")

    def generate(self, prompt: str, max_tokens: Optional[int] = None) -> str:
        """Generate mock response."""
        if self._should_fail:
            from .base import GenerationError
            raise GenerationError(self.config.name, self._fail_message)

        if not self._responses:
            # Return a default valid JSON response
            return '{"title": "Mock Job Title", "description": "Mock job description"}'

        # Cycle through predefined responses
        response = self._responses[self._response_index % len(self._responses)]
        self._response_index += 1
        return response

    def tokenize(self, text: str) -> List[int]:
        """Mock tokenization - just return list of character codes."""
        return [ord(c) for c in text[:100]]  # Limit for simplicity

    def count_tokens(self, text: str) -> int:
        """Mock token counting - approximate."""
        return len(text) // 4  # Rough approximation


def create_mock_model_config(name: str = "mock-model") -> ModelConfig:
    """Create a mock model configuration for testing."""
    return ModelConfig(
        name=name,
        repository_id="mock/model",
        max_tokens=2048,
        context_length=4096,
        memory_requirement_gb=1.0,
        quantized_memory_gb=0.5,
        provider="mock",
        supports_quantization=True,
    )