"""Base classes for model implementations."""

import logging
from abc import ABC, abstractmethod
from typing import Dict, Any, Optional, List
from dataclasses import dataclass

import torch
import psutil


@dataclass
class ModelConfig:
    """Configuration for a model."""

    name: str
    repository_id: str
    max_tokens: int
    context_length: int
    memory_requirement_gb: float
    quantized_memory_gb: float
    provider: str
    supports_quantization: bool = True
    supports_local: bool = True
    supports_remote: bool = False


class BaseModel(ABC):
    """Abstract base class for all model implementations."""

    def __init__(self, config: ModelConfig, device: str = "auto", quantized: bool = True):
        self.config = config
        self.device = self._determine_device(device)
        self.quantized = quantized and config.supports_quantization
        self.logger = logging.getLogger(f"{__name__}.{self.__class__.__name__}")

        # Model components (loaded lazily)
        self._model = None
        self._tokenizer = None
        self._is_loaded = False

    @abstractmethod
    def load(self) -> None:
        """Load the model and tokenizer."""
        pass

    @abstractmethod
    def generate(self, prompt: str, max_tokens: Optional[int] = None) -> str:
        """Generate text from the given prompt."""
        pass

    @abstractmethod
    def tokenize(self, text: str) -> List[int]:
        """Tokenize text and return token IDs."""
        pass

    def count_tokens(self, text: str) -> int:
        """Count the number of tokens in the text."""
        return len(self.tokenize(text))

    def is_loaded(self) -> bool:
        """Check if the model is loaded."""
        return self._is_loaded

    def unload(self) -> None:
        """Unload the model to free memory."""
        self._model = None
        self._tokenizer = None
        self._is_loaded = False
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        self.logger.info(f"Model {self.config.name} unloaded")

    def get_memory_usage(self) -> Dict[str, float]:
        """Get current memory usage statistics."""
        memory_info = {}

        # System memory
        memory = psutil.virtual_memory()
        memory_info["system_total_gb"] = memory.total / (1024**3)
        memory_info["system_available_gb"] = memory.available / (1024**3)
        memory_info["system_used_gb"] = memory.used / (1024**3)

        # GPU memory
        if torch.cuda.is_available():
            memory_info["gpu_total_gb"] = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            memory_info["gpu_allocated_gb"] = torch.cuda.memory_allocated() / (1024**3)
            memory_info["gpu_cached_gb"] = torch.cuda.memory_reserved() / (1024**3)

        return memory_info

    def _determine_device(self, device: str) -> str:
        """Determine the best device to use."""
        if device != "auto":
            return device

        # Auto-select based on available hardware
        if torch.cuda.is_available():
            return "cuda"
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            return "mps"
        else:
            return "cpu"

    def _check_memory_requirements(self) -> bool:
        """Check if there's enough memory to load the model."""
        memory_info = self.get_memory_usage()
        required_memory = (
            self.config.quantized_memory_gb if self.quantized
            else self.config.memory_requirement_gb
        )

        if self.device == "cpu":
            available_memory = memory_info["system_available_gb"]
        elif self.device == "mps":
            # MPS uses system memory, be conservative
            available_memory = memory_info["system_available_gb"] * 0.6
        else:
            # CUDA GPU
            available_memory = memory_info.get("gpu_total_gb", 0)

        if available_memory < required_memory:
            self.logger.warning(
                f"Insufficient memory for {self.config.name}: "
                f"required={required_memory:.1f}GB, available={available_memory:.1f}GB"
            )
            return False

        return True


class ModelLoadError(Exception):
    """Exception raised when model loading fails."""

    def __init__(self, model_name: str, reason: str):
        self.model_name = model_name
        self.reason = reason
        super().__init__(f"Failed to load model {model_name}: {reason}")


class GenerationError(Exception):
    """Exception raised during text generation."""

    def __init__(self, model_name: str, reason: str):
        self.model_name = model_name
        self.reason = reason
        super().__init__(f"Generation failed for {model_name}: {reason}")


class ModelNotAvailableError(Exception):
    """Exception raised when a requested model is not available."""

    def __init__(self, model_name: str, provider: str, available_providers: List[str] = None):
        self.model_name = model_name
        self.provider = provider
        self.available_providers = available_providers or []

        message = f"Model '{model_name}' with provider '{provider}' is not available. "
        if self.available_providers:
            message += f"Available providers: {', '.join(self.available_providers)}"
        else:
            message += "No providers are currently implemented."

        super().__init__(message)