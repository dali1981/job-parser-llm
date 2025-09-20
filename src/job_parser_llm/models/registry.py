"""Model registry and automatic selection logic."""

import logging
from typing import Dict, List, Optional, Tuple
from enum import Enum

import psutil
import torch

from .base import ModelConfig


class ModelTier(Enum):
    """Model performance tiers based on accuracy and capability."""

    OPTIMAL = "optimal"        # Best accuracy, higher resource requirements
    BALANCED = "balanced"      # Good accuracy/resource balance
    LIGHTWEIGHT = "lightweight"  # Fast, minimal resources
    FALLBACK = "fallback"     # Basic capability, ultra-low resources


# Supported providers (only include implemented providers)
SUPPORTED_PROVIDERS = {"qwen", "tinyllama", "microsoft", "facebook"}

# Model configurations based on 2024 research
# Only include models with supported providers
MODEL_CONFIGS: Dict[str, ModelConfig] = {
    # Tier 1 - Optimal (Qwen 2.5 Series) - SUPPORTED
    "qwen-7b": ModelConfig(
        name="qwen-7b",
        repository_id="Qwen/Qwen2.5-7B-Instruct",
        max_tokens=8192,
        context_length=32768,
        memory_requirement_gb=14.0,
        quantized_memory_gb=7.0,
        provider="qwen",
        supports_quantization=True,
    ),
    "qwen-1.5b": ModelConfig(
        name="qwen-1.5b",
        repository_id="Qwen/Qwen2.5-1.5B-Instruct",
        max_tokens=8192,
        context_length=32768,
        memory_requirement_gb=3.0,
        quantized_memory_gb=2.0,
        provider="qwen",
        supports_quantization=True,
    ),
    # Tier 3 - Lightweight/Medium models
    "phi-3-mini": ModelConfig(
        name="phi-3-mini",
        repository_id="microsoft/Phi-3-mini-4k-instruct",
        max_tokens=2048,
        context_length=4096,
        memory_requirement_gb=7.6,  # 3.8B params
        quantized_memory_gb=3.8,
        provider="microsoft",
        supports_quantization=True,
    ),
    # Tier 4 - Ultra-lightweight models
    "tinyllama": ModelConfig(
        name="tinyllama",
        repository_id="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        max_tokens=2048,
        context_length=2048,
        memory_requirement_gb=2.2,
        quantized_memory_gb=0.7,  # ~637MB quantized
        provider="tinyllama",
        supports_quantization=True,
    ),
    "opt-125m": ModelConfig(
        name="opt-125m",
        repository_id="facebook/opt-125m",
        max_tokens=1024,
        context_length=2048,
        memory_requirement_gb=0.8,  # 125M params
        quantized_memory_gb=0.4,
        provider="facebook",
        supports_quantization=True,
    ),
    "dialogpt-small": ModelConfig(
        name="dialogpt-small",
        repository_id="microsoft/DialoGPT-small",
        max_tokens=1024,
        context_length=1024,
        memory_requirement_gb=0.8,  # 117M params
        quantized_memory_gb=0.4,
        provider="microsoft",
        supports_quantization=True,
    ),
}

# Future model configurations (not yet implemented)
# These will be added as providers are implemented
FUTURE_MODEL_CONFIGS: Dict[str, ModelConfig] = {
    # Tier 2 - Balanced (Mistral/Zephyr) - NOT YET IMPLEMENTED
    "mistral-7b": ModelConfig(
        name="mistral-7b",
        repository_id="mistralai/Mistral-7B-Instruct-v0.3",
        max_tokens=4096,
        context_length=8192,
        memory_requirement_gb=13.0,
        quantized_memory_gb=6.5,
        provider="mistral",
        supports_quantization=True,
    ),
    "zephyr-7b": ModelConfig(
        name="zephyr-7b",
        repository_id="HuggingFaceH4/zephyr-7b-beta",
        max_tokens=4096,
        context_length=8192,
        memory_requirement_gb=13.0,
        quantized_memory_gb=6.5,
        provider="zephyr",
        supports_quantization=True,
    ),

    # Tier 3 - Lightweight - NOT YET IMPLEMENTED
    "phi-3-mini": ModelConfig(
        name="phi-3-mini",
        repository_id="microsoft/Phi-3-mini-4k-instruct",
        max_tokens=2048,
        context_length=4096,
        memory_requirement_gb=7.0,
        quantized_memory_gb=4.0,
        provider="microsoft",
        supports_quantization=True,
    ),

}

# Model tier mappings (only include supported models)
MODEL_TIERS: Dict[ModelTier, List[str]] = {
    ModelTier.OPTIMAL: ["qwen-7b"],
    ModelTier.BALANCED: ["qwen-1.5b", "phi-3-mini"],
    ModelTier.LIGHTWEIGHT: ["tinyllama"],
    ModelTier.FALLBACK: ["opt-125m", "dialogpt-small"],  # Ultra-lightweight models
}


class ModelRegistry:
    """Registry for managing and selecting models."""

    def __init__(self):
        self.logger = logging.getLogger(f"{__name__}.{self.__class__.__name__}")
        self._available_models = MODEL_CONFIGS.copy()

    def get_model_config(self, model_name: str) -> Optional[ModelConfig]:
        """Get configuration for a specific model."""
        return self._available_models.get(model_name)

    def list_models(self) -> Dict[str, ModelConfig]:
        """Get all available model configurations."""
        return self._available_models.copy()

    def list_models_by_tier(self, tier: ModelTier) -> List[ModelConfig]:
        """Get models in a specific tier."""
        model_names = MODEL_TIERS.get(tier, [])
        return [self._available_models[name] for name in model_names if name in self._available_models]

    def list_future_models(self) -> Dict[str, ModelConfig]:
        """Get all future model configurations (not yet implemented)."""
        return FUTURE_MODEL_CONFIGS.copy()

    def get_supported_providers(self) -> List[str]:
        """Get list of supported model providers."""
        return list(SUPPORTED_PROVIDERS)

    def is_provider_supported(self, provider: str) -> bool:
        """Check if a provider is supported."""
        return provider in SUPPORTED_PROVIDERS

    def assert_model_available(self, model_name: str) -> ModelConfig:
        """Assert that a model is available and return its config, or raise ModelNotAvailableError."""
        from .base import ModelNotAvailableError

        # Check active models first
        config = self.get_model_config(model_name)
        if config:
            return config

        # Check future models
        if model_name in FUTURE_MODEL_CONFIGS:
            future_config = FUTURE_MODEL_CONFIGS[model_name]
            raise ModelNotAvailableError(
                model_name,
                future_config.provider,
                self.get_supported_providers()
            )

        # Completely unknown model
        raise ModelNotAvailableError(
            model_name,
            "unknown",
            self.get_supported_providers()
        )

    def enable_future_model(self, model_name: str) -> bool:
        """Enable a future model by moving it from FUTURE_MODEL_CONFIGS to MODEL_CONFIGS."""
        if model_name in FUTURE_MODEL_CONFIGS:
            config = FUTURE_MODEL_CONFIGS[model_name]

            # Check if the provider is supported by template models
            try:
                from .template import PROVIDER_MODEL_CLASSES
                if config.provider in PROVIDER_MODEL_CLASSES:
                    # Move model to active configs
                    MODEL_CONFIGS[model_name] = config
                    self._available_models[model_name] = config

                    # Update tier mappings (avoid duplicates)
                    for tier, models in MODEL_TIERS.items():
                        if model_name not in models:  # Prevent duplicates
                            # Add to appropriate tier based on model characteristics
                            if "7b" in model_name.lower():
                                if tier in [ModelTier.OPTIMAL, ModelTier.BALANCED]:
                                    models.append(model_name)
                                    break
                            elif "mini" in model_name.lower() or "small" in model_name.lower():
                                if tier == ModelTier.LIGHTWEIGHT:
                                    models.append(model_name)
                                    break
                            elif "tiny" in model_name.lower():
                                if tier == ModelTier.FALLBACK:
                                    models.append(model_name)
                                    break

                    # Remove from future configs to prevent re-enabling
                    del FUTURE_MODEL_CONFIGS[model_name]

                    self.logger.info(f"Enabled future model: {model_name}")
                    return True
                else:
                    self.logger.warning(f"Provider {config.provider} not supported by template models")
                    return False

            except ImportError:
                self.logger.warning("Template models not available")
                return False

        return False

    def enable_all_future_models(self) -> List[str]:
        """Enable all future models that have supported providers."""
        enabled = []
        for model_name in list(FUTURE_MODEL_CONFIGS.keys()):
            if self.enable_future_model(model_name):
                enabled.append(model_name)
        return enabled

    def get_model_requirements(self, model_name: str) -> dict:
        """Get requirements for a specific model."""
        config = self.get_model_config(model_name)
        if not config:
            return {}

        try:
            from .template import get_provider_requirements
            return get_provider_requirements(config.provider)
        except ImportError:
            return {"error": "Template models not available"}

    def check_model_compatibility(self, model_name: str) -> dict:
        """Check if a model can be loaded on the current system."""
        config = self.get_model_config(model_name)
        if not config:
            return {"compatible": False, "reason": "Model not found"}

        # Check memory requirements
        max_memory = self._get_available_memory("auto")
        required_memory = config.quantized_memory_gb if config.supports_quantization else config.memory_requirement_gb

        if required_memory > max_memory:
            return {
                "compatible": False,
                "reason": f"Insufficient memory: {required_memory:.1f}GB required, {max_memory:.1f}GB available"
            }

        # Check if provider is supported
        if config.provider == "qwen":
            return {"compatible": True, "reason": "Native Qwen support"}

        try:
            from .template import PROVIDER_MODEL_CLASSES
            if config.provider in PROVIDER_MODEL_CLASSES:
                return {"compatible": True, "reason": f"Template support for {config.provider}"}
            else:
                return {"compatible": False, "reason": f"Provider {config.provider} not supported"}
        except ImportError:
            return {"compatible": False, "reason": "Template models not available"}

    def select_optimal_model(
        self,
        device: str = "auto",
        max_memory_gb: Optional[float] = None,
        text_length: Optional[int] = None,
        prefer_accuracy: bool = True,
    ) -> Tuple[str, ModelConfig]:
        """
        Automatically select the best model based on system constraints.

        Args:
            device: Target device ("auto", "cuda", "mps", "cpu")
            max_memory_gb: Maximum memory to use (None for auto-detect)
            text_length: Length of text to process (affects context requirements)
            prefer_accuracy: Whether to prioritize accuracy over speed

        Returns:
            Tuple of (model_name, model_config)
        """
        # Determine actual device
        actual_device = self._determine_device(device)

        # Get available memory
        if max_memory_gb is None:
            max_memory_gb = self._get_available_memory(actual_device)

        self.logger.info(
            f"Selecting model for device={actual_device}, "
            f"max_memory={max_memory_gb:.1f}GB, text_length={text_length}"
        )

        # Determine required context length
        required_context = self._estimate_required_context(text_length) if text_length else 2048

        # Filter models by constraints
        suitable_models = self._filter_suitable_models(
            max_memory_gb=max_memory_gb,
            required_context=required_context,
            device=actual_device
        )

        if not suitable_models:
            # Try to find any available model as ultimate fallback
            if self._available_models:
                fallback_name = next(iter(self._available_models))
                fallback_config = self._available_models[fallback_name]
                self.logger.warning(
                    f"No suitable models found, using fallback: {fallback_name}"
                )
                return fallback_name, fallback_config
            else:
                raise ValueError("No models available in registry. Check supported providers.")

        # Select best model from suitable options
        selected_name, selected_config = self._select_best_model(
            suitable_models, prefer_accuracy=prefer_accuracy
        )

        self.logger.info(
            f"Selected model: {selected_name} "
            f"(memory={selected_config.quantized_memory_gb:.1f}GB, "
            f"context={selected_config.context_length})"
        )

        return selected_name, selected_config

    def _determine_device(self, device: str) -> str:
        """Determine the actual device to use."""
        if device != "auto":
            return device

        if torch.cuda.is_available():
            return "cuda"
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            return "mps"
        else:
            return "cpu"

    def _get_available_memory(self, device: str) -> float:
        """Get available memory for the device in GB."""
        if device == "cpu":
            memory = psutil.virtual_memory()
            # Reserve 25% of system memory for OS and other processes
            available_gb = (memory.available * 0.75) / (1024**3)
        elif device == "cuda" and torch.cuda.is_available():
            # Get GPU memory
            gpu_memory = torch.cuda.get_device_properties(0).total_memory
            available_gb = (gpu_memory * 0.9) / (1024**3)  # Reserve 10% for CUDA overhead
        elif device == "mps":
            # For MPS, use system memory but be more conservative
            memory = psutil.virtual_memory()
            available_gb = (memory.available * 0.6) / (1024**3)
        else:
            # Conservative fallback
            available_gb = 4.0

        self.logger.debug(f"Available memory for {device}: {available_gb:.1f}GB")
        return available_gb

    def _estimate_required_context(self, text_length: int) -> int:
        """Estimate required context length based on text length."""
        # Rough estimation: 1 token ≈ 4 characters
        estimated_tokens = text_length // 4

        # Add overhead for prompt and output
        required_context = estimated_tokens + 2048

        # Round up to common context sizes
        if required_context <= 2048:
            return 2048
        elif required_context <= 4096:
            return 4096
        elif required_context <= 8192:
            return 8192
        else:
            return 32768

    def _filter_suitable_models(
        self,
        max_memory_gb: float,
        required_context: int,
        device: str,
    ) -> Dict[str, ModelConfig]:
        """Filter models based on constraints."""
        suitable = {}

        for name, config in self._available_models.items():
            # Check memory requirement (use quantized memory if supported)
            memory_needed = (
                config.quantized_memory_gb if config.supports_quantization
                else config.memory_requirement_gb
            )

            # Check if model fits in memory
            if memory_needed > max_memory_gb:
                self.logger.debug(
                    f"Model {name} requires {memory_needed:.1f}GB, "
                    f"but only {max_memory_gb:.1f}GB available"
                )
                continue

            # Check context length requirement
            if config.context_length < required_context:
                self.logger.debug(
                    f"Model {name} context length {config.context_length} "
                    f"< required {required_context}"
                )
                continue

            suitable[name] = config

        return suitable

    def _select_best_model(
        self,
        suitable_models: Dict[str, ModelConfig],
        prefer_accuracy: bool = True,
    ) -> Tuple[str, ModelConfig]:
        """Select the best model from suitable options."""
        if not suitable_models:
            raise ValueError("No suitable models available")

        # Define priority order based on tiers
        if prefer_accuracy:
            tier_priority = [
                ModelTier.OPTIMAL,
                ModelTier.BALANCED,
                ModelTier.LIGHTWEIGHT,
                ModelTier.FALLBACK,
            ]
        else:
            tier_priority = [
                ModelTier.LIGHTWEIGHT,
                ModelTier.BALANCED,
                ModelTier.OPTIMAL,
                ModelTier.FALLBACK,
            ]

        # Find the best model in priority order
        for tier in tier_priority:
            tier_models = MODEL_TIERS.get(tier, [])
            for model_name in tier_models:
                if model_name in suitable_models:
                    return model_name, suitable_models[model_name]

        # Fallback to first available model
        model_name = next(iter(suitable_models))
        return model_name, suitable_models[model_name]


# Global registry instance
model_registry = ModelRegistry()