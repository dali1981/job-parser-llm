"""Template model implementations for future providers."""

from abc import abstractmethod
from typing import List, Optional
from .base import BaseModel, ModelConfig, ModelLoadError, GenerationError


class HuggingFaceModelTemplate(BaseModel):
    """Template for HuggingFace-based model implementations."""

    def __init__(self, config: ModelConfig, device: str = "auto", quantized: bool = True):
        super().__init__(config, device, quantized)
        self._tokenizer = None
        self._model = None

    def load(self) -> None:
        """Load the HuggingFace model and tokenizer."""
        try:
            # Import HuggingFace libraries
            from transformers import AutoTokenizer, AutoModelForCausalLM
            import torch

            # Check memory requirements
            if not self._check_memory_requirements():
                raise ModelLoadError(
                    self.config.name,
                    "Insufficient memory for model"
                )

            # Load tokenizer
            self.logger.info(f"Loading tokenizer for {self.config.name}")
            self._tokenizer = AutoTokenizer.from_pretrained(
                self.config.repository_id,
                trust_remote_code=True
            )

            # Set pad token if not present
            if self._tokenizer.pad_token is None:
                self._tokenizer.pad_token = self._tokenizer.eos_token

            # Load model with appropriate settings
            model_kwargs = {
                "dtype": torch.float16 if self.device != "cpu" else torch.float32,
                "device_map": "auto" if self.device != "cpu" else None,
                "trust_remote_code": True,
            }

            if self.quantized and self.device != "cpu" and self.device != "mps":
                # Only use bitsandbytes quantization on CUDA
                try:
                    from bitsandbytes import BitsAndBytesConfig
                    model_kwargs.update({
                        "load_in_4bit": True,
                        "bnb_4bit_compute_dtype": torch.float16,
                        "bnb_4bit_use_double_quant": True,
                    })
                except ImportError:
                    self.logger.warning("bitsandbytes not available, using float16 instead")

            self.logger.info(f"Loading model {self.config.name}")
            self._model = AutoModelForCausalLM.from_pretrained(
                self.config.repository_id,
                **model_kwargs
            )

            # Move to device if needed
            if self.device == "cpu" or not model_kwargs.get("device_map"):
                self._model = self._model.to(self.device)

            self._is_loaded = True
            self.logger.info(f"Model {self.config.name} loaded successfully")

        except ImportError as e:
            raise ModelLoadError(
                self.config.name,
                f"Required dependencies not available: {e}"
            )
        except Exception as e:
            raise ModelLoadError(self.config.name, str(e))

    def generate(self, prompt: str, max_tokens: Optional[int] = None) -> str:
        """Generate text using the loaded model."""
        if not self._is_loaded:
            raise GenerationError(self.config.name, "Model not loaded")

        try:
            import torch

            max_tokens = max_tokens or self.config.max_tokens

            # Tokenize input
            inputs = self._tokenizer.encode(prompt, return_tensors="pt")
            inputs = inputs.to(self.device)

            # Generate with appropriate settings
            with torch.no_grad():
                outputs = self._model.generate(
                    inputs,
                    max_new_tokens=max_tokens,
                    do_sample=True,
                    temperature=0.7,
                    top_p=0.9,
                    pad_token_id=self._tokenizer.eos_token_id,
                    eos_token_id=self._tokenizer.eos_token_id,
                )

            # Decode response (exclude input prompt)
            generated_tokens = outputs[0][inputs.shape[1]:]
            response = self._tokenizer.decode(generated_tokens, skip_special_tokens=True)

            return response.strip()

        except Exception as e:
            raise GenerationError(self.config.name, str(e))

    def tokenize(self, text: str) -> List[int]:
        """Tokenize text and return token IDs."""
        if not self._tokenizer:
            raise RuntimeError("Tokenizer not loaded")

        return self._tokenizer.encode(text)


class MistralModel(HuggingFaceModelTemplate):
    """Mistral model implementation."""

    def generate(self, prompt: str, max_tokens: Optional[int] = None) -> str:
        """Generate text with Mistral-specific formatting."""
        # Format prompt for Mistral
        formatted_prompt = f"[INST] {prompt} [/INST]"
        return super().generate(formatted_prompt, max_tokens)


class MicrosoftPhiModel(HuggingFaceModelTemplate):
    """Microsoft Phi model implementation."""

    def generate(self, prompt: str, max_tokens: Optional[int] = None) -> str:
        """Generate text with Phi-specific formatting."""
        # Format prompt for Phi models
        formatted_prompt = f"<|user|>\n{prompt}<|end|>\n<|assistant|>\n"
        return super().generate(formatted_prompt, max_tokens)


class TinyLlamaModel(HuggingFaceModelTemplate):
    """TinyLlama model implementation."""

    def generate(self, prompt: str, max_tokens: Optional[int] = None) -> str:
        """Generate text with TinyLlama-specific formatting."""
        # Format prompt for TinyLlama
        formatted_prompt = f"<|system|>\nYou are a helpful assistant that extracts job information.<|user|>\n{prompt}<|assistant|>\n"
        return super().generate(formatted_prompt, max_tokens)


class FacebookModel(HuggingFaceModelTemplate):
    """Facebook model implementation (OPT, etc.)."""

    def generate(self, prompt: str, max_tokens: Optional[int] = None) -> str:
        """Generate text with Facebook model formatting."""
        # Simple prompt format for OPT models
        formatted_prompt = f"Extract job information from the following text:\n\n{prompt}\n\nExtracted information:"
        return super().generate(formatted_prompt, max_tokens)


# Provider mapping for future use
PROVIDER_MODEL_CLASSES = {
    "mistral": MistralModel,
    "microsoft": MicrosoftPhiModel,
    "tinyllama": TinyLlamaModel,
    "facebook": FacebookModel,
    "zephyr": HuggingFaceModelTemplate,  # Generic HuggingFace for now
}


def create_model_instance(config: ModelConfig, device: str = "auto", quantized: bool = True) -> BaseModel:
    """Factory function to create model instances based on provider."""
    provider = config.provider.lower()

    if provider in PROVIDER_MODEL_CLASSES:
        model_class = PROVIDER_MODEL_CLASSES[provider]
        return model_class(config, device, quantized)
    else:
        from .base import ModelNotAvailableError
        available_providers = list(PROVIDER_MODEL_CLASSES.keys()) + ["qwen"]
        raise ModelNotAvailableError(config.name, provider, available_providers)


def get_provider_requirements(provider: str) -> dict:
    """Get requirements for a specific provider."""
    base_requirements = {
        "transformers": ">=4.30.0",
        "torch": ">=2.0.0",
        "accelerate": ">=0.20.0",
    }

    provider_specific = {
        "mistral": {
            **base_requirements,
            "notes": "Requires CUDA for optimal performance"
        },
        "microsoft": {
            **base_requirements,
            "notes": "Phi models work well on CPU"
        },
        "tinyllama": {
            **base_requirements,
            "notes": "Lightweight model, good for resource-constrained environments"
        },
        "facebook": {
            **base_requirements,
            "notes": "Facebook OPT models, very lightweight and fast"
        },
        "zephyr": {
            **base_requirements,
            "notes": "Fine-tuned Mistral model for instruction following"
        }
    }

    return provider_specific.get(provider, base_requirements)