"""Qwen model implementation."""

from typing import List, Optional

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    GenerationConfig,
)
import torch

from .base import BaseModel, ModelLoadError, GenerationError


class QwenModel(BaseModel):
    """Qwen 2.5 model implementation."""

    def load(self) -> None:
        """Load the Qwen model and tokenizer."""
        if self._is_loaded:
            return

        if not self._check_memory_requirements():
            raise ModelLoadError(
                self.config.name,
                "Insufficient memory available"
            )

        try:
            self.logger.info(f"Loading Qwen model: {self.config.repository_id}")

            # Load tokenizer
            self._tokenizer = AutoTokenizer.from_pretrained(
                self.config.repository_id,
                trust_remote_code=True,
            )

            # Ensure tokenizer has a pad token
            if self._tokenizer.pad_token is None:
                self._tokenizer.pad_token = self._tokenizer.eos_token

            # Configure quantization if enabled
            model_kwargs = {
                "trust_remote_code": True,
                "torch_dtype": torch.float16 if self.device != "cpu" else torch.float32,
            }

            if self.quantized and self.device != "cpu":
                quantization_config = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.float16,
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_quant_type="nf4",
                )
                model_kwargs["quantization_config"] = quantization_config
                model_kwargs["device_map"] = "auto"
            else:
                model_kwargs["device_map"] = None

            # Load model
            self._model = AutoModelForCausalLM.from_pretrained(
                self.config.repository_id,
                **model_kwargs
            )

            # Move to device if not using device_map
            if model_kwargs["device_map"] is None:
                self._model.to(self.device)

            # Set generation config
            self._model.generation_config = GenerationConfig(
                max_new_tokens=self.config.max_tokens,
                do_sample=False,
                temperature=0.1,
                top_p=0.9,
                repetition_penalty=1.1,
                pad_token_id=self._tokenizer.pad_token_id,
                eos_token_id=self._tokenizer.eos_token_id,
            )

            self._is_loaded = True
            self.logger.info(f"Successfully loaded {self.config.name}")

        except Exception as e:
            self.logger.error(f"Failed to load Qwen model: {e}")
            raise ModelLoadError(self.config.name, str(e))

    def generate(self, prompt: str, max_tokens: Optional[int] = None) -> str:
        """Generate text using the Qwen model."""
        if not self._is_loaded:
            self.load()

        try:
            # Tokenize input
            inputs = self._tokenizer(
                prompt,
                return_tensors="pt",
                truncation=True,
                max_length=self.config.context_length - (max_tokens or self.config.max_tokens),
            )

            # Move inputs to device
            if self.device != "cpu":
                inputs = {k: v.to(self.device) for k, v in inputs.items()}

            # Generate response
            with torch.no_grad():
                generation_config = self._model.generation_config
                if max_tokens:
                    generation_config.max_new_tokens = min(max_tokens, self.config.max_tokens)

                outputs = self._model.generate(
                    **inputs,
                    generation_config=generation_config,
                )

            # Decode response
            response_ids = outputs[0][inputs["input_ids"].shape[1]:]
            response = self._tokenizer.decode(
                response_ids,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=True,
            )

            return response.strip()

        except Exception as e:
            self.logger.error(f"Generation failed for {self.config.name}: {e}")
            raise GenerationError(self.config.name, str(e))

    def tokenize(self, text: str) -> List[int]:
        """Tokenize text using the Qwen tokenizer."""
        if not self._tokenizer:
            # Load just the tokenizer if model isn't loaded
            self._tokenizer = AutoTokenizer.from_pretrained(
                self.config.repository_id,
                trust_remote_code=True,
            )

        return self._tokenizer.encode(text, add_special_tokens=False)

    def format_prompt(self, instruction: str, context: str = "") -> str:
        """Format prompt for Qwen model."""
        # Qwen uses a simple instruction format
        if context:
            return f"<|im_start|>system\n{instruction}<|im_end|>\n<|im_start|>user\n{context}<|im_end|>\n<|im_start|>assistant\n"
        else:
            return f"<|im_start|>user\n{instruction}<|im_end|>\n<|im_start|>assistant\n"