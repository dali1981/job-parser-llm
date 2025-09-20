"""Model caching utilities for efficient memory management."""

import logging
import threading
from typing import Dict, Optional, Any
from weakref import WeakValueDictionary

from ..models.base import BaseModel


class ModelCache:
    """Thread-safe cache for loaded models."""

    _instance = None
    _lock = threading.Lock()

    def __new__(cls):
        """Singleton pattern for global model cache."""
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self):
        """Initialize the cache."""
        if hasattr(self, '_initialized'):
            return

        self._models: Dict[str, BaseModel] = {}
        self._access_count: Dict[str, int] = {}
        self._lock = threading.RLock()
        self._max_models = 3  # Maximum models to keep in memory
        self.logger = logging.getLogger(f"{__name__}.{self.__class__.__name__}")
        self._initialized = True

    def get(self, model_name: str) -> Optional[BaseModel]:
        """Get a cached model."""
        with self._lock:
            model = self._models.get(model_name)
            if model:
                self._access_count[model_name] = self._access_count.get(model_name, 0) + 1
                self.logger.debug(f"Cache hit for model: {model_name}")
                return model

            self.logger.debug(f"Cache miss for model: {model_name}")
            return None

    def set(self, model_name: str, model: BaseModel) -> None:
        """Cache a model with LRU eviction."""
        with self._lock:
            # If cache is full, evict least recently used model
            if len(self._models) >= self._max_models and model_name not in self._models:
                self._evict_lru()

            # Cache the model
            self._models[model_name] = model
            self._access_count[model_name] = 1
            self.logger.info(f"Cached model: {model_name}")

    def _evict_lru(self) -> None:
        """Evict the least recently used model."""
        if not self._models:
            return

        # Find model with lowest access count
        lru_model = min(self._access_count.items(), key=lambda x: x[1])
        model_name = lru_model[0]

        # Unload and remove
        model = self._models.pop(model_name)
        self._access_count.pop(model_name)

        try:
            model.unload()
        except Exception as e:
            self.logger.warning(f"Error unloading model {model_name}: {e}")

        self.logger.info(f"Evicted model from cache: {model_name}")

    def clear(self) -> None:
        """Clear all cached models."""
        with self._lock:
            for model_name, model in self._models.items():
                try:
                    model.unload()
                except Exception as e:
                    self.logger.warning(f"Error unloading model {model_name}: {e}")

            self._models.clear()
            self._access_count.clear()
            self.logger.info("Cleared model cache")

    def get_stats(self) -> Dict[str, Any]:
        """Get cache statistics."""
        with self._lock:
            return {
                "cached_models": list(self._models.keys()),
                "access_counts": self._access_count.copy(),
                "cache_size": len(self._models),
                "max_size": self._max_models,
            }

    def set_max_models(self, max_models: int) -> None:
        """Set maximum number of models to cache."""
        with self._lock:
            self._max_models = max_models

            # Evict excess models if necessary
            while len(self._models) > max_models:
                self._evict_lru()


class ResultCache:
    """Cache for extraction results to avoid reprocessing identical texts."""

    def __init__(self, max_size: int = 1000):
        """Initialize result cache."""
        self._cache: Dict[str, Any] = {}
        self._access_order: list = []
        self._max_size = max_size
        self._lock = threading.RLock()
        self.logger = logging.getLogger(f"{__name__}.{self.__class__.__name__}")

    def _make_key(self, text: str, model_name: str, chunk_size: int) -> str:
        """Create cache key from text and parameters."""
        import hashlib
        content = f"{text[:1000]}{model_name}{chunk_size}"  # Use first 1000 chars
        return hashlib.sha256(content.encode()).hexdigest()[:16]

    def get(self, text: str, model_name: str, chunk_size: int) -> Optional[Dict[str, Any]]:
        """Get cached result."""
        key = self._make_key(text, model_name, chunk_size)

        with self._lock:
            if key in self._cache:
                # Move to end (most recent)
                self._access_order.remove(key)
                self._access_order.append(key)

                result = self._cache[key].copy()
                self.logger.debug(f"Result cache hit for key: {key}")
                return result

            self.logger.debug(f"Result cache miss for key: {key}")
            return None

    def set(self, text: str, model_name: str, chunk_size: int, result: Dict[str, Any]) -> None:
        """Cache a result."""
        key = self._make_key(text, model_name, chunk_size)

        with self._lock:
            # Evict if at capacity
            if len(self._cache) >= self._max_size and key not in self._cache:
                oldest_key = self._access_order.pop(0)
                del self._cache[oldest_key]

            # Cache the result
            self._cache[key] = result.copy()

            # Update access order
            if key in self._access_order:
                self._access_order.remove(key)
            self._access_order.append(key)

            self.logger.debug(f"Cached result for key: {key}")

    def clear(self) -> None:
        """Clear the cache."""
        with self._lock:
            self._cache.clear()
            self._access_order.clear()
            self.logger.info("Cleared result cache")

    def get_stats(self) -> Dict[str, Any]:
        """Get cache statistics."""
        with self._lock:
            return {
                "cache_size": len(self._cache),
                "max_size": self._max_size,
                "hit_rate": getattr(self, '_hits', 0) / max(getattr(self, '_requests', 1), 1),
            }