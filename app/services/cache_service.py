"""
cache_service.py — Thread-safe async TTL in-memory caching service.
Prevents rate-limiting and redundant external API calls (e.g. yfinance, news APIs).
"""
import time
import asyncio
import logging
from typing import Any, Optional

logger = logging.getLogger(__name__)


class TTLMemoryCache:
    """Thread-safe, asynchronous in-memory key-value cache with Time-To-Live (TTL)."""

    def __init__(self, default_ttl_seconds: int = 300):
        self._cache: dict[str, tuple[float, Any]] = {}
        self._lock = asyncio.Lock()
        self.default_ttl = default_ttl_seconds

    async def get(self, key: str) -> Optional[Any]:
        """Retrieves a cached item if it exists and has not expired."""
        async with self._lock:
            if key not in self._cache:
                return None
            
            exp_time, value = self._cache[key]
            if time.time() > exp_time:
                # Expired -> remove and return None
                del self._cache[key]
                logger.debug(f"[Cache MISS - EXPIRED] Key: {key}")
                return None

            logger.debug(f"[Cache HIT] Key: {key}")
            return value

    async def set(self, key: str, value: Any, ttl_seconds: Optional[int] = None) -> None:
        """Stores an item in the cache with a specified or default TTL in seconds."""
        async with self._lock:
            ttl = ttl_seconds if ttl_seconds is not None else self.default_ttl
            exp_time = time.time() + ttl
            self._cache[key] = (exp_time, value)
            logger.debug(f"[Cache SET] Key: {key} (TTL: {ttl}s)")

    async def delete(self, key: str) -> None:
        """Removes a key from the cache."""
        async with self._lock:
            if key in self._cache:
                del self._cache[key]

    async def clear(self) -> None:
        """Clears all entries from the cache."""
        async with self._lock:
            self._cache.clear()


# Global cache service instance
cache_service = TTLMemoryCache(default_ttl_seconds=300)
