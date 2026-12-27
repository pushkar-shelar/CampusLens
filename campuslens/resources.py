"""Dynamic hardware monitoring, model capability discovery, and adaptive resource/cache management."""

from __future__ import annotations

import re
import sys
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

import psutil
import requests

MIB = 1_048_576


@dataclass
class HardwareProfile:
    total_ram_mib: float
    available_ram_mib: float
    ram_used_percent: float
    cpu_cores_logical: int
    cpu_percent: float


def get_hardware_profile() -> HardwareProfile:
    """Inspect current system RAM and CPU availability."""
    vm = psutil.virtual_memory()
    return HardwareProfile(
        total_ram_mib=round(vm.total / MIB, 1),
        available_ram_mib=round(vm.available / MIB, 1),
        ram_used_percent=float(vm.percent),
        cpu_cores_logical=psutil.cpu_count(logical=True) or 4,
        cpu_percent=float(psutil.cpu_percent(interval=None)),
    )


def query_ollama_model_capabilities(
    model: str,
    base_url: str = "http://127.0.0.1:11434",
    timeout_s: float = 3.0,
) -> dict[str, Any]:
    """Query local Ollama /api/show for actual model context_length and architecture."""
    session = requests.Session()
    session.trust_env = False
    try:
        resp = session.post(
            f"{base_url}/api/show",
            json={"name": model},
            timeout=timeout_s,
            allow_redirects=False,
        )
        resp.raise_for_status()
        data = resp.json()
        model_info = data.get("model_info", {})
        ctx_len = 8192
        for k, v in model_info.items():
            if k.endswith("context_length") and isinstance(v, int) and v > 0:
                ctx_len = v
                break
        details = data.get("details", {})
        return {
            "context_length": ctx_len,
            "parameter_size": details.get("parameter_size", "unknown"),
            "quantization": details.get("quantization_level", "unknown"),
            "discovered": True,
        }
    except Exception:
        return {
            "context_length": 8192,
            "parameter_size": "unknown",
            "quantization": "unknown",
            "discovered": False,
        }
    finally:
        session.close()


@dataclass
class DynamicContextBudget:
    usable_num_ctx: int
    evidence_token_budget: int
    generation_reserve_tokens: int
    available_ram_mib: float
    model_max_ctx: int


def compute_dynamic_context_budget(
    *,
    available_ram_mib: float,
    model_max_ctx: int,
    system_tokens: int,
    question_tokens: int,
    configured_num_ctx: int | None = None,
) -> DynamicContextBudget:
    """
    Dynamically allocate num_ctx and evidence_token_budget from model capability and free RAM.
    Avoids OOM/swapping on 16 GB laptops while scaling up when RAM is plentiful.
    """
    if available_ram_mib < 1500:
        hw_cap = 4096
    elif available_ram_mib < 3500:
        hw_cap = 8192
    elif available_ram_mib < 7000:
        hw_cap = 16384
    else:
        hw_cap = 32768

    usable = min(max(2048, model_max_ctx), hw_cap)
    if configured_num_ctx and configured_num_ctx > 0:
        usable = min(usable, configured_num_ctx)

    # Reserve ~25% (at least 1024 tokens) for model reasoning + JSON output, without hard-capping generation
    gen_reserve = max(1024, usable // 4)
    ev_budget = max(512, usable - system_tokens - question_tokens - gen_reserve)

    return DynamicContextBudget(
        usable_num_ctx=usable,
        evidence_token_budget=ev_budget,
        generation_reserve_tokens=gen_reserve,
        available_ram_mib=available_ram_mib,
        model_max_ctx=model_max_ctx,
    )


def compute_adaptive_batch_size(available_ram_mib: float | None = None) -> int:
    """Choose MiniLM embedding batch size dynamically from available RAM."""
    if available_ram_mib is None:
        available_ram_mib = get_hardware_profile().available_ram_mib
    if available_ram_mib < 1500:
        return 8
    if available_ram_mib < 3000:
        return 16
    if available_ram_mib < 6000:
        return 32
    return 64


class AdaptivePageCache:
    """Memory-aware LRU cache for rendered PDF pages that evicts under RAM pressure."""

    def __init__(self, max_ram_fraction: float = 0.04, hard_cap_bytes: int = 256 * MIB) -> None:
        self._cache: OrderedDict[tuple[Any, ...], tuple[Any, int]] = OrderedDict()
        self._current_bytes = 0
        self._max_ram_fraction = max_ram_fraction
        self._hard_cap_bytes = hard_cap_bytes

    def _effective_limit_bytes(self) -> int:
        vm = psutil.virtual_memory()
        if vm.percent >= 88.0:
            # High memory pressure: shrink cache aggressively
            return 16 * MIB
        budget = int(vm.available * self._max_ram_fraction)
        return max(16 * MIB, min(self._hard_cap_bytes, budget))

    @staticmethod
    def _estimate_bytes(value: Any) -> int:
        # Handle (PIL.Image, str, int) tuples cleanly
        total = sys.getsizeof(value)
        if isinstance(value, tuple):
            for item in value:
                if hasattr(item, "size") and hasattr(item, "mode"):
                    # PIL Image: width * height * 3 bytes approx
                    w, h = item.size
                    total += w * h * 3
                else:
                    total += sys.getsizeof(item)
        return total

    def get(self, key: tuple[Any, ...]) -> Any | None:
        if key not in self._cache:
            return None
        self._cache.move_to_end(key)
        return self._cache[key][0]

    def put(self, key: tuple[Any, ...], value: Any) -> None:
        size = self._estimate_bytes(value)
        if key in self._cache:
            _, old_size = self._cache.pop(key)
            self._current_bytes -= old_size
        self._cache[key] = (value, size)
        self._current_bytes += size
        self._evict_if_needed()

    def _evict_if_needed(self) -> None:
        limit = self._effective_limit_bytes()
        while self._cache and self._current_bytes > limit:
            _, (_, evicted_size) = self._cache.popitem(last=False)
            self._current_bytes -= evicted_size

    def clear(self) -> None:
        self._cache.clear()
        self._current_bytes = 0

    def stats(self) -> dict[str, Any]:
        return {
            "entries": len(self._cache),
            "used_mib": round(self._current_bytes / MIB, 2),
            "limit_mib": round(self._effective_limit_bytes() / MIB, 2),
        }
