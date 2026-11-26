# SPDX-License-Identifier: Apache-2.0
"""Pure validation for the opt-in, non-offloaded Prefill KV lifecycle."""

from collections.abc import Iterable, Mapping
from typing import Any


def resolve_producer_kv_cache_mode(kv_role: str, extra: Mapping[str, Any] | None) -> str:
    """Keep legacy ownership by default; resident ownership is producer-only."""
    mode = (extra or {}).get("producer_kv_cache_mode", "auto")
    if mode not in ("auto", "resident"):
        raise ValueError(f"producer_kv_cache_mode must be 'auto' or 'resident', got {mode!r}")
    if mode == "resident" and kv_role != "kv_producer":
        raise ValueError("producer_kv_cache_mode=resident requires kv_role=kv_producer")
    return mode


def validate_resident_kv_regions(regions: Iterable[tuple[str, int, int]]) -> None:
    """Reject overlapping component views, including partial storage aliases.

    Different, adjacent views of one allocation are valid. Comparing storage
    objects or only base addresses would respectively reject these valid views
    or miss partially overlapping ones.
    """
    ordered = []
    for name, pointer, size in regions:
        if not isinstance(pointer, int) or not isinstance(size, int) or pointer <= 0 or size <= 0:
            raise ValueError(f"Resident KV region {name!r} requires a positive address and byte size")
        ordered.append((pointer, pointer + size, name))
    if not ordered:
        raise ValueError("Resident Prefill requires non-empty KV component regions")
    ordered.sort()
    previous = ordered[0]
    for current in ordered[1:]:
        if current[0] < previous[1]:
            raise ValueError(
                f"Resident Prefill KV regions overlap: {previous[2]!r} and {current[2]!r}; "
                "disable shared layerwise buffers and allocate independent KV for each layer"
            )
        previous = current
