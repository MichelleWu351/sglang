"""Shared-read-done event utilities for graph and eager runners."""

import logging
from typing import Optional

import torch

from sglang.srt.layers.attention.base_attn_backend import SharedReadEnds
from sglang.srt.runtime_context import get_memory

logger = logging.getLogger(__name__)


def make_external_event(device_module) -> Optional[torch.cuda.Event]:
    """Create a persistent external event, e.g., for graph capture.

    Tries ``Event(external=True)`` first (CUDA-style); falls back to a
    regular event on platforms that do not support the external flag.
    """
    try:
        return device_module.Event(external=True)
    except TypeError:
        try:
            return device_module.Event()
        except Exception:
            return None
    except Exception:
        return None


def maybe_publish_prefill_shared_read_done(
    model_runner, shared_read_ends: SharedReadEnds, device_module
) -> None:
    """Publish prefill read-done at the resolved pre-replay boundary."""
    if shared_read_ends is not SharedReadEnds.PRE_REPLAY:
        return
    if not model_runner.spec_algorithm.supports_prefill_shared_read_done():
        return
    # Host and storage offload copy a stashed chunk's KV ordered only behind the
    # schedule stream, so they need the whole-forward barrier unless every such
    # copy waits for the forward stream itself.
    memory = get_memory()
    if memory.enable_lmcache or (
        (memory.enable_hierarchical_cache or memory.hicache_storage_backend is not None)
        and not model_runner.kv_offload_fenced_on_forward_stream
    ):
        return
    logger.info_once(
        "Prefill shared-read-done fastpath active (%s)",
        type(model_runner.attn_backend).__name__,
    )
    read_done = device_module.Event()
    read_done.record()
    model_runner.shared_read_done_event = read_done
