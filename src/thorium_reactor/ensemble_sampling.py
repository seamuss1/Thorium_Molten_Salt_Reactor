"""Vectorized draws from the ``random.Random(seed).gauss`` stream.

The reference integrator samples its ensemble with ``random.Random``. The
vector backends have to draw the *same* ensemble, or a CPU run and a GPU run of
one seed stop being comparable, but calling ``gauss`` once per value costs about
0.7 microseconds and dominates a large sweep.

CPython's ``Random`` and NumPy's legacy ``RandomState`` are the same Mersenne
Twister with the same 53-bit double construction, so transplanting the state
reproduces every uniform exactly. ``gauss`` is a plain Box-Muller transform that
returns the cosine half of a pair and caches the sine half for the next call;
doing that arithmetic on arrays gives the same normals in the same order.

The uniforms are identical on every platform. The normals go through NumPy's
``log``/``sin``/``cos``, which on some CPUs differ from the C library's in the
last bit.
"""

from __future__ import annotations

import math
import os
import random
from collections import deque
from collections.abc import Iterator
from concurrent.futures import Future, ThreadPoolExecutor

import numpy as np

_TWO_PI = 2.0 * math.pi
#: Pairs transformed per task: small enough for the scratch arrays to stay in cache.
_CHUNK_PAIRS = 1 << 16
_MAX_WORKERS = 8


def iter_normal_blocks(seed: int, *, block_size: int, blocks: int) -> Iterator[np.ndarray]:
    """Yield ``blocks`` arrays of ``block_size`` standard normals.

    Concatenated, they equal successive ``random.Random(seed).gauss(0, 1)``
    calls. The cached half of a Box-Muller pair carries over from one block to
    the next, as it does between successive ``gauss`` calls.
    """
    if block_size < 1 or blocks < 0:
        raise ValueError("block_size must be positive and blocks non-negative.")
    uniform = _transplanted_uniform_source(seed)
    workers = min(_MAX_WORKERS, os.cpu_count() or 1)
    carried = np.empty(0)
    # The uniforms can only be drawn one after another, so those of the next block
    # are drawn while the threads still transform this one.
    ahead: deque[tuple[np.ndarray, list[Future[None]]]] = deque()
    drawn, surplus = 0, 0
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="ensemble-sampling") as pool:
        for _ in range(blocks):
            while drawn < blocks and len(ahead) < 2:
                pairs = (block_size - surplus + 1) // 2
                surplus += 2 * pairs - block_size
                ahead.append(_box_muller(uniform.random_sample(2 * pairs), pool))
                drawn += 1
            fresh, tasks = ahead.popleft()
            for task in tasks:
                task.result()
            values = np.concatenate([carried, fresh]) if carried.size else fresh
            carried = values[block_size:].copy()
            yield values[:block_size]


def _transplanted_uniform_source(seed: int) -> np.random.RandomState:
    _, internal_state, _ = random.Random(seed).getstate()
    source = np.random.RandomState()
    source.set_state(("MT19937", np.array(internal_state[:-1], dtype=np.uint32), internal_state[-1], 0, 0.0))
    return source


def _box_muller(uniforms: np.ndarray, pool: ThreadPoolExecutor) -> tuple[np.ndarray, list[Future[None]]]:
    """An array for the normals, and the tasks that are filling it."""
    pairs = uniforms.size // 2
    normals = np.empty_like(uniforms)

    def transform(start: int) -> None:
        window = slice(2 * start, 2 * min(start + _CHUNK_PAIRS, pairs))
        angle = uniforms[window][0::2] * _TWO_PI
        radius = np.sqrt(-2.0 * np.log(1.0 - uniforms[window][1::2]))
        normals[window][0::2] = np.cos(angle) * radius
        normals[window][1::2] = np.sin(angle) * radius

    # NumPy releases the GIL inside each of these ufuncs.
    return normals, [pool.submit(transform, start) for start in range(0, pairs, _CHUNK_PAIRS)]
