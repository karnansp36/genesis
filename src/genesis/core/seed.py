"""Seeded random utility ensuring full reproducibility across experiments and runs."""

from __future__ import annotations

import os
import random
from collections.abc import Generator
from contextlib import contextmanager


def set_seed(seed: int) -> None:
    """Set global seed for Python's built-in random module and Python hash seed.

    Also sets seeds for optional libraries (numpy, torch) if they are imported/available.
    """
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

    try:
        import numpy as np  # type: ignore[import-not-found]

        np.random.seed(seed)
    except ImportError:
        pass

    try:
        import torch  # type: ignore[import-not-found]

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


@contextmanager
def temporary_seed(seed: int) -> Generator[random.Random, None, None]:
    """Provide a deterministic isolated random generator context without mutating global state.

    Usage:
        with temporary_seed(42) as rng:
            val = rng.choice(items)
    """
    rng = random.Random(seed)
    yield rng
