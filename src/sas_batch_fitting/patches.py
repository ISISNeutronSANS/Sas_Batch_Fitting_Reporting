"""
Compatibility patches for third-party libraries.
"""

from __future__ import annotations

import numpy as np
import bumps.dream.state as dream_state

_original_mark_outliers = dream_state.MCMCDraw.mark_outliers


def _safe_mark_outliers(self, *args, **kwargs):
    """
    Robust patch for DREAM MCMC state outlier handling with NumPy 2.0+.
    Prevents indexing crashes when _good_chains is empty or has non-integer dtype.
    """
    _original_mark_outliers(self, *args, **kwargs)
    if isinstance(self._good_chains, np.ndarray):
        if len(self._good_chains) == 0:
            self._good_chains = slice(None, None)
        elif self._good_chains.dtype != int:
            self._good_chains = self._good_chains.astype(int)


def apply_dream_patches() -> None:
    """Apply the DREAM MCMCDraw mark_outliers monkey-patch safely."""
    dream_state.MCMCDraw.mark_outliers = _safe_mark_outliers


# Apply on module import
apply_dream_patches()
