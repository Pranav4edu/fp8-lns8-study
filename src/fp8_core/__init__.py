"""FP8 E4M3FN evaluation path, matching the lns8_core interface."""
from .format import FP8E4M3, POLICY_VERSION
from .inference import linear, forward

__all__ = ['FP8E4M3', 'POLICY_VERSION', 'linear', 'forward']
