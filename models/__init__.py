"""Models package initialization"""

from .fdia_detector import FDIADetector, get_trained_fdia_detector
from .mitm_detector import MITMDetector, get_trained_mitm_detector

__all__ = [
    'FDIADetector',
    'MITMDetector',
    'get_trained_fdia_detector',
    'get_trained_mitm_detector'
]
