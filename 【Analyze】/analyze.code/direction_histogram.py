"""
direction_histogram.py
風花圖分析模組 (已與 analysis1_direction 整合對齊)
提供 export_direction_histogram 與 LatitudeDirectionAnalyzer。
"""

from __future__ import annotations

import os
import sys

_CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if _CURRENT_DIR not in sys.path:
    sys.path.insert(0, _CURRENT_DIR)

from pipeline.analysis1_direction import LatitudeDirectionAnalyzer, export_direction_histogram

__all__ = ["LatitudeDirectionAnalyzer", "export_direction_histogram"]
