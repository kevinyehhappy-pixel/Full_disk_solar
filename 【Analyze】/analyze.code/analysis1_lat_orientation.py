"""
analysis1_lat_orientation.py
向後相容橋接：原『緯度對方向分析』已由 LatitudeDirectionAnalyzer (分緯度帶球面方位角走向風花圖分析) 平替。
"""

from __future__ import annotations
from analysis1_direction import LatitudeDirectionAnalyzer

# 提供別名以維持歷史相容性
LatitudeOrientationAnalyzer = LatitudeDirectionAnalyzer

__all__ = ["LatitudeDirectionAnalyzer", "LatitudeOrientationAnalyzer"]
