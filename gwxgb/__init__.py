"""
GW-XGBoost — Geographically Weighted XGBoost

两阶段混合空间机器学习框架:
  Stage 1: GWR 提取空间变化系数作为局部关系描述符
  Stage 2: XGBoost 在增强特征上学习非线性响应
  Stage 3: SHAP 解释 + 敏感性分类制图

参考: Khosravi & Ouarda (2026). A geographically weighted XGBoost
      framework for Pixel-Level modeling of vegetation responses.
      ISPRS Journal of Photogrammetry and Remote Sensing, 235, 105-132.
"""

from .core import GWXGBoost
from .gwr_extractor import GWRExtractor

__version__ = "0.1.0"
