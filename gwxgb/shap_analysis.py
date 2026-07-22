"""
SHAP 可解释性分析与敏感性分类制图模块（论文 Section 2.8-2.9）。

提供:
  - 全局 SHAP 特征重要性
  - 局部 SHAP 值空间分布
  - 复合气候敏感性分类 (heat/cold/rainfall)
"""

import numpy as np
import pandas as pd


def compute_shap_values(model, X, max_display=20, sample_size=None):
    """
    计算 SHAP 值（论文 Section 2.8）。

    Parameters
    ----------
    model : GWXGBoost
        已训练的 GW-XGBoost 模型。
    X : pd.DataFrame
        增强特征矩阵 X̃。
    max_display : int
        显示的最大特征数。
    sample_size : int or None
        大数据集时采样以加速计算。

    Returns
    -------
    shap_values : np.ndarray, shape (n, m)
        SHAP 值矩阵。
    explainer : shap.Explainer
    """
    try:
        import shap
    except ImportError:
        raise ImportError("请安装 shap: pip install shap")

    X_scaled = model.scaler_.transform(X)

    if sample_size and sample_size < len(X):
        idx = np.random.choice(len(X), sample_size, replace=False)
        X_sample = X_scaled[idx]
    else:
        X_sample = X_scaled

    # 使用 TreeExplainer（XGBoost 原生支持，速度快）
    explainer = shap.TreeExplainer(model.xgb_model_)
    shap_values = explainer.shap_values(X_sample)

    return shap_values, explainer


def global_shap_importance(shap_values, feature_names, top_n=15):
    """
    全局 SHAP 特征重要性排序。

    Parameters
    ----------
    shap_values : np.ndarray, shape (n, m)
    feature_names : list of str
    top_n : int

    Returns
    -------
    pd.DataFrame: columns=['feature', 'shap_importance']
    """
    importance = np.abs(shap_values).mean(axis=0)
    df = pd.DataFrame({
        'feature': feature_names,
        'shap_importance': importance,
    }).sort_values('shap_importance', ascending=False)

    return df.head(top_n).reset_index(drop=True)


def shap_spatial_map(shap_values, feature_idx, coords, rows, cols):
    """
    生成单个特征的 SHAP 值空间分布矩阵。

    Parameters
    ----------
    shap_values : np.ndarray, shape (n, m)
    feature_idx : int or str
        目标特征索引或名称。
    coords : np.ndarray, shape (n, 2)
    rows, cols : int
        栅格行列数。

    Returns
    -------
    shap_map : np.ndarray, shape (rows, cols)
    """
    shap_col = (shap_values[:, feature_idx]
                if isinstance(feature_idx, int)
                else shap_values[:, feature_idx])

    # 简单方案：按坐标分配
    shap_map = np.full((rows, cols), np.nan, dtype=np.float32)
    # 坐标需转为行列索引（简化，实际使用中需要精确映射）
    coords_min = coords.min(axis=0)
    coords_max = coords.max(axis=0)
    row_idx = ((coords[:, 1] - coords_min[1]) /
               (coords_max[1] - coords_min[1] + 1e-10) * (rows - 1)).astype(int)
    col_idx = ((coords[:, 0] - coords_min[0]) /
               (coords_max[0] - coords_min[0] + 1e-10) * (cols - 1)).astype(int)
    shap_map[row_idx, col_idx] = shap_col
    return shap_map


# ================================================================
# 复合气候敏感性分类（论文 Section 2.9）
# ================================================================

def sensitivity_classification(shap_values, feature_names,
                                heat_indices, cold_indices,
                                rainfall_index, percentile=90):
    """
    SHAP 驱动的复合气候敏感性分类制图。

    论文中的 8 类分类方案:
      0: 不敏感
      1: 仅热敏感
      2: 仅冷敏感
      3: 热+冷敏感
      4: 仅降水敏感
      5: 热+降水敏感
      6: 冷+降水敏感
      7: 三重复合敏感

    Parameters
    ----------
    shap_values : np.ndarray, shape (n, m)
    feature_names : list of str
    heat_indices : list of str
        热相关指数名 (如 ['TX90p', 'TN90p', 'WSDI'])。
    cold_indices : list of str
        冷相关指数名 (如 ['TX10p', 'TN10p', 'CSDI'])。
    rainfall_index : str
        强降水指数名 (如 'RX5D')。
    percentile : int
        百分位阈值（默认 90）。

    Returns
    -------
    sensitivity_class : np.ndarray, shape (n,), dtype=int
        每个像素的敏感性类别 (0-7)。
    sensitivity_labels : dict
    """
    n = shap_values.shape[0]

    # 获取各指标 SHAP 值
    def get_shap(indices):
        cols = [list(feature_names).index(name) for name in indices
                if name in feature_names]
        if not cols:
            return np.zeros(n)
        return shap_values[:, cols]

    shap_heat = get_shap(heat_indices)
    shap_cold = get_shap(cold_indices)
    shap_rain = get_shap([rainfall_index]) if rainfall_index in feature_names \
        else np.zeros((n, 1))

    # 阈值
    heat_thresh = np.percentile(
        shap_heat.max(axis=1) if shap_heat.ndim > 1 else shap_heat, percentile
    )
    cold_thresh = np.percentile(
        shap_cold.min(axis=1) if shap_cold.ndim > 1 else shap_cold,
        100 - percentile
    )
    rain_thresh = np.percentile(
        shap_rain.ravel(), percentile
    )

    # 判定规则：至少 2 个指标超阈值
    is_heat = (shap_heat > heat_thresh).sum(axis=1) >= 2 \
        if shap_heat.ndim > 1 else shap_heat > heat_thresh
    is_cold = (shap_cold < cold_thresh).sum(axis=1) >= 2 \
        if shap_cold.ndim > 1 else shap_cold < cold_thresh
    is_rain = shap_rain.ravel() > rain_thresh

    # 8 类编码（论文 Table/Figure）
    sensitivity_class = np.zeros(n, dtype=int)
    sensitivity_class[is_heat] += 1
    sensitivity_class[is_cold] += 2
    sensitivity_class[is_rain] += 4

    sensitivity_labels = {
        0: '不敏感 (None)',
        1: '仅热敏感 (Heat)',
        2: '仅冷敏感 (Cold)',
        3: '热+冷 (Heat+Cold)',
        4: '仅降水敏感 (Rainfall)',
        5: '热+降水 (Heat+Rainfall)',
        6: '冷+降水 (Cold+Rainfall)',
        7: '三重复合 (Heat+Cold+Rainfall)',
    }

    return sensitivity_class, sensitivity_labels


def sensitivity_summary(sensitivity_class, labels):
    """
    敏感性分类统计摘要。

    Returns
    -------
    pd.DataFrame
    """
    unique, counts = np.unique(sensitivity_class, return_counts=True)
    total = counts.sum()
    return pd.DataFrame({
        '类别': [labels.get(c, f'Unknown({c})') for c in unique],
        '像素数': counts,
        '占比(%)': np.round(counts / total * 100, 2),
    }).sort_values('像素数', ascending=False).reset_index(drop=True)
