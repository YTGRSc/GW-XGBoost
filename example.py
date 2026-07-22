"""
GW-XGBoost 示例 — 植被对极端气候的响应建模

复现 Khosravi & Ouarda (2026) 论文流程:

  Stage 1: GWR 提取空间变化系数
  Stage 2: 特征增强 + XGBoost 训练
  Stage 3: SHAP 可解释性分析
  Stage 4: 复合气候敏感性分类制图

用法:
  python example.py
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from gwxgb import GWXGBoost
from gwxgb.gwr_extractor import GWRExtractor
from gwxgb.shap_analysis import (
    compute_shap_values, global_shap_importance,
    sensitivity_classification, sensitivity_summary,
)


def main():
    print("=" * 60)
    print("GW-XGBoost — 植被对极端气候响应建模")
    print("=" * 60)

    # ================================================================
    # 数据准备
    # ================================================================
    print("\n[1] 数据准备...")

    # 使用 California Housing 数据模拟（实际使用中替换为 NDVI + 气候数据）
    from sklearn.datasets import fetch_california_housing
    data = fetch_california_housing()
    X = pd.DataFrame(data.data, columns=data.feature_names)
    y = pd.Series(data.target, name='NDVI')

    # 模拟坐标
    np.random.seed(42)
    coords = np.column_stack([
        np.random.uniform(-124, -114, len(y)),  # lon
        np.random.uniform(32, 42, len(y)),       # lat
    ])

    print(f"  样本数: {len(y)}, 特征数: {X.shape[1]}")

    # 划分训练/测试
    train_idx, test_idx = train_test_split(
        np.arange(len(y)), test_size=0.2, random_state=42
    )

    # ================================================================
    # Stage 1: GWR 系数提取
    # ================================================================
    print("\n[2] Stage 1: GWR 系数提取...")

    gwr = GWRExtractor(kernel='bisquare', bw=None, fixed=False)
    gwr.fit(X.iloc[train_idx], y.iloc[train_idx], coords[train_idx])
    print(f"  最优带宽: {gwr.bandwidth_:.0f}")

    # 增强训练特征
    X_train_aug = gwr.augment_features(X.iloc[train_idx])
    print(f"  增强后特征维度: {X_train_aug.shape[1]} "
          f"(原始 {X.shape[1]} + GWR系数 {gwr.coefficients_.shape[1]})")

    # ================================================================
    # Stage 2: XGBoost 在增强特征上训练
    # ================================================================
    print("\n[3] Stage 2: XGBoost 训练...")

    model = GWXGBoost(
        gwr_kernel='bisquare', gwr_bw=None, gwr_fixed=False,
        xgb_params=None,  # 用 GridSearchCV
    )
    model.fit(X.iloc[train_idx], y.iloc[train_idx], coords[train_idx])

    # 评估
    y_pred = model.predict(X_train_aug)
    metrics = model.evaluate(y.iloc[train_idx].values, y_pred)
    print(f"  训练集 — R²={metrics['R2']:.4f}, RMSE={metrics['RMSE']:.4f}, "
          f"MAE={metrics['MAE']:.4f}")

    # ================================================================
    # 交叉验证
    # ================================================================
    print("\n[4] 交叉验证...")
    cv_results = model.cross_validate(
        X.iloc[train_idx], y.iloc[train_idx], coords[train_idx], cv=5
    )
    print(f"  CV R²: {cv_results['R2_mean']:.4f} ± {cv_results['R2_std']:.4f}")

    # ================================================================
    # Stage 3: SHAP 解释
    # ================================================================
    print("\n[5] Stage 3: SHAP 可解释性分析...")

    try:
        shap_vals, explainer = compute_shap_values(
            model, X_train_aug, sample_size=500
        )
        importance_df = global_shap_importance(
            shap_vals, X_train_aug.columns.tolist(), top_n=10
        )
        print("\n  Top-10 SHAP 重要性:")
        print(importance_df.to_string(index=False))
    except ImportError:
        print("  (跳过 — pip install shap 后可用)")

    # ================================================================
    # Stage 4: 敏感性分类
    # ================================================================
    print("\n[6] Stage 4: 复合气候敏感性分类...")

    # 使用 GWR 系数列的 SHAP 值做演示分类
    # 实际应用中 use heat/cold/rainfall indices
    gwr_cols = [c for c in X_train_aug.columns if c.endswith('_gwr')]
    heat_cols = gwr_cols[:len(gwr_cols)//3] if gwr_cols else X.columns.tolist()[:2]
    cold_cols = gwr_cols[len(gwr_cols)//3:2*len(gwr_cols)//3] if gwr_cols else X.columns.tolist()[2:4]
    rain_col = gwr_cols[-1] if gwr_cols else X.columns[-1]

    try:
        sens_class, sens_labels = sensitivity_classification(
            shap_vals, X_train_aug.columns.tolist(),
            heat_indices=heat_cols,
            cold_indices=cold_cols,
            rainfall_index=rain_col,
            percentile=90,
        )
        summary = sensitivity_summary(sens_class, sens_labels)
        print(summary.to_string(index=False))
    except (ImportError, NameError):
        print("  (跳过 — 需要 SHAP 计算结果)")

    # ================================================================
    print("\n" + "=" * 60)
    print("✅ GW-XGBoost 演示完成!")
    print("=" * 60)


if __name__ == '__main__':
    main()
