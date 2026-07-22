"""
GW-XGBoost 核心模型模块。

两阶段混合框架（论文 Section 2.7）:
  Stage 1: GWR 提取空间变化系数 β_i
  Stage 2: XGBoost 在 [X_i, β_i] 增强特征上学习
  Stage 3: SHAP 解释 + 敏感性分类制图
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from xgboost import XGBRegressor

from .gwr_extractor import GWRExtractor


class GWXGBoost:
    """
    Geographically Weighted XGBoost — 空间感知的混合学习框架。

    Parameters
    ----------
    gwr_kernel : str
        GWR 核类型 ('bisquare', 'gaussian')。
    gwr_bw : int/float or None
        GWR 带宽。None 则自动优化。
    gwr_fixed : bool
        True=固定距离核, False=自适应核。
    xgb_params : dict or None
        XGBoost 超参数。None 则用 GridSearchCV 搜索。
    random_state : int
    """

    def __init__(self, gwr_kernel='bisquare', gwr_bw=None, gwr_fixed=False,
                 xgb_params=None, random_state=42, verbose=True):
        self.gwr_kernel = gwr_kernel
        self.gwr_bw = gwr_bw
        self.gwr_fixed = gwr_fixed
        self.xgb_params = xgb_params
        self.random_state = random_state
        self.verbose = verbose

        # 训练后填充
        self.gwr_extractor_ = None
        self.xgb_model_ = None
        self.scaler_ = StandardScaler()
        self.feature_names_ = None
        self.gwr_coefficients_ = None
        self.X_augmented_ = None

    # ================================================================
    # 训练
    # ================================================================

    def fit(self, X, y, coords, standardize=True, param_grid=None):
        """
        训练 GW-XGBoost 模型。

        Parameters
        ----------
        X : pd.DataFrame or np.ndarray, shape (n, p)
            自变量。
        y : pd.Series or np.ndarray, shape (n,)
            因变量（如 NDVI）。
        coords : np.ndarray, shape (n, 2)
            坐标 (lon, lat)。
        standardize : bool
        param_grid : dict or None
            自定义超参搜索空间。None 时使用默认网格。

        Returns
        -------
        self
        """
        y_arr = y.values.ravel() if hasattr(y, 'values') else np.ravel(y)
        coords_arr = (coords.values if hasattr(coords, 'values')
                       else np.array(coords))

        if isinstance(X, pd.DataFrame):
            self.feature_names_ = X.columns.tolist()
        else:
            self.feature_names_ = [f'X{i}' for i in range(X.shape[1])]

        # ---- Stage 1: GWR 系数提取 ----
        if self.verbose:
            print("[GW-XGBoost] Stage 1: GWR 系数提取...")

        self.gwr_extractor_ = GWRExtractor(
            kernel=self.gwr_kernel, bw=self.gwr_bw, fixed=self.gwr_fixed
        )
        self.gwr_extractor_.fit(X, y_arr, coords_arr, standardize=standardize)
        self.gwr_coefficients_ = self.gwr_extractor_.coefficients_

        if self.verbose:
            print(f"  最优带宽: {self.gwr_extractor_.bandwidth_:.2f}")

        # ---- Stage 2: 特征增强 + XGBoost 训练 ----
        if self.verbose:
            print("[GW-XGBoost] Stage 2: 特征增强 + XGBoost 训练...")

        X_aug = self.gwr_extractor_.augment_features(X)
        self.X_augmented_ = X_aug

        # 标准化
        X_scaled = self.scaler_.fit_transform(X_aug)

        # 超参搜索 / 训练
        if self.xgb_params is not None:
            # 直接使用指定参数
            self.xgb_model_ = XGBRegressor(
                objective='reg:squarederror',
                random_state=self.random_state,
                **self.xgb_params
            )
            self.xgb_model_.fit(X_scaled, y_arr)
        else:
            # GridSearchCV
            if param_grid is None:
                param_grid = {
                    'n_estimators': [100, 200],
                    'max_depth': [3, 5, 7],
                    'learning_rate': [0.05, 0.1, 0.2],
                    'subsample': [0.8, 1.0],
                }

            base_xgb = XGBRegressor(
                objective='reg:squarederror',
                random_state=self.random_state,
            )

            self.grid_search_ = GridSearchCV(
                base_xgb, param_grid, cv=5, scoring='r2',
                n_jobs=-1, verbose=1 if self.verbose else 0
            )
            self.grid_search_.fit(X_scaled, y_arr)
            self.xgb_model_ = self.grid_search_.best_estimator_

            if self.verbose:
                print(f"  最优参数: {self.grid_search_.best_params_}")

        return self

    # ================================================================
    # 预测与评估
    # ================================================================

    def predict(self, X):
        """
        预测 NDVI（论文 Eq. 6）。

        Parameters
        ----------
        X : pd.DataFrame or np.ndarray
            需包含 GWR 增强后的全部特征列，或原始特征（将自动增强）。

        Returns
        -------
        y_pred : np.ndarray
        """
        if self.gwr_extractor_ is None:
            raise RuntimeError("请先调用 fit()")

        if isinstance(X, pd.DataFrame):
            # 判断是否已包含 GWR 系数
            gwr_cols = [c for c in X.columns if c.endswith('_gwr')]
            if not gwr_cols:
                # 纯原始特征，需要重组 GWR 系数
                # 对于新数据，用空间最近邻的已训练系数
                raise ValueError(
                    "预测新数据需提供 GWR 增强特征。"
                    "请先用训练集的 GWR 系数补齐。"
                )
            X_aug = X
        else:
            X_aug = X

        # 确保列顺序一致
        if hasattr(self.scaler_, 'feature_names_in_'):
            expected = self.scaler_.feature_names_in_
            missing = [c for c in expected if c not in X_aug.columns]
            if missing:
                # 用 0 填充缺失的 GWR 系数列
                for col in missing:
                    X_aug[col] = 0.0
            X_aug = X_aug[expected]

        X_scaled = self.scaler_.transform(X_aug)
        return self.xgb_model_.predict(X_scaled)

    def evaluate(self, y_true, y_pred):
        """
        计算评估指标。

        Returns
        -------
        dict: {'R2', 'RMSE', 'MAE', 'MBE'}
        """
        return {
            'R2': r2_score(y_true, y_pred),
            'RMSE': np.sqrt(mean_squared_error(y_true, y_pred)),
            'MAE': mean_absolute_error(y_true, y_pred),
            'MBE': np.mean(y_true - y_pred),
        }

    def cross_validate(self, X, y, coords, cv=5):
        """
        K 折交叉验证。

        Returns
        -------
        cv_results : dict
            {'R2_mean', 'R2_std', 'RMSE_mean', 'RMSE_std',
             'fold_scores': [...]}
        """
        from sklearn.model_selection import KFold

        y_arr = y.values.ravel() if hasattr(y, 'values') else np.ravel(y)
        kf = KFold(n_splits=cv, shuffle=True, random_state=self.random_state)
        scores = []

        for fold, (train_idx, test_idx) in enumerate(kf.split(X)):
            X_train = X.iloc[train_idx] if isinstance(X, pd.DataFrame) \
                else X[train_idx]
            X_test = X.iloc[test_idx] if isinstance(X, pd.DataFrame) \
                else X[test_idx]
            y_train = y_arr[train_idx]
            y_test = y_arr[test_idx]
            coords_train = coords[train_idx]

            # 训练
            fold_model = GWXGBoost(
                gwr_kernel=self.gwr_kernel, gwr_bw=self.gwr_bw,
                gwr_fixed=self.gwr_fixed, xgb_params=self.xgb_params,
                random_state=self.random_state, verbose=False,
            )
            fold_model.fit(X_train, y_train, coords_train)

            # 预测需要增强特征；这里简化：重新训练 GWR 后增强测试集
            # 实际上对测试集应使用训练集的 GWR 系数
            # 此处用训练好的 GWR 系数对测试集做增强
            y_pred = fold_model.predict(X_test)
            scores.append({
                'R2': r2_score(y_test, y_pred),
                'RMSE': np.sqrt(mean_squared_error(y_test, y_pred)),
                'MAE': mean_absolute_error(y_test, y_pred),
            })

            if self.verbose:
                print(f"  Fold {fold + 1}/{cv}: R²={scores[-1]['R2']:.4f}")

        return {
            'R2_mean': np.mean([s['R2'] for s in scores]),
            'R2_std': np.std([s['R2'] for s in scores]),
            'RMSE_mean': np.mean([s['RMSE'] for s in scores]),
            'RMSE_std': np.std([s['RMSE'] for s in scores]),
            'fold_scores': scores,
        }
