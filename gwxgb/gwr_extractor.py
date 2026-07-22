"""
GWR 系数提取模块 — GW-XGBoost 的第一阶段。

对每个像素/空间单元估计空间变化回归系数，
作为局部关系描述符输入第二阶段 XGBoost。

支持两种后端:
  - mgwr: 经典 GWR 库 (推荐)
  - statsmodels: 备选
"""

import numpy as np
import pandas as pd


class GWRExtractor:
    """
    使用 GWR 提取空间变化系数（论文 Eq. 3-4）。

    Parameters
    ----------
    kernel : str
        空间加权核 ('bisquare', 'gaussian', 'exponential')。
    bw : int or float or None
        带宽。None 时自动通过 AICc/CV 优化。
    fixed : bool
        True=固定距离核, False=自适应核（邻居数）。

    Attributes
    ----------
    coefficients_ : np.ndarray, shape (n, p+1)
        空间变化系数（含截距）。
    bandwidth_ : float
        最优带宽值。
    """

    def __init__(self, kernel='bisquare', bw=None, fixed=False):
        self.kernel = kernel
        self.bw = bw
        self.fixed = fixed
        self.coefficients_ = None
        self.bandwidth_ = None
        self.local_r2_ = None

    def fit(self, X, y, coords, standardize=True):
        """
        拟合 GWR 并提取局部系数。

        Parameters
        ----------
        X : np.ndarray or pd.DataFrame, shape (n, p)
            自变量。
        y : np.ndarray or pd.Series, shape (n,)
            因变量。
        coords : np.ndarray, shape (n, 2)
            坐标 (lon, lat) 或 (x, y)。
        standardize : bool
            是否先标准化 X。

        Returns
        -------
        self
        """
        # 转换输入
        if isinstance(X, pd.DataFrame):
            self.feature_names_ = X.columns.tolist()
            X_arr = X.values
        else:
            self.feature_names_ = [f'X{i}' for i in range(X.shape[1])]
            X_arr = X

        y_arr = y.values.ravel() if hasattr(y, 'values') else np.ravel(y)
        coords_arr = (coords.values if hasattr(coords, 'values')
                      else np.array(coords))

        # 标准化
        from sklearn.preprocessing import StandardScaler
        self.scaler_ = StandardScaler()
        X_scaled = self.scaler_.fit_transform(X_arr)

        # 使用 mgwr 拟合 GWR
        self._fit_mgwr(X_scaled, y_arr, coords_arr)

        return self

    def _fit_mgwr(self, X, y, coords):
        """使用 mgwr 库拟合 GWR。"""
        try:
            from mgwr.gwr import GWR
            from mgwr.sel_bw import Sel_BW
        except ImportError:
            raise ImportError(
                "请安装 mgwr: pip install mgwr\n"
                "或使用 pip install git+https://github.com/pysal/mgwr.git"
            )

        # 带宽选择
        if self.bw is None:
            selector = Sel_BW(
                coords, y.reshape(-1, 1), X,
                kernel=self.kernel, fixed=self.fixed
            )
            self.bandwidth_ = selector.search()
        else:
            self.bandwidth_ = self.bw

        # 拟合 GWR 模型
        gwr = GWR(
            coords, y.reshape(-1, 1), X,
            bw=self.bandwidth_,
            kernel=self.kernel,
            fixed=self.fixed,
        )
        gwr_results = gwr.fit()

        # 提取系数（含截距）
        self.coefficients_ = gwr_results.params  # (n, p+1)
        self.local_r2_ = gwr_results.localR2.flatten() if hasattr(
            gwr_results, 'localR2'
        ) else None

        # 残差
        self.residuals_ = gwr_results.resid_response.reshape(-1)

    def _fit_statsmodels(self, X, y, coords):
        """备选：使用 statsmodels 的 GLM+GWR。"""
        raise NotImplementedError("请使用 mgwr 后端")

    def get_coefficient_dataframe(self, var_names=None):
        """
        将 GWR 系数转为 DataFrame。

        Parameters
        ----------
        var_names : list of str or None
            变量名列表。None 时使用 feature_names_。

        Returns
        -------
        pd.DataFrame, shape (n, p+1)
            列: ['Intercept'] + var_names
        """
        if self.coefficients_ is None:
            raise RuntimeError("请先调用 fit()")

        if var_names is None:
            var_names = self.feature_names_
        cols = ['Intercept'] + var_names
        return pd.DataFrame(self.coefficients_, columns=cols)

    def augment_features(self, X, include_coords=False, coords=None):
        """
        将原始特征与 GWR 系数拼接（论文 Eq. 5）。

        X̃_i = [X_i, β_i]

        Parameters
        ----------
        X : np.ndarray or pd.DataFrame, shape (n, p)
            原始自变量。
        include_coords : bool
            是否也加入坐标。
        coords : np.ndarray, optional

        Returns
        -------
        X_aug : pd.DataFrame
            增强特征矩阵，shape (n, 2p + 1)。
        """
        if self.coefficients_ is None:
            raise RuntimeError("请先调用 fit()")

        coef_df = self.get_coefficient_dataframe()
        # 给 GWR 系数列加后缀以区分
        coef_df = coef_df.add_suffix('_gwr')

        if isinstance(X, pd.DataFrame):
            X_df = X.reset_index(drop=True)
        else:
            X_df = pd.DataFrame(X, columns=self.feature_names_)

        X_df = X_df.reset_index(drop=True)
        coef_df = coef_df.reset_index(drop=True)

        X_aug = pd.concat([X_df, coef_df], axis=1)

        if include_coords and coords is not None:
            coords_df = pd.DataFrame(
                coords, columns=['lon', 'lat']
            )
            X_aug = pd.concat([X_aug, coords_df.reset_index(drop=True)],
                              axis=1)

        return X_aug
