# GW-XGBoost: Geographically Weighted XGBoost

> GWR 系数增强 + XGBoost + SHAP 的混合空间学习框架

📄 **论文**: Khosravi & Ouarda (2026). *A geographically weighted XGBoost framework for Pixel-Level modeling of vegetation responses using Multi-Source Earth Observation data.* ISPRS Journal of Photogrammetry and Remote Sensing, 235, 105–132. [DOI](https://doi.org/10.1016/j.isprsjprs.2026.03.006)

---

## 1. 核心思想

GW-XGBoost 用**两阶段策略**联合处理空间异质性和非线性响应：

```
  Stage 1: GWR 提取                 Stage 2: XGBoost 学习
  ┌─────────────────┐               ┌─────────────────┐
  │ 每个像素 i:      │               │ X̃_i = [X_i, β_i]│
  │ NDVI_i = β_0(u,v)│  ──→ β_i ──→  │ 增强特征矩阵     │──→ NDVI 预测
  │ + Σ β_k(u,v)·X_k │               │ XGBoost 非线性   │
  └─────────────────┘               └─────────────────┘
                                          │
                                          ↓
                                    Stage 3: SHAP
                                    ┌─────────────────┐
                                    │ • 全局重要性      │
                                    │ • 局部驱动因子图  │
                                    │ • 复合敏感性分类  │
                                    └─────────────────┘
```

**GWR 系数 β_i 的意义**：不是普通的空间坐标——而是**每个气候变量在局部的敏感性斜率**，给 XGBoost 提供了有物理意义的"局部关系描述符"。

---

## 2. 与 G-XGBoost 的区别

| | **GW-XGBoost (本项目)** | **G-XGBoost (Project 3)** |
|---|---|---|
| 空间化策略 | GWR 系数 → 外部特征 | 空间权重 → 乘入梯度 |
| 模型架构 | 两阶段流水线 | N 个局部模型 + 集成 |
| XGBoost 修改 | ❌ 不修改内部算法 | ✅ 修改目标函数 |
| 计算成本 | 中 | 高 |
| 特色 | SHAP + 敏感性分类 | alpha weight 集成 |

> 两篇论文的方法互补：GW-XGBoost 更工程化、更易部署；G-XGBoost 更算法化、更彻底。

---

## 3. 方法公式

### Stage 1: 局部系数提取

$$\text{NDVI}_i = \beta_0(u_i,v_i) + \sum_{k=1}^{p} \beta_k(u_i,v_i) X_{k,i} + \varepsilon_i$$

### Stage 2: 特征增强

$$\tilde{X}_i = [X_i,\ \beta_i]$$

### Stage 3: XGBoost 学习

$$\text{NDVI}_i = \sum_{m=1}^{M} f_m(\tilde{X}_i)$$

### Stage 4: SHAP 解释 + 敏感性分类

- 热敏感: ≥2 个暖指数 (TX90, TN90, WSDI) SHAP > 90th 分位
- 冷敏感: ≥2 个冷指数 (TX10, TN10, CSDI) SHAP < 10th 分位
- 降水敏感: RX5D SHAP > 90th 分位
- 8 类复合分类 (0=不敏感 ... 7=三重复合)

---

## 4. 项目结构

```
GW-XGBoost/
├── README.md
├── requirements.txt
├── example.py                     # 完整流程示例
└── gwxgb/
    ├── __init__.py
    ├── core.py                    # GWXGBoost 核心类
    ├── gwr_extractor.py           # GWR 系数提取器
    └── shap_analysis.py           # SHAP + 敏感性分类
```

---

## 5. 快速开始

```bash
pip install -r requirements.txt
python example.py
```

### 基本用法

```python
from gwxgb import GWXGBoost

# 输入: X (自变量), y (NDVI), coords (lon, lat)
model = GWXGBoost(gwr_kernel='bisquare')
model.fit(X, y, coords)

# 评估
metrics = model.evaluate(y_test, model.predict(X_test))

# SHAP 分析
from gwxgb.shap_analysis import (
    compute_shap_values, global_shap_importance,
    sensitivity_classification
)
shap_vals, _ = compute_shap_values(model, X_aug)
importance = global_shap_importance(shap_vals, feature_names)

# 敏感性分类制图
sens_class, labels = sensitivity_classification(
    shap_vals, feature_names,
    heat_indices=['TX90p', 'TN90p', 'WSDI'],
    cold_indices=['TX10p', 'TN10p', 'CSDI'],
    rainfall_index='RX5D',
)
```

---

## 6. 论文结果

在中东地区 30 年 Landsat NDVI + ERA5 极端气候指数上的表现：

| 季节 | R² | RMSE |
|---|---|---|
| 春季 | 0.80–0.85 | ≤ 0.02 |
| 夏季 | 0.80–0.85 | ≤ 0.02 |
| 秋季 | 0.80–0.85 | ≤ 0.02 |
| 冬季 | 0.80–0.85 | ≤ 0.02 |
| **CV 均值** | **0.82** | **0.037** |

> 比 OLS/GWR/XGBoost 基准模型提升 8–15% 的解释方差。

---

## 7. 适配你的数据

修改 `example.py` 中的数据加载部分：

```python
# 使用你的 CSV 数据
df = pd.read_csv('your_ndvi_climate_data.csv')
X = df[['TXn', 'TNn', 'TX90p', 'TN90p', 'WSDI', 'CSDI', 'RX5D',
        'Elev', 'Slope', 'Aspect']]
y = df['NDVI']
coords = df[['longitude', 'latitude']].values

model = GWXGBoost()
model.fit(X, y, coords)
```

---

## 8. 参考文献

- **Khosravi, Y. & Ouarda, T.B.M.J. (2026).** GW-XGBoost. *ISPRS Journal of Photogrammetry and Remote Sensing, 235*, 105–132.
- Chen, T. & Guestrin, C. (2016). XGBoost. *KDD*.
- Fotheringham, A.S. et al. (2009). Geographically Weighted Regression. *Wiley*.
- Lundberg, S. & Lee, S. (2017). SHAP. *NeurIPS*.

---

> 📌 **说明**: 本仓库是对论文方法的教学实现，与你原有的 `GW-XGBoost.py` 脚本互补——脚本侧重批量处理，本仓库侧重模块化框架和可解释性。
>
> 📬 **作者**: YTGRSc | GIS · Remote Sensing · Spatial ML · Explainable AI
