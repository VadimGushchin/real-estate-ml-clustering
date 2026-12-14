# Project Map: `real-estate-ml-clustering`

**Дата актуализации:** 2026-12-14 | **Статус:** актуально, все модули `src/`, ноутбуки `notebooks/` и графики `assets/` собраны и проверены.

## Дерево директорий

```text
real-estate-ml-clustering/
├── README.md
├── project-map.md
├── requirements.txt
├── .gitignore
├── assets/
│   ├── geo_clusters.png
│   └── shap_summary.png
├── src/
│   ├── __init__.py
│   ├── features.py
│   ├── validation.py
│   ├── linear_models.py
│   ├── clustering.py
│   └── selection_and_tuning.py
└── notebooks/
    ├── 01_eda_and_linear_regression.ipynb
    ├── 02_validation_and_shap_tuning.ipynb
    └── 03_geo_clustering.ipynb
```

## Карта модулей (`src/`)

| Путь к файлу | Назначение (1 строка) | Ключевые публичные классы / функции | Основные зависимости |
| :--- | :--- | :--- | :--- |
| `src/__init__.py` | Пакетный фасад и публичные реэкспорты всех модулей (36 символов) | `__all__` (модели, трансформеры, сплиттеры, кластеризация, метрики и поиск) | `src.*` |
| `src/features.py` | Парсинг удобств, фильтрация выбросов, кастомные скейлеры и FE-пайплайн | `clean_features`, `remove_outliers`, `extract_top_amenities`, `FeatureCreator`, `CustomMinMaxScaler`, `CustomStandardScaler`, `LogTransformedModel`, `FeaturePipeline` | `numpy`, `pandas`, `scikit-learn` |
| `src/validation.py` | Детерминированные сплиттеры (random/date) и 4 кастомных CV-класса | `train_test_split`, `train_test_val_split`, `train_test_data_split`, `train_val_test_data_split`, `BaseCV`, `myKFold`, `myGroupKFold`, `myStratifiedKFold`, `myTimeSeriesSplit` | `numpy`, `pandas` |
| `src/linear_models.py` | Кастомные линейные модели (OLS, GD, SGD, Mini-Batch) и регуляризация | `LinearRegression`, `RegularizedLinearRegression`, `RidgeRegression`, `LassoRegression`, `ElasticNetRegression` | `numpy` |
| `src/clustering.py` | Кастомный K-Means (`forgy` / `random_partition`) и инференс по центроидам | `KMeans`, `get_centroids`, `assign_nearest_cluster` | `numpy`, `scikit-learn` |
| `src/selection_and_tuning.py` | Отбор признаков, оценка метрик (`MAE`/`RMSE`/`R²`) и перебор гиперпараметров | `simple_feature_selection`, `evaluate_model`, `calculate_metrics`, `evaluate_feature_set`, `evaluate_params_cv`, `train_and_predict`, `metrics_in_dollars`, `format_model_name`, `HyperparameterSearch`, `UniversalGridSearch`, `ModelAnalyzer` | `numpy`, `pandas`, `scikit-learn` |

## Карта экспериментов (`notebooks/`)

| Ноутбук | Назначение | Используемые модули `src/` | Выходные артефакты |
| :--- | :--- | :--- | :--- |
| `notebooks/01_eda_and_linear_regression.ipynb` | Очистка цен, сверка OLS/GD/SGD/Mini-Batch и скейлеров со `sklearn`, полиномы 10-й степени, `log1p(price)` + `FeaturePipeline` (499 признаков, $R^2$ val = 0.7156) | `src.features`, `src.linear_models`, `src.selection_and_tuning`, `src.validation` | Таблицы метрик по 5 этапам |
| `notebooks/02_validation_and_shap_tuning.ipynb` | Сверка 4 CV-сплиттеров со `sklearn`, сравнение Lasso / corr / Permutation / SHAP (7 общих признаков), тюнинг ElasticNet в `HyperparameterSearch` и `Optuna` | `src.features`, `src.selection_and_tuning`, `src.validation` | `assets/shap_summary.png` |
| `notebooks/03_geo_clustering.ipynb` | Геокластеризация NYC ($K = 30$: `KMeans`, `DBSCAN`, `AgglomerativeClustering`, `GMM`) и изолированная оценка вклада кластерных признаков в `Lasso` | `src.clustering`, `src.features`, `src.validation` | `assets/geo_clusters.png` |

## Точки расширения (после отправки CV)

* **REST API (`app.py`):** обёртывание лучшего пайплайна (`FeaturePipeline` + `Ridge(alpha=75)` с `log1p`/`expm1`) в FastAPI + Pydantic (`POST /predict`).
* **Контейнеризация и тесты:** `Dockerfile` (`python:3.10-slim`) и `tests/` (`pytest`) поверх фасада `src/__init__.py`.