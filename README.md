# Real Estate Analytics: Feature Engineering, Custom Validation & Geo-Clustering

Сквозной ML-пайплайн прогнозирования стоимости аренды недвижимости на датасете **Rental Listing Inquiries** (Kaggle, 49 352 объекта): от парсинга списков удобств, кастомных алгоритмов линейной регрессии и схем кросс-валидации с нуля до отбора признаков через SHAP, байесовской оптимизации Optuna и геокластеризации Нью-Йорка.

## Ключевые результаты

| Этап / Модель | Признаки и валидация | MAE val ($) | RMSE val ($) | $R^2$ val | Примечание |
| :--- | :--- | ---: | ---: | ---: | :--- |
| Naive Mean (baseline) | Константное среднее (`train/val` 80/20) | 1116.76 | 1551.97 | 0.0000 | Базовый ориентир на очищенной цене |
| Naive Median (baseline) | Константная медиана (`train/val` 80/20) | 1063.66 | 1595.86 | -0.0574 | Устойчивее к правосторонней асимметрии |
| Linear Regression (Custom OLS) | 22 признака (топ-20 удобств + `bathrooms`, `bedrooms`) | 708.45 | 1022.08 | 0.5663 | Полное совпадение со `sklearn` (`0.566253`) |
| Ridge Custom (`StandardScaler`) | 22 признака, GD | 708.33 | 1022.00 | 0.5663 | Снижение MAE на 33.4% относительно медианы |
| ElasticNet Mini-Batch (`Standard`) | 22 признака, `batch_size=256` | 709.19 | 1022.04 | 0.5663 | Обучение за `0.53 с` (~25x быстрее полного GD) |
| Polynomial Degree 10 + Ridge | `bathrooms`, `bedrooms` (65 признаков), `StandardScaler` | 758.65 | 1078.69 | 0.5360 | Без скейлера $R^2$ падает до `-42.66` |
| ElasticNet + SHAP + Optuna | Топ-7 общих признаков, `GroupKFold (bathrooms)` | 721.29 | 1042.85 | 0.5807 | `Test R² = 0.4638` на неотфильтрованном тесте |
| Baseline + Geo Cluster (GMM) | 24 признака + метка геокластера ($K = 30$) | 646.87 | 952.85 | 0.6229 | Прирост к бейзлайну геоданных (`R² = 0.6195`) |
| **Final FE Pipeline + Ridge** | **`499` признаков (`FeaturePipeline`) + `log1p(price)`** | **523.95** | **824.82** | **0.7156** | **-50.7% MAE к медиане, +26.4% $R^2$ к базовой ЛР** |

## Ключевые инженерные решения

* **Валидация и очистка без утечек (`src/validation.py`, `src/features.py`):**
  * Реализованы детерминированные сплиттеры (`train_test_split`, `train_test_val_split`, хронологические `train_test_data_split`, `train_val_test_data_split` по `created`) и 4 схемы кросс-валидации с нуля (`myKFold`, `myGroupKFold`, `myStratifiedKFold`, `myTimeSeriesSplit`) с точным совпадением размеров фолдов со `scikit-learn`.
  * Квантильные границы выбросов цены (`[0.01, 0.99]`), словарь топ-20 удобств (`FeatureCreator`), скейлеры и трансформеры обучаются строго на `train`.
* **Линейные модели и регуляризация с нуля (`src/linear_models.py`):**
  * Реализованы аналитический МНК (`np.linalg.pinv`), полный градиентный спуск (GD), стохастический (SGD) и векторизованный Mini-Batch GD с ранней остановкой для `LinearRegression`, `RidgeRegression`, `LassoRegression` и `ElasticNetRegression`.
  * Продемонстрирована критичность `StandardScaler` для полиномиальных признаков 10-й степени (стабилизация $R^2$ с `-42.66` до `0.5360`).
* **Отбор признаков и байесовский тюнинг (`src/selection_and_tuning.py`):**
  * Сопоставлены 4 метода отбора топ-10 признаков: коэффициенты `Lasso`, корреляционный фильтр (`simple_feature_selection`), `Permutation Importance` и `SHAP` (`shap.LinearExplainer`). Выделено стабильное ядро из 7 признаков (`bathrooms`, `bedrooms`, `doorman`, `laundryinunit`, `fitnesscenter`, `elevator`, `dishwasher`).
  * Проведено сравнение `GridSearch`, лог-равномерного `RandomSearch` и `Optuna` (TPE) по схемам `KFold`, `StratifiedKFold`, `GroupKFold` и `TimeSeriesSplit`.
* **Геокластеризация и инференс кластеров (`src/clustering.py`):**
  * Реализован `KMeans` на NumPy со стратегиями инициализации `forgy` (`Silhouette = 0.4092`) и `random_partition` (`Silhouette = 0.4715`, `ARI = 0.6281` относительно `sklearn`), а также утилиты переноса кластеров по центроидам (`get_centroids`, `assign_nearest_cluster`) для `DBSCAN` и `AgglomerativeClustering`.
  * При изолированном добавлении геокластеров ($K = 30$) в `Lasso` наибольший прирост дал `GaussianMixture` (`R² val: 0.6195 -> 0.6229`, `MAE val: 648.66 -> 646.87`), так как эллиптические компоненты точнее описывают вытянутую географию районов Манхэттена.

## Визуализации и анализ признаков

### Геокластеризация объектов аренды Нью-Йорка (`latitude`, `longitude`, $K = 30$)
![Geo Clustering Comparison](assets/geo_clusters.png)

### Важность признаков (SHAP Summary Plot, Top-10)
![SHAP Feature Importance](assets/shap_summary.png)

## Структура репозитория

Полная карта модулей, классов и точек входа приведена в [`project-map.md`](project-map.md).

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

## Быстрый старт

1. Клонируйте репозиторий и установите зависимости:
   ```bash
   git clone https://github.com/VadimGushchin/real-estate-ml-clustering.git
   cd real-estate-ml-clustering
   pip install -r requirements.txt
   ```
2. Поместите файл `train.json` из датасета Kaggle *Two Sigma Connect: Rental Listing Inquiries* в директорию `data/train.json`.
3. Запустите ноутбуки в `notebooks/` последовательно (`01` $\rightarrow$ `02` $\rightarrow$ `03`) или импортируйте компоненты напрямую из пакета `src`:
   ```python
   from src import (
       FeatureCreator,
       FeaturePipeline,
       KMeans,
       LinearRegression,
       RidgeRegression,
       myGroupKFold,
       train_test_val_split,
   )
   ```