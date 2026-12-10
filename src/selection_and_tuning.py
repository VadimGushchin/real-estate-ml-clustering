"""Отбор признаков, расчёт регрессионных метрик и подбор гиперпараметров (Grid / Random / CV)."""

import time
from collections.abc import Callable, Sequence
from itertools import product
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import ElasticNet, Lasso
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler


def simple_feature_selection(
    X: pd.DataFrame,
    y: pd.Series,
    nan_thresh: float = 0.5,
    corr_thresh: float = 0.9,
    top_k: int = 10,
) -> list[str]:
    """Отбирает top_k признаков по корреляции с таргетом после фильтрации NaN, констант и мультиколлинеарности.
    Вход: матрица признаков X, вектор y, пороги nan_thresh, corr_thresh и число признаков top_k. Выход: список имён.
    """
    nan_ratio = X.isnull().mean()
    filtered_frame = X[nan_ratio[nan_ratio <= nan_thresh].index.tolist()].copy()

    constant_columns = filtered_frame.columns[filtered_frame.std() == 0].tolist()
    filtered_frame = filtered_frame.drop(columns=constant_columns)

    corr_matrix = filtered_frame.corr().abs()
    upper_triangle = corr_matrix.where(
        np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
    )
    collinear_columns = [
        column
        for column in upper_triangle.columns
        if any(upper_triangle[column] > corr_thresh)
    ]
    filtered_frame = filtered_frame.drop(columns=collinear_columns)

    target_correlations = filtered_frame.apply(lambda column: column.corr(y))
    return (
        target_correlations.abs()
        .sort_values(ascending=False)
        .head(top_k)
        .index.tolist()
    )


def evaluate_model(
    model: Any,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    model_name: str,
) -> dict[str, Any]:
    """Обучает модель и возвращает словарь метрик (MAE, RMSE, R^2) и время обучения на train/val.
    Вход: модель, матрицы X_train/X_val, векторы y_train/y_val, имя model_name. Выход: словарь метрик.
    """
    start_time = time.time()
    model.fit(X_train, y_train)
    pred_train = model.predict(X_train)
    pred_val = model.predict(X_val)
    fit_time = time.time() - start_time

    return {
        "model": model_name,
        "mae_train": float(mean_absolute_error(y_train, pred_train)),
        "mae_val": float(mean_absolute_error(y_val, pred_val)),
        "rmse_train": float(np.sqrt(mean_squared_error(y_train, pred_train))),
        "rmse_val": float(np.sqrt(mean_squared_error(y_val, pred_val))),
        "r2_train": float(r2_score(y_train, pred_train)),
        "r2_val": float(r2_score(y_val, pred_val)),
        "fit_time": float(fit_time),
    }


def calculate_metrics(
    model: Any,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    method_name: str,
    alpha: float,
    l1_ratio: float,
) -> dict[str, Any]:
    """Считает R^2, MAE и RMSE обученной модели на выборках train, validation и test.
    Вход: обученная модель, 3 пары (X, y), название метода, alpha, l1_ratio. Выход: словарь метрик.
    """
    pred_train = model.predict(X_train)
    pred_val = model.predict(X_val)
    pred_test = model.predict(X_test)

    return {
        "Method": method_name,
        "alpha": alpha,
        "l1_ratio": l1_ratio,
        "R2_train": float(r2_score(y_train, pred_train)),
        "R2_val": float(r2_score(y_val, pred_val)),
        "R2_test": float(r2_score(y_test, pred_test)),
        "MAE_train": float(mean_absolute_error(y_train, pred_train)),
        "MAE_val": float(mean_absolute_error(y_val, pred_val)),
        "MAE_test": float(mean_absolute_error(y_test, pred_test)),
        "RMSE_train": float(np.sqrt(mean_squared_error(y_train, pred_train))),
        "RMSE_val": float(np.sqrt(mean_squared_error(y_val, pred_val))),
        "RMSE_test": float(np.sqrt(mean_squared_error(y_test, pred_test))),
    }


def evaluate_feature_set(
    feature_names: Sequence[str],
    X_train_df: pd.DataFrame,
    y_train: pd.Series,
    X_val_df: pd.DataFrame,
    y_val: pd.Series,
    X_test_df: pd.DataFrame,
    y_test: pd.Series,
    name: str,
) -> dict[str, Any]:
    """Оценивает качество подмножества признаков с помощью StandardScaler и Lasso(alpha=1.0).
    Вход: список feature_names, 3 пары DataFrame/Series, имя метода отбора name. Выход: словарь метрик.
    """
    scaler = StandardScaler()
    scaled_train = scaler.fit_transform(X_train_df[list(feature_names)])
    scaled_val = scaler.transform(X_val_df[list(feature_names)])
    scaled_test = scaler.transform(X_test_df[list(feature_names)])

    model = Lasso(alpha=1.0, max_iter=10000, random_state=42)
    model.fit(scaled_train, y_train)

    result = calculate_metrics(
        model,
        scaled_train,
        y_train,
        scaled_val,
        y_val,
        scaled_test,
        y_test,
        name,
        alpha=1.0,
        l1_ratio=1.0,
    )
    result["Top features"] = list(feature_names)
    return result


def evaluate_params_cv(
    params: dict[str, Any],
    X: np.ndarray,
    y: pd.Series,
    cv: Any,
    cv_groups: Any | None = None,
) -> float:
    """Вычисляет средний R^2 модели ElasticNet по фолдам переданного кросс-валидатора.
    Вход: гиперпараметры params, матрица X, таргет y, сплиттер cv, опционально cv_groups. Выход: средний R^2.
    """
    model = ElasticNet(max_iter=10000, random_state=42, **params)
    target_array = np.asarray(y)
    if cv_groups is None:
        splits = cv.split(X)
    elif isinstance(cv_groups, pd.DataFrame):
        splits = cv.split(cv_groups)
    else:
        splits = cv.split(X, y=cv_groups, groups=cv_groups)

    fold_scores = []
    for train_indices, val_indices in splits:
        model.fit(X[train_indices], target_array[train_indices])
        predictions = model.predict(X[val_indices])
        fold_scores.append(r2_score(target_array[val_indices], predictions))
    return float(np.mean(fold_scores))


def train_and_predict(
    model: Any, X_train: np.ndarray, y_train: np.ndarray, X_val: np.ndarray
) -> dict[str, Any]:
    """Клонирует модель, обучает на train и возвращает предсказания для train и val.
    Вход: модель, матрицы X_train/X_val, вектор y_train. Выход: словарь {'model', 'pred_train', 'pred_val'}.
    """
    fitted_model = clone(model)
    fitted_model.fit(X_train, y_train)
    return {
        "model": fitted_model,
        "pred_train": fitted_model.predict(X_train),
        "pred_val": fitted_model.predict(X_val),
    }


def metrics_in_dollars(
    y_true_train: np.ndarray,
    y_true_val: np.ndarray,
    y_pred_train: np.ndarray,
    y_pred_val: np.ndarray,
    target_scaler: Any,
) -> dict[str, float]:
    """Переводит масштабированные предсказания обратно в доллары и вычисляет MAE, RMSE и R^2.
    Вход: истинные y_true_*, предсказанные y_pred_*, обученный target_scaler. Выход: словарь метрик.
    """
    train_dollars = target_scaler.inverse_transform(
        np.asarray(y_pred_train).reshape(-1, 1)
    ).ravel()
    val_dollars = target_scaler.inverse_transform(
        np.asarray(y_pred_val).reshape(-1, 1)
    ).ravel()

    return {
        "mae_train": float(mean_absolute_error(y_true_train, train_dollars)),
        "mae_val": float(mean_absolute_error(y_true_val, val_dollars)),
        "rmse_train": float(np.sqrt(mean_squared_error(y_true_train, train_dollars))),
        "rmse_val": float(np.sqrt(mean_squared_error(y_true_val, val_dollars))),
        "r2_train": float(r2_score(y_true_train, train_dollars)),
        "r2_val": float(r2_score(y_true_val, val_dollars)),
    }


def format_model_name(model: Any) -> str:
    """Форматирует строковое представление sklearn-пайплайна в компактную подпись.
    Вход: объект или строка модели. Выход: краткое имя вида 'Standard+Ridge(alpha=10.0)'.
    """
    model_repr = str(model)
    estimator = model.steps[-1][1] if hasattr(model, "steps") else model
    estimator_name = (
        type(estimator).__name__ if not isinstance(model, str) else model_repr
    )

    reg_type = next(
        (
            name
            for name in ("Ridge", "Lasso", "ElasticNet", "LinearRegression")
            if name in estimator_name
        ),
        "Unknown",
    )
    if reg_type == "LinearRegression":
        reg_type = "Linear"

    scaler_label = (
        "Standard"
        if "StandardScaler" in model_repr
        else ("MinMax" if "MinMaxScaler" in model_repr else "NoScaler")
    )
    alpha_val = getattr(estimator, "alpha", None)
    l1_val = getattr(estimator, "l1_ratio", None)
    alpha_part = f"alpha={alpha_val}" if alpha_val is not None else ""
    l1_part = f", l1={l1_val}" if l1_val is not None else ""

    if reg_type == "Linear":
        return f"{scaler_label}+Linear"
    if reg_type in ("Ridge", "Lasso"):
        return f"{scaler_label}+{reg_type}({alpha_part})"
    if reg_type == "ElasticNet":
        return f"{scaler_label}+{reg_type}({alpha_part}{l1_part})"
    return model_repr[:50]


class HyperparameterSearch:
    """Подбор гиперпараметров (Grid Search и Random Search) по метрике R^2 на валидации."""

    def __init__(
        self,
        estimator: Any,
        param_grid: dict[str, Any],
        search_type: str = "grid",
        n_iter: int | None = None,
        random_state: int = 42,
        log_scale: bool = False,
    ):
        """Инициализирует стратегию перебора и пространство гиперпараметров.
        Вход: estimator, param_grid, search_type ('grid'|'random'), n_iter, random_state, log_scale.
        """
        self.estimator = estimator
        self.param_grid = param_grid
        self.search_type = search_type
        self.n_iter = n_iter
        self.random_state = random_state
        self.log_scale = log_scale
        self.best_params_: dict[str, Any] | None = None
        self.best_metrics_: dict[str, float] | None = None

    def _evaluate(
        self,
        params: dict[str, Any],
        X: np.ndarray,
        y: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
    ) -> dict[str, float]:
        """Обучает копию модели с заданными параметрами и считает R^2, MAE и RMSE на валидации.
        Вход: params, матрицы X/X_val, векторы y/y_val. Выход: словарь метрик.
        """
        model = self.estimator.__class__(**{**self.estimator.get_params(), **params})
        model.fit(X, y)
        predictions = model.predict(X_val)
        return {
            "r2": float(r2_score(y_val, predictions)),
            "mae": float(mean_absolute_error(y_val, predictions)),
            "rmse": float(np.sqrt(mean_squared_error(y_val, predictions))),
        }

    def _sample_random_combinations(self) -> list[dict[str, Any]]:
        """Генерирует n_iter случайных комбинаций гиперпараметров из заданных диапазонов.
        Вход: self.param_grid, self.n_iter, self.random_state. Выход: список словарей параметров.
        """
        if self.n_iter is None:
            raise ValueError("n_iter must be specified for random search")
        generator = np.random.RandomState(self.random_state)
        combinations: list[dict[str, Any]] = []
        for _ in range(self.n_iter):
            sampled: dict[str, Any] = {}
            for key, spec in self.param_grid.items():
                if isinstance(spec, tuple) and len(spec) == 3 and spec[2] == "log":
                    sampled[key] = float(
                        10.0 ** generator.uniform(np.log10(spec[0]), np.log10(spec[1]))
                    )
                elif isinstance(spec, tuple) and len(spec) == 2:
                    if self.log_scale and key == "alpha" and spec[0] > 0:
                        sampled[key] = float(
                            10.0
                            ** generator.uniform(np.log10(spec[0]), np.log10(spec[1]))
                        )
                    else:
                        sampled[key] = float(generator.uniform(spec[0], spec[1]))
                elif isinstance(spec, list):
                    sampled[key] = spec[int(generator.randint(0, len(spec)))]
                else:
                    sampled[key] = spec
            combinations.append(sampled)
        return combinations

    def fit(
        self, X: np.ndarray, y: np.ndarray, X_val: np.ndarray, y_val: np.ndarray
    ) -> "HyperparameterSearch":
        """Выполняет поиск лучших гиперпараметров по R^2 и сохраняет best_params_ и best_metrics_.
        Вход: обучающие (X, y) и валидационные (X_val, y_val) выборки. Выход: обученный self.
        """
        if self.search_type == "grid":
            keys = list(self.param_grid.keys())
            combinations = [
                dict(zip(keys, values))
                for values in product(*(self.param_grid[k] for k in keys))
            ]
        elif self.search_type == "random":
            combinations = self._sample_random_combinations()
        else:
            raise ValueError("search_type must be 'grid' or 'random'")

        best_score = -np.inf
        for params in combinations:
            metrics = self._evaluate(params, X, y, X_val, y_val)
            if metrics["r2"] > best_score:
                best_score = metrics["r2"]
                self.best_params_ = params
                self.best_metrics_ = metrics
        return self


class UniversalGridSearch:
    """Расширенный перебор по сетке с поддержкой скейлеров, ранней остановки и логирования в CSV."""

    def __init__(
        self,
        evaluate_func: Callable[..., dict[str, Any]],
        results_file: str | None = "grid_results.csv",
    ):
        """Инициализирует функцию оценки и путь для сохранения таблицы результатов.
        Вход: evaluate_func, путь results_file (или None без записи на диск). Выход: None.
        """
        self.evaluate = evaluate_func
        self.results_file = results_file
        self.results: list[dict[str, Any]] = []
        self.current_stage = 0

    def run_grid(
        self,
        model_class: Any,
        model_name: str,
        param_grid: dict[str, list[Any]],
        scalers: list[Any] | None = None,
        X_train: np.ndarray | None = None,
        y_train: np.ndarray | None = None,
        X_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
        max_combinations: int | None = None,
        early_stopping: dict[str, Any] | None = None,
        verbose: bool = True,
    ) -> pd.DataFrame:
        """Перебирает комбинации параметров по скейлерам и сохраняет метрики этапа в DataFrame.
        Вход: класс модели, имя, сетка параметров, скейлеры, выборки, ограничения. Выход: DataFrame.
        """
        self.current_stage += 1
        stage_results: list[dict[str, Any]] = []
        data_variants = scalers if scalers else [("NoScaler", X_train, X_val)]
        keys = list(param_grid.keys())
        combinations = [
            dict(zip(keys, values))
            for values in product(*(param_grid[k] for k in keys))
        ]

        evaluated = 0
        for scaler_name, train_features, val_features in data_variants:
            for params in combinations:
                evaluated += 1
                if max_combinations is not None and evaluated > max_combinations:
                    break
                try:
                    model = model_class(**params)
                    if early_stopping and hasattr(model, "patience"):
                        model.patience = early_stopping.get("patience", 10)
                    full_name = f"{model_name} | {scaler_name} | {params}"
                    metrics = self.evaluate(
                        model, train_features, y_train, val_features, y_val, full_name
                    )
                    actual_iterations = (
                        len(model.loss_history)
                        if hasattr(model, "loss_history")
                        else None
                    )
                    early_stopped = bool(
                        actual_iterations is not None
                        and "n_iterations" in params
                        and actual_iterations < params["n_iterations"]
                    )
                    metrics.update(
                        {
                            "model_type": model_name,
                            "scaler": scaler_name,
                            "actual_iterations": actual_iterations,
                            "early_stopped": early_stopped,
                            **params,
                        }
                    )
                    stage_results.append(metrics)
                    self.results.append(metrics)
                except Exception as error:
                    if verbose:
                        print(f"Error in {model_name} {params}: {str(error)[:100]}")

        stage_frame = pd.DataFrame(stage_results)
        if not stage_frame.empty and self.results_file:
            pd.DataFrame(self.results).to_csv(self.results_file, index=False)
        return stage_frame

    def get_best(self, model_type: str | None = None, n: int = 5) -> pd.DataFrame:
        """Возвращает топ-n моделей по валидационному R^2.
        Вход: опциональный фильтр model_type, количество n. Выход: отсортированный DataFrame.
        """
        results_frame = pd.DataFrame(self.results)
        if model_type:
            results_frame = results_frame[results_frame["model_type"] == model_type]
        columns = [
            c
            for c in (
                "model",
                "r2_val",
                "mae_val",
                "scaler",
                "fit_time",
                "actual_iterations",
            )
            if c in results_frame.columns
        ]
        return results_frame.nlargest(n, "r2_val")[columns]

    def summary(self) -> pd.DataFrame:
        """Формирует сводку лучших результатов по каждому семейству моделей.
        Вход: self.results. Выход: DataFrame со сводкой по типам моделей.
        """
        results_frame = pd.DataFrame(self.results)
        rows = []
        for model_type in results_frame["model_type"].unique():
            subset = results_frame[results_frame["model_type"] == model_type]
            best = subset.nlargest(1, "r2_val").iloc[0]
            rows.append(
                {
                    "Тип": model_type,
                    "Лучший R²": best["r2_val"],
                    "MAE": best["mae_val"],
                    "Скалер": best["scaler"],
                    "Итераций": best.get("actual_iterations", "N/A"),
                }
            )
        return pd.DataFrame(rows).sort_values("Лучший R²", ascending=False)


class ModelAnalyzer:
    """Анализатор сводных таблиц экспериментов для отбора лучших моделей и подсчёта весов Lasso."""

    def __init__(
        self,
        results_df: pd.DataFrame,
        predictions_list: list[dict[str, Any]] | None = None,
    ):
        """Сохраняет таблицу метрик и опциональный список предсказаний.
        Вход: results_df с колонкой 'model', опционально predictions_list. Выход: None.
        """
        self.df = results_df.copy()
        self.df["model_str"] = self.df["model"].astype(str)
        self.predictions_by_index = predictions_list or []

    @staticmethod
    def _has_scaler(model_str: str) -> bool:
        """Проверяет наличие StandardScaler в строковом описании модели.
        Вход: строка model_str. Выход: bool.
        """
        return "standardscaler" in model_str.lower()

    @staticmethod
    def _count_nonzero_features(model_obj: Any) -> int | None:
        """Подсчитывает число ненулевых коэффициентов Lasso в модели или пайплайне.
        Вход: объект модели или sklearn Pipeline. Выход: число признаков int или None.
        """
        if hasattr(model_obj, "named_steps"):
            if "lasso" not in model_obj.named_steps:
                return None
            coefficients = model_obj.named_steps["lasso"].coef_
        else:
            coefficients = getattr(model_obj, "coef_", None)
            if coefficients is None:
                return None
        return int(np.sum(np.abs(coefficients) > 1e-6))

    def find_best_by_type(
        self, model_type: str = "lasso", with_scaler: bool | None = None
    ) -> dict[str, Any] | None:
        """Находит лучшую модель указанного семейства по r2_val с фильтром по скейлеру.
        Вход: model_type, флаг with_scaler (True/False/None). Выход: словарь параметров или None.
        """
        mask = self.df["model_str"].str.contains(model_type, case=False, na=False)
        if with_scaler is True:
            mask &= self.df["model_str"].str.contains(
                "standardscaler", case=False, na=False
            )
        elif with_scaler is False:
            mask &= ~self.df["model_str"].str.contains(
                "standardscaler", case=False, na=False
            )

        filtered = self.df[mask]
        if filtered.empty:
            return None

        best_row = filtered.loc[filtered["r2_val"].idxmax()]
        result: dict[str, Any] = {
            "model_name": str(best_row["model"]),
            "model_obj": best_row["model"],
            "r2_train": best_row["r2_train"],
            "r2_val": best_row["r2_val"],
            "mae_val": best_row["mae_val"],
            "rmse_val": best_row["rmse_val"],
            "has_scaler": self._has_scaler(str(best_row["model"])),
        }
        if model_type.lower() == "lasso":
            result["n_features"] = self._count_nonzero_features(best_row["model"])
        return result

    def get_best_ridge_df(self, with_scaler: bool | None = None) -> pd.DataFrame:
        """Возвращает однострочный DataFrame с метриками лучшей Ridge-модели.
        Вход: флаг with_scaler. Выход: DataFrame.
        """
        best = self.find_best_by_type("ridge", with_scaler)
        if not best:
            return pd.DataFrame()
        scaler_label = "со Scaler" if best["has_scaler"] else "без Scaler"
        return pd.DataFrame(
            [
                {
                    "Модель": f"Ridge {scaler_label}",
                    "R² train": f"{best['r2_train']:.4f}",
                    "R² val": f"{best['r2_val']:.4f}",
                    "MAE val": f"{best['mae_val']:.2f}",
                    "RMSE val": f"{best['rmse_val']:.2f}",
                }
            ]
        )

    def get_best_lasso_df(self, with_scaler: bool | None = None) -> pd.DataFrame:
        """Возвращает однострочный DataFrame с метриками лучшей Lasso-модели и числом признаков.
        Вход: флаг with_scaler. Выход: DataFrame.
        """
        best = self.find_best_by_type("lasso", with_scaler)
        if not best:
            return pd.DataFrame()
        scaler_label = "со Scaler" if best["has_scaler"] else "без Scaler"
        row: dict[str, Any] = {
            "Модель": f"Lasso {scaler_label}",
            "R² train": f"{best['r2_train']:.4f}",
            "R² val": f"{best['r2_val']:.4f}",
            "MAE val": f"{best['mae_val']:.2f}",
            "RMSE val": f"{best['rmse_val']:.2f}",
        }
        if best.get("n_features") is not None:
            row["Ненулевых весов"] = best["n_features"]
        return pd.DataFrame([row])

    def get_comparison_df(self, model_type: str = "ridge") -> pd.DataFrame:
        """Сравнивает качество лучшей модели выбранного типа со скейлером и без него.
        Вход: model_type. Выход: DataFrame сравнения.
        """
        rows = []
        for flag, suffix in ((False, "без Scaler"), (True, "со Scaler")):
            best = self.find_best_by_type(model_type, with_scaler=flag)
            if best:
                rows.append(
                    {
                        "Тип": f"{model_type.capitalize()} {suffix}",
                        "R² val": f"{best['r2_val']:.4f}",
                        "MAE val": f"{best['mae_val']:.2f}",
                    }
                )
        return pd.DataFrame(rows)

    def print_summary(self) -> None:
        """Выводит сводную таблицу лучших моделей и сравнение влияния нормализации.
        Вход: self.df. Выход: None.
        """
        try:
            from IPython.display import display as show_table
        except ImportError:
            show_table = print

        summary_frame = pd.concat(
            [
                self.get_best_ridge_df(with_scaler=True),
                self.get_best_ridge_df(with_scaler=False),
                self.get_best_lasso_df(with_scaler=True),
                self.get_best_lasso_df(with_scaler=False),
            ],
            ignore_index=True,
        )
        show_table(summary_frame)
        for model_type in ("ridge", "lasso"):
            comparison = self.get_comparison_df(model_type)
            if not comparison.empty:
                show_table(comparison)
