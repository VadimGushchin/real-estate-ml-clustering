"""Препроцессинг объявлений недвижимости, кастомные скейлеры и генерация признаков."""

from collections import Counter
from collections.abc import Iterable

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import Ridge
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

DROP_RAW_COLUMNS: tuple[str, ...] = (
    "features",
    "description",
    "display_address",
    "street_address",
    "image_urls",
    "Features_cleaned",
    "created",
)
DESCRIPTION_KEYWORDS: tuple[str, ...] = (
    "luxury",
    "penthouse",
    "view",
    "renovated",
    "modern",
    "spacious",
    "balcony",
    "terrace",
    "elevator",
    "doorman",
)


def _normalize_amenity_token(raw_token: str) -> str:
    """Приводит название удобства к нижнему регистру без пробелов.
    Вход: исходная строка raw_token. Выход: нормализованный токен str.
    """
    return str(raw_token).strip().lower().replace(" ", "")


def clean_features(feature_str: object) -> list[str]:
    """Преобразует значение колонки features (список или строку) в список нормализованных токенов.
    Вход: список или строковое представление списка удобств. Выход: список нормализованных строк.
    """
    if isinstance(feature_str, list):
        return [_normalize_amenity_token(item) for item in feature_str if item]
    if isinstance(feature_str, str) and feature_str.strip():
        cleaned_text = (
            feature_str.replace("[", "")
            .replace("]", "")
            .replace("'", "")
            .replace('"', "")
        )
        return [
            _normalize_amenity_token(item)
            for item in cleaned_text.split(",")
            if item.strip()
        ]
    return []


def remove_outliers(
    df: pd.DataFrame,
    column: str = "price",
    lower_q: float = 0.01,
    upper_q: float = 0.99,
    lower_bound: float | None = None,
    upper_bound: float | None = None,
) -> pd.DataFrame:
    """Фильтрует выбросы в числовой колонке по явным границам или квантилям.
    Вход: DataFrame, имя колонки, квантили или явные границы [lower_bound, upper_bound]. Выход: копия DataFrame.
    """
    filtered_frame = df.copy()
    filtered_frame[column] = pd.to_numeric(filtered_frame[column], errors="coerce")
    filtered_frame = filtered_frame.dropna(subset=[column])

    if lower_bound is not None and upper_bound is not None:
        mask = (filtered_frame[column] >= lower_bound) & (
            filtered_frame[column] <= upper_bound
        )
        return filtered_frame.loc[mask].copy()

    quantile_low = filtered_frame[column].quantile(lower_q)
    quantile_high = filtered_frame[column].quantile(upper_q)
    mask = (filtered_frame[column] > quantile_low) & (
        filtered_frame[column] < quantile_high
    )
    return filtered_frame.loc[mask].copy()


def extract_top_amenities(
    data: pd.DataFrame, top_k: int = 20, column: str = "features"
) -> list[str]:
    """Определяет top_k самых частых нормализованных удобств по обучающей выборке.
    Вход: DataFrame, число удобств top_k, имя колонки. Выход: список из top_k нормализованных имён.
    """
    amenity_counter: Counter = Counter()
    for raw_entry in data[column]:
        amenity_counter.update(clean_features(raw_entry))
    return [amenity_name for amenity_name, _ in amenity_counter.most_common(top_k)]


class FeatureCreator(BaseEstimator, TransformerMixin):
    """Sklearn-совместимый трансформер бинарных признаков удобств из колонки features."""

    def __init__(
        self,
        feature_list: Iterable[str] | None = None,
        drop_interest_level: bool = True,
    ):
        """Сохраняет список целевых удобств и флаг удаления interest_level.
        Вход: feature_list, drop_interest_level. Выход: None.
        """
        self.feature_list = feature_list
        self.drop_interest_level = drop_interest_level
        self.feature_list_lower: list[str] | None = None

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> "FeatureCreator":
        """Фиксирует нормализованный список бинарных признаков удобств.
        Вход: обучающий DataFrame X, опционально y. Выход: обученный self.
        """
        if self.feature_list is None:
            self.feature_list_lower = extract_top_amenities(X, top_k=20)
        else:
            self.feature_list_lower = [
                _normalize_amenity_token(item) for item in self.feature_list
            ]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Добавляет бинарные столбцы удобств (0/1) и удаляет исходную колонку features.
        Вход: DataFrame X с колонкой features. Выход: обновлённая копия DataFrame.
        """
        transformed_frame = X.copy()
        cleaned_lists = transformed_frame["features"].apply(
            lambda entry: set(clean_features(entry))
        )
        for amenity_name in self.feature_list_lower:
            transformed_frame[amenity_name] = cleaned_lists.apply(
                lambda tokens: int(amenity_name in tokens)
            )
        columns_to_drop = ["features"]
        if self.drop_interest_level and "interest_level" in transformed_frame.columns:
            columns_to_drop.append("interest_level")
        return transformed_frame.drop(columns=columns_to_drop)


class CustomMinMaxScaler:
    """Кастомный MinMaxScaler с приведением признаков в диапазон [0, 1] и обратным преобразованием."""

    def __init__(self):
        """Инициализирует внутренние статистики масштабирования."""
        self.data_min_: np.ndarray | None = None
        self.data_max_: np.ndarray | None = None
        self.data_range_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> "CustomMinMaxScaler":
        """Вычисляет минимум, максимум и размах по каждому признаку.
        Вход: матрица признаков X (N, D). Выход: обученный self.
        """
        feature_matrix = np.asarray(X, dtype=float)
        self.data_min_ = feature_matrix.min(axis=0)
        self.data_max_ = feature_matrix.max(axis=0)
        self.data_range_ = self.data_max_ - self.data_min_
        self.data_range_[self.data_range_ == 0.0] = 1.0
        return self

    def transform(self, X: np.ndarray, inverse: bool = False) -> np.ndarray:
        """Выполняет прямое или обратное (inverse=True) MinMax-преобразование.
        Вход: матрица X (N, D), флаг inverse. Выход: преобразованный ndarray (N, D).
        """
        feature_matrix = np.asarray(X, dtype=float)
        if inverse:
            return feature_matrix * self.data_range_ + self.data_min_
        return (feature_matrix - self.data_min_) / self.data_range_

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        """Обучает скейлер на X и возвращает масштабированную матрицу.
        Вход: матрица X (N, D). Выход: ndarray (N, D) в [0, 1].
        """
        return self.fit(X).transform(X)


class CustomStandardScaler:
    """Кастомный StandardScaler (среднее 0, стандартное отклонение 1) с обратным преобразованием."""

    def __init__(self):
        """Инициализирует внутренние статистики стандартизации."""
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> "CustomStandardScaler":
        """Вычисляет среднее и стандартное отклонение по каждому признаку.
        Вход: матрица признаков X (N, D). Выход: обученный self.
        """
        feature_matrix = np.asarray(X, dtype=float)
        self.mean_ = feature_matrix.mean(axis=0)
        self.std_ = feature_matrix.std(axis=0)
        self.std_[self.std_ == 0.0] = 1.0
        return self

    def transform(self, X: np.ndarray, inverse: bool = False) -> np.ndarray:
        """Выполняет прямую или обратную (inverse=True) стандартизацию.
        Вход: матрица X (N, D), флаг inverse. Выход: преобразованный ndarray (N, D).
        """
        feature_matrix = np.asarray(X, dtype=float)
        if inverse:
            return feature_matrix * self.std_ + self.mean_
        return (feature_matrix - self.mean_) / self.std_

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        """Обучает скейлер на X и возвращает стандартизованную матрицу.
        Вход: матрица X (N, D). Выход: стандартизованный ndarray (N, D).
        """
        return self.fit(X).transform(X)


class LogTransformedModel:
    """Обёртка регрессора с обучением на log1p(y) и обратным преобразованием expm1."""

    def __init__(self, base_model: object):
        """Сохраняет базовую модель регрессии.
        Вход: sklearn-совместимая модель base_model. Выход: None.
        """
        self.base_model = base_model

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LogTransformedModel":
        """Обучает базовую модель на логарифмированной целевой переменной log1p(y).
        Вход: матрица X (N, D), вектор цен y (N,). Выход: обученный self.
        """
        self.base_model.fit(X, np.log1p(y))
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Предсказывает значения в исходном масштабе через expm1.
        Вход: матрица X (N, D). Выход: вектор предсказаний (N,).
        """
        return np.expm1(self.base_model.predict(X))


class FeaturePipeline(BaseEstimator, TransformerMixin):
    """Сквозной трансформер гео-, полиномиальных (degree=2), текстовых признаков и их взаимодействий."""

    def __init__(
        self,
        top_features_ratio: float = 0.5,
        n_top_interactions: int = 20,
        alpha_selector: float = 250.0,
    ):
        """Инициализирует пороги отбора полиномиальных признаков и взаимодействий.
        Вход: top_features_ratio, n_top_interactions, alpha_selector. Выход: None.
        """
        self.top_features_ratio = top_features_ratio
        self.n_top_interactions = n_top_interactions
        self.alpha_selector = alpha_selector
        self.poly: PolynomialFeatures | None = None
        self.scaler_poly: StandardScaler | None = None
        self.scaler_text: StandardScaler | None = None
        self.important_features: np.ndarray | None = None
        self.top20_indices: np.ndarray | None = None
        self.feature_names: list[str] | None = None
        self.text_cols: list[str] | None = None

    @staticmethod
    def _add_base_features(dataframe: pd.DataFrame) -> pd.DataFrame:
        """Добавляет гео-взаимодействие, квадраты комнат и индикатор luxury_score.
        Вход: DataFrame объявлений. Выход: обогащённая копия DataFrame.
        """
        enriched = dataframe.copy()
        if {"latitude", "longitude"}.issubset(enriched.columns):
            enriched["lat_lon_interaction"] = (
                enriched["latitude"] * enriched["longitude"]
            )
        if {"bathrooms", "bedrooms"}.issubset(enriched.columns):
            enriched["rooms"] = enriched["bathrooms"] + enriched["bedrooms"]
            enriched["bath_squared"] = enriched["bathrooms"] ** 2
            enriched["bed_squared"] = enriched["bedrooms"] ** 2
        luxury_columns = [
            col
            for col in (
                "Doorman",
                "Elevator",
                "Dishwasher",
                "doorman",
                "elevator",
                "dishwasher",
            )
            if col in enriched.columns
        ]
        if luxury_columns:
            enriched["luxury_score"] = enriched[luxury_columns].sum(axis=1)
        return enriched

    @staticmethod
    def _get_text_features(dataframe: pd.DataFrame) -> pd.DataFrame:
        """Извлекает длину описания, число слов и флаги ключевых слов из description.
        Вход: DataFrame с колонкой description. Выход: DataFrame текстовых признаков.
        """
        descriptions = dataframe["description"].fillna("")
        text_frame = pd.DataFrame(index=dataframe.index)
        text_frame["desc_length"] = descriptions.str.len()
        text_frame["desc_word_count"] = descriptions.str.split().str.len()
        for keyword in DESCRIPTION_KEYWORDS:
            text_frame[f"has_{keyword}"] = descriptions.str.contains(
                keyword, case=False, regex=False
            ).astype(int)
        return text_frame

    def _extract_numeric_matrix(
        self, dataframe: pd.DataFrame, row_mask: np.ndarray | None
    ) -> np.ndarray:
        """Формирует числовую матрицу базовых признаков с опциональной фильтрацией по маске.
        Вход: DataFrame, булева маска row_mask или None. Выход: ndarray (N, D_num).
        """
        enriched = self._add_base_features(dataframe)
        drop_columns = [
            column for column in DROP_RAW_COLUMNS if column in enriched.columns
        ]
        numeric_frame = enriched.drop(columns=drop_columns).select_dtypes(
            include=[np.number]
        )
        if self.feature_names is None:
            self.feature_names = [
                column for column in numeric_frame.columns if column != "price"
            ]
        numeric_matrix = numeric_frame[self.feature_names].to_numpy(dtype=float)
        return numeric_matrix[row_mask] if row_mask is not None else numeric_matrix

    def _extract_text_matrix(
        self, dataframe: pd.DataFrame, row_mask: np.ndarray | None
    ) -> np.ndarray:
        """Формирует очищенную матрицу текстовых признаков с опциональной маской строк.
        Вход: DataFrame, булева маска row_mask или None. Выход: ndarray (N, D_text).
        """
        text_frame = self._get_text_features(dataframe)
        if self.text_cols is None:
            self.text_cols = list(text_frame.columns)
        text_matrix = (
            text_frame[self.text_cols]
            .replace([np.inf, -np.inf], np.nan)
            .fillna(0.0)
            .to_numpy(dtype=float)
        )
        return text_matrix[row_mask] if row_mask is not None else text_matrix

    def fit(
        self,
        X: pd.DataFrame,
        y: np.ndarray | None = None,
        train_mask: np.ndarray | None = None,
    ) -> "FeaturePipeline":
        """Обучает скейлеры, полиномиальный генератор и отбор признаков строго на train.
        Вход: исходный DataFrame X, очищенный таргет y, опционально train_mask. Выход: обученный self.
        """
        self.feature_names = None
        self.text_cols = None
        numeric_matrix = self._extract_numeric_matrix(X, train_mask)
        self.scaler_poly = StandardScaler()
        poly_matrix = PolynomialFeatures(degree=2, include_bias=False)
        scaled_numeric = self.scaler_poly.fit_transform(numeric_matrix)
        self.poly = poly_matrix
        poly_features = self.poly.fit_transform(scaled_numeric)

        selector = Ridge(alpha=self.alpha_selector).fit(poly_features, y)
        abs_coefficients = np.abs(selector.coef_)
        threshold = np.percentile(abs_coefficients, self.top_features_ratio * 100.0)
        self.important_features = abs_coefficients > threshold
        if not np.any(self.important_features):
            self.important_features = np.ones_like(abs_coefficients, dtype=bool)

        selected_poly = poly_features[:, self.important_features]
        selector_top = Ridge(alpha=self.alpha_selector).fit(selected_poly, y)
        top_count = min(self.n_top_interactions, selected_poly.shape[1])
        self.top20_indices = np.argsort(np.abs(selector_top.coef_))[-top_count:]

        text_matrix = self._extract_text_matrix(X, train_mask)
        self.scaler_text = StandardScaler().fit(text_matrix)
        return self

    def transform(self, X: pd.DataFrame, mask: np.ndarray | None = None) -> np.ndarray:
        """Преобразует выборку в матрицу отобранных полиномиальных, текстовых и кросс-признаков.
        Вход: DataFrame X, опциональная маска строк mask. Выход: ndarray (N, D_total).
        """
        numeric_matrix = self._extract_numeric_matrix(X, mask)
        selected_poly = self.poly.transform(self.scaler_poly.transform(numeric_matrix))[
            :, self.important_features
        ]
        top_selected = selected_poly[:, self.top20_indices]

        scaled_text = self.scaler_text.transform(self._extract_text_matrix(X, mask))
        interactions = (
            scaled_text[:, :, np.newaxis] * top_selected[:, np.newaxis, :]
        ).reshape(selected_poly.shape[0], -1)
        return np.hstack([selected_poly, scaled_text, interactions])

    def fit_transform(
        self,
        X: pd.DataFrame,
        y: np.ndarray | None = None,
        mask: np.ndarray | None = None,
    ) -> np.ndarray:
        """Обучает пайплайн и сразу возвращает преобразованную матрицу признаков.
        Вход: DataFrame X, таргет y, опционально mask. Выход: ndarray (N, D_total).
        """
        return self.fit(X, y, mask).transform(X, mask)
