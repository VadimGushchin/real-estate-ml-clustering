"""Детерминированные сплиттеры выборок и кастомные схемы кросс-валидации с нуля."""

from typing import Union

import numpy as np
import pandas as pd

DateLike = Union[str, pd.Timestamp]


def _validate_ratio(ratio_value: float, parameter_name: str) -> None:
    """Проверяет, что доля разбиения лежит строго в интервале (0, 1).
    Вход: ratio_value, parameter_name. Выход: None или ValueError.
    """
    if not 0.0 < ratio_value < 1.0:
        raise ValueError(f"{parameter_name} must be between 0 and 1")


def _validate_date_cutoff(
    date_series: pd.Series, cutoff_date: pd.Timestamp, raw_label: DateLike
) -> None:
    """Проверяет попадание даты отсечки внутрь временного диапазона данных.
    Вход: временная серия date_series, cutoff_date, исходное значение raw_label. Выход: None или ValueError.
    """
    if cutoff_date < date_series.min() or cutoff_date > date_series.max():
        raise ValueError(f"Date {raw_label} is outside the data range")


def train_test_split(
    data: pd.DataFrame,
    test_size: float,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Детерминированно разделяет DataFrame на обучающую и тестовую выборки.
    Вход: DataFrame data, доля test_size в (0, 1), random_state. Выход: кортеж (train, test).
    """
    _validate_ratio(test_size, "test_size")
    shuffled_frame = data.sample(frac=1.0, random_state=random_state).reset_index(
        drop=True
    )
    split_index = int(len(shuffled_frame) * (1.0 - test_size))
    return shuffled_frame.iloc[:split_index].copy(), shuffled_frame.iloc[
        split_index:
    ].copy()


def train_test_val_split(
    data: pd.DataFrame,
    test_size: float,
    val_size: float,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Детерминированно разделяет DataFrame на train, validation и test выборки.
    Вход: DataFrame data, доли test_size и val_size (в сумме < 1), random_state. Выход: (train, val, test).
    """
    _validate_ratio(test_size, "test_size")
    _validate_ratio(val_size, "val_size")
    if test_size + val_size >= 1.0:
        raise ValueError(
            f"Sum of test_size and val_size ({test_size + val_size}) must be less than 1"
        )

    shuffled_frame = data.sample(frac=1.0, random_state=random_state).reset_index(
        drop=True
    )
    val_start = int(len(shuffled_frame) * (1.0 - test_size - val_size))
    test_start = int(len(shuffled_frame) * (1.0 - test_size))
    return (
        shuffled_frame.iloc[:val_start].copy(),
        shuffled_frame.iloc[val_start:test_start].copy(),
        shuffled_frame.iloc[test_start:].copy(),
    )


def train_test_data_split(
    data: pd.DataFrame,
    date_split: DateLike,
    date_column: str = "created",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Разделяет DataFrame на обучающую и тестовую выборки по временной отсечке.
    Вход: DataFrame data, дата отсечки date_split, имя колонки date_column. Выход: (train, test).
    """
    timestamps = pd.to_datetime(data[date_column])
    cutoff_date = pd.to_datetime(date_split)
    _validate_date_cutoff(timestamps, cutoff_date, date_split)
    train_mask = timestamps < cutoff_date
    return data.loc[train_mask].copy(), data.loc[~train_mask].copy()


def train_val_test_data_split(
    data: pd.DataFrame,
    date_split_val: DateLike,
    date_split_test: DateLike,
    date_column: str = "created",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Разделяет DataFrame на train, validation и test по двум хронологическим отсечкам.
    Вход: DataFrame data, даты date_split_val < date_split_test, date_column. Выход: (train, val, test).
    """
    timestamps = pd.to_datetime(data[date_column])
    cutoff_val = pd.to_datetime(date_split_val)
    cutoff_test = pd.to_datetime(date_split_test)
    _validate_date_cutoff(timestamps, cutoff_val, date_split_val)
    _validate_date_cutoff(timestamps, cutoff_test, date_split_test)
    if cutoff_test < cutoff_val:
        raise ValueError("Dates are wrong! Val date should be less than Test date!")

    train_mask = timestamps < cutoff_val
    val_mask = (timestamps >= cutoff_val) & (timestamps < cutoff_test)
    test_mask = timestamps >= cutoff_test
    return (
        data.loc[train_mask].copy(),
        data.loc[val_mask].copy(),
        data.loc[test_mask].copy(),
    )


class BaseCV:
    """Базовый класс детерминированных схем кросс-валидации."""

    def __init__(self, k: int, random_state: int = 42):
        """Инициализирует число фолдов и генератор случайных чисел.
        Вход: k >= 2, random_state. Выход: None.
        """
        if k < 2:
            raise ValueError("Number of folds k must be at least 2")
        self.k = k
        self.rng = np.random.RandomState(random_state)

    def split(self, data: pd.DataFrame) -> list[tuple[np.ndarray, np.ndarray]]:
        """Возвращает список кортежей позиционных индексов (train_indices, test_indices).
        Вход: DataFrame data. Выход: список длины k из пар ndarray.
        """
        raise NotImplementedError


class myKFold(BaseCV):
    """K-Fold: разбиение данных на k равных (±1) фолдов с опциональным перемешиванием."""

    def __init__(self, k: int, shuffle: bool = True, random_state: int = 42):
        """Инициализирует параметры K-Fold.
        Вход: число фолдов k, флаг shuffle, random_state. Выход: None.
        """
        super().__init__(k, random_state)
        self.shuffle = shuffle

    def split(self, data: pd.DataFrame) -> list[tuple[np.ndarray, np.ndarray]]:
        """Генерирует k разбиений (train_indices, test_indices) по позициям строк.
        Вход: DataFrame data. Выход: список кортежей индексов длины k.
        """
        sample_count = len(data)
        ordered_indices = (
            self.rng.permutation(sample_count)
            if self.shuffle
            else np.arange(sample_count)
        )
        fold_sizes = [
            sample_count // self.k + int(fold_index < sample_count % self.k)
            for fold_index in range(self.k)
        ]

        folds: list[tuple[np.ndarray, np.ndarray]] = []
        fold_start = 0
        for fold_size in fold_sizes:
            fold_end = fold_start + fold_size
            test_indices = ordered_indices[fold_start:fold_end]
            train_indices = np.concatenate(
                (ordered_indices[:fold_start], ordered_indices[fold_end:])
            )
            folds.append((train_indices, test_indices))
            fold_start = fold_end
        return folds


class myGroupKFold(BaseCV):
    """Group K-Fold: неразрывное распределение групп по сбалансированным фолдам."""

    def __init__(self, k: int, group_field: str, random_state: int = 42):
        """Инициализирует параметры групповой кросс-валидации.
        Вход: число фолдов k, имя колонки группы group_field, random_state. Выход: None.
        """
        super().__init__(k, random_state)
        self.group_field = group_field

    def split(self, data: pd.DataFrame) -> list[tuple[np.ndarray, np.ndarray]]:
        """Распределяет группы жадным алгоритмом по наименее заполненным фолдам.
        Вход: DataFrame data с колонкой group_field. Выход: список кортежей индексов длины k.
        """
        grouped_items = list(data.groupby(self.group_field, sort=False).indices.items())
        self.rng.shuffle(grouped_items)
        grouped_items.sort(key=lambda item: -len(item[1]))

        fold_sizes = [0] * self.k
        fold_buckets: list[list[np.ndarray]] = [[] for _ in range(self.k)]
        for _, member_indices in grouped_items:
            target_fold = min(
                range(self.k), key=lambda fold_index: fold_sizes[fold_index]
            )
            fold_buckets[target_fold].append(member_indices)
            fold_sizes[target_fold] += len(member_indices)

        folds: list[tuple[np.ndarray, np.ndarray]] = []
        for fold_index in range(self.k):
            test_indices = np.concatenate(fold_buckets[fold_index])
            train_indices = np.concatenate(
                [
                    indices
                    for other_index in range(self.k)
                    if other_index != fold_index
                    for indices in fold_buckets[other_index]
                ]
            )
            folds.append((train_indices, test_indices))
        return folds


class myStratifiedKFold(BaseCV):
    """Stratified K-Fold: сохранение пропорций классов и баланса размеров фолдов."""

    def __init__(
        self, k: int, stratify_field: str, shuffle: bool = True, random_state: int = 42
    ):
        """Инициализирует параметры стратифицированной кросс-валидации.
        Вход: k, имя колонки меток stratify_field, shuffle, random_state. Выход: None.
        """
        super().__init__(k, random_state)
        self.stratify_field = stratify_field
        self.shuffle = shuffle

    def split(self, data: pd.DataFrame) -> list[tuple[np.ndarray, np.ndarray]]:
        """Разбивает данные на k стратифицированных фолдов с точным балансом остатков.
        Вход: DataFrame data с колонкой stratify_field. Выход: список кортежей индексов длины k.
        """
        class_buckets = [
            np.array(indices, copy=True)
            for indices in data.groupby(
                self.stratify_field, sort=False
            ).indices.values()
        ]
        if self.shuffle:
            for member_indices in class_buckets:
                self.rng.shuffle(member_indices)

        fold_buckets: list[list[np.ndarray]] = [[] for _ in range(self.k)]
        remainder_offset = 0
        for member_indices in class_buckets:
            class_size = len(member_indices)
            fold_sizes = np.full(self.k, class_size // self.k, dtype=int)
            remainder = class_size % self.k
            for step in range(remainder):
                fold_sizes[(remainder_offset + step) % self.k] += 1
            remainder_offset = (remainder_offset + remainder) % self.k

            cursor = 0
            for fold_index in range(self.k):
                next_cursor = cursor + int(fold_sizes[fold_index])
                fold_buckets[fold_index].append(member_indices[cursor:next_cursor])
                cursor = next_cursor

        folds: list[tuple[np.ndarray, np.ndarray]] = []
        for fold_index in range(self.k):
            test_indices = np.concatenate(fold_buckets[fold_index])
            train_indices = np.concatenate(
                [
                    np.concatenate(fold_buckets[other_index])
                    for other_index in range(self.k)
                    if other_index != fold_index
                ]
            )
            folds.append((train_indices, test_indices))
        return folds


class myTimeSeriesSplit(BaseCV):
    """Time Series Split: расширяющееся обучающее окно и скользящий тест во времени."""

    def __init__(self, k: int, date_field: str):
        """Инициализирует параметры временного разбиения.
        Вход: число сплитов k, имя колонки даты date_field. Выход: None.
        """
        super().__init__(k)
        self.date_field = date_field

    def split(self, data: pd.DataFrame) -> list[tuple[np.ndarray, np.ndarray]]:
        """Возвращает k хронологических сплитов по позициям строк (эквивалентно sklearn).
        Вход: DataFrame data с колонкой date_field. Выход: список кортежей позиционных индексов.
        """
        sorted_positions = np.argsort(
            pd.to_datetime(data[self.date_field]).to_numpy(), kind="mergesort"
        )
        sample_count = len(sorted_positions)
        test_size = sample_count // (self.k + 1)
        first_train_size = test_size + sample_count % (self.k + 1)

        folds: list[tuple[np.ndarray, np.ndarray]] = []
        for fold_index in range(self.k):
            train_end = first_train_size + fold_index * test_size
            test_end = train_end + test_size
            folds.append(
                (sorted_positions[:train_end], sorted_positions[train_end:test_end])
            )
        return folds
