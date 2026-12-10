"""Кастомные линейные модели регрессии и регуляризации (OLS, Ridge, Lasso, ElasticNet) на NumPy."""

import numpy as np


class LinearRegression:
    """Линейная регрессия с аналитическим решением (OLS) и градиентными методами (GD, SGD, Mini-Batch)."""

    def __init__(
        self,
        method: str = "sgd",
        learning_rate: float = 0.01,
        n_iterations: int = 1000,
        random_state: int | None = None,
        batch_size: int = 256,
        patience: int = 10,
    ):
        """Инициализирует гиперпараметры оптимизации линейной регрессии.
        Вход: method ('analytical'|'gd'|'sgd'|'mini-batch'), learning_rate, n_iterations, random_state, batch_size, patience.
        """
        self.method = method
        self.learning_rate = learning_rate
        self.n_iterations = n_iterations
        self.random_state = random_state
        self.batch_size = batch_size
        self.patience = patience
        self.weights: np.ndarray | None = None
        self.bias: float | None = None
        self.loss_history: list[float] = []

    def _make_generator(self, offset: int = 0) -> np.random.RandomState:
        """Создаёт локальный генератор случайных чисел для воспроизводимости.
        Вход: целочисленное смещение offset. Выход: экземпляр np.random.RandomState.
        """
        seed = None if self.random_state is None else self.random_state + offset
        return np.random.RandomState(seed)

    @staticmethod
    def _add_bias(feature_matrix: np.ndarray) -> np.ndarray:
        """Добавляет ведущий столбец единиц для свободного члена.
        Вход: матрица признаков (N, D). Выход: расширенная матрица (N, D + 1).
        """
        return np.c_[np.ones(feature_matrix.shape[0]), feature_matrix]

    def _regularization_gradient(self, weights: np.ndarray) -> np.ndarray:
        """Возвращает градиент регуляризационного штрафа (нулевой для базовой модели).
        Вход: вектор весов weights (D,). Выход: вектор градиента штрафа (D,).
        """
        return np.zeros_like(weights)

    def _compute_gradient(
        self, feature_batch: np.ndarray, target_batch: np.ndarray
    ) -> tuple[np.ndarray, float]:
        """Вычисляет градиент MSE и регуляризационного члена по батчу.
        Вход: feature_batch (B, D), target_batch (B,). Выход: кортеж (grad_weights, grad_bias).
        """
        batch_length = feature_batch.shape[0]
        errors = feature_batch @ self.weights + self.bias - target_batch
        grad_weights = (2.0 / batch_length) * (
            feature_batch.T @ errors
        ) + self._regularization_gradient(self.weights)
        grad_bias = float((2.0 / batch_length) * np.sum(errors))
        return grad_weights, grad_bias

    def _analytical_solution(
        self, feature_matrix: np.ndarray, target_vector: np.ndarray
    ) -> None:
        """Находит веса аналитически через псевдообратную матрицу нормального уравнения.
        Вход: feature_matrix (N, D), target_vector (N,). Выход: None (обновляет bias и weights).
        """
        design_matrix = self._add_bias(feature_matrix)
        parameters = (
            np.linalg.pinv(design_matrix.T @ design_matrix)
            @ design_matrix.T
            @ target_vector
        )
        self.bias = float(parameters[0])
        self.weights = parameters[1:]

    def _gradient_descent(
        self, feature_matrix: np.ndarray, target_vector: np.ndarray
    ) -> None:
        """Обучает веса полным градиентным спуском (Batch Gradient Descent).
        Вход: feature_matrix (N, D), target_vector (N,). Выход: None.
        """
        generator = self._make_generator()
        self.weights = generator.randn(feature_matrix.shape[1]) * 0.01
        self.bias = 0.0

        for _ in range(self.n_iterations):
            grad_weights, grad_bias = self._compute_gradient(
                feature_matrix, target_vector
            )
            self.weights -= self.learning_rate * grad_weights
            self.bias -= self.learning_rate * grad_bias

            predictions = feature_matrix @ self.weights + self.bias
            current_mse = float(np.mean((target_vector - predictions) ** 2))
            self.loss_history.append(current_mse)
            if (
                len(self.loss_history) > 1
                and abs(self.loss_history[-1] - self.loss_history[-2]) < 1e-6
            ):
                break

    def _stochastic_gradient_descent(
        self, feature_matrix: np.ndarray, target_vector: np.ndarray
    ) -> None:
        """Обучает веса стохастическим градиентным спуском (SGD) с ранней остановкой.
        Вход: feature_matrix (N, D), target_vector (N,). Выход: None.
        """
        sample_count, feature_count = feature_matrix.shape
        self.weights = np.zeros(feature_count, dtype=float)
        self.bias = 0.0
        best_loss, stalled_epochs = float("inf"), 0

        for epoch_index in range(self.n_iterations):
            indices = self._make_generator(epoch_index).permutation(sample_count)
            epoch_loss = 0.0

            for sample_index in indices:
                sample_features = feature_matrix[sample_index]
                error = float(
                    np.dot(sample_features, self.weights)
                    + self.bias
                    - target_vector[sample_index]
                )
                grad_weights = (
                    2.0 * error * sample_features
                    + self._regularization_gradient(self.weights)
                )
                self.weights -= self.learning_rate * grad_weights
                self.bias -= self.learning_rate * (2.0 * error)
                epoch_loss += error * error

            average_loss = epoch_loss / sample_count
            self.loss_history.append(average_loss)
            if average_loss < best_loss - 1e-4:
                best_loss, stalled_epochs = average_loss, 0
            else:
                stalled_epochs += 1
                if stalled_epochs >= self.patience:
                    break
            if (
                len(self.loss_history) > 1
                and abs(self.loss_history[-1] - self.loss_history[-2]) < 1e-6
            ):
                break

    def _mini_batch_gradient_descent(
        self, feature_matrix: np.ndarray, target_vector: np.ndarray
    ) -> None:
        """Обучает веса векторизованным Mini-Batch градиентным спуском с ранней остановкой.
        Вход: feature_matrix (N, D), target_vector (N,). Выход: None.
        """
        sample_count, feature_count = feature_matrix.shape
        self.weights = np.zeros(feature_count, dtype=float)
        self.bias = 0.0
        best_loss, stalled_epochs = float("inf"), 0

        for epoch_index in range(self.n_iterations):
            indices = self._make_generator(epoch_index).permutation(sample_count)
            shuffled_features = feature_matrix[indices]
            shuffled_targets = target_vector[indices]
            epoch_loss = 0.0

            for batch_start in range(0, sample_count, self.batch_size):
                feature_batch = shuffled_features[
                    batch_start : batch_start + self.batch_size
                ]
                target_batch = shuffled_targets[
                    batch_start : batch_start + self.batch_size
                ]
                grad_weights, grad_bias = self._compute_gradient(
                    feature_batch, target_batch
                )
                self.weights -= self.learning_rate * grad_weights
                self.bias -= self.learning_rate * grad_bias
                batch_errors = feature_batch @ self.weights + self.bias - target_batch
                epoch_loss += float(np.sum(batch_errors**2))

            average_loss = epoch_loss / sample_count
            self.loss_history.append(average_loss)
            if average_loss < best_loss - 1e-4:
                best_loss, stalled_epochs = average_loss, 0
            else:
                stalled_epochs += 1
                if stalled_epochs >= self.patience:
                    break

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LinearRegression":
        """Обучает модель выбранным методом оптимизации.
        Вход: матрица признаков X (N, D), целевой вектор y (N,). Выход: обученный self.
        """
        feature_matrix = np.asarray(X, dtype=float)
        target_vector = np.asarray(y, dtype=float).ravel()
        if feature_matrix.shape[0] != target_vector.shape[0]:
            raise ValueError("Sample count mismatch between X and y")

        self.loss_history = []
        solvers = {
            "analytical": self._analytical_solution,
            "gd": self._gradient_descent,
            "sgd": self._stochastic_gradient_descent,
            "mini-batch": self._mini_batch_gradient_descent,
        }
        if self.method not in solvers:
            raise ValueError(f"Unsupported optimization method: {self.method}")
        solvers[self.method](feature_matrix, target_vector)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Возвращает линейные предсказания для матрицы признаков.
        Вход: матрица X (N, D). Выход: вектор предсказаний (N,).
        """
        return np.asarray(X, dtype=float) @ self.weights + self.bias

    def rscore(self, X: np.ndarray, y: np.ndarray) -> float:
        """Вычисляет коэффициент детерминации R^2 на выборке.
        Вход: матрица X (N, D), истинные значения y (N,). Выход: float R^2.
        """
        predictions = self.predict(X)
        targets = np.asarray(y, dtype=float).ravel()
        total_variance = float(np.sum((targets - np.mean(targets)) ** 2))
        if total_variance == 0.0:
            return 0.0
        residual_variance = float(np.sum((targets - predictions) ** 2))
        return 1.0 - residual_variance / total_variance


class RegularizedLinearRegression(LinearRegression):
    """Базовый класс регуляризованной линейной регрессии."""

    def __init__(
        self,
        alpha: float = 1.0,
        l1_ratio: float = 0.5,
        method: str = "sgd",
        learning_rate: float = 0.01,
        n_iterations: int = 1000,
        random_state: int | None = None,
        batch_size: int = 256,
        patience: int = 10,
    ):
        """Инициализирует гиперпараметры регуляризации и оптимизатора.
        Вход: alpha, l1_ratio и параметры базового класса LinearRegression. Выход: None.
        """
        super().__init__(
            method, learning_rate, n_iterations, random_state, batch_size, patience
        )
        self.alpha = alpha
        self.l1_ratio = l1_ratio


class RidgeRegression(RegularizedLinearRegression):
    """Линейная регрессия с L2-регуляризацией (Ridge)."""

    def __init__(
        self,
        alpha: float = 1.0,
        method: str = "sgd",
        learning_rate: float = 0.01,
        n_iterations: int = 1000,
        random_state: int | None = None,
        batch_size: int = 256,
        patience: int = 10,
    ):
        """Инициализирует Ridge-регрессию (l1_ratio=0.0)."""
        super().__init__(
            alpha,
            0.0,
            method,
            learning_rate,
            n_iterations,
            random_state,
            batch_size,
            patience,
        )

    def _regularization_gradient(self, weights: np.ndarray) -> np.ndarray:
        """Вычисляет градиент L2-штрафа: 2 * alpha * weights.
        Вход: вектор весов weights (D,). Выход: вектор градиента (D,).
        """
        return 2.0 * self.alpha * weights


class LassoRegression(RegularizedLinearRegression):
    """Линейная регрессия с L1-регуляризацией (Lasso)."""

    def __init__(
        self,
        alpha: float = 1.0,
        method: str = "sgd",
        learning_rate: float = 0.01,
        n_iterations: int = 1000,
        random_state: int | None = None,
        batch_size: int = 256,
        patience: int = 10,
    ):
        """Инициализирует Lasso-регрессию (l1_ratio=1.0)."""
        super().__init__(
            alpha,
            1.0,
            method,
            learning_rate,
            n_iterations,
            random_state,
            batch_size,
            patience,
        )

    def _regularization_gradient(self, weights: np.ndarray) -> np.ndarray:
        """Вычисляет субградиент L1-штрафа: alpha * sign(weights).
        Вход: вектор весов weights (D,). Выход: вектор субградиента (D,).
        """
        return self.alpha * np.sign(weights)


class ElasticNetRegression(RegularizedLinearRegression):
    """Линейная регрессия с комбинированной L1 + L2 регуляризацией (ElasticNet)."""

    def _regularization_gradient(self, weights: np.ndarray) -> np.ndarray:
        """Вычисляет градиент ElasticNet-штрафа по l1_ratio и alpha.
        Вход: вектор весов weights (D,). Выход: вектор градиента (D,).
        """
        l1_component = self.l1_ratio * np.sign(weights)
        l2_component = 2.0 * (1.0 - self.l1_ratio) * weights
        return self.alpha * (l1_component + l2_component)
