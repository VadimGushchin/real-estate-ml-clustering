"""Кастомный алгоритм K-Means (Forgy / Random Partition) и утилиты инференса кластеров."""

import numpy as np
from sklearn.neighbors import NearestNeighbors


class KMeans:
    """Кластеризация K-Means на NumPy с поддержкой инициализаций Forgy и Random Partition."""

    def __init__(
        self,
        n_clusters: int,
        max_iters: int = 300,
        init: str = "forgy",
        random_state: int | None = None,
    ):
        """Инициализирует параметры кластеризации K-Means.
        Вход: n_clusters >= 1, max_iters, init ('forgy' | 'random_partition'), random_state. Выход: None.
        """
        if n_clusters < 1:
            raise ValueError("n_clusters must be at least 1")
        if init not in ("forgy", "random_partition"):
            raise ValueError(f"Unsupported init strategy: {init}")
        self.n_clusters = n_clusters
        self.max_iters = max_iters
        self.init = init
        self.random_state = random_state
        self.centroids: np.ndarray | None = None
        self.labels_: np.ndarray | None = None
        self.inertia_: float | None = None

    @staticmethod
    def _compute_squared_distances(
        feature_matrix: np.ndarray, centroids: np.ndarray
    ) -> np.ndarray:
        """Вычисляет матрицу квадратов евклидовых расстояний без 3D-broadcasting.
        Вход: feature_matrix (N, D), centroids (K, D). Выход: матрица расстояний (N, K).
        """
        sample_norms = np.sum(feature_matrix**2, axis=1, keepdims=True)
        centroid_norms = np.sum(centroids**2, axis=1, keepdims=True).T
        return np.maximum(
            sample_norms + centroid_norms - 2.0 * (feature_matrix @ centroids.T), 0.0
        )

    def _initialize_centroids(
        self, feature_matrix: np.ndarray, generator: np.random.RandomState
    ) -> np.ndarray:
        """Инициализирует центроиды стратегией Forgy или Random Partition.
        Вход: feature_matrix (N, D), генератор случайных чисел. Выход: матрица центроидов (K, D).
        """
        sample_count = feature_matrix.shape[0]
        if sample_count < self.n_clusters:
            raise ValueError("n_clusters cannot exceed the number of samples")

        if self.init == "forgy":
            chosen_indices = generator.choice(
                sample_count, self.n_clusters, replace=False
            )
            return feature_matrix[chosen_indices].copy()

        # Random Partition с гарантией минимум одного объекта в каждом кластере
        base_labels = np.arange(self.n_clusters)
        extra_labels = generator.randint(
            0, self.n_clusters, size=sample_count - self.n_clusters
        )
        random_labels = np.concatenate((base_labels, extra_labels))
        generator.shuffle(random_labels)
        return np.array(
            [
                feature_matrix[random_labels == cluster_id].mean(axis=0)
                for cluster_id in range(self.n_clusters)
            ]
        )

    def fit(self, X: np.ndarray) -> "KMeans":
        """Обучает центроиды K-Means с защитой от пустых кластеров и вычисляет inertia_.
        Вход: матрица признаков X (N, D). Выход: обученный self.
        """
        feature_matrix = np.asarray(X, dtype=float)
        generator = np.random.RandomState(self.random_state)
        centroids = self._initialize_centroids(feature_matrix, generator)
        squared_distances = np.empty(
            (feature_matrix.shape[0], self.n_clusters), dtype=float
        )
        labels = np.zeros(feature_matrix.shape[0], dtype=int)

        for _ in range(self.max_iters):
            squared_distances = self._compute_squared_distances(
                feature_matrix, centroids
            )
            labels = np.argmin(squared_distances, axis=1)

            new_centroids = centroids.copy()
            for cluster_id in range(self.n_clusters):
                member_mask = labels == cluster_id
                if np.any(member_mask):
                    new_centroids[cluster_id] = feature_matrix[member_mask].mean(axis=0)
                else:
                    farthest_sample = int(np.argmax(np.min(squared_distances, axis=1)))
                    new_centroids[cluster_id] = feature_matrix[farthest_sample]

            if np.allclose(centroids, new_centroids):
                centroids = new_centroids
                break
            centroids = new_centroids

        final_distances = self._compute_squared_distances(feature_matrix, centroids)
        self.centroids = centroids
        self.labels_ = np.argmin(final_distances, axis=1)
        self.inertia_ = float(np.sum(np.min(final_distances, axis=1)))
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Назначает каждому объекту индекс ближайшего обученного центроида.
        Вход: матрица X (M, D). Выход: вектор меток кластеров (M,).
        """
        feature_matrix = np.asarray(X, dtype=float)
        return np.argmin(
            self._compute_squared_distances(feature_matrix, self.centroids), axis=1
        )

    def fit_predict(self, X: np.ndarray) -> np.ndarray:
        """Обучает кластеры на X и возвращает массив меток обучающих объектов.
        Вход: матрица X (N, D). Выход: вектор меток кластеров (N,).
        """
        return self.fit(X).labels_


def get_centroids(coordinates: np.ndarray, labels: np.ndarray) -> np.ndarray | None:
    """Вычисляет центроиды всех нешумовых кластеров (исключая метку -1).
    Вход: матрица признаков coordinates (N, D), метки labels (N,). Выход: ndarray (K, D) или None.
    """
    feature_matrix = np.asarray(coordinates, dtype=float)
    label_array = np.asarray(labels)
    valid_labels = [label for label in np.unique(label_array) if label != -1]
    if not valid_labels:
        return None
    return np.array(
        [feature_matrix[label_array == label].mean(axis=0) for label in valid_labels]
    )


def assign_nearest_cluster(
    coordinates: np.ndarray,
    centroids: np.ndarray | None,
    labels: np.ndarray,
) -> np.ndarray:
    """Назначает новым точкам метку ближайшего центроида (для DBSCAN и AgglomerativeClustering).
    Вход: матрица coordinates (M, D), centroids (K, D) или None, обучающие labels. Выход: массив меток (M,).
    """
    feature_matrix = np.asarray(coordinates, dtype=float)
    if centroids is None or len(centroids) == 0:
        return np.full(feature_matrix.shape[0], -1, dtype=int)

    unique_labels = np.unique(labels)
    cluster_labels = unique_labels[unique_labels != -1]
    nearest = NearestNeighbors(n_neighbors=1).fit(centroids)
    _, neighbor_indices = nearest.kneighbors(feature_matrix)
    return cluster_labels[neighbor_indices.ravel()]
