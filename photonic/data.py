import os
from dataclasses import dataclass

import numpy as np


@dataclass
class Dataset:
    x_train: np.ndarray
    y_train: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray
    n_modes: int
    n_classes: int
    name: str


def _pca_fit(x, n_components):
    mean = x.mean(axis=0)
    centered = x - mean
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    return mean, vt[:n_components]


def _encode(x, mean, components):
    projected = (x - mean) @ components.T
    norms = np.linalg.norm(projected, axis=1, keepdims=True)
    return projected / np.maximum(norms, 1e-12)


def _raw_digits():
    from sklearn.datasets import load_digits

    data = load_digits()
    return data.data.astype(float) / 16.0, data.target.astype(int), 10


def _raw_mnist(path):
    archive = np.load(path)
    images = archive["x"].reshape(len(archive["x"]), -1).astype(float) / 255.0
    return images, archive["y"].astype(int), 10


def load_dataset(name="digits", n_modes=16, test_fraction=0.25, seed=0, mnist_path=None):
    if name == "mnist":
        target = mnist_path or os.environ.get("MNIST_NPZ", "mnist.npz")
        x, y, n_classes = _raw_mnist(target)
    else:
        x, y, n_classes = _raw_digits()

    rng = np.random.default_rng(seed)
    order = rng.permutation(len(x))
    x, y = x[order], y[order]
    split = int(len(x) * (1.0 - test_fraction))

    mean, components = _pca_fit(x[:split], n_modes)
    x_encoded = _encode(x, mean, components)

    return Dataset(
        x_train=x_encoded[:split],
        y_train=y[:split],
        x_test=x_encoded[split:],
        y_test=y[split:],
        n_modes=n_modes,
        n_classes=n_classes,
        name=name,
    )


def batches(x, y, batch_size, rng):
    order = rng.permutation(len(x))
    for start in range(0, len(x), batch_size):
        index = order[start : start + batch_size]
        yield x[index], y[index]
