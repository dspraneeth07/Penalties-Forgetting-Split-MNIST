"""MNIST download with checksum verification, and the Split-MNIST task stream.

The four IDX files are fetched once into <repo>/.cache/ADV-001 and checked against the MD5 digests that
torchvision publishes for the same files. Raw data never enters git.
"""
from __future__ import annotations

import gzip
import hashlib
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ._paths import CACHE

FILES = {
    "train_images": ("train-images-idx3-ubyte.gz", "f68b3c2dcbeaaa9fbdd348bbdeb94873"),
    "train_labels": ("train-labels-idx1-ubyte.gz", "d53e105ee54ea40749a09fcbcd1e9432"),
    "test_images": ("t10k-images-idx3-ubyte.gz", "9fb629c4189551a2d022fa330f9573f3"),
    "test_labels": ("t10k-labels-idx1-ubyte.gz", "ec29112dd5afa0611ce80d1b7f02629c"),
}
MIRRORS = ["https://ossci-datasets.s3.amazonaws.com/mnist/", "https://storage.googleapis.com/cvdf-datasets/mnist/"]
TASKS = [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9)]
VAL_FRACTION = 0.10
VAL_SPLIT_SEED = 20261117  # fixed: the validation carve-out is identical for every run


def md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def download(cache: Path = CACHE) -> dict[str, Path]:
    cache.mkdir(parents=True, exist_ok=True)
    out = {}
    for key, (name, digest) in FILES.items():
        path = cache / name
        if not path.is_file() or md5(path) != digest:
            last = None
            for mirror in MIRRORS:
                try:
                    path.write_bytes(urllib.request.urlopen(mirror + name, timeout=120).read())
                    if md5(path) == digest:
                        break
                except OSError as exc:  # try the next mirror
                    last = exc
            else:
                raise RuntimeError(f"could not download {name} with the expected MD5 ({last})")
        if md5(path) != digest:
            raise RuntimeError(f"{name}: MD5 mismatch")
        out[key] = path
    return out


def _idx(path: Path) -> np.ndarray:
    raw = gzip.decompress(path.read_bytes())
    magic = int.from_bytes(raw[:4], "big")
    ndim = magic & 0xFF
    dims = [int.from_bytes(raw[4 + 4 * i: 8 + 4 * i], "big") for i in range(ndim)]
    return np.frombuffer(raw, dtype=np.uint8, offset=4 + 4 * ndim).reshape(dims).copy()


@dataclass
class Mnist:
    x_train: np.ndarray  # (60000, 784) uint8
    y_train: np.ndarray
    x_test: np.ndarray   # (10000, 784) uint8
    y_test: np.ndarray


def load(cache: Path = CACHE) -> Mnist:
    p = download(cache)
    return Mnist(_idx(p["train_images"]).reshape(-1, 784), _idx(p["train_labels"]).astype(np.int64),
                 _idx(p["test_images"]).reshape(-1, 784), _idx(p["test_labels"]).astype(np.int64))


@dataclass
class Task:
    index: int
    classes: tuple[int, int]
    train: np.ndarray  # row indices into x_train
    val: np.ndarray    # row indices into x_train, disjoint from train
    test: np.ndarray   # row indices into x_test


def split_mnist(m: Mnist, val_fraction: float = VAL_FRACTION, seed: int = VAL_SPLIT_SEED) -> list[Task]:
    """Five two-class tasks. Each task's training rows are split, stratified by digit, into train and validation."""
    rng = np.random.default_rng(seed)
    tasks = []
    for t, (a, b) in enumerate(TASKS):
        train, val = [], []
        for d in (a, b):
            rows = np.flatnonzero(m.y_train == d)
            rows = rows[rng.permutation(len(rows))]
            k = int(round(val_fraction * len(rows)))
            val.append(rows[:k])
            train.append(rows[k:])
        test = np.flatnonzero((m.y_test == a) | (m.y_test == b))
        tasks.append(Task(t, (a, b), np.sort(np.concatenate(train)), np.sort(np.concatenate(val)), test))
    return tasks


def audit(m: Mnist, tasks: list[Task], paths: dict[str, Path] | None = None) -> dict:
    """Facts about the data that the paper reports. Everything is measured, nothing assumed."""
    rep = {
        "train_shape": list(m.x_train.shape), "test_shape": list(m.x_test.shape),
        "train_class_counts": {int(k): int(v) for k, v in zip(*np.unique(m.y_train, return_counts=True))},
        "test_class_counts": {int(k): int(v) for k, v in zip(*np.unique(m.y_test, return_counts=True))},
        "pixel_min": int(m.x_train.min()), "pixel_max": int(m.x_train.max()),
        "duplicate_train_images": int(len(m.x_train) - len(np.unique(m.x_train, axis=0))),
        "tasks": [{"task": t.index + 1, "classes": list(t.classes), "train": int(len(t.train)), "val": int(len(t.val)),
                   "test": int(len(t.test))} for t in tasks],
    }
    # exact train/test overlap: identical images present in both official splits
    train_hashes = {hashlib.sha1(r.tobytes()).digest() for r in m.x_train}
    rep["test_images_identical_to_a_train_image"] = int(sum(hashlib.sha1(r.tobytes()).digest() in train_hashes for r in m.x_test))
    if paths:
        rep["files"] = {k: {"name": p.name, "md5": md5(p), "sha256": sha256(p)} for k, p in paths.items()}
    return rep
