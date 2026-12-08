from itertools import product

import numpy as np
from scipy import stats

from metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    sensitivity_score,
    specificity_score,
)

METRICS = ("accuracy", "precision", "recall", "sensitivity", "f1", "auc", "auprc")
HYPERPLANE_METRICS = ("accuracy", "precision", "recall", "sensitivity", "specificity", "f1", "auc", "auprc")


def stratified_k_fold(y, k=10, seed=0):
    y = np.asarray(y)
    if k < 2:
        raise ValueError("k must be at least 2.")

    classes, counts = np.unique(y, return_counts=True)
    if counts.min() < k:
        raise ValueError("Every class must have at least k samples.")

    rng = np.random.default_rng(seed)
    fold_of = np.empty(len(y), dtype=int)
    offset = 0
    for cls in classes:
        idx = rng.permutation(np.where(y == cls)[0])
        fold_of[idx] = (np.arange(len(idx)) + offset) % k
        offset += len(idx)

    all_idx = np.arange(len(y))
    return [(all_idx[fold_of != f], all_idx[fold_of == f]) for f in range(k)]


def evaluate_model(model, X_test, y_test, average="macro"):
    y_pred = model.predict(X_test)
    scores = model.decision_function(X_test)
    classes = model.classes_

    return {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, average=average, labels=classes),
        "recall": recall_score(y_test, y_pred, average=average, labels=classes),
        "sensitivity": sensitivity_score(y_test, y_pred, average=average, labels=classes),
        "f1": f1_score(y_test, y_pred, average=average, labels=classes),
        "auc": roc_auc_score(y_test, scores, classes=classes, average=average),
        "auprc": average_precision_score(y_test, scores, classes=classes, average=average),
    }


def evaluate_hyperplanes(model, X_test, y_test):
    y_test = np.asarray(y_test)
    scores = model.decision_function(X_test)

    results = {}
    for k, cls in enumerate(model.classes_):
        y_true = (y_test == cls).astype(int)
        y_pred = (scores[:, k] > 0).astype(int)
        results[cls] = {
            "accuracy": accuracy_score(y_true, y_pred),
            "precision": precision_score(y_true, y_pred, labels=[1]),
            "recall": recall_score(y_true, y_pred, labels=[1]),
            "sensitivity": sensitivity_score(y_true, y_pred, labels=[1]),
            "specificity": specificity_score(y_true, y_pred, labels=[1]),
            "f1": f1_score(y_true, y_pred, labels=[1]),
            "auc": roc_auc_score(y_true, scores[:, k], classes=[0, 1]),
            "auprc": average_precision_score(y_true, scores[:, k], classes=[0, 1]),
        }
    return results


def cross_validate(make_model, X, y, k=10, seed=0):
    X = np.asarray(X)
    y = np.asarray(y)

    results = {"macro": {}, "micro": {}, "hyperplanes": {}}
    for train_idx, test_idx in stratified_k_fold(y, k=k, seed=seed):
        model = make_model().fit(X[train_idx], y[train_idx])
        for average in ("macro", "micro"):
            for name, value in evaluate_model(model, X[test_idx], y[test_idx], average=average).items():
                results[average].setdefault(name, []).append(value)
        for cls, fold in evaluate_hyperplanes(model, X[test_idx], y[test_idx]).items():
            for name, value in fold.items():
                results["hyperplanes"].setdefault(cls, {}).setdefault(name, []).append(value)

    return {
        "macro": {name: np.array(values) for name, values in results["macro"].items()},
        "micro": {name: np.array(values) for name, values in results["micro"].items()},
        "hyperplanes": {cls: {name: np.array(values) for name, values in metrics.items()}
                        for cls, metrics in results["hyperplanes"].items()},
    }


def grid_search(make_model, param_grid, X, y, k=10, seed=0):
    names = list(param_grid)
    rows = []
    for values in product(*(param_grid[name] for name in names)):
        params = dict(zip(names, values))
        f1 = cross_validate(lambda: make_model(**params), X, y, k=k, seed=seed)["macro"]["f1"]
        rows.append({**params, "mean": float(f1.mean()), "std": float(f1.std(ddof=1))})

    best = max(rows, key=lambda row: row["mean"])
    return {name: best[name] for name in names}, rows


def summarize(values):
    values = np.asarray(values, dtype=float)
    mean = values.mean()
    std = values.std(ddof=1)
    half_width = stats.t.ppf(0.975, df=len(values) - 1) * std / np.sqrt(len(values))
    return {
        "mean": float(mean),
        "std": float(std),
        "min": float(values.min()),
        "max": float(values.max()),
        "ci_low": float(mean - half_width),
        "ci_high": float(mean + half_width),
    }


def cross_validation_report(results):
    lines = [f"{'metric':>12}  {'mean':>7}  {'std':>7}  {'min':>7}  {'max':>7}  {'95% CI':>17}", ""]
    for name, values in results.items():
        s = summarize(values)
        lines.append(f"{name:>12}  {s['mean']:7.4f}  {s['std']:7.4f}  {s['min']:7.4f}  {s['max']:7.4f}  "
                     f"[{s['ci_low']:.4f}, {s['ci_high']:.4f}]")
    return "\n".join(lines)
