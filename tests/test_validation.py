import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "svm"))
sys.path.insert(0, str(ROOT / "src" / "metrics"))
sys.path.insert(0, str(ROOT / "src" / "validation"))
from svm import SVM  # noqa: E402
from validation import (  # noqa: E402
    HYPERPLANE_METRICS,
    METRICS,
    cross_validate,
    cross_validation_report,
    evaluate_hyperplanes,
    grid_search,
    stratified_k_fold,
    summarize,
)


def three_clusters_2d():
    rng = np.random.default_rng(0)
    centers = np.array([[5.0, 0.0], [-2.5, 4.33], [-2.5, -4.33]])
    X = np.vstack([c + 0.3 * rng.normal(size=(20, 2)) for c in centers])
    y = np.repeat([0, 1, 2], 20)
    return X, y


def test_folds_cover_every_sample_exactly_once():
    y = np.repeat(["A", "B", "C"], [30, 20, 10])
    folds = stratified_k_fold(y, k=5, seed=0)
    assert len(folds) == 5
    all_test = np.concatenate([test for _, test in folds])
    assert np.array_equal(np.sort(all_test), np.arange(len(y)))


def test_train_and_test_indices_are_disjoint():
    y = np.repeat([0, 1], 25)
    for train, test in stratified_k_fold(y, k=5, seed=0):
        assert len(np.intersect1d(train, test)) == 0
        assert len(train) + len(test) == len(y)


def test_folds_keep_class_proportions():
    y = np.repeat(["A", "B", "C"], [30, 20, 10])
    for _, test in stratified_k_fold(y, k=5, seed=0):
        labels, counts = np.unique(y[test], return_counts=True)
        assert list(labels) == ["A", "B", "C"]
        assert list(counts) == [6, 4, 2]


def test_same_seed_gives_same_folds():
    y = np.repeat([0, 1], 25)
    a = stratified_k_fold(y, k=5, seed=3)
    b = stratified_k_fold(y, k=5, seed=3)
    assert all(np.array_equal(ta, tb) for (_, ta), (_, tb) in zip(a, b))


def test_too_few_samples_per_class_raises_value_error():
    with pytest.raises(ValueError):
        stratified_k_fold([0, 0, 0, 1, 1], k=3)


def test_cross_validate_returns_one_value_per_fold_for_every_metric():
    X, y = three_clusters_2d()
    results = cross_validate(lambda: SVM(C=1.0, seed=0), X, y, k=5, seed=0)
    assert set(results) == {"macro", "micro", "hyperplanes"}
    for metrics in (results["macro"], results["micro"]):
        assert set(metrics) == set(METRICS)
        for values in metrics.values():
            assert values.shape == (5,)
            assert np.all((values >= 0) & (values <= 1))


def test_cross_validate_on_separable_data_is_perfect():
    X, y = three_clusters_2d()
    results = cross_validate(lambda: SVM(C=1.0, seed=0), X, y, k=5, seed=0)
    for average in ("macro", "micro"):
        assert results[average]["accuracy"] == pytest.approx(np.ones(5))
        assert results[average]["auc"] == pytest.approx(np.ones(5))


def test_micro_precision_recall_and_f1_equal_accuracy_in_every_fold():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(60, 3))
    y = np.repeat([0, 1, 2], 20)
    micro = cross_validate(lambda: SVM(C=1.0, T=50, seed=0), X, y, k=5, seed=0)["micro"]
    for name in ("precision", "recall", "f1"):
        assert micro[name] == pytest.approx(micro["accuracy"])


def test_summary_statistics_by_hand():
    values = [0.8, 0.9, 1.0]
    s = summarize(values)
    assert s["mean"] == pytest.approx(0.9)
    assert s["std"] == pytest.approx(0.1)
    assert s["min"] == 0.8 and s["max"] == 1.0


def test_confidence_interval_uses_student_t():
    s = summarize([0.8, 0.9, 1.0])
    half = stats.t.ppf(0.975, df=2) * 0.1 / np.sqrt(3)
    assert (s["ci_low"], s["ci_high"]) == pytest.approx((0.9 - half, 0.9 + half))


def test_report_lists_every_metric():
    text = cross_validation_report({"accuracy": np.array([0.8, 0.9]), "f1": np.array([0.7, 0.8])})
    assert "accuracy" in text and "f1" in text and "95% CI" in text


def test_grid_search_tries_every_combination_and_returns_the_best():
    X, y = three_clusters_2d()
    best, rows = grid_search(lambda C, T: SVM(C=C, T=T, seed=0), {"C": [0.1, 1.0], "T": [10, 500]},
                             X, y, k=3, seed=0)
    assert len(rows) == 4
    assert {(row["C"], row["T"]) for row in rows} == {(0.1, 10), (0.1, 500), (1.0, 10), (1.0, 500)}
    best_row = max(rows, key=lambda row: row["mean"])
    assert best == {"C": best_row["C"], "T": best_row["T"]}


def test_hyperplanes_are_evaluated_as_binary_classifiers_by_hand():
    class FixedModel:
        classes_ = np.array(["A", "B"])

        def decision_function(self, X):
            return np.asarray(X, dtype=float)

    scores = np.array([[1.0, -1.0], [0.5, -0.2], [-0.3, 0.4], [0.2, 0.9]])
    y = np.array(["A", "A", "B", "B"])
    result = evaluate_hyperplanes(FixedModel(), scores, y)

    a = result["A"]
    assert a["accuracy"] == pytest.approx(3 / 4)
    assert a["precision"] == pytest.approx(2 / 3)
    assert a["recall"] == pytest.approx(1.0)
    assert a["sensitivity"] == pytest.approx(1.0)
    assert a["specificity"] == pytest.approx(1 / 2)
    assert a["f1"] == pytest.approx(0.8)
    assert a["auc"] == pytest.approx(1.0)

    b = result["B"]
    assert b["accuracy"] == pytest.approx(1.0)
    assert b["specificity"] == pytest.approx(1.0)


def test_cross_validate_can_return_one_result_per_hyperplane():
    X, y = three_clusters_2d()
    results = cross_validate(lambda: SVM(C=1.0, seed=0), X, y, k=5, seed=0)
    assert set(results["hyperplanes"]) == {0, 1, 2}
    for metrics in results["hyperplanes"].values():
        assert set(metrics) == set(HYPERPLANE_METRICS)
        for values in metrics.values():
            assert values.shape == (5,)
