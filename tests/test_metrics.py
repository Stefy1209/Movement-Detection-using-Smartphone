import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "metrics"))
from metrics import (  # noqa: E402
    _per_class_counts,
    accuracy_score,
    auc,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    sensitivity_score,
    specificity_score,
)


Y_TRUE = np.array(list("AAAABBBCCC"))
Y_PRED = np.array(list("AABCBBACCB"))


def test_confusion_matrix_by_hand():
    expected = np.array([[2, 1, 1],
                         [1, 2, 0],
                         [0, 1, 2]])
    assert np.array_equal(confusion_matrix(Y_TRUE, Y_PRED), expected)


def test_confusion_matrix_respects_given_label_order():
    cm = confusion_matrix(Y_TRUE, Y_PRED, labels=["C", "B", "A"])
    assert np.array_equal(cm, [[2, 1, 0],
                               [0, 2, 1],
                               [1, 1, 2]])


def test_per_class_counts_by_hand():
    labels, tp, fp, tn, fn = _per_class_counts(Y_TRUE, Y_PRED)
    assert list(labels) == ["A", "B", "C"]
    assert list(tp) == [2, 2, 2]
    assert list(fp) == [1, 2, 1]
    assert list(tn) == [5, 5, 6]
    assert list(fn) == [2, 1, 1]


def test_per_class_counts_with_a_subset_of_labels_still_count_every_sample():
    labels, tp, fp, tn, fn = _per_class_counts(Y_TRUE, Y_PRED, labels=["B"])
    assert list(tp) == [2] and list(fp) == [2] and list(tn) == [5] and list(fn) == [1]


def test_accuracy_by_hand():
    assert accuracy_score(Y_TRUE, Y_PRED) == pytest.approx(6 / 10)


def test_precision_per_class_by_hand():
    assert precision_score(Y_TRUE, Y_PRED, average=None) == pytest.approx([2 / 3, 2 / 4, 2 / 3])


def test_recall_per_class_by_hand():
    assert recall_score(Y_TRUE, Y_PRED, average=None) == pytest.approx([2 / 4, 2 / 3, 2 / 3])


def test_macro_average_is_plain_mean_of_classes():
    assert precision_score(Y_TRUE, Y_PRED, average="macro") == pytest.approx((2/3 + 2/4 + 2/3) / 3)
    assert recall_score(Y_TRUE, Y_PRED, average="macro") == pytest.approx((2/4 + 2/3 + 2/3) / 3)


def test_micro_average_equals_accuracy_for_single_label_multiclass():
    acc = accuracy_score(Y_TRUE, Y_PRED)
    assert precision_score(Y_TRUE, Y_PRED, average="micro") == pytest.approx(acc)
    assert recall_score(Y_TRUE, Y_PRED, average="micro") == pytest.approx(acc)


def test_weighted_average_uses_class_support():
    expected = (4 * 2/4 + 3 * 2/3 + 3 * 2/3) / 10
    assert recall_score(Y_TRUE, Y_PRED, average="weighted") == pytest.approx(expected)


def test_class_never_predicted_has_zero_precision():
    y_true = ["A", "B", "C"]
    y_pred = ["A", "B", "B"]
    assert precision_score(y_true, y_pred, average=None) == pytest.approx([1.0, 0.5, 0.0])


def test_perfect_predictions_give_ones():
    assert accuracy_score(Y_TRUE, Y_TRUE) == 1.0
    assert precision_score(Y_TRUE, Y_TRUE) == 1.0
    assert recall_score(Y_TRUE, Y_TRUE) == 1.0


def test_sensitivity_is_recall():
    for average in (None, "macro", "micro", "weighted"):
        assert sensitivity_score(Y_TRUE, Y_PRED, average=average) == pytest.approx(
            recall_score(Y_TRUE, Y_PRED, average=average))


def test_specificity_per_class_by_hand():
    assert specificity_score(Y_TRUE, Y_PRED, average=None) == pytest.approx([5 / 6, 5 / 7, 6 / 7])


def test_f1_per_class_by_hand():
    p = np.array([2 / 3, 2 / 4, 2 / 3])
    r = np.array([2 / 4, 2 / 3, 2 / 3])
    assert f1_score(Y_TRUE, Y_PRED, average=None) == pytest.approx(2 * p * r / (p + r))


def test_micro_f1_equals_accuracy():
    assert f1_score(Y_TRUE, Y_PRED, average="micro") == pytest.approx(accuracy_score(Y_TRUE, Y_PRED))


def test_precision_recall_curve_by_hand():
    precision, recall, thr = precision_recall_curve([1, 0, 1, 0], [0.9, 0.8, 0.4, 0.1])
    assert precision == pytest.approx([1, 1, 1 / 2, 2 / 3, 2 / 4])
    assert recall == pytest.approx([0, 0.5, 0.5, 1, 1])
    assert thr[0] == np.inf


def test_average_precision_by_hand():
    assert average_precision_score([1, 0, 1, 0], [0.9, 0.8, 0.4, 0.1]) == pytest.approx(0.5 * 1 + 0.5 * 2 / 3)


def test_average_precision_perfect_scores():
    assert average_precision_score([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == pytest.approx(1.0)


def test_roc_curve_by_hand():
    y = [1, 0, 1, 0]
    s = [0.9, 0.8, 0.4, 0.1]
    fpr, tpr, thr = roc_curve(y, s)
    assert fpr == pytest.approx([0, 0, 0.5, 0.5, 1])
    assert tpr == pytest.approx([0, 0.5, 0.5, 1, 1])
    assert thr[0] == np.inf


def test_auc_by_hand():
    assert roc_auc_score([1, 0, 1, 0], [0.9, 0.8, 0.4, 0.1]) == pytest.approx(0.75)


def test_auc_perfect_and_reversed_scores():
    y = [0, 0, 1, 1]
    assert roc_auc_score(y, [0.1, 0.2, 0.8, 0.9]) == pytest.approx(1.0)
    assert roc_auc_score(y, [0.9, 0.8, 0.2, 0.1]) == pytest.approx(0.0)


def test_auc_equal_scores_give_half():
    assert roc_auc_score([0, 1, 0, 1], [0.3, 0.3, 0.3, 0.3]) == pytest.approx(0.5)


def test_auc_trapezoid_rule():
    assert auc([0, 1], [0, 1]) == pytest.approx(0.5)
    assert auc([0, 0.5, 1], [0, 1, 1]) == pytest.approx(0.75)


def test_auc_equals_probability_positive_scored_higher():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, size=200)
    s = np.round(rng.normal(size=200) + y, 1)
    pos, neg = s[y == 1], s[y == 0]
    diff = pos[:, None] - neg[None, :]
    expected = np.mean(diff > 0) + 0.5 * np.mean(diff == 0)
    assert roc_auc_score(y, s) == pytest.approx(expected)


def test_multiclass_auc_one_vs_rest():
    y = np.array([0, 0, 1, 1, 2, 2])
    scores = np.eye(3)[y] + 0.1
    assert roc_auc_score(y, scores, average=None) == pytest.approx([1, 1, 1])
    assert roc_auc_score(y, scores, average="macro") == pytest.approx(1.0)
    assert roc_auc_score(y, scores, average="micro") == pytest.approx(1.0)


def test_roc_needs_both_classes():
    with pytest.raises(ValueError):
        roc_curve([1, 1, 1], [0.1, 0.2, 0.3])


def test_different_lengths_raise_value_error():
    with pytest.raises(ValueError):
        accuracy_score([1, 2, 3], [1, 2])


def test_unknown_average_raises_value_error():
    with pytest.raises(ValueError):
        precision_score(Y_TRUE, Y_PRED, average="samples")


def test_classification_report_mentions_every_class():
    classes = np.array(["A", "B", "C"])
    scores = (Y_PRED[:, None] == classes[None, :]).astype(float)
    text = classification_report(Y_TRUE, Y_PRED, scores=scores, classes=classes)
    for c in ("A", "B", "C", "f1", "AUC", "AUPRC", "accuracy", "macro avg", "micro avg"):
        assert c in text


sk = pytest.importorskip("sklearn.metrics")


def random_multiclass_problem(seed, n=300, K=6):
    rng = np.random.default_rng(seed)
    y_true = rng.integers(0, K, size=n)
    scores = rng.normal(size=(n, K)) + 1.5 * np.eye(K)[y_true]
    scores = np.round(scores, 1)
    y_pred = scores.argmax(axis=1)
    return y_true, y_pred, scores


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("average", [None, "macro", "micro", "weighted"])
def test_precision_recall_match_sklearn(seed, average):
    y_true, y_pred, _ = random_multiclass_problem(seed)
    assert precision_score(y_true, y_pred, average=average) == pytest.approx(
        sk.precision_score(y_true, y_pred, average=average, zero_division=0))
    assert recall_score(y_true, y_pred, average=average) == pytest.approx(
        sk.recall_score(y_true, y_pred, average=average, zero_division=0))


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_accuracy_and_confusion_matrix_match_sklearn(seed):
    y_true, y_pred, _ = random_multiclass_problem(seed)
    assert accuracy_score(y_true, y_pred) == pytest.approx(sk.accuracy_score(y_true, y_pred))
    assert np.array_equal(confusion_matrix(y_true, y_pred), sk.confusion_matrix(y_true, y_pred))


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_binary_roc_matches_sklearn(seed):
    y_true, _, scores = random_multiclass_problem(seed)
    y = (y_true == 0).astype(int)
    s = scores[:, 0]
    fpr, tpr, _ = roc_curve(y, s)
    sk_fpr, sk_tpr, _ = sk.roc_curve(y, s, drop_intermediate=False)
    assert fpr == pytest.approx(sk_fpr)
    assert tpr == pytest.approx(sk_tpr)
    assert roc_auc_score(y, s) == pytest.approx(sk.roc_auc_score(y, s))


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("average", [None, "macro", "micro", "weighted"])
def test_multiclass_auc_matches_sklearn(seed, average):
    y_true, _, scores = random_multiclass_problem(seed)
    K = scores.shape[1]
    Y = np.eye(K)[y_true]
    expected = sk.roc_auc_score(Y, scores, average=average)
    assert roc_auc_score(y_true, scores, average=average) == pytest.approx(expected)


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("average", [None, "macro", "micro", "weighted"])
def test_f1_and_specificity_match_sklearn(seed, average):
    y_true, y_pred, _ = random_multiclass_problem(seed)
    assert f1_score(y_true, y_pred, average=average) == pytest.approx(
        sk.f1_score(y_true, y_pred, average=average, zero_division=0))
    neg_recall = [sk.recall_score(y_true != k, y_pred != k) for k in range(6)]
    if average is None:
        assert specificity_score(y_true, y_pred, average=None) == pytest.approx(neg_recall)


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("average", [None, "macro", "micro", "weighted"])
def test_average_precision_matches_sklearn(seed, average):
    y_true, _, scores = random_multiclass_problem(seed)
    Y = np.eye(scores.shape[1])[y_true]
    expected = sk.average_precision_score(Y, scores, average=average)
    assert average_precision_score(y_true, scores, average=average) == pytest.approx(expected)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_binary_pr_curve_matches_sklearn(seed):
    y_true, _, scores = random_multiclass_problem(seed)
    y = (y_true == 0).astype(int)
    precision, recall, _ = precision_recall_curve(y, scores[:, 0])
    sk_precision, sk_recall, _ = sk.precision_recall_curve(y, scores[:, 0], drop_intermediate=False)
    assert precision == pytest.approx(sk_precision[::-1])
    assert recall == pytest.approx(sk_recall[::-1])


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_precision_recall_with_label_subset_match_sklearn(seed):
    y_true, y_pred, _ = random_multiclass_problem(seed)
    for average in (None, "macro", "micro"):
        assert precision_score(y_true, y_pred, average=average, labels=[1, 3]) == pytest.approx(
            sk.precision_score(y_true, y_pred, average=average, labels=[1, 3], zero_division=0))
        assert recall_score(y_true, y_pred, average=average, labels=[1, 3]) == pytest.approx(
            sk.recall_score(y_true, y_pred, average=average, labels=[1, 3], zero_division=0))
