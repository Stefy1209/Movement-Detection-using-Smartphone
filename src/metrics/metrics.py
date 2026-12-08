import numpy as np

_AVERAGES = (None, "macro", "micro", "weighted")


def _check_labels(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    if y_true.ndim != 1 or y_pred.ndim != 1:
        raise ValueError("y_true and y_pred must be 1D arrays.")
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length.")
    if len(y_true) == 0:
        raise ValueError("y_true and y_pred must not be empty.")

    return y_true, y_pred


def _check_average(average):
    if average not in _AVERAGES:
        raise ValueError(f"average must be one of {_AVERAGES}.")


def _safe_divide(numerator, denominator):
    numerator = np.asarray(numerator, dtype=float)
    denominator = np.asarray(denominator, dtype=float)
    result = np.zeros_like(numerator)
    np.divide(numerator, denominator, out=result, where=denominator != 0)
    return result


def confusion_matrix(y_true, y_pred, labels=None):
    y_true, y_pred = _check_labels(y_true, y_pred)

    if labels is None:
        labels = np.unique(np.concatenate([y_true, y_pred]))
    labels = np.asarray(labels)

    index = {label: i for i, label in enumerate(labels.tolist())}
    K = len(labels)
    matrix = np.zeros((K, K), dtype=int)

    for t, p in zip(y_true.tolist(), y_pred.tolist()):
        if t in index and p in index:
            matrix[index[t], index[p]] += 1

    return matrix


def _per_class_counts(y_true, y_pred, labels=None):
    y_true, y_pred = _check_labels(y_true, y_pred)
    if labels is None:
        labels = np.unique(np.concatenate([y_true, y_pred]))
    labels = np.asarray(labels)

    is_true = y_true[None, :] == labels[:, None]
    is_pred = y_pred[None, :] == labels[:, None]
    tp = np.sum(is_true & is_pred, axis=1)
    fp = np.sum(~is_true & is_pred, axis=1)
    fn = np.sum(is_true & ~is_pred, axis=1)
    tn = len(y_true) - tp - fp - fn
    return labels, tp, fp, tn, fn


def accuracy_score(y_true, y_pred):
    y_true, y_pred = _check_labels(y_true, y_pred)
    return float(np.mean(y_true == y_pred))


def _average_scores(per_class, support, average, micro_value):
    if average is None:
        return per_class
    if average == "macro":
        return float(np.mean(per_class))
    if average == "weighted":
        return float(_safe_divide(np.sum(per_class * support), np.sum(support)))
    return float(micro_value)


def precision_score(y_true, y_pred, average="macro", labels=None):
    _check_average(average)
    labels, tp, fp, tn, fn = _per_class_counts(y_true, y_pred, labels)

    per_class = _safe_divide(tp, tp + fp)
    micro = _safe_divide(tp.sum(), tp.sum() + fp.sum())
    return _average_scores(per_class, tp + fn, average, micro)


def sensitivity_score(y_true, y_pred, average="macro", labels=None):
    return recall_score(y_true, y_pred, average=average, labels=labels)


def specificity_score(y_true, y_pred, average="macro", labels=None):
    _check_average(average)
    labels, tp, fp, tn, fn = _per_class_counts(y_true, y_pred, labels)

    per_class = _safe_divide(tn, tn + fp)
    micro = _safe_divide(tn.sum(), tn.sum() + fp.sum())
    return _average_scores(per_class, tp + fn, average, micro)


def recall_score(y_true, y_pred, average="macro", labels=None):
    _check_average(average)
    labels, tp, fp, tn, fn = _per_class_counts(y_true, y_pred, labels)

    per_class = _safe_divide(tp, tp + fn)
    micro = _safe_divide(tp.sum(), tp.sum() + fn.sum())
    return _average_scores(per_class, tp + fn, average, micro)


def f1_score(y_true, y_pred, average="macro", labels=None):
    _check_average(average)
    labels, tp, fp, tn, fn = _per_class_counts(y_true, y_pred, labels)

    per_class = _safe_divide(2 * tp, 2 * tp + fp + fn)
    micro = _safe_divide(2 * tp.sum(), 2 * tp.sum() + fp.sum() + fn.sum())
    return _average_scores(per_class, tp + fn, average, micro)


def _binary_threshold_counts(y_true, scores, pos_label):
    y_true = np.asarray(y_true)
    scores = np.asarray(scores, dtype=float)

    if y_true.ndim != 1 or scores.ndim != 1 or len(y_true) != len(scores):
        raise ValueError("y_true and scores must be 1D arrays of the same length.")

    positive = (y_true == pos_label).astype(int)
    n_pos = positive.sum()
    n_neg = len(positive) - n_pos

    order = np.argsort(-scores, kind="mergesort")
    scores = scores[order]
    positive = positive[order]

    last_of_group = np.r_[np.where(np.diff(scores) != 0)[0], len(scores) - 1]

    tp = np.cumsum(positive)[last_of_group]
    fp = (last_of_group + 1) - tp
    return tp, fp, n_pos, n_neg, scores[last_of_group]


def roc_curve(y_true, scores, pos_label=1):
    tp, fp, n_pos, n_neg, thresholds = _binary_threshold_counts(y_true, scores, pos_label)
    if n_pos == 0 or n_neg == 0:
        raise ValueError("ROC curve requires at least one positive and one negative sample.")

    tpr = np.r_[0.0, tp / n_pos]
    fpr = np.r_[0.0, fp / n_neg]
    return fpr, tpr, np.r_[np.inf, thresholds]


def precision_recall_curve(y_true, scores, pos_label=1):
    tp, fp, n_pos, n_neg, thresholds = _binary_threshold_counts(y_true, scores, pos_label)
    if n_pos == 0:
        raise ValueError("PR curve requires at least one positive sample.")

    precision = tp / (tp + fp)
    recall = tp / n_pos
    return np.r_[1.0, precision], np.r_[0.0, recall], np.r_[np.inf, thresholds]


def auc(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    return float(np.sum(np.diff(x) * (y[1:] + y[:-1]) / 2))


def _binary_roc_auc(y_true, scores, pos_label):
    fpr, tpr, _ = roc_curve(y_true, scores, pos_label=pos_label)
    return auc(fpr, tpr)


def _binary_average_precision(y_true, scores, pos_label):
    precision, recall, _ = precision_recall_curve(y_true, scores, pos_label=pos_label)
    return float(np.sum(np.diff(recall) * precision[1:]))


def _score_based_metric(binary_metric, y_true, scores, classes, average):
    _check_average(average)
    y_true = np.asarray(y_true)
    scores = np.asarray(scores, dtype=float)

    if classes is None:
        classes = np.unique(y_true)
    classes = np.asarray(classes)

    if scores.ndim == 1:
        if len(classes) != 2:
            raise ValueError("1D scores require exactly 2 classes.")
        return binary_metric(y_true, scores, classes[1])

    if scores.shape != (len(y_true), len(classes)):
        raise ValueError("scores must have shape (n_samples, n_classes).")

    Y = (y_true[:, None] == classes[None, :]).astype(int)

    if average == "micro":
        return binary_metric(Y.ravel(), scores.ravel(), 1)

    per_class = np.array([binary_metric(Y[:, k], scores[:, k], 1) for k in range(len(classes))])

    if average is None:
        return per_class
    if average == "macro":
        return float(per_class.mean())
    support = Y.sum(axis=0)
    return float(np.sum(per_class * support) / support.sum())


def roc_auc_score(y_true, scores, classes=None, average="macro"):
    return _score_based_metric(_binary_roc_auc, y_true, scores, classes, average)


def average_precision_score(y_true, scores, classes=None, average="macro"):
    return _score_based_metric(_binary_average_precision, y_true, scores, classes, average)



def classification_report(y_true, y_pred, scores, classes):
    y_true, y_pred = _check_labels(y_true, y_pred)
    classes = np.asarray(classes)
    support = np.array([np.sum(y_true == c) for c in classes])
    columns = ["precision", "recall", "f1", "AUC", "AUPRC", "support"]

    def row_values(average):
        return [
            precision_score(y_true, y_pred, average=average, labels=classes),
            recall_score(y_true, y_pred, average=average, labels=classes),
            f1_score(y_true, y_pred, average=average, labels=classes),
            roc_auc_score(y_true, scores, classes=classes, average=average),
            average_precision_score(y_true, scores, classes=classes, average=average),
        ]

    width = max(12, max(len(str(c)) for c in classes))
    lines = [f"{'':>{width}}" + "".join(f"  {name:>9}" for name in columns), ""]

    per_class = row_values(None)
    for k, c in enumerate(classes):
        lines.append(f"{str(c):>{width}}" + "".join(f"  {v[k]:9.4f}" for v in per_class)
                     + f"  {support[k]:9d}")

    lines.append("")
    lines.append(f"{'accuracy':>{width}}  {accuracy_score(y_true, y_pred):9.4f}"
                 + " " * (11 * (len(columns) - 2)) + f"  {support.sum():9d}")

    for avg in ("macro", "micro", "weighted"):
        lines.append(f"{avg + ' avg':>{width}}" + "".join(f"  {v:9.4f}" for v in row_values(avg))
                     + f"  {support.sum():9d}")

    return "\n".join(lines)
