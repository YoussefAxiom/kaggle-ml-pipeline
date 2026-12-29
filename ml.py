"""Kaggle Learn: Intro to Machine Learning + Intermediate Machine Learning.

Covers what the two courses teach, in plain Python so the logic is visible:
a mean baseline, mean absolute error, a one-level decision stump trained by
searching split points, train/validation split, missing-value imputation and
one-hot encoding of categorical columns.
"""
from statistics import mean


def mae(actual: list, predicted: list) -> float:
    if len(actual) != len(predicted):
        raise ValueError("lengths differ")
    if not actual:
        raise ValueError("empty input")
    return sum(abs(a - p) for a, p in zip(actual, predicted)) / len(actual)


def baseline_predictions(train_y: list, n: int) -> list:
    """The course's first model: always predict the training mean."""
    m = mean(train_y)
    return [m] * n


def train_val_split(rows: list, val_fraction: float = 0.25) -> tuple:
    """Deterministic split: every k-th row goes to validation, the rest train."""
    if not 0 < val_fraction < 1:
        raise ValueError("val_fraction must be between 0 and 1")
    step = max(int(round(1 / val_fraction)), 2)
    train = [r for i, r in enumerate(rows) if i % step != 0]
    val = [r for i, r in enumerate(rows) if i % step == 0]
    return train, val


def fit_stump(xs: list, ys: list) -> dict:
    """Find the split point that minimises MAE for a one-feature stump."""
    if len(xs) != len(ys) or not xs:
        raise ValueError("need equal, non-empty inputs")
    best = None
    for i in range(len(xs)):
        threshold = xs[i]
        left = [y for x, y in zip(xs, ys) if x <= threshold]
        right = [y for x, y in zip(xs, ys) if x > threshold]
        if not left or not right:
            continue
        left_mean, right_mean = mean(left), mean(right)
        preds = [left_mean if x <= threshold else right_mean for x in xs]
        score = mae(ys, preds)
        if best is None or score < best["mae"]:
            best = {"threshold": threshold, "left": left_mean, "right": right_mean, "mae": score}
    if best is None:
        raise ValueError("no valid split")
    return best


def predict_stump(model: dict, xs: list) -> list:
    return [model["left"] if x <= model["threshold"] else model["right"] for x in xs]


def impute_mean(values: list):
    """Intermediate ML: fill missing (None) values with the column mean."""
    present = [v for v in values if v is not None]
    if not present:
        raise ValueError("column is entirely missing")
    fill = mean(present)
    return [fill if v is None else v for v in values]


def one_hot(values: list) -> tuple:
    """Return (encoded rows, column names) for a categorical column."""
    categories = sorted({v for v in values})
    rows = [[1 if v == c else 0 for c in categories] for v in values]
    return rows, categories
