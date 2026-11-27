import platform

import numpy as np

from .data import FEATURES_PER_SENSOR, LABELS, archive_sha256, load_data
from .model import fit_logistic, fuse, predict_labels

SEED = 42
MISSING_RATES = (0.0, 0.25, 0.5, 1.0)
DEMO_ROWS = np.array([1, 301, 651, 1111, 1681, 2241])


def summarize(labels, probabilities):
    predictions = predict_labels(probabilities)
    matrix = np.zeros((len(LABELS), len(LABELS)), dtype=int)
    np.add.at(matrix, (labels - 1, predictions - 1), 1)
    f1 = 2 * matrix.diagonal() / (matrix.sum(axis=0) + matrix.sum(axis=1))
    return {
        "acc": float(np.mean(labels == predictions)),
        "f1": float(f1.mean()),
        "cm": matrix.tolist(),
        "class_f1": f1.tolist(),
        "correct": int(matrix.trace()),
    }


def run_experiment(source):
    train, test = load_data(source)
    acc_model = fit_logistic(train.acc, train.labels)
    gyro_model = fit_logistic(train.gyro, train.labels)
    concat_model = fit_logistic(train.concat, train.labels)
    test_concat = test.concat
    acc = acc_model.predict_proba(test.acc)
    gyro = gyro_model.predict_proba(test.gyro)
    concat = concat_model.predict_proba(test_concat)
    vote = fuse(acc, gyro)
    main = {
        name: summarize(test.labels, p)
        for name, p in (("acc", acc), ("gyro", gyro), ("concat", concat), ("vote", vote))
    }

    order = np.random.default_rng(SEED).permutation(len(test.labels))
    missing_conditions = []
    for rate in MISSING_RATES:
        missing = order[:round(len(order) * rate)]
        filled = test_concat.copy()
        filled[missing, FEATURES_PER_SENSOR:] = concat_model.mean[FEATURES_PER_SENSOR:]
        filled_output = concat_model.predict_proba(filled)
        fallback_output = fuse(acc, gyro, missing)
        if rate == 0 and (not np.array_equal(concat, filled_output) or not np.array_equal(vote, fallback_output)):
            raise RuntimeError("Zero missingness must reproduce the complete-sensor predictions")
        if rate == 1 and not np.array_equal(acc, fallback_output):
            raise RuntimeError("Full gyroscope loss must reproduce accelerometer-only probabilities")
        missing_conditions.append({
            "rate": rate,
            "count": len(missing),
            "concat": summarize(test.labels, filled_output),
            "vote": summarize(test.labels, fallback_output),
        })

    rows = DEMO_ROWS - 1
    demo = {
        "rows": DEMO_ROWS,
        "subjects": test.subjects[rows],
        "labels": test.labels[rows],
        "acc": test.acc[rows],
        "gyro": test.gyro[rows],
    }
    for key, model in (("acc", acc_model), ("gyro", gyro_model)):
        for attribute in ("mean", "scale", "weights"):
            demo[f"{key}_{attribute}"] = getattr(model, attribute)

    results = {
        "main": main,
        "missing": missing_conditions,
        "train_count": np.bincount(train.labels)[1:].tolist(),
        "test_count": np.bincount(test.labels)[1:].tolist(),
        "train_subject": np.unique(train.subjects).tolist(),
        "test_subject": np.unique(test.subjects).tolist(),
        "demos": demo_predictions(demo),
        "seed": SEED,
        "numpy": np.__version__,
        "python": platform.python_version(),
        "archive_sha256": archive_sha256(source),
    }
    return results, demo


def demo_predictions(bundle):
    from .model import design, softmax

    def probabilities(key):
        x = design(bundle[key], bundle[f"{key}_mean"], bundle[f"{key}_scale"])
        return softmax(x @ bundle[f"{key}_weights"])

    acc, gyro = probabilities("acc"), probabilities("gyro")
    full = predict_labels(fuse(acc, gyro))
    fallback = predict_labels(fuse(acc, gyro, np.arange(len(acc))))
    return [
        dict(zip(("id", "subject", "expected", "acc", "vote"), map(int, row)))
        for row in zip(bundle["rows"], bundle["subjects"], bundle["labels"], fallback, full)
    ]


def verify(results, reference):
    for key in ("train_count", "test_count", "train_subject", "test_subject", "demos"):
        if results[key] != reference[key]:
            raise RuntimeError(f"Reference mismatch for {key}")
    for method, metrics in results["main"].items():
        if metrics["cm"] != reference["main"][method]:
            raise RuntimeError(f"Main experiment differs from the report for {method}")
    for actual, expected in zip(results["missing"], reference["missing"], strict=True):
        comparable = {"rate": actual["rate"], "count": actual["count"]}
        comparable.update({method: actual[method]["cm"] for method in ("concat", "vote")})
        if comparable != expected:
            raise RuntimeError(f"Missingness result differs from the report at {actual['rate']:.0%}")
