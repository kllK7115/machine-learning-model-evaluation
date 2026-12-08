"""Run four evaluation examples on generated data and write a clustering figure."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs, make_classification, make_regression
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score,
    r2_score, root_mean_squared_error, silhouette_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

SEED = 42


def regression():
    x, y = make_regression(n_samples=600, n_features=3, noise=18, random_state=SEED)
    x_tr, x_te, y_tr, y_te = train_test_split(x, y, random_state=SEED)
    results = {}
    for name, model in (("mean", DummyRegressor()), ("linear", LinearRegression())):
        predictions = model.fit(x_tr, y_tr).predict(x_te)
        results[name] = {
            "r2": r2_score(y_te, predictions),
            "rmse": root_mean_squared_error(y_te, predictions),
        }
    return results


def classification():
    x, y = make_classification(n_samples=650, weights=[.7, .3], random_state=SEED)
    x_tr, x_te, y_tr, y_te = train_test_split(x, y, stratify=y, random_state=SEED)
    results = {}
    models = (
        ("majority", DummyClassifier(strategy="most_frequent")),
        ("tree", DecisionTreeClassifier(max_depth=4, random_state=SEED)),
    )
    for name, model in models:
        predictions = model.fit(x_tr, y_tr).predict(x_te)
        results[name] = {
            "accuracy": accuracy_score(y_te, predictions),
            "balanced_accuracy": balanced_accuracy_score(y_te, predictions),
        }
    return results


def clustering(output):
    x, _ = make_blobs(n_samples=500, centers=3, n_features=5, random_state=SEED)
    reference = StandardScaler().fit_transform(x)
    pca = PCA(n_components=2)
    projection = pca.fit_transform(reference)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), layout="constrained",
                             sharex=True, sharey=True)
    results = {}
    for axis, (name, fit_space) in zip(axes, [
        ("Standardized features", reference), ("Two PCA components", projection),
    ]):
        labels = KMeans(n_clusters=3, n_init=10, random_state=SEED).fit_predict(fit_space)
        score = silhouette_score(reference, labels)
        results[name] = score
        for label, marker, color in [(0, "o", "#1d4ed8"), (1, "^", "#b45309"),
                                     (2, "s", "#047857")]:
            points = projection[labels == label]
            axis.scatter(points[:, 0], points[:, 1], s=15, marker=marker,
                         color=color, alpha=.7)
        axis.set(title=f"{name}\nShared-space silhouette = {score:.3f}", xlabel="PC 1")
    axes[0].set_ylabel("PC 2")
    fig.suptitle("K-means on synthetic data · both panels shown in PCA coordinates")
    fig.savefig(output / "clustering.png", dpi=140)
    plt.close(fig)
    return results


def anomaly_detection():
    rng = np.random.default_rng(SEED)
    direction = np.array([1., 1.]).reshape(1, 2)
    train = rng.normal(size=(500, 1)) @ direction + rng.normal(0, .15, (500, 2))
    normal = rng.normal(size=(200, 1)) @ direction + rng.normal(0, .15, (200, 2))
    anomalies = rng.normal(size=(25, 1)) @ direction + np.array([1., -1.])
    test = np.vstack((normal, anomalies))
    truth = np.r_[np.zeros(len(normal)), np.ones(len(anomalies))]
    pca = PCA(n_components=1).fit(train)
    reconstructed = pca.inverse_transform(pca.transform(test))
    error = np.square(test - reconstructed).mean(axis=1)
    return {
        "average_precision": average_precision_score(truth, error),
        "positive_prevalence": float(truth.mean()),
    }


def main():
    output = Path(__file__).resolve().parent / "results"
    output.mkdir(exist_ok=True)
    results = {
        "regression": regression(),
        "classification": classification(),
        "clustering_silhouette_in_shared_space": clustering(output),
        "pca_anomaly_detection": anomaly_detection(),
    }
    (output / "synthetic_metrics.json").write_text(
        json.dumps(results, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
