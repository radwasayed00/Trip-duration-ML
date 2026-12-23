"""Run: python verify_features.py NYC_Prepared_Data_300K.zip"""
import argparse
import io
import tempfile
import zipfile
from pathlib import Path

import joblib
import numpy as np
from scipy import sparse
from sklearn.model_selection import GridSearchCV
from sklearn.tree import DecisionTreeRegressor

from features import (
    FoldSafePreprocessor, build_pipeline, load_development_data, make_folds,
    _seconds, _traffic_keys, WEEK_SECONDS,
)


def equal_sparse(a, b, tol=1e-5):
    assert a.shape == b.shape
    delta = (a - b).tocsr()
    max_diff = float(np.max(np.abs(delta.data))) if delta.nnz else 0.0
    assert max_diff <= tol, f"Matrix deviation: {max_diff}"
    return max_diff


def verify(path):
    d = load_development_data(path)
    print("PASS: Original rows, dates, target, 64 feature names and disjoint IDs.", flush=True)
    full = FoldSafePreprocessor().fit(d.inputs_train, d.y_train)
    assert full.get_feature_names_out().tolist() == d.feature_names
    fit_matrix = full.transform(d.inputs_train)
    val_matrix = full.transform(d.inputs_val)
    with zipfile.ZipFile(path) as z:
        a = sparse.load_npz(io.BytesIO(z.read("X_train.npz"))).tocsr()
        b = sparse.load_npz(io.BytesIO(z.read("X_val.npz"))).tocsr()
        with np.load(io.BytesIO(z.read("traffic_history.npz"))) as history:
            np.testing.assert_array_equal(full.weekly_[:len(history["weekly"])], history["weekly"])
            np.testing.assert_array_equal(full.frozen_, history["frozen"])
    train_delta = equal_sparse(fit_matrix, a)
    val_delta = equal_sparse(val_matrix, b)
    print(f"PASS: Full train and May parity: shapes {fit_matrix.shape}, {val_matrix.shape}; "
          f"max absolute differences {train_delta:.3g}, {val_delta:.3g}.", flush=True)
    del fit_matrix, val_matrix, a, b

    folds = make_folds(d.inputs_train, d.y_train)
    for i, (train, val) in enumerate(folds, 1):
        X_a, X_b = d.inputs_train.iloc[train], d.inputs_train.iloc[val]
        prep = FoldSafePreprocessor()
        A = prep.fit_transform(X_a, d.y_train[train])
        B = prep.transform(X_b)
        assert prep.train_rows_ == len(train)
        assert A.shape[0] == len(train) and B.shape[0] == len(val)
        assert A.shape[1] == B.shape[1]
        assert np.isfinite(A.data).all() and np.isfinite(B.data).all()
        assert prep.last_completion_ < _seconds(X_b).min()
        raw_val = prep.raw_features(X_b)
        np.testing.assert_array_equal(raw_val.traffic_kmh.to_numpy(),
                                      prep.frozen_[_traffic_keys(X_b)])
        np.testing.assert_allclose(prep.weekly_[0], 12.0)
        print(f"PASS: Fold {i}: {len(train):,} train / {len(val):,} validation; "
              f"{A.shape[1]} fold-fitted features; frozen history and temporal gap.",
              flush=True)
        del A, B, prep, raw_val

    clock = _seconds(d.inputs_train)
    y_changed = d.y_train.copy()
    later = clock >= 2 * WEEK_SECONDS
    y_changed[later] = 600
    altered = FoldSafePreprocessor().fit(d.inputs_train, y_changed)
    np.testing.assert_array_equal(full.weekly_[:3], altered.weekly_[:3])
    early = d.inputs_train.iloc[np.flatnonzero(clock < 3 * WEEK_SECONDS)]
    original_history = full.raw_features(early)[["traffic_kmh", "traffic_eta_log"]]
    changed_history = altered.raw_features(early)[["traffic_kmh", "traffic_eta_log"]]
    np.testing.assert_array_equal(original_history.to_numpy(), changed_history.to_numpy())
    assert not np.array_equal(full.frozen_, altered.frozen_)
    print("PASS: Changing future durations cannot change earlier raw historical traffic features.",
          flush=True)

    for invalid in (d.inputs_train.iloc[:100].assign(trip_duration=1), d.inputs_val.iloc[:100]):
        try:
            FoldSafePreprocessor().fit(invalid, np.full(len(invalid), 600))
        except ValueError:
            pass
        else:
            raise AssertionError("Forbidden outcome column or May fit accepted.")
    print("PASS: Target-as-feature and May fitting are rejected.", flush=True)

    # Deterministic chronological screening sample to test the sklearn API,
    # not an official model score or a claim about the best hyperparameters.
    rng = np.random.default_rng(42)
    idx = np.sort(rng.choice(len(d.y_train), size=12_000, replace=False))
    X = d.inputs_train.iloc[idx]
    y = d.y_train[idx]
    search = GridSearchCV(
        build_pipeline(DecisionTreeRegressor(random_state=42)),
        {"model__max_depth": [5, 8]},
        scoring="neg_root_mean_squared_error",
        cv=make_folds(X, y),
        return_train_score=True,
        refit=True,
        n_jobs=1,
        error_score="raise",
    ).fit(X, y)
    assert np.isfinite(search.best_score_)
    val_sample = d.inputs_val.iloc[:100]
    prediction = search.best_estimator_.predict(val_sample)
    assert len(prediction) == len(val_sample) and np.isfinite(prediction).all()
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "pipeline.joblib"
        joblib.dump(search.best_estimator_, p)
        np.testing.assert_array_equal(prediction, joblib.load(p).predict(val_sample))
    print("PASS: GridSearchCV clones, fits and scores the pipeline; saved reload parity.", flush=True)
    print("ALL CHECKS PASSED. June was not read. No final model performance claimed.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", nargs="?", default="NYC_Prepared_Data_300K.zip")
    verify(parser.parse_args().archive)
