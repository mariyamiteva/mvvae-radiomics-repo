from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from .config import ExperimentConfig
from .data import load_aligned_dataset, make_train_test_split
from .models import MultiViewVAE, build_baseline_rf


@dataclass
class ModelResult:
    model_name: str
    accuracy: float
    auc: float
    best_params: dict[str, Any] | None = None


@dataclass
class ExperimentArtifacts:
    results: list[ModelResult]
    classification_reports: dict[str, dict[str, Any]]
    latent_train_shape: tuple[int, int]
    latent_test_shape: tuple[int, int]
    output_dir: str


RF_PARAM_GRID = {
    'n_estimators': [100, 200, 400],
    'max_depth': [None, 10, 20],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4],
    'max_features': ['sqrt', 'log2', None],
}

RF_LATENT_PARAM_GRID = {
    'n_estimators': [200, 400, 600],
    'max_depth': [None, 10, 20],
    'min_samples_split': [2, 5],
    'min_samples_leaf': [1, 2],
    'max_features': ['sqrt', 'log2'],
    'class_weight': [None, 'balanced'],
}


def set_global_seed(seed: int) -> None:
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    try:
        tf.config.experimental.enable_op_determinism()
    except Exception:
        pass


def evaluate_predictions(model_name: str, y_true: np.ndarray, y_pred: np.ndarray, y_proba: np.ndarray, best_params: dict | None = None):
    return ModelResult(
        model_name=model_name,
        accuracy=float(accuracy_score(y_true, y_pred)),
        auc=float(roc_auc_score(y_true, y_proba)),
        best_params=best_params,
    ), classification_report(y_true, y_pred, output_dict=True)


def run_experiment(config: ExperimentConfig) -> ExperimentArtifacts:
    set_global_seed(config.random_state)
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    bundle = load_aligned_dataset(config)
    split = make_train_test_split(bundle, config)

    x_train_concat = np.hstack([split.x_t1_train, split.x_flair_train])
    x_test_concat = np.hstack([split.x_t1_test, split.x_flair_test])

    results: list[ModelResult] = []
    reports: dict[str, dict[str, Any]] = {}

    baseline_rf = build_baseline_rf(config.random_state)
    baseline_rf.fit(x_train_concat, split.y_train)
    baseline_pred = baseline_rf.predict(x_test_concat)
    baseline_proba = baseline_rf.predict_proba(x_test_concat)[:, 1]
    result, report = evaluate_predictions('baseline_rf_early_fusion', split.y_test, baseline_pred, baseline_proba)
    results.append(result)
    reports[result.model_name] = report

    inner_cv = StratifiedKFold(n_splits=config.n_splits, shuffle=True, random_state=config.random_state)
    tuned_search = GridSearchCV(
        estimator=build_baseline_rf(config.random_state),
        param_grid=RF_PARAM_GRID,
        scoring='roc_auc',
        cv=inner_cv,
        n_jobs=-1,
        verbose=1,
    )
    tuned_search.fit(x_train_concat, split.y_train)
    tuned_rf = tuned_search.best_estimator_
    tuned_pred = tuned_rf.predict(x_test_concat)
    tuned_proba = tuned_rf.predict_proba(x_test_concat)[:, 1]
    result, report = evaluate_predictions(
        'tuned_rf_early_fusion',
        split.y_test,
        tuned_pred,
        tuned_proba,
        best_params=tuned_search.best_params_,
    )
    results.append(result)
    reports[result.model_name] = report

    vae = MultiViewVAE(
        input_dim_t1=split.x_t1_train.shape[1],
        input_dim_flair=split.x_flair_train.shape[1],
        latent_dim=config.latent_dim,
        beta=config.beta,
        name='multi_view_vae',
    )
    vae.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=config.learning_rate))
    _ = vae([
        tf.zeros((1, split.x_t1_train.shape[1]), dtype=tf.float32),
        tf.zeros((1, split.x_flair_train.shape[1]), dtype=tf.float32),
    ], training=False)

    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=config.patience_early_stop, restore_best_weights=True, verbose=1),
        tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=config.patience_reduce_lr, verbose=1),
    ]
    history = vae.fit(
        x=[split.x_t1_train, split.x_flair_train],
        y=None,
        epochs=config.epochs,
        batch_size=config.batch_size,
        validation_split=config.val_split,
        callbacks=callbacks,
        verbose=1,
    )

    z_train = vae.get_latent(
        tf.convert_to_tensor(split.x_t1_train, dtype=tf.float32),
        tf.convert_to_tensor(split.x_flair_train, dtype=tf.float32),
        use_mean=True,
    ).numpy()
    z_test = vae.get_latent(
        tf.convert_to_tensor(split.x_t1_test, dtype=tf.float32),
        tf.convert_to_tensor(split.x_flair_test, dtype=tf.float32),
        use_mean=True,
    ).numpy()

    latent_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=config.random_state)
    latent_search = GridSearchCV(
        estimator=build_baseline_rf(config.random_state),
        param_grid=RF_LATENT_PARAM_GRID,
        scoring='roc_auc',
        cv=latent_cv,
        n_jobs=-1,
        verbose=1,
    )
    latent_search.fit(z_train, split.y_train)
    latent_rf = latent_search.best_estimator_
    latent_pred = latent_rf.predict(z_test)
    latent_proba = latent_rf.predict_proba(z_test)[:, 1]
    result, report = evaluate_predictions(
        'tuned_rf_on_mvvae_latent',
        split.y_test,
        latent_pred,
        latent_proba,
        best_params=latent_search.best_params_,
    )
    results.append(result)
    reports[result.model_name] = report

    pd.DataFrame([asdict(r) for r in results]).to_csv(output_dir / 'results.csv', index=False)
    with (output_dir / 'classification_reports.json').open('w', encoding='utf-8') as f:
        json.dump(reports, f, indent=2)
    with (output_dir / 'config.json').open('w', encoding='utf-8') as f:
        json.dump(config.to_dict(), f, indent=2)
    pd.DataFrame(history.history).to_csv(output_dir / 'vae_history.csv', index=False)
    np.save(output_dir / 'z_train.npy', z_train)
    np.save(output_dir / 'z_test.npy', z_test)
    np.save(output_dir / 'y_test.npy', split.y_test)
    np.save(output_dir / 'latent_pred_proba.npy', latent_proba)

    return ExperimentArtifacts(
        results=results,
        classification_reports=reports,
        latent_train_shape=z_train.shape,
        latent_test_shape=z_test.shape,
        output_dir=str(output_dir),
    )
