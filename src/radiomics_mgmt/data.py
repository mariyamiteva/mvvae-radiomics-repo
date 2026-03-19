from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .config import ExperimentConfig
from .features import map_mgmt_labels, PerModalityPreprocessor


@dataclass
class DatasetBundle:
    ids: list[str]
    x_t1: np.ndarray
    x_flair: np.ndarray
    y: np.ndarray
    feature_names_t1: list[str]
    feature_names_flair: list[str]


@dataclass
class SplitBundle:
    x_t1_train: np.ndarray
    x_t1_test: np.ndarray
    x_flair_train: np.ndarray
    x_flair_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    train_ids: list[str]
    test_ids: list[str]
    preprocessor: PerModalityPreprocessor


def _read_csv(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f'Missing file: {path}')
    return pd.read_csv(path)


def load_aligned_dataset(config: ExperimentConfig) -> DatasetBundle:
    df_t1 = _read_csv(config.t1_path)
    df_flair = _read_csv(config.flair_path)
    df_clin = _read_csv(config.clinical_path)

    df_clin = df_clin.copy()
    df_clin[config.label_col] = map_mgmt_labels(df_clin[config.label_col])
    df_clin = df_clin.dropna(subset=[config.label_col]).copy()
    df_clin[config.label_col] = df_clin[config.label_col].astype(int)

    ids_t1 = set(df_t1[config.id_col_imaging])
    ids_flair = set(df_flair[config.id_col_imaging])
    ids_clin = set(df_clin[config.id_col_clinical])
    common_ids = sorted(ids_t1 & ids_flair & ids_clin)
    if not common_ids:
        raise ValueError('No overlapping patients between T1Gd, FLAIR, and clinical tables.')

    df_t1 = df_t1[df_t1[config.id_col_imaging].isin(common_ids)].set_index(config.id_col_imaging).loc[common_ids]
    df_flair = df_flair[df_flair[config.id_col_imaging].isin(common_ids)].set_index(config.id_col_imaging).loc[common_ids]
    df_clin = df_clin[df_clin[config.id_col_clinical].isin(common_ids)].set_index(config.id_col_clinical).loc[common_ids]

    numeric_t1 = df_t1.select_dtypes(include=[np.number]).replace([np.inf, -np.inf], np.nan)
    numeric_flair = df_flair.select_dtypes(include=[np.number]).replace([np.inf, -np.inf], np.nan)

    empty_t1 = numeric_t1.columns[numeric_t1.isna().all()].tolist()
    empty_flair = numeric_flair.columns[numeric_flair.isna().all()].tolist()
    numeric_t1 = numeric_t1.drop(columns=empty_t1)
    numeric_flair = numeric_flair.drop(columns=empty_flair)

    x_t1 = numeric_t1.to_numpy(dtype=float)
    x_flair = numeric_flair.to_numpy(dtype=float)
    y = df_clin[config.label_col].to_numpy(dtype=int)

    return DatasetBundle(
        ids=common_ids,
        x_t1=x_t1,
        x_flair=x_flair,
        y=y,
        feature_names_t1=numeric_t1.columns.tolist(),
        feature_names_flair=numeric_flair.columns.tolist(),
    )


def make_train_test_split(bundle: DatasetBundle, config: ExperimentConfig) -> SplitBundle:
    (
        x_t1_train,
        x_t1_test,
        x_flair_train,
        x_flair_test,
        y_train,
        y_test,
        ids_train,
        ids_test,
    ) = train_test_split(
        bundle.x_t1,
        bundle.x_flair,
        bundle.y,
        bundle.ids,
        test_size=config.test_size,
        random_state=config.random_state,
        stratify=bundle.y,
    )

    preprocessor = PerModalityPreprocessor()
    x_t1_train_sc, x_flair_train_sc = preprocessor.fit_transform(x_t1_train, x_flair_train)
    x_t1_test_sc, x_flair_test_sc = preprocessor.transform(x_t1_test, x_flair_test)

    return SplitBundle(
        x_t1_train=x_t1_train_sc,
        x_t1_test=x_t1_test_sc,
        x_flair_train=x_flair_train_sc,
        x_flair_test=x_flair_test_sc,
        y_train=y_train,
        y_test=y_test,
        train_ids=list(ids_train),
        test_ids=list(ids_test),
        preprocessor=preprocessor,
    )
