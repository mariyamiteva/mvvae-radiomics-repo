from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler


MGMT_MAP = {
    'Methylated': 1,
    'Unmethylated': 0,
    'Meth': 1,
    'Unmeth': 0,
}


class PerModalityPreprocessor:
    """Fits imputation + scaling independently for each modality."""

    def __init__(self) -> None:
        self.imputer_t1 = SimpleImputer(strategy='median')
        self.imputer_flair = SimpleImputer(strategy='median')
        self.scaler_t1 = StandardScaler()
        self.scaler_flair = StandardScaler()

    def fit_transform(self, x_t1: np.ndarray, x_flair: np.ndarray):
        x_t1_imp = self.imputer_t1.fit_transform(x_t1)
        x_flair_imp = self.imputer_flair.fit_transform(x_flair)
        return (
            self.scaler_t1.fit_transform(x_t1_imp),
            self.scaler_flair.fit_transform(x_flair_imp),
        )

    def transform(self, x_t1: np.ndarray, x_flair: np.ndarray):
        x_t1_imp = self.imputer_t1.transform(x_t1)
        x_flair_imp = self.imputer_flair.transform(x_flair)
        return (
            self.scaler_t1.transform(x_t1_imp),
            self.scaler_flair.transform(x_flair_imp),
        )


def map_mgmt_labels(series: pd.Series) -> pd.Series:
    return series.map(MGMT_MAP)
