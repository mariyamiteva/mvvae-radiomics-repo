from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
import json


@dataclass
class ExperimentConfig:
    random_state: int = 42
    test_size: float = 0.20
    n_splits: int = 5

    latent_dim: int = 6
    beta: float = 0.3
    epochs: int = 200
    batch_size: int = 16
    val_split: float = 0.2
    learning_rate: float = 1e-3
    patience_early_stop: int = 20
    patience_reduce_lr: int = 10

    id_col_imaging: str = 'SubjectID'
    id_col_clinical: str = 'ID'
    label_col: str = 'MGMT'

    t1_path: str = 'data/raw/Radiomic_Features_CaPTk_automaticsegm_T1GD_NC.csv'
    flair_path: str = 'data/raw/Radiomic_Features_CaPTk_automaticsegm_FLAIR_NC.csv'
    clinical_path: str = 'data/raw/UPENN-GBM_clinical_info_v2.1.csv'
    output_dir: str = 'artifacts'

    def to_dict(self) -> dict:
        return asdict(self)

    def save_json(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding='utf-8')


def load_config(path: str | Path | None = None) -> ExperimentConfig:
    if path is None:
        return ExperimentConfig()
    raw = json.loads(Path(path).read_text(encoding='utf-8'))
    return ExperimentConfig(**raw)
