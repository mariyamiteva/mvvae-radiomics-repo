from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from radiomics_mgmt.config import load_config, ExperimentConfig
from radiomics_mgmt.training import run_experiment


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Run MGMT radiomics experiment.')
    parser.add_argument('--config', type=str, default=None, help='Optional path to JSON config.')
    parser.add_argument('--t1-path', type=str, default=None)
    parser.add_argument('--flair-path', type=str, default=None)
    parser.add_argument('--clinical-path', type=str, default=None)
    parser.add_argument('--output-dir', type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config) if args.config else ExperimentConfig()
    if args.t1_path:
        config.t1_path = args.t1_path
    if args.flair_path:
        config.flair_path = args.flair_path
    if args.clinical_path:
        config.clinical_path = args.clinical_path
    if args.output_dir:
        config.output_dir = args.output_dir

    artifacts = run_experiment(config)
    print('Finished experiment.')
    for result in artifacts.results:
        print(f"{result.model_name}: accuracy={result.accuracy:.3f}, auc={result.auc:.3f}")
    print(f"Outputs written to: {artifacts.output_dir}")


if __name__ == '__main__':
    main()
