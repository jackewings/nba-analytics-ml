from __future__ import annotations

import sys

import pandas as pd
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import repo_bootstrap  # noqa: E402

repo_bootstrap.ensure_src_on_path()

from nba_analytics_ml.config import Settings
from nba_analytics_ml.data.io import read_parquet, write_parquet
from nba_analytics_ml.features.dataset import build_matchup_dataset
from nba_analytics_ml.features.team_season_to_date import build_team_s2d_features


def main() -> None:
    settings = Settings()

    team_reg = read_parquet(settings.team_reg_parquet)

    team_s2d = build_team_s2d_features(team_reg)
    write_parquet(team_s2d, settings.team_s2d_parquet)
    print(f"Wrote team season-to-date table: {settings.team_s2d_parquet}")

    result = build_matchup_dataset(team_reg)

    out_path = settings.feature_dataset_parquet
    write_parquet(result.dataset, out_path)

    print(f"Wrote modeling dataset: {out_path}")
    print(f"Rows: {len(result.dataset):,}")
    print(f"Features: {len(result.feature_cols)}")


if __name__ == "__main__":
    main()
