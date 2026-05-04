from __future__ import annotations

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    mlflow_tracking_uri: str = Field(default="mlruns", alias="MLFLOW_TRACKING_URI")
    mlflow_experiment_name: str = Field(default="nba-win-prob", alias="MLFLOW_EXPERIMENT_NAME")
    model_uri: str | None = Field(default=None, alias="MODEL_URI")

    team_reg_parquet: str = Field(default="data/processed/app/team/team_all_reg.parquet", alias="TEAM_REG_PARQUET")
    team_post_parquet: str = Field(default="data/processed/app/team/team_all_post.parquet", alias="TEAM_POST_PARQUET")

    player_reg_parquet: str = Field(
        default="data/processed/app/player/player_all_reg.parquet", alias="PLAYER_REG_PARQUET"
    )
    player_post_parquet: str = Field(
        default="data/processed/app/player/player_all_post.parquet", alias="PLAYER_POST_PARQUET"
    )

    feature_dataset_parquet: str = Field(
        default="data/processed/modeling/team_matchup_s2d_reg.parquet",
        alias="FEATURE_DATASET_PARQUET",
    )

    team_s2d_parquet: str = Field(
        default="data/processed/modeling/team_s2d_reg.parquet",
        alias="TEAM_S2D_PARQUET",
    )

    schedule_cache_dir: str = Field(default="data/processed/app/schedule", alias="SCHEDULE_CACHE_DIR")

    def path(self, value: str) -> Path:
        return Path(value)
