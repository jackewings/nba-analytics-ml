from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class FeatureSpec:
    stat_cols: list[str]
    windows: tuple[int, ...] = (5, 10)


_ID_COLS_DEFAULT = {
    "gameId",
    "GAME_ID",
    "teamId",
    "TEAM_ID",
    "season",
    "SEASON",
    "win",
    "WIN",
}


def infer_sort_cols(df: pd.DataFrame) -> list[str]:
    # Prefer real dates if present; fall back to gameId ordering.
    for date_col in [
        "gameDate",
        "game_date",
        "GAME_DATE",
        "GAME_DATE_EST",
        "gameDateEst",
        "date",
    ]:
        if date_col in df.columns:
            return [date_col, "gameId"] if "gameId" in df.columns else [date_col]

    # gameId is often monotonically increasing within a season.
    if "gameId" in df.columns:
        return ["gameId"]
    if "GAME_ID" in df.columns:
        return ["GAME_ID"]

    raise ValueError("Cannot infer a sort column; add a game date column or gameId.")


def infer_stat_cols(df: pd.DataFrame) -> list[str]:
    numeric_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    stat_cols: list[str] = []
    for c in numeric_cols:
        if c in _ID_COLS_DEFAULT:
            continue
        if c.endswith("_opp") or c.endswith("_diff"):
            continue
        stat_cols.append(c)
    return stat_cols


def build_team_s2d_features(
    team_games: pd.DataFrame,
    *,
    season_col: str = "season",
    team_id_col: str = "teamId",
    game_id_col: str = "gameId",
    feature_spec: FeatureSpec | None = None,
) -> pd.DataFrame:
    """Compute season-to-date features for each team/game row.

    - Uses only games earlier in the same season via shift(1)
    - Returns a DataFrame keyed by (season, gameId, teamId)
    """

    df = team_games.copy()

    if feature_spec is None:
        feature_spec = FeatureSpec(stat_cols=infer_stat_cols(df))

    sort_cols = infer_sort_cols(df)
    df = df.sort_values([season_col, team_id_col, *sort_cols])

    grp = df.groupby([season_col, team_id_col], sort=False)

    keys = df[[season_col, game_id_col, team_id_col]].copy()
    feat: dict[str, pd.Series] = {}

    for col in feature_spec.stat_cols:
        # Pre-game features (no leakage): shift(1)
        feat[f"s2d_{col}_mean"] = (
            grp[col]
            .apply(lambda s: s.shift(1).expanding().mean())
            .reset_index(level=[0, 1], drop=True)
        )

        for w in feature_spec.windows:
            feat[f"s2d_{col}_rolling{w}_mean"] = (
                grp[col]
                .apply(lambda s: s.shift(1).rolling(window=w, min_periods=1).mean())
                .reset_index(level=[0, 1], drop=True)
            )

        # Post-game features (inclusive): useful for predicting the *next* game
        feat[f"s2d_post_{col}_mean"] = (
            grp[col]
            .apply(lambda s: s.expanding().mean())
            .reset_index(level=[0, 1], drop=True)
        )
        for w in feature_spec.windows:
            feat[f"s2d_post_{col}_rolling{w}_mean"] = (
                grp[col]
                .apply(lambda s: s.rolling(window=w, min_periods=1).mean())
                .reset_index(level=[0, 1], drop=True)
            )

    feat_df = pd.DataFrame(feat)
    return pd.concat([keys.reset_index(drop=True), feat_df.reset_index(drop=True)], axis=1)


def latest_team_snapshot(
    s2d_features: pd.DataFrame,
    *,
    season: str,
    team_id: int,
    season_col: str = "season",
    team_id_col: str = "teamId",
    sort_col: str | None = None,
) -> pd.Series:
    """Return the most recent season-to-date feature row for a team."""

    df = s2d_features
    df = df[(df[season_col] == season) & (df[team_id_col] == team_id)]
    if df.empty:
        raise ValueError(f"No features found for season={season}, team_id={team_id}")

    if sort_col and sort_col in df.columns:
        df = df.sort_values(sort_col)
    else:
        # fall back to gameId
        game_id_col = "gameId" if "gameId" in df.columns else "GAME_ID"
        df = df.sort_values(game_id_col)

    return df.iloc[-1]
