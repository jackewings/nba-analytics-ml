from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from nba_analytics_ml.features.team_season_to_date import FeatureSpec, build_team_s2d_features


@dataclass(frozen=True)
class DatasetBuildResult:
    dataset: pd.DataFrame
    feature_cols: list[str]


def build_matchup_dataset(
    team_games: pd.DataFrame,
    *,
    season_col: str = "season",
    team_id_col: str = "teamId",
    opp_team_id_col: str = "teamId_opp",
    game_id_col: str = "gameId",
    target_col: str = "win",
    feature_spec: FeatureSpec | None = None,
) -> DatasetBuildResult:
    """Build modeling dataset with team + opponent season-to-date features.

    Assumptions:
    - One row per team per game
    - `opp_team_id_col` exists on each row
    - `target_col` is present (win/loss for that team)

    Returns dataset where each row is a team-game with:
    - `team_*` season-to-date features computed from prior games
    - `opp_*` season-to-date features computed from opponent prior games
    """

    if feature_spec is None:
        feature_spec = FeatureSpec(stat_cols=[])

    base = team_games.copy()

    s2d = build_team_s2d_features(
        base,
        season_col=season_col,
        team_id_col=team_id_col,
        game_id_col=game_id_col,
        feature_spec=feature_spec if feature_spec.stat_cols else None,
    )

    # Merge team features
    merged = base.merge(
        s2d,
        on=[season_col, game_id_col, team_id_col],
        how="left",
        validate="one_to_one",
    )

    # Training features must be pre-game only (no leakage): exclude s2d_post_* columns
    s2d_cols = [
        c
        for c in s2d.columns
        if c not in {season_col, game_id_col, team_id_col} and not c.startswith("s2d_post_")
    ]
    team_feature_cols = [f"team_{c}" for c in s2d_cols]
    merged = merged.rename(columns={c: f"team_{c}" for c in s2d_cols})

    # Build opponent lookup from s2d (same features, keyed by opponent teamId)
    opp_lookup = s2d.rename(columns={team_id_col: opp_team_id_col})
    opp_lookup_cols = [
        c
        for c in opp_lookup.columns
        if c not in {season_col, game_id_col, opp_team_id_col} and not c.startswith("s2d_post_")
    ]

    merged = merged.merge(
        opp_lookup[[season_col, game_id_col, opp_team_id_col, *opp_lookup_cols]],
        on=[season_col, game_id_col, opp_team_id_col],
        how="left",
        validate="many_to_one",
        suffixes=("", ""),
    )

    merged = merged.rename(columns={c: f"opp_{c}" for c in opp_lookup_cols})
    opp_feature_cols = [f"opp_{c}" for c in opp_lookup_cols]

    feature_cols = team_feature_cols + opp_feature_cols

    # Drop rows where we don't have prior-game history (first game of season etc.)
    merged = merged.dropna(subset=feature_cols + [target_col])

    return DatasetBuildResult(dataset=merged, feature_cols=feature_cols)
