from __future__ import annotations

import contextlib
from datetime import date
import os
from pathlib import Path
import socket
import sys

import altair as alt
import pandas as pd
import requests
import streamlit as st

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import repo_bootstrap  # noqa: E402

repo_bootstrap.ensure_src_on_path()

from nba_analytics_ml.config import Settings


st.set_page_config(page_title="NBA Analytics + ML", layout="wide")

settings = Settings()

st.title("NBA Analytics + ML")


def _guess_lan_ip() -> str | None:
    with contextlib.suppress(Exception):
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        if ip and not ip.startswith("127."):
            return ip
    return None


lan_ip = _guess_lan_ip()
default_api_url = os.environ.get("API_URL") or (f"http://{lan_ip}:8000" if lan_ip else "http://127.0.0.1:8000")
api_url = st.sidebar.text_input("API URL", value=default_api_url)


@st.cache_data
def _load_team_lookup(team_parquet_path: str) -> tuple[pd.DataFrame, dict[int, str], list[str]]:
    try:
        df = pd.read_parquet(Path(team_parquet_path))
    except Exception:
        return pd.DataFrame(), {}, []
    if "teamDisplayName" not in df.columns and {"teamCity", "teamName"}.issubset(df.columns):
        df["teamDisplayName"] = (df["teamCity"].astype(str).str.strip() + " " + df["teamName"].astype(str).str.strip()).str.strip()

    lookup: dict[int, str] = {}
    if {"teamId", "teamDisplayName"}.issubset(df.columns):
        uniq = df[["teamId", "teamDisplayName"]].dropna().drop_duplicates(subset=["teamId"]).copy()
        lookup = {int(r.teamId): str(r.teamDisplayName) for r in uniq.itertuples(index=False)}

    seasons: list[str] = []
    if "season" in df.columns:
        seasons = sorted([str(s) for s in df["season"].dropna().unique().tolist()])

    return df, lookup, seasons


team_df, team_lookup, available_seasons = _load_team_lookup(settings.team_reg_parquet)

default_season = available_seasons[-1] if available_seasons else "2024-25"
season_options = ["All seasons"] + (available_seasons or [default_season])
season = st.sidebar.selectbox(
    "Season",
    options=season_options,
    index=(1 + (len(available_seasons) - 1)) if available_seasons else 1,
)

season_single = (
    default_season
    if season == "All seasons"
    else season
)


@st.cache_data
def _build_team_season_summary(df: pd.DataFrame) -> pd.DataFrame:
    base = df.copy()
    needed = {"season", "teamDisplayName", "gameId"}
    if not needed.issubset(base.columns):
        return pd.DataFrame()

    sum_stats = [
        "points",
        "reboundsTotal",
        "assists",
        "turnovers",
        "steals",
        "blocks",
        "fieldGoalsMade",
        "fieldGoalsAttempted",
        "threePointersMade",
        "threePointersAttempted",
        "freeThrowsMade",
        "freeThrowsAttempted",
    ]
    sum_stats = [c for c in sum_stats if c in base.columns]

    out = (
        base.groupby(["season", "teamDisplayName"], as_index=False)
        .agg({"gameId": "nunique", **{c: "sum" for c in sum_stats}})
        .rename(columns={"gameId": "games"})
    )

    for c in sum_stats:
        out[f"{c}_per_game"] = out[c] / out["games"].clip(lower=1)

    # A few ratio/percent stats that are easier as averages
    avg_stats = [
        "fieldGoalsPercentage",
        "threePointersPercentage",
        "freeThrowsPercentage",
        "offensiveRating",
        "defensiveRating",
        "netRating",
        "pace",
        "trueShootingPercentage",
    ]
    avg_stats = [c for c in avg_stats if c in base.columns]
    if avg_stats:
        avgs = base.groupby(["season", "teamDisplayName"], as_index=False)[avg_stats].mean(numeric_only=True)
        out = out.merge(avgs, on=["season", "teamDisplayName"], how="left", validate="one_to_one")

    return out


@st.cache_data
def _build_player_season_summary(player_parquet_path: str) -> pd.DataFrame:
    try:
        df = pd.read_parquet(Path(player_parquet_path))
    except Exception:
        return pd.DataFrame()
    if {"teamCity", "teamName"}.issubset(df.columns) and "teamDisplayName" not in df.columns:
        df["teamDisplayName"] = (df["teamCity"].astype(str).str.strip() + " " + df["teamName"].astype(str).str.strip()).str.strip()

    needed = {"season", "personId", "firstName", "familyName", "gameId"}
    if not needed.issubset(df.columns):
        return pd.DataFrame()

    played = df.copy()
    if "minutes" in played.columns:
        played = played[played["minutes"].notna()]

    sum_stats = ["points", "reboundsTotal", "assists", "steals", "blocks", "turnovers"]
    sum_stats = [c for c in sum_stats if c in played.columns]

    group_cols = ["season", "personId", "firstName", "familyName"]
    if "teamDisplayName" in played.columns:
        group_cols.append("teamDisplayName")

    out = (
        played.groupby(group_cols, as_index=False)
        .agg({"gameId": "nunique", **{c: "sum" for c in sum_stats}})
        .rename(columns={"gameId": "games"})
    )

    for c in sum_stats:
        out[f"{c}_per_game"] = out[c] / out["games"].clip(lower=1)

    # Per-game/rate stats: these are already "rates" at the game level, so keep them as averages.
    avg_stats = [
        "fieldGoalsPercentage",
        "threePointersPercentage",
        "freeThrowsPercentage",
        "trueShootingPercentage",
        "effectiveFieldGoalPercentage",
        "offensiveRating",
        "defensiveRating",
        "netRating",
        "usageRate",
    ]
    avg_stats = [c for c in avg_stats if c in played.columns]
    if avg_stats:
        avgs = played.groupby(group_cols, as_index=False)[avg_stats].mean(numeric_only=True)
        out = out.merge(avgs, on=group_cols, how="left", validate="one_to_one")

    return out


team_season_summary = _build_team_season_summary(team_df)
player_season_summary = _build_player_season_summary(settings.player_reg_parquet)

teams_tab, players_tab, games_tab = st.tabs(["Teams", "Players", "Games Today (ML)"])

with teams_tab:
    st.subheader("Team Season Summary")
    if team_season_summary.empty:
        st.warning("Team season summary not available.")
    else:
        st.caption(f"Seasons in dataset: {', '.join(available_seasons)}")
        team_names = sorted(team_season_summary["teamDisplayName"].dropna().unique().tolist())
        team_filter = st.selectbox("Team", options=["All teams"] + team_names, index=0)

        show = team_season_summary.copy()
        if season != "All seasons" and "season" in show.columns:
            show = show[show["season"] == season]
        if team_filter != "All teams":
            show = show[show["teamDisplayName"] == team_filter]

        totals_cols = [
            "season",
            "teamDisplayName",
            "points",
            "reboundsTotal",
            "assists",
            "turnovers",
            "steals",
            "blocks",
            "fieldGoalsMade",
            "fieldGoalsAttempted",
            "threePointersMade",
            "threePointersAttempted",
            "freeThrowsMade",
            "freeThrowsAttempted",
        ]
        totals_cols = [c for c in totals_cols if c in show.columns]
        per_game_cols = [
            "season",
            "teamDisplayName",
            "points_per_game",
            "reboundsTotal_per_game",
            "assists_per_game",
            "turnovers_per_game",
            "steals_per_game",
            "blocks_per_game",
            "fieldGoalsPercentage",
            "threePointersPercentage",
            "freeThrowsPercentage",
            "offensiveRating",
            "defensiveRating",
            "netRating",
            "pace",
            "trueShootingPercentage",
        ]
        per_game_cols = [c for c in per_game_cols if c in show.columns]

        st.markdown("#### Totals")
        if totals_cols:
            st.dataframe(show[totals_cols].sort_values(["season", "teamDisplayName"]), use_container_width=True)
        else:
            st.info("No total stats available.")

        st.markdown("#### Per Game / Rates")
        if per_game_cols:
            st.dataframe(show[per_game_cols].sort_values(["season", "teamDisplayName"]), use_container_width=True)
        else:
            st.info("No per-game stats available.")

    st.subheader("Team Comparison")
    if not team_season_summary.empty:
        if season == "All seasons":
            st.caption(f"Comparison uses {season_single} (select a single season to change this).")
        team_names = sorted(team_season_summary["teamDisplayName"].dropna().unique().tolist())
        c1, c2 = st.columns(2)
        with c1:
            team_a = st.selectbox("Team A", options=team_names, index=0)
        with c2:
            team_b = st.selectbox("Team B", options=team_names, index=min(1, len(team_names) - 1))

        comp_base = team_season_summary[team_season_summary["season"] == season_single]
        metric_candidates = [c for c in ["points_per_game", "reboundsTotal_per_game", "assists_per_game", "turnovers_per_game", "netRating", "pace"] if c in comp_base.columns]
        metrics = st.multiselect("Metrics", options=metric_candidates, default=metric_candidates[:4])

        if metrics:
            a_row = comp_base[comp_base["teamDisplayName"] == team_a]
            b_row = comp_base[comp_base["teamDisplayName"] == team_b]
            if not a_row.empty and not b_row.empty:
                out = pd.concat([
                    a_row[["teamDisplayName", *metrics]].set_index("teamDisplayName"),
                    b_row[["teamDisplayName", *metrics]].set_index("teamDisplayName"),
                ])
                out.loc["Diff (A - B)"] = out.loc[team_a] - out.loc[team_b]
                st.dataframe(out.round(3), use_container_width=True)
            else:
                st.info("Not enough data to compare those teams for the selected season.")

    st.subheader("Interactive Team Trends")
    if "teamDisplayName" in team_df.columns:
        if season == "All seasons":
            st.caption(f"Trends use {season_single} (select a single season to change this).")
        team_names = sorted(team_df["teamDisplayName"].dropna().unique().tolist())
        trend_team = st.selectbox("Trend team", options=team_names, index=0)
        trend_metrics = [m for m in ["points", "reboundsTotal", "assists", "netRating", "pace", "trueShootingPercentage"] if m in team_df.columns]
        trend_metric = st.selectbox("Trend metric", options=trend_metrics, index=0)
        window = st.slider("Rolling window (games)", min_value=1, max_value=20, value=5)

        trend = team_df.copy()
        if "season" in trend.columns:
            trend = trend[trend["season"] == season_single]
        trend = trend[trend["teamDisplayName"] == trend_team]
        trend = trend.sort_values("gameId") if "gameId" in trend.columns else trend

        if trend.empty or trend_metric not in trend.columns:
            st.info("No trend data for that team/season.")
        else:
            y = (
                pd.to_numeric(trend[trend_metric], errors="coerce")
                .replace([float("inf"), float("-inf")], float("nan"))
                .astype(float)
            )
            if y.dropna().empty:
                st.info("No numeric values available for that metric.")
            else:
                rolled = y.rolling(window=window, min_periods=1).mean()
                chart = pd.DataFrame(
                    {
                        "Game #": range(1, len(rolled) + 1),
                        f"{trend_metric} (rolling {window})": rolled.to_numpy(),
                    }
                )
                chart = chart.replace([float("inf"), float("-inf")], float("nan")).dropna()
                if chart.empty:
                    st.info("No numeric values available for that metric.")
                else:
                    y_col = f"{trend_metric} (rolling {window})"
                    plot_df = chart.rename(columns={"Game #": "game_num", y_col: "value"})

                    x_max = int(plot_df["game_num"].max())
                    y_min = float(plot_df["value"].min())
                    y_max = float(plot_df["value"].max())
                    if y_min == y_max:
                        y_min -= 1.0
                        y_max += 1.0

                    base = alt.Chart(plot_df).encode(
                        x=alt.X("game_num:Q", title="Game #", scale=alt.Scale(domain=[1, x_max])),
                        y=alt.Y("value:Q", title=y_col, scale=alt.Scale(domain=[y_min, y_max])),
                        tooltip=[alt.Tooltip("game_num:Q", title="Game #"), alt.Tooltip("value:Q", title=y_col, format=".3f")],
                    )
                    st.altair_chart(base.mark_line(), use_container_width=True)


with players_tab:
    st.subheader("Player Season Summary")
    if player_season_summary.empty:
        st.warning("Player season summary not available.")
    else:
        team_filter_options = ["All teams"]
        if "teamDisplayName" in player_season_summary.columns:
            team_filter_options += sorted(player_season_summary["teamDisplayName"].dropna().unique().tolist())
        team_filter = st.selectbox("Team filter", options=team_filter_options, index=0)
        name_query = st.text_input("Search player", value="")
        min_games = st.slider("Minimum games played", min_value=1, max_value=82, value=10)

        show = player_season_summary.copy()
        if season != "All seasons" and "season" in show.columns:
            show = show[show["season"] == season]
        show = show[show["games"] >= min_games]

        if team_filter != "All teams" and "teamDisplayName" in show.columns:
            show = show[show["teamDisplayName"] == team_filter]

        if name_query.strip():
            q = name_query.strip().lower()
            full = (show["firstName"].astype(str) + " " + show["familyName"].astype(str)).str.lower()
            show = show[full.str.contains(q, na=False)]

        id_cols = [c for c in ["season", "teamDisplayName", "firstName", "familyName", "games"] if c in show.columns]
        totals_cols = id_cols + [c for c in ["points", "reboundsTotal", "assists", "steals", "blocks", "turnovers"] if c in show.columns]
        per_game_cols = [c for c in ["season", "teamDisplayName", "firstName", "familyName", "games"] if c in show.columns]
        per_game_cols += [c for c in ["points_per_game", "reboundsTotal_per_game", "assists_per_game", "steals_per_game", "blocks_per_game", "turnovers_per_game"] if c in show.columns]
        per_game_cols += [
            c
            for c in [
                "fieldGoalsPercentage",
                "threePointersPercentage",
                "freeThrowsPercentage",
                "trueShootingPercentage",
                "effectiveFieldGoalPercentage",
                "offensiveRating",
                "defensiveRating",
                "netRating",
                "usageRate",
            ]
            if c in show.columns
        ]

        st.markdown("#### Totals")
        if totals_cols:
            sort_col = "points" if "points" in totals_cols else totals_cols[-1]
            st.dataframe(show[totals_cols].sort_values(sort_col, ascending=False).head(50), use_container_width=True)
        else:
            st.info("No total stats available.")

        st.markdown("#### Per Game")
        if per_game_cols:
            sort_col = "points_per_game" if "points_per_game" in per_game_cols else per_game_cols[-1]
            st.dataframe(show[per_game_cols].sort_values(sort_col, ascending=False).head(50), use_container_width=True)
        else:
            st.info("No per-game stats available.")

        st.subheader("Player Leaderboard")
        stat_options = [
            ("Points per game", "points_per_game"),
            ("Rebounds per game", "reboundsTotal_per_game"),
            ("Assists per game", "assists_per_game"),
            ("Steals per game", "steals_per_game"),
            ("Blocks per game", "blocks_per_game"),
            ("Net rating", "netRating"),
            ("Offensive rating", "offensiveRating"),
            ("Defensive rating", "defensiveRating"),
            ("True shooting %", "trueShootingPercentage"),
        ]

        stat_label, stat_col = st.selectbox("Metric", options=stat_options, format_func=lambda x: x[0], index=0)
        lb = player_season_summary.copy()
        if season != "All seasons" and "season" in lb.columns:
            lb = lb[lb["season"] == season]
        lb = lb[lb["games"] >= min_games]
        if team_filter != "All teams" and "teamDisplayName" in lb.columns:
            lb = lb[lb["teamDisplayName"] == team_filter]

        if stat_col in lb.columns:
            lb = lb.sort_values(stat_col, ascending=False).head(25)
            cols = [c for c in ["season", "firstName", "familyName", "teamDisplayName", "games", stat_col] if c in lb.columns]
            st.dataframe(lb[cols].rename(columns={stat_col: stat_label}), use_container_width=True)


with games_tab:
    st.subheader("Predict Win Probability")

    if season == "All seasons":
        st.caption(f"Predictions use {season_single} (select a single season to change this).")

    st.caption(
        "Uses the trained model via FastAPI and season-to-date team snapshots. "
        "For each team, the features come from all games played earlier in the same season."
    )

    cache_dir = Path(settings.schedule_cache_dir)
    today_path = cache_dir / f"games_{date.today().isoformat()}.parquet"
    if today_path.exists():
        st.write(f"Using cached schedule: {today_path}")
        games_today = pd.read_parquet(today_path)
        if games_today.empty:
            st.info("No games found in today’s cache.")
        else:
            rows = []
            for _, g in games_today.iterrows():
                home_id = int(g["home_team_id"])
                away_id = int(g["away_team_id"])

                home_name = team_lookup.get(home_id, str(home_id))
                away_name = team_lookup.get(away_id, str(away_id))

                try:
                    resp = requests.post(
                        f"{api_url}/predict",
                        json={"season": season_single, "team_id": home_id, "opp_team_id": away_id},
                        timeout=30,
                    )
                    if resp.status_code == 200:
                        p_home = float(resp.json()["win_probability"])
                    else:
                        p_home = float("nan")
                except Exception:
                    p_home = float("nan")

                rows.append(
                    {
                        "game_id": g.get("GAME_ID") if "GAME_ID" in games_today.columns else g.get("game_id"),
                        "home_team": home_name,
                        "away_team": away_name,
                        "home_team_id": home_id,
                        "away_team_id": away_id,
                        "home_win_pct": None if pd.isna(p_home) else round(100 * p_home, 1),
                        "away_win_pct": None if pd.isna(p_home) else round(100 * (1 - p_home), 1),
                    }
                )

            out = pd.DataFrame(rows)
            out["matchup"] = out["away_team"].astype(str) + " @ " + out["home_team"].astype(str)
            out = out[["game_id", "matchup", "home_win_pct", "away_win_pct"]]
            st.dataframe(out, use_container_width=True)
    else:
        st.warning(
            "Today’s schedule cache is missing. Run `uv run python scripts/cache_schedule.py` first."
        )

    col1, col2 = st.columns(2)
    with col1:
        team_options = sorted([(name, tid) for tid, name in team_lookup.items()], key=lambda x: x[0])
        default_team_id = 1610612747
        default_team_idx = next((i for i, (_, tid) in enumerate(team_options) if tid == default_team_id), 0)
        team_label = st.selectbox("Team", options=team_options, format_func=lambda x: x[0], index=default_team_idx)
    with col2:
        default_opp_id = 1610612738
        default_opp_idx = next((i for i, (_, tid) in enumerate(team_options) if tid == default_opp_id), 0)
        opp_label = st.selectbox("Opponent", options=team_options, format_func=lambda x: x[0], index=default_opp_idx)

    if st.button("Predict"):
        try:
            _, team_id = team_label
            _, opp_team_id = opp_label
            resp = requests.post(
                f"{api_url}/predict",
                json={"season": season_single, "team_id": int(team_id), "opp_team_id": int(opp_team_id)},
                timeout=30,
            )
            if resp.status_code != 200:
                st.error(f"API error {resp.status_code}: {resp.text}")
            else:
                data = resp.json()
                st.metric("Win Probability", f"{100*data['win_probability']:.1f}%")
        except Exception as e:
            st.error(str(e))
