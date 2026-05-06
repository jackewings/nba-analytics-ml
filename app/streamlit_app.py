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
import time

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import repo_bootstrap  # noqa: E402

repo_bootstrap.ensure_src_on_path()

from nba_analytics_ml.config import Settings


st.set_page_config(page_title="NBA Analytics + ML", layout="wide")

settings = Settings()

st.title("NBA Analytics + ML")


PRETTY_COLS: dict[str, str] = {
    "season": "Season",
    "games": "GP",
    "teamDisplayName": "Team",
    "team_id": "Team ID",
    "opp_team_id": "Opp ID",
    "game_id": "Game ID",
    "matchup": "Matchup",
    "home_win_pct": "Home Win %",
    "away_win_pct": "Away Win %",
    "points": "PTS",
    "reboundsTotal": "REB",
    "assists": "AST",
    "turnovers": "TOV",
    "steals": "STL",
    "blocks": "BLK",
    "fieldGoalsMade": "FGM",
    "fieldGoalsAttempted": "FGA",
    "fieldGoalsPercentage": "FG%",
    "threePointersMade": "3PM",
    "threePointersAttempted": "3PA",
    "threePointersPercentage": "3P%",
    "freeThrowsMade": "FTM",
    "freeThrowsAttempted": "FTA",
    "freeThrowsPercentage": "FT%",
    "pace": "PACE",
    "offensiveRating": "ORtg",
    "defensiveRating": "DRtg",
    "netRating": "NetRtg",
    "trueShootingPercentage": "TS%",
    "effectiveFieldGoalPercentage": "eFG%",
    "usageRate": "USG%",
    "points_per_game": "PTS/G",
    "reboundsTotal_per_game": "REB/G",
    "assists_per_game": "AST/G",
    "turnovers_per_game": "TOV/G",
    "steals_per_game": "STL/G",
    "blocks_per_game": "BLK/G",
    "fieldGoalsMade_per_game": "FGM/G",
    "fieldGoalsAttempted_per_game": "FGA/G",
    "threePointersMade_per_game": "3PM/G",
    "threePointersAttempted_per_game": "3PA/G",
    "freeThrowsMade_per_game": "FTM/G",
    "freeThrowsAttempted_per_game": "FTA/G",
}


def _pretty(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    return df.rename(columns={c: PRETTY_COLS.get(c, c) for c in df.columns})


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


def _predict_endpoint(url: str) -> str:
    base = (url or "").strip()
    base = base.rstrip("/")
    if base.endswith("/predict"):
        return base
    return f"{base}/predict"


predict_url = _predict_endpoint(api_url)


def _post_predict(payload: dict, *, timeout_s: int = 90, retries: int = 2) -> tuple[float | None, str | None]:
    last_err: str | None = None
    for attempt in range(1, retries + 1):
        try:
            resp = requests.post(predict_url, json=payload, timeout=timeout_s)
            if resp.status_code != 200:
                last_err = f"API {resp.status_code}: {resp.text[:500]}"
            else:
                data = resp.json()
                if "win_probability" not in data:
                    last_err = f"API response missing win_probability: {str(data)[:500]}"
                else:
                    return float(data["win_probability"]), None
        except Exception as e:  # noqa: BLE001
            last_err = str(e)

        if attempt < retries:
            time.sleep(0.6 * attempt)

    return None, last_err


@st.cache_data(ttl=60 * 60)
def _fetch_scoreboard(game_date_iso: str) -> pd.DataFrame:
    game_date = date.fromisoformat(game_date_iso)

    # Prefer v3; fall back to v2.
    try:
        from nba_api.stats.endpoints import scoreboardv3

        sb3 = scoreboardv3.ScoreboardV3(game_date=game_date.strftime("%m/%d/%Y"))
        d = sb3.get_dict()
        games = d.get("scoreboard", {}).get("games", [])
        out = pd.DataFrame(
            [
                {
                    "game_id": g.get("gameId"),
                    "home_team_id": g.get("homeTeam", {}).get("teamId"),
                    "away_team_id": g.get("awayTeam", {}).get("teamId"),
                    "game_date": game_date,
                }
                for g in games
            ]
        )
        if not out.empty:
            out["game_id"] = out["game_id"].astype(str)
            out["home_team_id"] = out["home_team_id"].astype(int)
            out["away_team_id"] = out["away_team_id"].astype(int)
        return out
    except Exception:
        from nba_api.stats.endpoints import scoreboardv2

        sb2 = scoreboardv2.ScoreboardV2(game_date=game_date.strftime("%m/%d/%Y"))
        games = sb2.game_header.get_data_frame()
        if games.empty:
            return pd.DataFrame(columns=["game_id", "home_team_id", "away_team_id", "game_date"])

        out = games[["GAME_ID", "GAME_DATE_EST", "HOME_TEAM_ID", "VISITOR_TEAM_ID"]].copy()
        out = out.rename(
            columns={
                "GAME_ID": "game_id",
                "HOME_TEAM_ID": "home_team_id",
                "VISITOR_TEAM_ID": "away_team_id",
            }
        )
        out["game_date"] = pd.to_datetime(out["GAME_DATE_EST"]).dt.date
        out = out.drop(columns=["GAME_DATE_EST"])
        out["game_id"] = out["game_id"].astype(str)
        out["home_team_id"] = out["home_team_id"].astype(int)
        out["away_team_id"] = out["away_team_id"].astype(int)
        return out


def _load_or_fetch_today_games(today_path: Path) -> tuple[pd.DataFrame, str | None]:
    if today_path.exists():
        return pd.read_parquet(today_path), None

    try:
        games_today = _fetch_scoreboard(date.today().isoformat())
        today_path.parent.mkdir(parents=True, exist_ok=True)
        games_today.to_parquet(today_path, index=False)
        return games_today, "Schedule cache was missing; fetched live from nba_api and cached it."
    except Exception as e:  # noqa: BLE001
        return pd.DataFrame(), f"Schedule cache missing and live fetch failed: {e}"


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
            pretty = _pretty(show[totals_cols])
            sort_cols = [c for c in ["Season", "Team"] if c in pretty.columns]
            if sort_cols:
                pretty = pretty.sort_values(sort_cols)
            st.dataframe(pretty, use_container_width=True)
        else:
            st.info("No total stats available.")

        st.markdown("#### Per Game / Rates")
        if per_game_cols:
            pretty = _pretty(show[per_game_cols])
            sort_cols = [c for c in ["Season", "Team"] if c in pretty.columns]
            if sort_cols:
                pretty = pretty.sort_values(sort_cols)
            st.dataframe(pretty, use_container_width=True)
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
                st.dataframe(_pretty(out).round(3), use_container_width=True)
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

        if {"firstName", "familyName"}.issubset(show.columns) and "Player" not in show.columns:
            show = show.copy()
            show["Player"] = (show["firstName"].astype(str).str.strip() + " " + show["familyName"].astype(str).str.strip()).str.strip()

        if team_filter != "All teams" and "teamDisplayName" in show.columns:
            show = show[show["teamDisplayName"] == team_filter]

        if name_query.strip():
            q = name_query.strip().lower()
            full = (show["firstName"].astype(str) + " " + show["familyName"].astype(str)).str.lower()
            show = show[full.str.contains(q, na=False)]

        id_cols = [c for c in ["season", "teamDisplayName", "Player", "games"] if c in show.columns]
        totals_cols = id_cols + [c for c in ["points", "reboundsTotal", "assists", "steals", "blocks", "turnovers"] if c in show.columns]
        per_game_cols = [c for c in ["season", "teamDisplayName", "Player", "games"] if c in show.columns]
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
            disp = show[totals_cols].copy()
            disp = disp.drop(columns=[c for c in ["firstName", "familyName"] if c in disp.columns])
            st.dataframe(_pretty(disp).sort_values(PRETTY_COLS.get(sort_col, sort_col), ascending=False).head(50), use_container_width=True)
        else:
            st.info("No total stats available.")

        st.markdown("#### Per Game")
        if per_game_cols:
            sort_col = "points_per_game" if "points_per_game" in per_game_cols else per_game_cols[-1]
            disp = show[per_game_cols].copy()
            disp = disp.drop(columns=[c for c in ["firstName", "familyName"] if c in disp.columns])
            st.dataframe(_pretty(disp).sort_values(PRETTY_COLS.get(sort_col, sort_col), ascending=False).head(50), use_container_width=True)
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
            lb_disp = lb[cols].copy()
            if {"firstName", "familyName"}.issubset(lb_disp.columns):
                lb_disp["Player"] = (lb_disp["firstName"].astype(str).str.strip() + " " + lb_disp["familyName"].astype(str).str.strip()).str.strip()
                lb_disp = lb_disp.drop(columns=[c for c in ["firstName", "familyName"] if c in lb_disp.columns])
            lb_disp = lb_disp.rename(columns={stat_col: stat_label})
            st.dataframe(_pretty(lb_disp), use_container_width=True)

    st.subheader("Player Comparison")
    if player_season_summary.empty:
        st.info("Not enough player data to compare.")
    else:
        if season == "All seasons":
            st.caption(f"Comparison uses {season_single} (select a single season to change this).")

        comp_base = player_season_summary[player_season_summary["season"] == season_single].copy() if "season" in player_season_summary.columns else player_season_summary.copy()
        if comp_base.empty:
            st.info("No players available for that season.")
        else:
            has_team = "teamDisplayName" in comp_base.columns
            comp_base["player_label"] = (
                comp_base["firstName"].astype(str).str.strip()
                + " "
                + comp_base["familyName"].astype(str).str.strip()
                + (" (" + comp_base["teamDisplayName"].astype(str).str.strip() + ")" if has_team else "")
            ).str.strip()

            key_cols = ["personId"] + (["teamDisplayName"] if has_team else [])
            uniq = comp_base[["player_label", *key_cols]].dropna().drop_duplicates().sort_values("player_label")
            options = [(r.player_label, *[getattr(r, c) for c in key_cols]) for r in uniq.itertuples(index=False)]

            c1, c2 = st.columns(2)
            with c1:
                p_a = st.selectbox("Player A", options=options, format_func=lambda x: x[0], index=0)
            with c2:
                p_b = st.selectbox("Player B", options=options, format_func=lambda x: x[0], index=min(1, len(options) - 1))

            metric_candidates = [
                c
                for c in [
                    "points_per_game",
                    "reboundsTotal_per_game",
                    "assists_per_game",
                    "turnovers_per_game",
                    "netRating",
                    "usageRate",
                    "trueShootingPercentage",
                    "effectiveFieldGoalPercentage",
                    "offensiveRating",
                    "defensiveRating",
                    "threePointersPercentage",
                    "fieldGoalsPercentage",
                    "freeThrowsPercentage",
                ]
                if c in comp_base.columns
            ]
            metrics = st.multiselect("Metrics", options=metric_candidates, default=metric_candidates[:4])

            if metrics:
                label_a, *keys_a = p_a
                label_b, *keys_b = p_b

                a_mask = comp_base["personId"].astype(str) == str(keys_a[0])
                b_mask = comp_base["personId"].astype(str) == str(keys_b[0])
                if has_team:
                    a_mask &= comp_base["teamDisplayName"].astype(str) == str(keys_a[1])
                    b_mask &= comp_base["teamDisplayName"].astype(str) == str(keys_b[1])

                a_row = comp_base[a_mask].head(1)
                b_row = comp_base[b_mask].head(1)

                if a_row.empty or b_row.empty:
                    st.info("Not enough data to compare those players.")
                else:
                    comp = pd.DataFrame(
                        [a_row.iloc[0][metrics], b_row.iloc[0][metrics]],
                        index=[label_a, label_b],
                    )
                    comp = comp.apply(pd.to_numeric, errors="coerce")
                    comp.loc["Diff (A - B)"] = comp.iloc[0] - comp.iloc[1]
                    st.dataframe(_pretty(comp).round(3), use_container_width=True)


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
    games_today, schedule_note = _load_or_fetch_today_games(today_path)
    if schedule_note:
        if "failed" in schedule_note.lower():
            st.warning(schedule_note)
            st.caption("If you’re deploying on a cloud host, nba_api requests can sometimes be blocked. As a fallback, you can generate the cache locally with `uv run python scripts/cache_schedule.py`.")
        else:
            st.info(schedule_note)

    if games_today.empty:
        st.info("No games available for today.")
    else:
        st.write(f"Schedule cache path: {today_path}")
        rows = []
        errors: list[str] = []
        for _, g in games_today.iterrows():
            home_id = int(g["home_team_id"])
            away_id = int(g["away_team_id"])

            home_name = team_lookup.get(home_id, str(home_id))
            away_name = team_lookup.get(away_id, str(away_id))

            p_home, err = _post_predict(
                {"season": season_single, "team_id": home_id, "opp_team_id": away_id},
                timeout_s=90,
                retries=2,
            )
            if err:
                errors.append(f"{away_name} @ {home_name}: {err}")

            rows.append(
                {
                    "game_id": g.get("game_id"),
                    "home_team": home_name,
                    "away_team": away_name,
                    "home_win_pct": None if p_home is None else round(100 * p_home, 1),
                    "away_win_pct": None if p_home is None else round(100 * (1 - p_home), 1),
                    "api_error": None if err is None else err,
                }
            )

        out = pd.DataFrame(rows)
        out["matchup"] = out["away_team"].astype(str) + " @ " + out["home_team"].astype(str)
        show_cols = ["game_id", "matchup", "home_win_pct", "away_win_pct"]
        if "api_error" in out.columns and out["api_error"].notna().any():
            show_cols.append("api_error")
            st.warning(
                "Some predictions failed (often due to API cold start or an incorrect API URL). "
                "See the 'api_error' column for details."
            )
        st.dataframe(_pretty(out[show_cols]), use_container_width=True)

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
            p, err = _post_predict(
                {"season": season_single, "team_id": int(team_id), "opp_team_id": int(opp_team_id)},
                timeout_s=90,
                retries=2,
            )
            if err:
                st.error(err)
            else:
                st.metric("Win Probability", f"{100*p:.1f}%")
        except Exception as e:
            st.exception(e)
