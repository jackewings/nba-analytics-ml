from __future__ import annotations

import argparse
from datetime import date
import sys
import time

import pandas as pd
from pathlib import Path
from nba_api.stats.endpoints import scoreboardv2, scoreboardv3

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import repo_bootstrap  # noqa: E402

repo_bootstrap.ensure_src_on_path()

from nba_analytics_ml.config import Settings
from nba_analytics_ml.data.io import write_parquet
from nba_analytics_ml.paths import RepoPaths


def _fetch_scoreboard(*, game_date: date, retries: int = 3, backoff_s: float = 1.0) -> pd.DataFrame:
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            # Prefer v3 (more reliable); fall back to v2 if needed.
            try:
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
                # Ensure consistent dtypes even if no games.
                if not out.empty:
                    out["game_id"] = out["game_id"].astype(str)
                    out["home_team_id"] = out["home_team_id"].astype(int)
                    out["away_team_id"] = out["away_team_id"].astype(int)
                return out
            except Exception:
                sb2 = scoreboardv2.ScoreboardV2(game_date=game_date.strftime("%m/%d/%Y"))
                games = sb2.game_header.get_data_frame()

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
        except Exception as e:  # noqa: BLE001
            last_err = e
            if attempt < retries:
                time.sleep(backoff_s * attempt)
            else:
                raise
    raise RuntimeError("Unreachable") from last_err


def cache_today_games(*, game_date: date | None = None, retries: int = 3) -> pd.DataFrame:
    game_date = game_date or date.today()

    return _fetch_scoreboard(game_date=game_date, retries=retries)


def main() -> None:
    parser = argparse.ArgumentParser(description="Cache NBA games schedule for a given date via nba_api.")
    parser.add_argument(
        "--date",
        dest="game_date",
        default=date.today().isoformat(),
        help="Game date to cache (YYYY-MM-DD). Default: today.",
    )
    parser.add_argument(
        "--retries",
        type=int,
        default=3,
        help="Number of retries for the nba_api call.",
    )
    args = parser.parse_args()

    settings = Settings()
    paths = RepoPaths.detect()

    game_date = date.fromisoformat(args.game_date)

    df = cache_today_games(game_date=game_date, retries=int(args.retries))
    cache_dir = paths.root / settings.schedule_cache_dir
    cache_dir.mkdir(parents=True, exist_ok=True)

    out_path = cache_dir / f"games_{game_date.isoformat()}.parquet"
    write_parquet(df, out_path)
    print(f"Wrote {len(df)} games to {out_path}")


if __name__ == "__main__":
    main()
