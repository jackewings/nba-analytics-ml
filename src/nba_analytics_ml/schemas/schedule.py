from __future__ import annotations

from datetime import date

from pydantic import BaseModel, Field


class TodayGame(BaseModel):
    game_id: str = Field(..., description="NBA GAME_ID")
    game_date: date
    home_team_id: int
    away_team_id: int
    home_team_name: str | None = None
    away_team_name: str | None = None
