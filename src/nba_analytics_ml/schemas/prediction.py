from __future__ import annotations

from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    season: str = Field(..., description="NBA season string like '2024-25'")
    team_id: int = Field(..., description="Team ID for the team of interest")
    opp_team_id: int = Field(..., description="Opponent team ID")


class PredictResponse(BaseModel):
    season: str
    team_id: int
    opp_team_id: int
    win_probability: float
