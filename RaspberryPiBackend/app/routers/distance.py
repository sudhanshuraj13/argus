from __future__ import annotations

import sys
from pathlib import Path

from fastapi import APIRouter

from app.core.config import settings
from app.core.models import DistancePayload, DistanceResponse
from app.services.voice import voice_engine

AI_ASSISTANCE_DIR = Path(__file__).resolve().parents[3] / "AI_Assistance_for_ARGUS"
if str(AI_ASSISTANCE_DIR) not in sys.path:
    sys.path.insert(0, str(AI_ASSISTANCE_DIR))

from tools import world_state  # noqa: E402

router = APIRouter()


@router.post("/distance")
async def distance(payload: DistancePayload):
    obstacle = payload.distance <= settings.obstacle_distance_cm
    world_state.update_distance(payload.distance, obstacle)
    dist_cm = int(round(payload.distance))
    message = f"Path is clear, about {dist_cm} centimeters ahead."
    if obstacle:
        message = f"Careful, there is an obstacle about {dist_cm} centimeters ahead of you."
        voice_engine.speak(message)
    return DistanceResponse(
        ok=True,
        distance=payload.distance,
        obstacle_detected=obstacle,
        message=message,
    )
