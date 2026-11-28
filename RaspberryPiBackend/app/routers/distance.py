from __future__ import annotations

from fastapi import APIRouter

from app.core.config import settings
from app.core.models import DistancePayload, DistanceResponse
from app.services.voice import voice_engine

router = APIRouter()


@router.post("/distance")
async def distance(payload: DistancePayload):
    obstacle = payload.distance <= settings.obstacle_distance_cm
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
