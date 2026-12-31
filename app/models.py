"""
Data models for the Pace Pal backend.

These mirror src/types/index.ts in the frontend exactly -- this file IS the
API contract. If you change a field here, update the frontend type too, and
vice versa. Keeping them in lockstep is what lets the frontend swap sample
data for real API responses without touching any UI code.
"""

from __future__ import annotations
from typing import Literal, Optional
from pydantic import BaseModel, Field
import uuid
import time

ConfidenceLevel = Literal["high", "medium", "low", "insufficient"]


def confidence_level_from_score(score: Optional[float]) -> ConfidenceLevel:
    if score is None:
        return "insufficient"
    if score >= 85:
        return "high"
    if score >= 60:
        return "medium"
    return "low"


class Measurement(BaseModel):
    value: Optional[float] = None
    unit: str
    rangeLow: Optional[float] = None
    rangeHigh: Optional[float] = None
    confidence: Optional[float] = None
    confidenceLevel: ConfidenceLevel = "insufficient"
    reason: str = ""


class CalibrationState(BaseModel):
    status: Literal["not_started", "in_progress", "good", "acceptable", "poor"] = "not_started"
    stumpsDetected: bool = False
    pitchDetected: bool = False
    groundPlaneDetected: bool = False
    pitchLengthMetres: Optional[float] = None
    cameraQuality: int = 0
    cameraQualityNote: str = ""
    homography: Optional[list[float]] = None  # flattened 3x3, row-major, once calibrated


class VideoQuality(BaseModel):
    score: int = 0
    fps: float = 0
    resolution: str = ""
    motionBlur: Literal["low", "moderate", "high"] = "moderate"
    lighting: Literal["good", "moderate", "poor"] = "moderate"
    stability: Literal["stable", "minor_movement", "unstable"] = "stable"
    ballVisibility: int = 0
    frameCount: int = 0
    durationSeconds: float = 0
    note: str = ""


class TrackedPointModel(BaseModel):
    frame: int
    t: float
    x: float
    y: float
    confidence: float


class TrackingPreview(BaseModel):
    framesTotal: int = 0
    framesDetected: int = 0
    detectionRatePct: float = 0
    trajectory: list[TrackedPointModel] = Field(default_factory=list)
    fullTrajectory: list[TrackedPointModel] = Field(default_factory=list)  # before any trimming
    note: str = ""


class CalibrationPoints(BaseModel):
    mode: Literal["creases", "stumps"] = "creases"
    bowlerLeft: tuple[float, float]
    bowlerRight: tuple[float, float]
    batterLeft: tuple[float, float]
    batterRight: tuple[float, float]


class TrimRequest(BaseModel):
    startFrame: int
    endFrame: int


class BounceRequest(BaseModel):
    frame: Optional[int] = None   # omit (with clear=True) to go back to automatic bounce detection
    x: Optional[float] = None     # where the ball touches the ground, in video-frame pixels
    y: Optional[float] = None
    clear: bool = False


class ManualBounce(BaseModel):
    frame: int
    x: float
    y: float


class PaceResult(BaseModel):
    ok: bool = False
    kmh: Optional[float] = None
    lowKmh: Optional[float] = None
    highKmh: Optional[float] = None
    rmsPx: Optional[float] = None
    nPoints: int = 0
    focalPx: Optional[float] = None
    focalSource: str = ""
    note: str = ""


class SeedRequest(BaseModel):
    frame: int
    x: float
    y: float
    direction: Literal["both", "forward", "backward"] = "both"


class CalibratedResult(BaseModel):
    lineM: Optional[float] = None  # lateral offset from centreline, metres (None if bounce not found)
    lengthM: Optional[float] = None  # distance from batter-end stumps, metres (None if bounce not found)
    bounceFrame: Optional[float] = None  # video frame number (can be between detected frames)
    bounceX: Optional[float] = None  # bounce position in the video frame, pixels
    bounceY: Optional[float] = None
    bounceConfidence: Literal["clear", "weak", "manual", "none"] = "none"
    calibrationMode: Literal["creases", "stumps"] = "creases"
    note: str = ""


PROCESSING_STAGES = [
    "Video uploaded",
    "Reading video metadata",
    "Assessing video quality",
    "Camera calibration",
    "Delivery detection",
    "Ball tracking",
    "Results ready",
]


class Session(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    createdAt: float = Field(default_factory=time.time)
    name: str = "New session"
    calibration: CalibrationState = Field(default_factory=CalibrationState)
    videoQuality: VideoQuality = Field(default_factory=VideoQuality)
    status: Literal["draft", "uploaded", "processing", "complete", "failed"] = "draft"
    processingStage: int = 0
    processingStageLabel: str = PROCESSING_STAGES[0]
    processingProgress: Optional[int] = None  # 0-100 within the current stage, when known
    deliveries: list = Field(default_factory=list)
    trackingPreview: Optional[TrackingPreview] = None
    calibratedResult: Optional[CalibratedResult] = None
    manualBounce: Optional[ManualBounce] = None
    paceResult: Optional[PaceResult] = None
    isSampleData: bool = False
    note: str = ""
    error: Optional[str] = None


class ReplayRequest(BaseModel):
    stumpsX: float
    stumpsY: float
    releaseFrame: int | None = None   # no release tap means no pace
    bounceFrame: int | None = None    # leave all three bounce fields out to detect it
    bounceX: float | None = None
    bounceY: float | None = None
