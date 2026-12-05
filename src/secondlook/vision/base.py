"""Inspector interface shared by the mock and the OpenVINO inspector."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Protocol


@dataclass
class InspectionResult:
    present: bool
    score: Optional[float] = None           # anomaly score, threshold-normalised (model threshold at 0.5)
    latency_ms: float = 0.0                 # model inference time
    total_ms: float = 0.0                   # capture + preprocessing + inference
    presence_stat: Optional[float] = None   # pixel-difference statistic used for the presence check
    face: Optional[str] = None              # face the mock knows it saw (real inspectors leave None)
    crop: Any = None                        # BGR uint8 crop that was scored (numpy), if any
    heatmap: Any = None                     # float32 anomaly map in [0, 1] (numpy), if any
    threshold: Optional[float] = None       # decision threshold of the model that produced the score
    raw_score: Optional[float] = None       # model output before mapping onto the decision scale
    frame: Any = None                       # full BGR frame the crop came from (for the dashboard)
    roi: Any = None                         # [x, y, w, h] of the crop inside `frame`
    usable: bool = True                     # False: this look cannot be used (e.g. brick inside a container)
    unusable_why: Optional[str] = None


class Inspector(Protocol):
    view: str

    def inspect(self) -> InspectionResult: ...
