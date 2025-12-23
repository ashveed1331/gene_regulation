from __future__ import annotations
from dataclasses import dataclass

@dataclass
class Config:
    temp: float = 0.53
    L: int = 120
    seed: int | None = 42
