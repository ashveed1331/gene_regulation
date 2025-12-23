from __future__ import annotations
from dataclasses import dataclass
from enum import IntEnum
import numpy as np

class SID(IntEnum):
    RNAP = 0
    TF = 1
    LIG = 2

@dataclass
class Species:
    id: int
    name: str
    cap: int
    lam: float

@dataclass
class Schema:
    rnap: Species
    tf: Species
    lig: Species

    @property
    def list(self) -> list[Species]:
        return [self.rnap, self.tf, self.lig]

    def activities(self) -> dict[int, float]:
        return {s.id: s.lam for s in self.list}

    def caps(self) -> dict[int, int]:
        return {s.id: s.cap for s in self.list}

def default_schema(
    lambda_R: float = 1e-4,
    lambda_T: float = 1.5e-6,
    lambda_L: float = 1e-6,
    cap_R: int = 1,
    cap_TF: int = 2,
    cap_L: int = 2,
) -> Schema:
    # FIX: ensure ligand capacity never exceeds TF capacity
    cap_L = min(cap_L, cap_TF)

    return Schema(
        rnap=Species(id=SID.RNAP, name="RNAP", cap=cap_R, lam=lambda_R),
        tf=Species(id=SID.TF, name="TF", cap=cap_TF, lam=lambda_T),
        lig=Species(id=SID.LIG, name="Ligand", cap=cap_L, lam=lambda_L),
    )
