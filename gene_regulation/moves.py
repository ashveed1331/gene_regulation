from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from .lattice import Lattice
from .species import SID, Schema
from .energy import Energy


@dataclass
class MoveProb:
    insert: float = 0.3
    delete: float = 0.3
    translate: float = 0.3
    loop: float = 0.1    # rare loop move, adjust as needed


class Moves:
    """
    Monte Carlo move set:
      1) Insert particle
      2) Delete particle
      3) Translate particle
      4) Loop creation attempt (NO loop deletion here)
    """

    def __init__(self, schema: Schema, energy: Energy,
                 rng: np.random.Generator,
                 probs: MoveProb = MoveProb()):
        self.schema = schema
        self.E = energy
        self.rng = rng

        # normalize probability vector
        self.p = np.array(
            [probs.insert, probs.delete, probs.translate, probs.loop],
            dtype=float
        )
        self.p /= self.p.sum()

        self.allowed_species = [SID.RNAP, SID.TF, SID.LIG]

        # Loop-related flags. These can be overwritten from outside
        # (e.g. by GCMC.configure_looping or run.py).
        self.loop_enable: bool = True
        # Optional maximum number of loops; if None, no restriction.
        self.max_total_loops: int | None = None

    # ============================================================ #
    # MAIN STEP
    # ============================================================ #
    def step(self, lat: Lattice):

        m = int(self.rng.choice(4, p=self.p))

        if m == 0:
            self._insert(lat)
        elif m == 1:
            self._delete(lat)
        elif m == 2:
            self._translate(lat)
        else:
            self._loop_create(lat)

    # ============================================================ #
    # INSERTION MOVE
    # ============================================================ #
    def _insert(self, lat: Lattice):

        sid = self.rng.choice(self.allowed_species)
        i = int(self.rng.integers(0, lat.L))

        R = lat.occ[i, SID.RNAP]
        T = lat.occ[i, SID.TF]
        L = lat.occ[i, SID.LIG]

        # ---------------- RNAP insertion ----------------
        if sid == SID.RNAP:
            if R > 0:
                return
        #    if T > 0:
        #        return  # TF-first DNA binding blocks RNAP binding

        # ---------------- TF insertion ------------------
        if sid == SID.TF:
            if T >= 2:
                return  # max two TF on RNAP

        # ---------------- Ligand insertion --------------
        if sid == SID.LIG:
            if T == 0:
                return  # ligand requires TF
            if L >= T:
                return  # ligand <= TF

        # capacity constraint
        if not lat.capacity_ok(i, sid, self.schema.caps()[sid]):
            return

        # energy
        dU = self.E.dE_insert(lat, i, sid)
        Temp = self.E.temp
        lam = self.schema.activities()[sid]
        nSites = lat.L
        nPart = int(lat.occ[:, sid].sum())

        acc = np.exp(-dU / Temp) * lam * nSites / (nPart + 1.0)

        if self.rng.random() < min(1.0, acc):
            lat.occ[i, sid] += 1

    def _delete(self, lat: Lattice):

        # ----------------------------------------------------
        # Choose species and random occupied site
        # ----------------------------------------------------
        sid = self.rng.choice(self.allowed_species)
        occ_sites = np.nonzero(lat.occ[:, sid] > 0)[0]
        if occ_sites.size == 0:
            return

        i = int(self.rng.choice(occ_sites))
        
        R = lat.occ[i, SID.RNAP]
        T = lat.occ[i, SID.TF]
        L = lat.occ[i, SID.LIG]

        if sid == SID.LIG:
            pass

        if sid == SID.TF:
            if L >= T:
                return
            if (T - 1) < L:
                return

        if sid == SID.RNAP:
            if T > 0:
                return

        # ----------------------------------------------------
        # Energy acceptance
        # ----------------------------------------------------
        dU = self.E.dE_delete(lat, i, sid)
        Temp = self.E.temp
        lam = self.schema.activities()[sid]
        nSites = lat.L
        nPart = int(lat.occ[:, sid].sum())

        acc = np.exp(-dU / Temp) * (nPart / max(nSites * lam, 1e-300))

        if self.rng.random() < min(1.0, acc):

            # Perform deletion
            lat.occ[i, sid] -= 1

            # ----------------------------------------------------
            # LOOP DELETION (ONLY here)
            # Now safe to remove the loop if i was an endpoint
            # ----------------------------------------------------
            if sid in (SID.RNAP, SID.TF):
                loops_to_remove = []
                for (a, b) in lat.loops:
                    if i == a or i == b:
                        loops_to_remove.append((a, b))

                for (a, b) in loops_to_remove:
                    lat.remove_loop(a, b)

    # ============================================================ #
    # TRANSLATION MOVE
    # ============================================================ #
    def _translate(self, lat: Lattice):

        sid = self.rng.choice(self.allowed_species)
        occ_sites = np.nonzero(lat.occ[:, sid] > 0)[0]
        if occ_sites.size == 0:
            return

        i = int(self.rng.choice(occ_sites))

        # Block RNAP/TF movement if they are loop endpoints
        if sid in (SID.RNAP, SID.TF):
            for (a, b) in lat.loops:
                if i == a or i == b:
                    return  # cannot move loop endpoints

        # random global destination
        j = int(self.rng.integers(0, lat.L))
        if j == i:
            return

        cap = self.schema.caps()[sid]
        if not lat.capacity_ok(j, sid, cap):
            return

        # biochemical constraints
        if sid == SID.TF:
            R_dest = lat.occ[j, SID.RNAP]
            T_dest = lat.occ[j, SID.TF]

            if R_dest == 0 and T_dest >= 1:
                return  # cannot create TF=2 without RNAP

        if sid == SID.LIG:
            if lat.occ[j, SID.TF] == 0:
                return
            if (lat.occ[j, SID.LIG] + 1) > lat.occ[j, SID.TF]:
                return

        if sid == SID.RNAP:
            if lat.occ[i, SID.TF] > 0:
                return

        # energy
        dU = self.E.dE_translate(lat, i, j, sid)
        Temp = self.E.temp

        if (dU <= 0) or (self.rng.random() < np.exp(-dU / Temp)):
            lat.occ[i, sid] -= 1
            lat.occ[j, sid] += 1

    def _loop_create(self, lat: Lattice):

        if not self.loop_enable:
            return

        # Restrict to exactly one loop if configured
        if self.loop_restriction and getattr(self, "max_total_loops", None) == 1:
            if len(lat.loops) >= 1:
                return

        L = lat.L

        # pick two random sites
        i, j = self.rng.choice(np.arange(L), size=2, replace=False)
        a, b = sorted((i, j))

        # Enforce minimum loop length
        if hasattr(self, "min_loop_length"):
            if (b - a) < self.min_loop_length:
                return

        # ============================================================
        # Loop only allowed if BOTH endpoints contain RNAP
        # ============================================================
        if not (lat.occ[a, SID.RNAP] > 0 and lat.occ[b, SID.RNAP] > 0):
            return
        # ============================================================

        # No overlapping with existing loops
        if lat.loop_mask[a:b+1].any():
            return

        # ΔE
        dE = self.E.loop_energy_pair(lat, a, b)

        # Metropolis acceptance
        if (dE <= 0) or (self.rng.random() < np.exp(-dE / self.E.temp)):
            lat.add_loop(a, b)
