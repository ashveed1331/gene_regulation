from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Optional
import numpy as np
from datetime import datetime
import os
from tqdm import trange

from .random import make_rng
from .lattice import Lattice
from .species import Schema, SID
from .energy import Energy
from .measures import sample

from .moves import Moves


@dataclass
class Result:
    means: Dict[str, float]
    samples: List[Dict[str, float]]
    log_dir: str


class GCMC:
    def __init__(
        self,
        L: int,
        schema: Schema,
        energy: Energy,
        seed: Optional[int] = None,
        frac_specific: float = 0.1,
        log_base: Optional[str] = None,
    ):
        self.schema = schema
        self.energy = energy
        self.rng = make_rng(seed)
        self.lat = Lattice.empty(L=L, S=3, frac_specific=frac_specific, rng=self.rng)

        # Moves object controls insert/delete/translate/loop
        self.moves = Moves(schema=schema, energy=energy, rng=self.rng)

        # Where logs will be written
        self.log_base = log_base

    # ------------------------------------------------------------------
    # 🔥 NEW: Loop configuration method
    # ------------------------------------------------------------------
    def configure_looping(self, loop_cfg: dict):
        """
        Configure all loop-related behavior:
            - enable/disable looping
            - species required for loop anchor
            - loop_restriction (True/False)
            - max_loops (int or "random")
            - min_loop_length
            - loop_inside_interactions
            - d_min_loop
        """

        # ===============================================================
        # BASIC FLAGS
        # ===============================================================
        self.moves.loop_enable = loop_cfg.get("enable", True)
        self.moves.species_required = loop_cfg.get("species_required", "TF")

        # inside-loop interaction flags passed to Energy
        self.energy.p.loop_inside_interactions = loop_cfg.get("loop_inside_interactions", True)
        self.energy.p.d_min_loop = loop_cfg.get("d_min_loop", 1)

        # minimum loop length constraint
        self.moves.min_loop_length = loop_cfg.get("min_loop_length", 0)

        # ===============================================================
        # LOOP RESTRICTION MODE
        # ===============================================================
        loop_restriction = loop_cfg.get("loop_restriction", False)
        self.moves.loop_restriction = loop_restriction

        if not loop_restriction:
            self.moves.max_total_loops = None
            print("Loop restriction OFF → unlimited loops allowed")
            return

        # ===============================================================
        # LOOP RESTRICTION = ON
        # ===============================================================
        max_loops = loop_cfg.get("max_loops", None)

        # Case 1: integer max_loops
        if isinstance(max_loops, int):
            self.moves.max_total_loops = max_loops
            print(f"Loop restriction ON → max loops = {max_loops}")
            return

        # Case 2: random selection
        if isinstance(max_loops, str) and max_loops.lower() == "random":
            hi = loop_cfg.get("max_loops_value", 1)
            chosen = int(self.rng.integers(0, hi + 1))
            self.moves.max_total_loops = chosen
            print(f"Loop restriction ON → random max loops chosen = {chosen}")
            return

        # Case 3: fallback → no limit
        self.moves.max_total_loops = None
        print("Loop restriction ON but invalid max_loops → using unlimited")


    # ------------------------------------------------------------------
    def total_energy(self) -> float:
        lat = self.lat
        L = lat.L
        occ, sc = lat.occ, lat.site_class

        E = 0.0
        for i in range(L):
            E += self.energy.site_energy(occ[i], sc[i])
            j = (i + 1) % L
            E += self.energy.nn_energy(occ[i], occ[j])

        # Add loop energy if defined
        if hasattr(self.energy, "loop_energy"):
            E += self.energy.loop_energy(lat)

        return float(E)

    # ------------------------------------------------------------------
    def _log_config(self, step: int, lat: Lattice, E: float, fout):
        """
        Logs:
        step [[R0,T0,L0], ..., [R(L-1),T(L-1),L(L-1)]] (i1,j1) (i2,j2) ...
        """

        occ = lat.occ

        site_vectors = [
            [int(occ[i, SID.RNAP]), int(occ[i, SID.TF]), int(occ[i, SID.LIG])]
            for i in range(lat.L)
        ]

        loop_pairs = " ".join(f"({i},{j})" for (i, j) in lat.loops)

        fout.write(f"{step} {site_vectors} {loop_pairs}\n")

    # ------------------------------------------------------------------
    def _make_logdir(self) -> str:
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        base = self.log_base if self.log_base is not None else "logs"
        log_dir = os.path.join(base, f"run_{timestamp}")
        os.makedirs(log_dir, exist_ok=True)
        return log_dir

    # ------------------------------------------------------------------
    def run(
        self,
        equil: int = 1000,
        prod: int = 5000,
        every: int = 10,
        energy_logfile: str = "energy_trace.csv",
        config_logfile: str = "config_trace.csv",
        config_interval: int = 1000,
    ) -> Result:

        log_dir = self._make_logdir()
        energy_path = os.path.join(log_dir, energy_logfile)
        config_path = os.path.join(log_dir, config_logfile)

        # Equilibration run
        for _ in range(equil):
            self.moves.step(self.lat)

        fout_E = open(energy_path, "w")
        fout_C = open(config_path, "w")

        fout_E.write("# step,total_energy\n")
        fout_C.write("# step,total_energy,mean_R,mean_T,mean_L,configuration,n_loops,pairs\n")

        # ---------------------- Metadata Logging ----------------------
        with open(os.path.join(log_dir, "metadata.txt"), "w") as fmeta:
            fmeta.write(f"L = {self.lat.L}\n")
            fmeta.write(f"T = {self.energy.temp}\n")

            if hasattr(self.energy, "p"):
                p = self.energy.p
                fmeta.write(f"w_RR = {p.w_RR}\n")
                fmeta.write(f"eps_RD_spec = {p.eps_RD_spec}\n")
                fmeta.write(f"k_l = {p.k_l}\n")
                fmeta.write(f"L0 = {p.L0}\n")
                fmeta.write(f"w_loop = {p.w_loop}\n")
                fmeta.write(f"loop_inside_interactions = {p.loop_inside_interactions}\n")
                fmeta.write(f"d_min_loop = {p.d_min_loop}\n")

            # Moves metadata
            fmeta.write(f"loop_enable = {self.moves.loop_enable}\n")
            fmeta.write(f"max_total_loops = {self.moves.max_total_loops}\n")

            fmeta.write(f"equil = {equil}\nprod = {prod}\nevery = {every}\n")

        # ---------------- Production Run ------------------------------
        sums: Dict[str, float] = {}
        samples: List[Dict[str, float]] = []
        n = 0

        for s in trange(prod, desc="MC Production", ncols=80):
            self.moves.step(self.lat)

            if s % every == 0 or s == 0 or s == prod - 1:
                E = self.total_energy()
                fout_E.write(f"{s},{E:.6f}\n")
                fout_E.flush()

            if s % config_interval == 0 or s == 0 or s == prod - 1:
                E = self.total_energy()
                self._log_config(step=s, lat=self.lat, E=E, fout=fout_C)
                fout_C.flush()

            if s % every == 0:
                obs = sample(self.lat, schema=self.schema)
                for k, v in obs.items():
                    sums[k] = sums.get(k, 0.0) + float(v)
                samples.append(obs)
                n += 1

        fout_E.close()
        fout_C.close()

        means = {k: v / n for k, v in sums.items()} if n > 0 else {}
        return Result(means=means, samples=samples, log_dir=log_dir)
