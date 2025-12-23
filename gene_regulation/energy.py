from __future__ import annotations
from dataclasses import dataclass
from typing import Optional
import numpy as np
from .species import SID
from .lattice import Lattice

@dataclass
class EParams:
    eps_RD_spec: float = -4.68
    eps_RD_nonspec: float = -4.68
    eps_TD: float = -8.88
    eps_TR: float = -3.0
    eps_TT: float = -2.0
    eps_TL: float = -1.0
    eps_RL: float = 0.0

    w_RR: float = -5.0
    w_TT: float = -1.0
    w_TR: float = 0.0

    k_l: float = 0.0  
    L0: int = 10
    w_loop: float = 0.0

    # NEW: loop-interior interaction settings
    d_min_loop: int = 1                  # ignore pairs with |i-j| <= d_min_loop
    loop_inside_interactions: bool = True  # if False, only endpoints contribute

class Energy:
    def __init__(self, params: EParams, temp: float = 0.53):
        self.p = params
        self.temp = float(temp)

    def site_energy(self, occ_site: np.ndarray, site_class: int) -> float:
        eps_RD = self.p.eps_RD_spec if site_class == 1 else self.p.eps_RD_nonspec
        nR = int(occ_site[SID.RNAP])
        nT = int(occ_site[SID.TF])
        nL = int(occ_site[SID.LIG])

        e = 0.0
        if nR > 0:
            e += eps_RD
        if nT > 0:
            e += nT * self.p.eps_TD
        if nR > 0 and nT > 0:
            e += nR * nT * self.p.eps_TR
        if nT >= 2:
            e += self.p.eps_TT
        if nT > 0 and nL > 0:
            n_bind = min(nT, nL)
            e += n_bind * self.p.eps_TL
            if nR > 0:
                e += n_bind * self.p.eps_RL
        return float(e)

    def nn_energy(self, occ_i: np.ndarray, occ_j: np.ndarray) -> float:
        e = 0.0

        # RNAP–RNAP interaction
        nRi = int(occ_i[SID.RNAP])
        nRj = int(occ_j[SID.RNAP])
        if nRi > 0 and nRj > 0:
            e += (nRi*nRj) * self.p.w_RR

        # TF–TF multiplicative interaction (nTi * nTj)
        nTi = int(occ_i[SID.TF])
        nTj = int(occ_j[SID.TF])
        if nTi > 0 and nTj > 0:
            e += (nTi * nTj) * self.p.w_TT

        # TF–RNAP multiplicative interaction
        # scales with TF number at TF-containing site
        if nTi > 0 and nRj > 0:
            e += nRj * nTi * self.p.w_TR     # TF at i interacting with RNAP at j

        if nRi > 0 and nTj > 0:
            e += nRi * nTj * self.p.w_TR     # RNAP at i interacting with TF at j

        return float(e)

    def loop_energy_pair(self, lat: Lattice, a: int, b: int) -> float:
        """
        Compute the loop energy contribution for forming a loop between
        endpoints (a, b), using the SAME definition as loop_energy():

            For every internal pair (i, j) with |j - i| > d_min_loop:

                E += (w_loop + k_l * (|j - i| - L0)^2) * n_i * n_j

        where n_i = RNAP(i), n_j = RNAP(j).
        """

        p = self.p

        # ensure ordered endpoints
        if a > b:
            a, b = b, a

        # If no internal interactions requested
        if not p.loop_inside_interactions:
            LOOP = b - a
            LOOPD = LOOP - int(p.L0)
            return float(p.w_loop + p.k_l * LOOPD * LOOPD)

        # Otherwise: full pairwise loop-interior interaction
        e = 0.0
        dmin = p.d_min_loop

        for i in range(a, b):
            oi = lat.occ[i]
            n_i = int(oi[SID.RNAP])

            if n_i == 0:
                continue 

            
            for j in range(i + 1, b + 1):
                oj = lat.occ[j]
                n_j = int(oj[SID.RNAP])

                if n_j == 0:
                    continue
                
                if (j - i) >= dmin:
                    # separation
                    LOOP = j - i
                    LOOPD = LOOP - int(p.L0)

                    # elastic + cooperative
                    e += (p.w_loop + p.k_l * LOOPD * LOOPD) * (n_i * n_j)

        return float(e)


    def loop_energy(self, lat: Lattice) -> float:
        """
        Total loop energy = sum of loop_energy_pair over all loops.
        Ensures consistency between ΔE (pair move) and total energy.
        """
        if not hasattr(lat, "loops") or len(lat.loops) == 0:
            return 0.0

        e_total = 0.0

        for (a, b) in lat.loops:
            # reorder if needed
            if a > b:
                a, b = b, a

            # always compute energy
            e_total += self.loop_energy_pair(lat, a, b)

        return float(e_total)


    def _local(self, lat: Lattice, i: int) -> float:
        """
        Local energy of site i: ONLY
        - site energy
        - nearest-neighbor interactions

        Loop energies are handled EXCLUSIVELY in self.loop_energy().
        """
        L = lat.L
        occ = lat.occ
        left = (i - 1) % L
        right = (i + 1) % L

        e = 0.0
        # site internal energy
        e += self.site_energy(occ[i], lat.site_class[i])

        # neighbor interactions
        e += self.nn_energy(occ[i], occ[left])
        e += self.nn_energy(occ[i], occ[right])

        return float(e)

    def dE_insert(self, lat: Lattice, i: int, sid: int) -> float:
        before = self._local(lat, i) + self.loop_energy(lat)
        lat.occ[i, sid] += 1
        after = self._local(lat, i) + self.loop_energy(lat)
        lat.occ[i, sid] -= 1
        return float(after - before)

    def dE_delete(self, lat: Lattice, i: int, sid: int) -> float:
        before = self._local(lat, i) + self.loop_energy(lat)
        lat.occ[i, sid] -= 1
        after = self._local(lat, i) + self.loop_energy(lat)
        lat.occ[i, sid] += 1
        return float(after - before)

    def dE_translate(self, lat: Lattice, i: int, j: int, sid: int) -> float:
        before = self._local(lat, i) + self._local(lat, j) + self.loop_energy(lat)
        lat.occ[i, sid] -= 1
        lat.occ[j, sid] += 1
        after = self._local(lat, i) + self._local(lat, j) + self.loop_energy(lat)
        lat.occ[i, sid] += 1
        lat.occ[j, sid] -= 1
        return float(after - before)

    def total_energy(self, lat: Lattice) -> float:
        L = lat.L
        occ = lat.occ
        sc = lat.site_class

        E = 0.0
        for i in range(L):
            E += self.site_energy(occ[i], sc[i])
            j = (i + 1) % L
            E += self.nn_energy(occ[i], occ[j])

        E += self.loop_energy(lat)
        return float(E)
