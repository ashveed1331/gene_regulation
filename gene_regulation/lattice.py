from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np

@dataclass
class Lattice:

    """
    1D lattice with loops.
    loops: list of (i, j) with i < j (endpoints)
    l
    """

    L: int
    occ: np.ndarray          # shape (L, S)
    site_class: np.ndarray   # 0 = nonspecific, 1 = specific
    loops: list[tuple[int, int]] = field(default_factory=list)
    loop_mask: np.ndarray = None

    # ------------------------------------------------------------------ #
    # --- INITIALIZATION ----------------------------------------------- #
    # ------------------------------------------------------------------ #

    @classmethod
    def empty(cls,
              L: int,
              S: int = 3,
              frac_specific: float = 0.1,
              rng=None,
              shuffle_specific: bool = True,
              specific_indices: list[int] | None = None) -> "Lattice":
        occ = np.zeros((L, S), dtype=np.int32)
        sc = np.zeros(L, dtype=np.int8)

        if specific_indices is not None and len(specific_indices) > 0:
            for idx in specific_indices:
                if 0 <= idx < L:
                    sc[idx] = 1
        else:
            n = max(1, int(frac_specific * L))
            sc[:n] = 1
            if shuffle_specific:
                if rng is None:
                    rng = np.random.default_rng()
                rng.shuffle(sc)

        # initialize with no loops and zero loop_mask
        return cls(L=L, occ=occ, site_class=sc, loops=[], loop_mask=np.zeros(L, dtype=np.int8))

    # ------------------------------------------------------------------ #
    # --- UTILITIES ---------------------------------------------------- #
    # ------------------------------------------------------------------ #

    def capacity_ok(self, i: int, sid: int, cap: int) -> bool:
        return int(self.occ[i, sid]) < cap

    # ------------------------------------------------------------------ #
    # --- LOOP MANAGEMENT ---------------------------------------------- #
    # ------------------------------------------------------------------ #

    def add_loop(self, i: int, j: int):
        """Add a new loop (i, j) if not already present. Enforce i<j and update loop_mask."""
        if not hasattr(self, "loops") or self.loops is None:
            self.loops = []
        a, b = int(i) % self.L, int(j) % self.L
        if a == b:
            return
        if a > b:
            a, b = b, a
        pair = (a, b)
        if pair in self.loops:
            return
        # check for overlap
        if self.loop_mask[a:b+1].any():
            return
        self.loops.append(pair)
        self.loop_mask[a:b+1] = 1

    def remove_loop(self, i: int, j: int):
        """Remove a specific loop (i, j) or (j, i) if it exists and clear mask."""
        if not hasattr(self, "loops") or self.loops is None:
            return
        a, b = int(i) % self.L, int(j) % self.L
        if a > b:
            a, b = b, a
        before_len = len(self.loops)
        self.loops = [lp for lp in self.loops if not (lp[0] == a and lp[1] == b)]
        if len(self.loops) < before_len:
            # clear mask over that span (ensure no other loops cover this span;
            # recompute mask from scratch)
            self.loop_mask[:] = 0
            for (x, y) in self.loops:
                self.loop_mask[x:y+1] = 1