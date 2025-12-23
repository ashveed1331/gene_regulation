from __future__ import annotations
from typing import Dict
import numpy as np
from .species import SID, Schema
from .lattice import Lattice

def sample(lat: Lattice, schema: Schema | None = None) -> Dict[str, float]:
    L = lat.L
    occ = lat.occ

    # capacities
    if schema is not None:
        caps = schema.caps()
        cap_R = caps.get(SID.RNAP, 1)
        cap_T = caps.get(SID.TF, 1)
        cap_L = caps.get(SID.LIG, 1)
    else:
        cap_R, cap_T, cap_L = 1, 1, 1

    def norm(val, cap):
        return np.nan if cap == 0 else val / cap

    # Mean occupancies
    oR_raw = occ[:, SID.RNAP].sum() / L
    oT_raw = occ[:, SID.TF].sum() / L
    oL_raw = occ[:, SID.LIG].sum() / L

    oR = norm(oR_raw, cap_R)
    oT = norm(oT_raw, cap_T)
    oL = norm(oL_raw, cap_L)

    # Local counts
    nR = occ[:, SID.RNAP]
    nT = occ[:, SID.TF]
    nL = occ[:, SID.LIG]

    # Existing complex observables
    oRT = ((nR == 1) & (nT == 1)).sum() / L
    oRTT = ((nR == 1) & (nT == 2)).sum() / L
    oRTL = ((nR == 1) & (nT == 1) & (nL == 1)).sum() / L
    oTTL = ((nR == 1) & (nT == 2) & (nL == 1)).sum() / L
    oRTTLL = ((nR == 1) & (nT == 2) & (nL == 2)).sum() / L
    oRL = ((nR > 0) & (nL > 0)).sum() / L
    oTT = (nT >= 2).sum() / L

    # ------------------------------------------------------------
    # NEW Requested Observables
    # ------------------------------------------------------------

    # a) RNAP alone
    rnap_alone = ((nR == 1) & (nT == 0) & (nL == 0)).sum() / L

    # b) RNAP + 1 TF only
    rnap_tf1 = ((nR == 1) & (nT == 1) & (nL == 0)).sum() / L

    # c) RNAP + 2 TF only
    rnap_tf2 = ((nR == 1) & (nT == 2) & (nL == 0)).sum() / L

    # d) RNAP + 1 TF + 1 Ligand
    rnap_tf1_l1 = ((nR == 1) & (nT == 1) & (nL == 1)).sum() / L

    # e) RNAP + 2 TF + 1 Ligand
    rnap_tf2_l1 = ((nR == 1) & (nT == 2) & (nL == 1)).sum() / L

    # f) RNAP + 2 TF + 2 Ligand
    rnap_tf2_l2 = ((nR == 1) & (nT == 2) & (nL == 2)).sum() / L

    # g) TF only
    tf_only = ((nR == 0) & (nT > 0) & (nL == 0)).sum() / L

    # Loop observables
    if hasattr(lat, "loops"):
        n_loops = len(lat.loops)
        f_loops = n_loops / L if L > 0 else np.nan
    else:
        n_loops, f_loops = 0, 0.0

    return {
        "o_R": float(oR), "o_T": float(oT), "o_L": float(oL),

        "o_RT": float(oRT), "o_RTT": float(oRTT),
        "o_RTL": float(oRTL), "o_TTL": float(oTTL),
        "o_RTTLL": float(oRTTLL),
        "o_RL": float(oRL), "o_TT": float(oTT),

        # NEW observables
        "RNAP_alone": float(rnap_alone),
        "RNAP_TF1": float(rnap_tf1),
        "RNAP_TF2": float(rnap_tf2),
        "RNAP_TF1_L1": float(rnap_tf1_l1),
        "RNAP_TF2_L1": float(rnap_tf2_l1),
        "RNAP_TF2_L2": float(rnap_tf2_l2),
        "TF_only": float(tf_only),

        "n_loops": float(n_loops),
        "f_loops": float(f_loops),
    }
