#!/usr/bin/env python3
import os
import json
from tqdm import tqdm
from multiprocessing import Pool, cpu_count

from gene_regulation.kernel import GCMC
from gene_regulation.species import default_schema
from gene_regulation.energy import Energy, EParams


def update_dict(d, u):
    """
    Recursive dictionary updater. Used to merge sweep parameters into base config.
    """
    for k, v in u.items():
        if isinstance(v, dict) and k in d:
            update_dict(d[k], v)
        else:
            d[k] = v


# ---------------------------------------------------------------------
# Function executed in PARALLEL for each sweep
# ---------------------------------------------------------------------
def run_single_sweep(args):
    sweep, base_params, base_dir = args

    # Clone base parameters into this sweep instance
    params = json.loads(json.dumps(base_params))
    update_dict(params, sweep)

    # Prepare output directory
    run_id = sweep.get("run_id", 1)
    run_dir = os.path.join(base_dir, f"{params['output']['prefix']}{run_id}")
    os.makedirs(run_dir, exist_ok=True)

    print(f"\n=== Starting Run {run_id} ===")
    print(f"Temperature: {params['simulation']['temperature']}")
    print(f"RNAP activity: {params['species']['RNAP']['activity']}")
    print(f"TF activity:   {params['species']['TF']['activity']}")
    print(f"Ligand act.:   {params['species']['Ligand']['activity']}")

    # -----------------------------------------------------------
    # Build species schema
    # -----------------------------------------------------------
    schema = default_schema(
        lambda_R=params["species"]["RNAP"]["activity"],
        lambda_T=params["species"]["TF"]["activity"],
        lambda_L=params["species"]["Ligand"]["activity"],
        cap_R=params["species"]["RNAP"]["capacity"],
        cap_TF=params["species"]["TF"]["capacity"],
        cap_L=params["species"]["Ligand"]["capacity"],
    )

    # -----------------------------------------------------------
    # Build Energy parameters (incl. NEW loop parameters)
    # -----------------------------------------------------------
    eparams = EParams(
        eps_RD_spec=params["interactions"]["eps_RD_spec"],
        eps_RD_nonspec=params["interactions"]["eps_RD_nonspec"],
        eps_TD=params["interactions"]["eps_TD"],
        eps_TR=params["interactions"]["eps_TR"],
        eps_TT=params["interactions"]["eps_TT"],
        eps_TL=params["interactions"]["eps_TL"],
        eps_RL=params["interactions"]["eps_RL"],
        w_RR=params["interactions"]["w_RR"],
        w_TT=params["interactions"]["w_TT"],
        w_TR=params["interactions"]["w_TR"],

        k_l=params["looping"]["loop_elasticity_k"],
        L0=params["looping"]["loop_preferred_length"],
        w_loop=params["looping"]["w_loop"],

        # NEW LOOP INSIDE SETTINGS
        d_min_loop=params["looping"].get("d_min_loop", 1),
        loop_inside_interactions=params["looping"].get("loop_inside_interactions", True),
    )

    energy = Energy(params=eparams, temp=params["simulation"]["temperature"])

    # -----------------------------------------------------------
    # Construct the GCMC simulation kernel
    # -----------------------------------------------------------
    sim = GCMC(
        L=params["lattice"]["n_sites_total"],
        schema=schema,
        energy=energy,
        seed=params["simulation"]["random_seed"],
        frac_specific=params["lattice"]["frac_specific"],
        log_base=run_dir,
    )

    # -----------------------------------------------------------
    # NEW: Configure all loop behavior here in a clean, modular way
    # -----------------------------------------------------------
    sim.configure_looping(params["looping"])

    # -----------------------------------------------------------
    # Run Monte Carlo simulation
    # -----------------------------------------------------------
    sim.run(
        equil=params["simulation"]["n_equilibration_steps"],
        prod=params["simulation"]["n_production_steps"],
        every=params["simulation"]["sampling_interval"],
        config_interval=params["simulation"]["sampling_interval"],
    )

    print(f"✅ Run {run_id} completed successfully.\n")
    return run_id


# ---------------------------------------------------------------------
# MAIN PARALLEL DRIVER
# ---------------------------------------------------------------------
def main():
    with open("config/params.json") as f:
        base_params = json.load(f)

    try:
        with open("config/sweep_params.json") as f:
            sweeps = json.load(f)
            sweeps = sweeps if isinstance(sweeps, list) else [sweeps]
    except FileNotFoundError:
        sweeps = [{"run_id": 1}]

    base_dir = base_params["output"]["base_dir"]
    os.makedirs(base_dir, exist_ok=True)

    NCPU = cpu_count()
    print(f"\nUsing {NCPU} CPU cores.\n")

    task_args = [(sweep, base_params, base_dir) for sweep in sweeps]

    with Pool(NCPU) as pool:
        list(tqdm(pool.imap_unordered(run_single_sweep, task_args),
                  total=len(task_args),
                  desc="Parallel sweep runs",
                  ncols=80))

    print("\n🎉 All sweeps completed.\n")


if __name__ == "__main__":
    main()
