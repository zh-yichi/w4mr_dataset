#!/usr/bin/env python3
"""Run CCSD + AFQMC/pt2ccsd + AFQMC/pt2ccsd_wrong for every molecule in the
W4-MR dataset and collect the results.

Layout
------
    geometry/*.xyz        input geometries (line 1: natoms, line 2: "<name> charge=<c> mult=<m>")
    script/run_w4mr.py    this driver
    script/work/<name>/   per-molecule scratch (integral files, raw afqmc.out)
    script/results/       collected outputs (one dir, everything worth keeping)

Usage
-----
    python run_w4mr.py all              # run every molecule (each in its own subprocess) then collect
    python run_w4mr.py all b2 c2 o3     # run only the named molecules then collect
    python run_w4mr.py run b2           # run a single molecule in-process (used internally by `all`)
    python run_w4mr.py collect          # (re)build results/summary.{csv,json,out} from whatever outputs exist

Each `run` produces, under results/:
    <name>_scf.json                  UHF + CCSD energies
    <name>_afqmc_pt2ccsd.out         AFQMC with the correct pt2ccsd trial
    <name>_afqmc_pt2ccsd_wrong.out   AFQMC with the pt2ccsd_wrong trial
"""

import os
os.environ.setdefault("XLA_PYTHON_CLIENT_ALLOCATOR", "platform")

import sys
import re
import csv
import json
import glob
import shutil
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
GEOM_DIR = os.path.abspath(os.path.join(HERE, "..", "geometry"))
WORK_DIR = os.path.join(HERE, "work")
RESULT_DIR = os.path.join(HERE, "results")

BASIS = "ccpvdz"

# Shared AFQMC options (mirrors example.py). `trial` is set per run.
AFQMC_OPTIONS = {
    "eql_time": 10,
    "n_blocks": 10,
    "n_walkers": 300,
    "max_memory": 8000,
    "seed": 17,
    "mix_precision": True,
}

# The two AFQMC trials the study compares, and the output basename for each.
TRIALS = {
    "pt2ccsd": "upt2ccsd",
    "pt2ccsd_wrong": "upt2ccsd_wrong",
}


# --------------------------------------------------------------------------- #
# geometry parsing
# --------------------------------------------------------------------------- #
def parse_xyz(path):
    """Return (name, charge, mult, atoms_string) from an xyz file.

    Line 1: number of atoms. Line 2: "<name> charge=<c> mult=<m>" (2S+1).
    """
    with open(path) as f:
        lines = [ln.rstrip("\n") for ln in f]

    natoms = int(lines[0].split()[0])
    header = lines[1]

    name = os.path.splitext(os.path.basename(path))[0]
    m = re.search(r"charge\s*=\s*(-?\d+)", header)
    charge = int(m.group(1)) if m else 0
    m = re.search(r"mult\s*=\s*(\d+)", header)
    mult = int(m.group(1)) if m else 1

    atom_lines = [ln for ln in lines[2:2 + natoms] if ln.strip()]
    atoms = "\n".join(atom_lines)
    return name, charge, mult, atoms


def all_molecule_names():
    names = []
    for path in sorted(glob.glob(os.path.join(GEOM_DIR, "*.xyz"))):
        names.append(os.path.splitext(os.path.basename(path))[0])
    return names


# --------------------------------------------------------------------------- #
# single-molecule run (in-process)
# --------------------------------------------------------------------------- #
def run_molecule(name):
    """Run UHF, CCSD and both AFQMC trials for one molecule.

    Runs inside work/<name>/ so the integral/scratch files (FCIDUMP_chol,
    amplitudes.npz, options.bin, afqmc.out) never collide between molecules.
    """
    import jax
    jax.config.update("jax_enable_x64", True)

    import numpy as np
    from pyscf import gto, scf, cc
    from afqmc import integral, launch_afqmc

    xyz = os.path.join(GEOM_DIR, f"{name}.xyz")
    mol_name, charge, mult, atoms = parse_xyz(xyz)
    spin = mult - 1  # pyscf spin = 2S = mult - 1

    os.makedirs(RESULT_DIR, exist_ok=True)
    work = os.path.join(WORK_DIR, name)
    os.makedirs(work, exist_ok=True)
    os.chdir(work)

    print(f"\n{'#' * 60}\n# {name}: charge={charge} mult={mult} (spin={spin})\n{'#' * 60}")

    mol = gto.M(atom=atoms, basis=BASIS, charge=charge, spin=spin,
                max_memory=40000, verbose=4)
    mol.build()

    # ---- UHF with stability optimization -------------------------------- #
    mf = scf.UHF(mol)
    mf.level_shift = 0.5
    mf.max_cycle = 100
    mf.kernel()

    for _ in range(10):
        mo_i, _, stable, _ = mf.stability(return_status=True)
        if stable:
            break
        dm = mf.make_rdm1(mo_i, mf.mo_occ)
        mf.kernel(dm0=dm)
    print(f"UHF Energy: {mf.e_tot}")

    # ---- CCSD ----------------------------------------------------------- #
    mycc = cc.CCSD(mf)
    mycc.set_frozen()
    mycc.max_cycle = 100
    mycc.kernel()
    print(f"CCSD Energy: {mycc.e_tot}")

    with open(os.path.join(RESULT_DIR, f"{name}_scf.json"), "w") as f:
        json.dump({
            "name": name,
            "charge": charge,
            "mult": mult,
            "spin": spin,
            "natoms": mol.natm,
            "nfrozen": mycc.frozen,
            "uhf_energy": float(mf.e_tot),
            "ccsd_corr": float(mycc.e_corr),
            "ccsd_energy": float(mycc.e_tot),
        }, f, indent=2)

    # ---- integrals + Cholesky + CC amplitudes for AFQMC ----------------- #
    integral.prep_integral(mycc, chol_cut=1e-5)

    # ---- AFQMC for each trial ------------------------------------------- #
    for tag, trial in TRIALS.items():
        options = dict(AFQMC_OPTIONS)
        options["trial"] = trial
        print(f"\n=== AFQMC [{name}] trial={trial} ===")
        launch_afqmc.ph_afqmc(options)
        dest = os.path.join(RESULT_DIR, f"{name}_afqmc_{tag}.out")
        shutil.move("afqmc.out", dest)
        print(f"saved {dest}")


# --------------------------------------------------------------------------- #
# driver: run each molecule in its own subprocess
# --------------------------------------------------------------------------- #
def run_all(names):
    os.makedirs(RESULT_DIR, exist_ok=True)
    log_dir = os.path.join(RESULT_DIR, "logs")
    os.makedirs(log_dir, exist_ok=True)

    failed = []
    for name in names:
        print(f"\n>>> {name} ...", flush=True)
        log_path = os.path.join(log_dir, f"{name}.log")
        with open(log_path, "w") as logf:
            proc = subprocess.run(
                [sys.executable, os.path.abspath(__file__), "run", name],
                stdout=logf, stderr=subprocess.STDOUT,
            )
        if proc.returncode != 0:
            print(f"    FAILED (rc={proc.returncode}) -- see {log_path}", flush=True)
            failed.append(name)
        else:
            print(f"    done -- log: {log_path}", flush=True)

    collect()
    if failed:
        print(f"\n{len(failed)} molecule(s) failed: {', '.join(failed)}")
    else:
        print("\nAll molecules finished successfully.")


# --------------------------------------------------------------------------- #
# result collection
# --------------------------------------------------------------------------- #
def _parse_afqmc_out(path):
    """Pull (guide_e, guide_err, trial_e, trial_err) from an AFQMC/pt2ccsd out."""
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        text = f.read()

    out = {}
    m = re.search(r"\[Guide\]\s*Energy \(Ha\)\s*(-?\d+\.\d+)\s*\+/-\s*(\d+\.\d+)", text)
    if m:
        out["guide"] = float(m.group(1))
        out["guide_err"] = float(m.group(2))
    m = re.search(r"\[Trial\]+\s*Energy \(Ha\)\s*(-?\d+\.\d+)\s*\+/-\s*(\d+\.\d+)", text)
    if m:
        out["trial"] = float(m.group(1))
        out["trial_err"] = float(m.group(2))
    return out


def collect():
    os.makedirs(RESULT_DIR, exist_ok=True)
    rows = []
    for name in all_molecule_names():
        scf_path = os.path.join(RESULT_DIR, f"{name}_scf.json")
        if not os.path.exists(scf_path):
            continue  # not run yet
        with open(scf_path) as f:
            scf = json.load(f)

        good = _parse_afqmc_out(os.path.join(RESULT_DIR, f"{name}_afqmc_pt2ccsd.out"))
        wrong = _parse_afqmc_out(os.path.join(RESULT_DIR, f"{name}_afqmc_pt2ccsd_wrong.out"))

        rows.append({
            "name": name,
            "uhf": scf["uhf_energy"],
            "ccsd": scf["ccsd_energy"],
            # AFQMC/pt2CCSD (correct trial): guide + trial, each with error
            "pt2ccsd_guide": good.get("guide"),
            "pt2ccsd_guide_err": good.get("guide_err"),
            "pt2ccsd_trial": good.get("trial"),
            "pt2ccsd_trial_err": good.get("trial_err"),
            # AFQMC/pt2CCSD_wrong: guide + trial, each with error
            "pt2ccsd_wrong_guide": wrong.get("guide"),
            "pt2ccsd_wrong_guide_err": wrong.get("guide_err"),
            "pt2ccsd_wrong_trial": wrong.get("trial"),
            "pt2ccsd_wrong_trial_err": wrong.get("trial_err"),
        })

    csv_path = os.path.join(RESULT_DIR, "summary.csv")
    fields = ["name", "uhf", "ccsd",
              "pt2ccsd_guide", "pt2ccsd_guide_err",
              "pt2ccsd_trial", "pt2ccsd_trial_err",
              "pt2ccsd_wrong_guide", "pt2ccsd_wrong_guide_err",
              "pt2ccsd_wrong_trial", "pt2ccsd_wrong_trial_err"]
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([column_label(fld) for fld in fields])
        for r in rows:
            w.writerow([r.get(fld) for fld in fields])

    with open(os.path.join(RESULT_DIR, "summary.json"), "w") as f:
        json.dump(rows, f, indent=2)

    write_summary_table(rows, fields, os.path.join(RESULT_DIR, "summary.out"))

    print(f"\nCollected {len(rows)} molecule(s) -> {csv_path}")
    for r in rows:
        print(f"  {r['name']:8s}  CCSD={r['ccsd']}  "
              f"pt2ccsd={r['pt2ccsd_trial']}  "
              f"pt2ccsd_wrong={r['pt2ccsd_wrong_trial']}")
    return rows


def column_label(field):
    """Header text for a field: every stochastic error column shows as 'error'."""
    return "error" if field.endswith("_err") else field


def write_summary_table(rows, fields, path):
    """Render `rows` as an aligned, human-readable table -> summary.out.

    Each column is padded to the width of the widest of its header and values,
    so the header names line up above the numbers they label.
    """
    # How each field is rendered as text (floats to fixed precision).
    energy_cols = {
        "uhf", "ccsd",
        "pt2ccsd_guide", "pt2ccsd_trial",
        "pt2ccsd_wrong_guide", "pt2ccsd_wrong_trial",
    }
    err_cols = {
        "pt2ccsd_guide_err", "pt2ccsd_trial_err",
        "pt2ccsd_wrong_guide_err", "pt2ccsd_wrong_trial_err",
    }

    def fmt(field, value):
        if value is None:
            return "-"
        if field in energy_cols:
            return f"{value:.6f}"
        if field in err_cols:
            return f"{value:.5f}"
        return str(value)

    # Column widths: max of header label and all cell strings.
    headers = [column_label(f) for f in fields]
    cells = [[fmt(f, r.get(f)) for f in fields] for r in rows]
    widths = [len(h) for h in headers]
    for row in cells:
        for i, c in enumerate(row):
            widths[i] = max(widths[i], len(c))

    # Left-align the name column, right-align everything else (numbers).
    def render(values):
        parts = []
        for i, (v, w) in enumerate(zip(values, widths)):
            parts.append(v.ljust(w) if i == 0 else v.rjust(w))
        return "  ".join(parts)

    header = render(headers)
    sep = "-" * len(header)
    lines = [header, sep]
    lines += [render(row) for row in cells]

    with open(path, "w") as f:
        f.write("W4-MR dataset: CCSD + AFQMC (pt2CCSD and pt2CCSD_wrong) summary\n")
        f.write("Energies in Hartree; 'error' columns are stochastic (blocking) error bars.\n\n")
        f.write("\n".join(lines) + "\n")


# --------------------------------------------------------------------------- #
def main():
    args = sys.argv[1:]
    if not args:
        print(__doc__)
        sys.exit(1)

    cmd = args[0]
    if cmd == "run":
        if len(args) != 2:
            sys.exit("usage: python run_w4mr.py run <name>")
        run_molecule(args[1])
    elif cmd == "all":
        names = args[1:] if len(args) > 1 else all_molecule_names()
        run_all(names)
    elif cmd == "collect":
        collect()
    else:
        sys.exit(f"unknown command: {cmd}\n\n{__doc__}")


if __name__ == "__main__":
    main()
