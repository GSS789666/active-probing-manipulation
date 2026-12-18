"""Reproduce the Study VI experiments on contact-induced displacement."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
INPUTS = ("train_features.csv.gz", "revision.jsonl")
MEANS = dict(interaction94=214/4096, gap98vs94=85/4096,
             early=0, net=19/4096, analytic=62/4096)
LOSSES = dict(early=763, split=763, net=744, analytic=701)


def run(script, *args):
    print(f"Running {script}", flush=True)
    subprocess.run([sys.executable, "-u", str(ROOT / "exp" / script), *args],
                   cwd=ROOT, check=True)


def smoke():
    sys.path.insert(0, str(ROOT / "exp"))
    import check_revision
    import newtrial
    import train_features
    from decision import choose_view
    import numpy as np

    sample = train_features.example(44)
    assert sample["centerplace"] == 1 and sample["offsetplace"] == 0
    assert sample["centerlift"] == sample["offsetlift"] == 1
    assert choose_view(np.linspace(0, 1, 16), 6).sum() == 6
    row = newtrial.job(256)
    assert len(row["X"]) == 52 and len(row["mixed"]["touch"]) == 40
    assert check_revision.replay((256, row)) == 12
    print("Smoke test passed (two layouts, 12 trajectory checks).")


def table(name, key):
    with (OUT / name).open(newline="", encoding="utf-8-sig") as f:
        return {r[key]: r for r in csv.DictReader(f)}


def compare():
    primary = table("primary.csv", "name")
    summary = table("summary.csv", "method")
    assert set(primary) == set(MEANS)
    ok = True
    for k, expected in MEANS.items():
        actual = float(primary[k]["mean"])
        print(f"{k:16} {actual:+.8f}  reference {expected:+.8f}")
        ok &= int(primary[k]["n"]) == 256 and abs(actual - expected) < 1e-10
    for k, expected in LOSSES.items():
        actual = int(summary[k]["loss"])
        print(f"{k:16} {actual:9d}  reference {expected}")
        ok &= actual == expected
    if not ok:
        raise SystemExit("Reference mismatch. Inspect the input records and environment.")
    print("All five mean contrasts and four loss totals match the reference.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["smoke", "simulate", "replay", "compare"])
    parser.add_argument("--archive", type=Path, help="Local Research_Materials.zip for replay")
    parser.add_argument("--workers", type=int, default=4, help="Simulation worker count")
    parser.add_argument("--full", action="store_true", help="Include sensitivity seeds and trajectory audit")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Use normal Python mode so that scientific checks run.")
    if args.workers < 1:
        parser.error("Choose at least one worker.")
    if args.archive and args.mode != "replay":
        parser.error("--archive requires replay mode.")
    if args.full and args.mode not in ("simulate", "replay"):
        parser.error("--full requires simulate or replay mode.")
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[key] = "1"
    os.environ["SIM_WORKERS"] = str(args.workers)
    if args.mode == "smoke":
        return smoke()
    if args.mode == "compare":
        return compare()
    OUT.mkdir(exist_ok=True)
    if args.archive:
        with zipfile.ZipFile(args.archive) as z:
            files = {f: z.read("revision/results/" + f) for f in INPUTS}
        for name, data in files.items():
            path = OUT / name
            if path.exists() and path.read_bytes() != data:
                parser.error(f"{path} differs from the archive. Use a fresh checkout.")
        for name, data in files.items():
            if not (OUT / name).exists():
                (OUT / name).write_bytes(data)
    if args.mode == "simulate":
        if any((OUT / f).exists() for f in INPUTS):
            parser.error("Inputs already exist. Use replay or a fresh checkout.")
        run("train_features.py")
        run("newtrial.py")
    if not all((OUT / f).is_file() for f in INPUTS):
        parser.error("Provide --archive, supply both inputs in results/, or run simulate.")
    with (OUT / "revision.jsonl").open(encoding="utf-8") as f:
        seeds = [json.loads(line)["seed"] for line in f]
    if seeds != list(range(13200000, 13204096)):
        parser.error("Expected 4,096 complete ordered evaluation records.")
    options = [] if args.full else ["--primary-only"]
    run("estimate.py", *options)
    run("assessment.py", *options)
    if args.full:
        run("simultaneous.py")
        run("check_revision.py")
    compare()


if __name__ == "__main__":
    main()
