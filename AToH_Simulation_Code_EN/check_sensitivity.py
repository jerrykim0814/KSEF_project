"""Recalculate the weight sensitivity results and compare them with slide 12.

python3 check_sensitivity.py
python3 check_sensitivity.py --data-dir path/to/merged
python3 check_sensitivity.py --runs path/to/ABC path/to/DEFG path/to/H

The analysis runs in sensitivity/code/run_sensitivity.py.
This script locates the inputs, checks the results and prints a summary.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

from sensitivity.code import run_sensitivity as analysis

ROOT = Path(__file__).resolve().parent
FILES = ("replicates_A_H.csv", "scenarios_A_H.csv")


def locate_inputs(directory):
    downloads = Path.home() / "Downloads" / "AToH_Result"
    locations = [directory] if directory else [
        ROOT / "sensitivity" / "data",
        ROOT / "data",
        downloads / "CTL_NK_weight_sensitivity_20261212" / "data",
        downloads / "CTL_NK_A_H_integrated_20261212" / "merged",
    ]
    for folder in locations:
        paths = [folder / name for name in FILES]
        if all(path.is_file() for path in paths):
            print(f"Input folder  {folder.resolve()}")
            return paths
    raise FileNotFoundError(
        f"Could not find {' and '.join(FILES)} in the same folder. "
        "Specify their folder with --data-dir or use --runs ABC DEFG H."
    )


def from_runs(folders, temp):
    """Combine the manifests and replicate records into two temporary CSV files."""
    rows, scenarios = [], []
    for folder, expected in zip(folders, ("ABC", "DEFG", "H"), strict=True):
        manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8-sig"))
        block = analysis.read_csv(folder / "replicates.csv")
        meta = manifest["scenarios"]
        if (manifest["profile"] != "full"
                or {m["experiment"] for m in meta.values()} != set(expected)
                or {r["scenario"] for r in block} != set(meta)
                or len(block) != manifest["expected_evaluations"]):
            raise ValueError(f"The folder {folder} does not contain a complete run for {expected}.")
        rows.extend(block)
        for name, m in meta.items():
            scenarios.append(dict(scenario=name, experiment=m["experiment"],
                                  depths=json.dumps(m["depths"]), background=m["background"],
                                  condition=m["condition"], mhc_rate=m.get("mhc_rate", ""),
                                  budget=m.get("budget", "")))
    paths = [temp / name for name in FILES]
    analysis.write_csv(paths[0], rows)
    analysis.write_csv(paths[1], scenarios)
    return paths


def compare_results(output, summary):
    """Recount the scenarios from the saved rankings and confidence intervals."""
    def has_deep(row, key):
        return any(n >= 3 for n in json.loads(row[key]))

    records = analysis.read_csv(output / "scenario_optima.csv")
    tested = [r for r in records if has_deep(r, "depths_tested")]
    eligible = {r["scenario"] for r in tested}
    winners = {r["scenario"] for r in tested if has_deep(r, "observed_best_depths")}
    compatible = {r["scenario"] for r in tested if has_deep(r, "compatible_depths")}
    excluded = eligible - compatible
    inference = summary["inference"]
    checks = [
        ("Replicate records", summary["record_count"], 28352),
        ("Total scenarios", summary["scenario_count"], 103),
        ("Weight settings", summary["settings_count"], 13),
        ("Paired bootstrap draws", inference["bootstrap_samples"], 20000),
        ("Comparisons covered by the global intervals", inference["global_contrasts"], 11349),
        ("Scenarios that tested three or more layers", len(eligible), 73),
        ("Scenarios where 3+ layers ranked first by mean fitness in any setting", len(winners), 0),
        ("Scenarios ruling out 3+ layers in all settings", len(excluded), 56),
        ("Scenarios retaining 3+ layers as candidates in at least one setting", len(compatible), 17),
        ("One or two layers ranked first throughout each continuous weight range", summary["continuous_oat"]["all_pass"], True),
    ]
    for setting, expected in [("atp_minus50", (44, 29)), ("baseline", (51, 22)),
                              ("atp_plus50", (55, 18))]:
        best = [int(r["observed_best_depth"]) for r in tested if r["setting"] == setting]
        checks.append((f"{setting} first-place counts (one layer, two layers)", (best.count(1), best.count(2)), expected))
    example = "G__mhc_only__budget_400__optimistic"
    pairs = analysis.read_csv(output / "pairwise_simultaneous_ci.csv")
    match = [r for r in pairs if r["setting"] == "atp_minus50" and r["scenario"] == example
             and r["a_depth"] == "2" and r["b_depth"] == "3"]
    values = None
    if len(match) == 1:
        values = tuple(round(float(match[0][k]), 4)
                       for k in ("mean", "simultaneous_ci_low", "simultaneous_ci_high"))
    checks.append(("Experiment G, three minus two layers (mean, lower 95% bound, upper 95% bound)", values, (-0.0366, -0.2805, 0.2073)))
    print("\nComparison with slide 12")
    for label, value, target in checks:
        status = "MATCH" if value == target else f"MISMATCH, expected {target}"
        print(f"  {label}  {value}  [{status}]")
    print(f"\nResults folder  {output}")
    return all(value == target for _, value, target in checks)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--data-dir", type=Path, help="Folder containing the two merged A-H CSV files")
    source.add_argument("--runs", nargs=3, type=Path, metavar=("ABC", "DEFG", "H"),
                        help="Full results folders in the order A-C, D-G and H")
    parser.add_argument("--output", type=Path, help="New folder for the results")
    args = parser.parse_args()
    output = (args.output or ROOT / "rerun" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")).resolve()
    try:
        with TemporaryDirectory() as tmp:
            raw, meta = from_runs(args.runs, Path(tmp)) if args.runs else locate_inputs(args.data_dir)
            if output.exists():
                parser.error(f"The folder {output} already exists. Choose a new --output path to preserve previous results.")
            summary = analysis.main(["--input", str(raw), "--scenarios", str(meta),
                                     "--output", str(output), "--bootstrap-samples", "20000",
                                     "--seed", "20261212", "--confidence", "0.95"])
        return 0 if compare_results(output, summary) else 1
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
