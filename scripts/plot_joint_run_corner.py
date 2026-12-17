"""Overlay the weighted joint posteriors from saved Bilby runs."""

import argparse
import ast
import json
from pathlib import Path
from textwrap import fill

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from utils.paths import get_base_output_dir, get_postprocessing_dir
from utils.posterior_plots import plot_corner_overlay


DEFAULT_RUNS = tuple(range(100, 105))
DEFAULT_PARAMETERS = (
    "chirp_mass_A", "mass_ratio_A", "geocent_time_A",
    "chirp_mass_B", "mass_ratio_B", "geocent_time_B",
)
LABELS = {
    "chirp_mass_A": r"$\mathcal{M}_A$ [$M_\odot$]",
    "chirp_mass_B": r"$\mathcal{M}_B$ [$M_\odot$]",
    "mass_ratio_A": r"$q_A$",
    "mass_ratio_B": r"$q_B$",
    "geocent_time_A": r"Geocentric $t_A$ [s]",
    "geocent_time_B": r"Geocentric $t_B$ [s]",
    "delta_t_AB": r"$t_A-t_B$ [s]",
}
for side in "AB":
    LABELS.update({
        f"luminosity_distance_{side}": rf"$d_{{L,{side}}}$ [Mpc]",
        f"ra_{side}": rf"$\mathrm{{RA}}_{side}$ [rad]",
        f"dec_{side}": rf"$\mathrm{{Dec}}_{side}$ [rad]",
        f"theta_jn_{side}": rf"$\theta_{{JN,{side}}}$ [rad]",
        f"psi_{side}": rf"$\psi_{side}$ [rad]",
        f"phase_{side}": rf"$\phi_{side}$ [rad]",
    })


def read_run_posterior(run_dir, parameters):
    path = run_dir / "log_dynesty_joint_likl_" / "joint_likl_result.json"
    with path.open() as handle:
        result = json.load(handle)
    nested = result.get("nested_samples")
    if not nested:
        raise ValueError(f"{path} has no saved nested samples.")

    draws = pd.DataFrame(nested["content"])
    if {"geocent_time_A", "delta_t_AB"}.issubset(draws):
        draws["geocent_time_B"] = draws["geocent_time_A"] - draws["delta_t_AB"]
    fixed = {}
    if parameters is None:
        sampled = list(result["search_parameter_keys"])
        # Include B's reconstructed time alongside the sampled time separation.
        if "geocent_time_B" in draws and "geocent_time_B" not in sampled:
            sampled.append("geocent_time_B")
        parameters = sorted(sampled, key=lambda key: (not key.endswith("_A"), not key.endswith("_B")))
        posterior = result["posterior"]["content"]
        fixed = {key: posterior[key][0] for key in result.get("fixed_parameter_keys", [])}
    columns = [*parameters, "weights"]
    missing = set(columns) - set(draws)
    if missing:
        raise ValueError(f"{path} is missing columns {', '.join(sorted(missing))}.")
    draws = draws.loc[:, columns]
    weights = draws["weights"]
    if not np.isfinite(draws.to_numpy()).all() or (weights < 0).any() or (weights > 0).sum() < 2:
        raise ValueError(f"{path} must contain finite samples and at least two positive posterior weights.")
    # Keep joint draws intact and use Bilby's posterior weights within each run.
    return draws.loc[weights > 0], fixed


def read_logged_injection(run_dir):
    path = run_dir / "my_run.log"
    if not path.is_file():
        return None
    marker = "$$$ inject_params: "
    signals = [
        ast.literal_eval(line.split(marker, 1)[1])
        for line in path.read_text().splitlines() if marker in line
    ]
    if len(signals) != 2:
        return None
    truth = {
        f"{name}_{side}": value
        for side, signal in zip("AB", signals, strict=True)
        for name, value in signal.items()
    }
    truth["delta_t_AB"] = truth["geocent_time_A"] - truth["geocent_time_B"]
    return truth


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", type=int, default=DEFAULT_RUNS,
                        help="Run numbers to overlay. Defaults to 100 through 104.")
    parser.add_argument("--input-dir", type=Path, default=get_base_output_dir() / "HPC_diagnostics",
                        help="Directory containing the joint_run_N folders.")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--parameters", nargs="+",
                           help="Posterior columns to plot. Defaults to the mass and time parameters.")
    selection.add_argument("--all-parameters", action="store_true",
                           help="Plot all sampled parameters and the reconstructed arrival time of B.")
    parser.add_argument("--output", type=Path, help="Path to the output figure.")
    args = parser.parse_args(argv)
    if len(set(args.runs)) != len(args.runs) or min(args.runs) < 1:
        parser.error("--runs requires distinct positive run numbers")
    parameters = args.parameters or DEFAULT_PARAMETERS
    if len(set(parameters)) != len(parameters) or "weights" in parameters:
        parser.error("--parameters requires distinct posterior parameters")

    posteriors = {}
    fixed_by_run = {}
    injections = []
    for run in args.runs:
        run_dir = args.input_dir.expanduser() / f"joint_run_{run}"
        label = f"Run {run}"
        posteriors[label], fixed_by_run[label] = read_run_posterior(
            run_dir, None if args.all_parameters else parameters,
        )
        injections.append(read_logged_injection(run_dir))
    if args.all_parameters:
        first = next(iter(posteriors.values()))
        parameters = list(first.columns.drop("weights"))
        if any(set(draws.columns) != set(first.columns) for draws in posteriors.values()):
            parser.error("The runs have different sampled parameters. Select shared columns with --parameters.")

    truths = []
    labels = [LABELS.get(key, key) for key in parameters]
    # A shared injection marker is appropriate only when the logs agree.
    injection = injections[0]
    if injection and all(value == injection for value in injections) and all(
        key in injection for key in parameters
    ):
        truths = [[injection[key] for key in parameters]]
        # Show small time differences in milliseconds around the common injection.
        for side in "AB":
            key = f"geocent_time_{side}"
            if key in parameters:
                index = parameters.index(key)
                for draws in posteriors.values():
                    draws[key] = 1000 * (draws[key] - injection[key])
                labels[index] = rf"Geocentric $t_{side}-t_{{{side},\mathrm{{inj}}}}$ [ms]"
                truths[0][index] = 0.0

    colors = [f"C{i % 10}" for i in range(len(posteriors))]
    fig = plot_corner_overlay(
        posteriors, parameters, truths, colors,
        labels=labels, levels=(0.50, 0.90), range_quantiles=(0.001, 0.999),
    )
    fig.suptitle("Joint posterior comparison (50% and 90% contours)")
    fixed = next(iter(fixed_by_run.values()))
    if fixed and all(values == fixed for values in fixed_by_run.values()):
        caption = fill(
            "Fixed in all runs  " + ", ".join(f"{key} = {value:g}" for key, value in fixed.items()),
            width=100,
        )
        fig.text(0.5, 0.96, caption, ha="center", va="top")
    elif any(fixed_by_run.values()):
        for label, values in fixed_by_run.items():
            print(f"{label} fixed parameters {values}")

    if tuple(args.runs) == DEFAULT_RUNS:
        default_output = get_postprocessing_dir() / "nested_run_comparison_100_104" / "posterior_corner"
    else:
        run_numbers = "_".join(map(str, args.runs))
        default_output = get_postprocessing_dir() / f"joint_runs_{run_numbers}_corner"
    default_output = (
        default_output.with_name(f"{default_output.name}_all_parameters.pdf")
        if args.all_parameters else default_output.with_suffix(".png")
    )
    output = (args.output or default_output).expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Corner plot saved to {output}")


if __name__ == "__main__":
    main()
