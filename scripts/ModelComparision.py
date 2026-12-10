import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from Pipeline import DINGO_pipeline, DingoModelType
from scenario.setUpLoggerScenario import setUpLoggerScenario
from utils.paths import get_postprocessing_dir
from utils.posterior_comparison import (
    histogram_overlap_kl,
    joint_overlap_kl,
    reference_prior_violations,
    waveform_mismatch,
)
from utils.posterior_plots import plot_corner_overlay
from utils.utils import join_waveform_posteriors, load_nested_sampling_results


DEFAULT_CORNER_PARAMETERS = (
    "chirp_mass_A", "mass_ratio_A", "geocent_time_A",
    "chirp_mass_B", "mass_ratio_B", "geocent_time_B",
)


def load_reference(logger, path=None):
    reference = join_waveform_posteriors(load_nested_sampling_results(logger, path))
    reference["delta_t_AB"] = reference["geocent_time_A"] - reference["geocent_time_B"]
    if reference.empty or not np.isfinite(reference.to_numpy()).all():
        raise ValueError("The nested-sampling posterior must contain finite paired draws.")
    return reference


def Main(args):
    output_dir = Path(getattr(args, "output_dir", get_postprocessing_dir() / "model_comparison"))
    scenario, logger, plot_dir, _ = setUpLoggerScenario(
        log_dir=output_dir, out_dir=output_dir, saved_scenario_id="test_correlation_lower"
    )
    reference = load_reference(logger, getattr(args, "nested_results", None))
    corner_parameters = list(getattr(args, "corner_parameters", DEFAULT_CORNER_PARAMETERS))
    truth_parameters = scenario.build_ref_injection(scenario.injct_params_waves)
    truth_parameters["delta_t_AB"] = truth_parameters["geocent_time_A"] - truth_parameters["geocent_time_B"]
    missing = set(corner_parameters) - (set(reference.columns) & truth_parameters.keys())
    if missing:
        raise ValueError(f"Corner parameters must be present in the reference and injection: {sorted(missing)}")
    target_prior = scenario.prior.getJointPriors(apply_scenario_controls=False)
    violations = reference_prior_violations(reference, target_prior)
    fraction_outside = violations.any(axis=1).mean()
    for column, count in violations.sum().items():
        if count:
            bound = target_prior[column]
            logger.warning(
                "%d/%d nested draws for %s are outside the Dingo target prior [%g, %g]. "
                "Nested range [%g, %g].",
                count, len(reference), column, bound.minimum, bound.maximum,
                reference[column].min(), reference[column].max(),
            )
    samples_by_model = {}
    joint_rows = {}
    mismatch_rows = []
    for model_type in DingoModelType:
        pipeline = DINGO_pipeline(
            logger, scenario, generateData=False, model_type=model_type
        )
        checkpoint = getattr(args, f"{model_type.value}_checkpoint", None) or args.checkpoint_name
        checkpoint = pipeline.train_dir / Path(checkpoint).expanduser()
        joint_row = {
            "model": model_type.value,
            "parameter": "joint",
            "reference_draws": len(reference),
            "reference_fraction_outside_prior": fraction_outside,
        }
        if fraction_outside == 1:
            joint_row.update(overlap=0.0, kl_nested_to_model_nats=np.inf,
                             estimator="disjoint_prior_support")
        joint_rows[model_type] = joint_row
        if not checkpoint.is_file():
            logger.error("Missing %s checkpoint: %s", model_type.value, checkpoint)
            joint_row["inference_status"] = "missing_checkpoint"
            for suffix in ("A", "B"):
                mismatch_rows.append({"model": model_type.value, "source": suffix,
                                      "status": "missing_checkpoint"})
            continue

        result = pipeline.infer(
            num_samples=args.num_samples_to_plot,
            model_name=checkpoint.resolve(),
            importance_sample=True,
            use_all_scenario_ifos=True,
        )
        samples = result.samples.loc[:, reference.columns]
        weights = result.samples["weights"].to_numpy(dtype=float)
        if not np.isfinite(samples.to_numpy()).all():
            raise ValueError(f"{model_type.value} returned non-finite posterior draws.")
        samples_by_model[model_type] = result.samples
        best_fit = result.samples.loc[result.samples["log_likelihood"].idxmax()]
        for suffix, injection in zip(("A", "B"), scenario.injct_params_waves, strict=True):
            recovered = {parameter: best_fit[f"{parameter}_{suffix}"] for parameter in injection}
            mismatch_rows.append({
                "model": model_type.value,
                "source": suffix,
                "waveform_mismatch": waveform_mismatch(scenario.wg, scenario.ifos, injection, recovered),
                "joint_log_likelihood": best_fit["log_likelihood"],
                "status": "complete",
            })
        joint_row.update(inference_status="complete", weighted_draws=result.num_samples,
                         effective_draws=result.n_eff, proposal_draws=result.proposal_count)
        if fraction_outside < 1:
            try:
                overlap, kl = joint_overlap_kl(reference, samples, weights)
            except (ValueError, np.linalg.LinAlgError) as error:
                logger.warning("Joint KDE unavailable for %s: %s", model_type.value, error)
                joint_row["estimator"] = "joint_kde_unavailable"
            else:
                joint_row.update(overlap=overlap, kl_nested_to_model_nats=kl, estimator="joint_kde")

    # Use the same bin edges for a parameter across all model comparisons.
    rows = list(joint_rows.values())
    combined = pd.concat([reference, *(df[reference.columns] for df in samples_by_model.values())])
    limits = combined.agg(["min", "max"])
    for model_type, samples in samples_by_model.items():
        weights = samples["weights"].to_numpy(dtype=float)
        for column in reference:
            overlap, kl = histogram_overlap_kl(
                reference[column], samples[column], weights, limits=tuple(limits[column])
            )
            rows.append({
                **joint_rows[model_type],
                "parameter": column,
                "overlap": overlap,
                "kl_nested_to_model_nats": kl,
                "estimator": "marginal_histogram_64_bins",
                "reference_fraction_outside_prior": (
                    violations[column].mean() if column in violations else np.nan
                ),
            })

    metrics = pd.DataFrame(rows)
    metrics_path = output_dir / "posterior_metrics.csv"
    metrics.to_csv(metrics_path, index=False)
    logger.info("Comparison metrics written to %s.", metrics_path)
    mismatch_path = output_dir / "waveform_mismatch.csv"
    pd.DataFrame(mismatch_rows, columns=[
        "model", "source", "waveform_mismatch", "joint_log_likelihood", "status",
    ]).to_csv(mismatch_path, index=False)
    logger.info("Waveform mismatches to the injection written to %s.", mismatch_path)
    corner_path = Path(plot_dir) / "posterior_corner.png"
    posteriors = {"Nested sampling": reference}
    posteriors.update({model.value: draws for model, draws in samples_by_model.items()})
    truths = [[truth_parameters[column] for column in corner_parameters]]
    colors = ["0.25", *(f"C{i}" for i in range(len(samples_by_model)))]
    fig = plot_corner_overlay(posteriors, corner_parameters, truths, colors)
    fig.savefig(corner_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    logger.info("Posterior corner plot written to %s.", corner_path)
    print(metrics.loc[metrics["parameter"] == "joint"].to_string(index=False))
    return samples_by_model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Compare importance-weighted Dingo posteriors to joint nested sampling."
    )
    parser.add_argument("--num-samples-to-plot", type=int, default=20_000)
    parser.add_argument(
        "--checkpoint-name", default="model_latest.pt",
        help="Checkpoint filename to load from each model's training directory.",
    )
    for model_type in DingoModelType:
        parser.add_argument(
            f"--{model_type.value}-checkpoint", type=Path,
            help=f"Override the {model_type.value} checkpoint with an absolute path or filename.",
        )
    parser.add_argument("--nested-results", type=Path, help="Override the reference HDF5 file.")
    parser.add_argument(
        "--corner-parameters", nargs="+", default=DEFAULT_CORNER_PARAMETERS, metavar="PARAMETER",
        help="Columns to plot. Defaults to chirp mass, mass ratio, and arrival time for A and B.",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=get_postprocessing_dir() / "model_comparison",
        help="Directory for the metrics CSV and inference log.",
    )
    samples_by_model = Main(parser.parse_args())
    raise SystemExit(0 if len(samples_by_model) == len(DingoModelType) else 1)
