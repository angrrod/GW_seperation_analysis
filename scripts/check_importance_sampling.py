"""Compare relative-binning and full-frequency weights on one saved H1/L1 injection.

Dingo supplies one set of paired A/B draws and the log proposal density for
each draw. Score those same rows twice with the same prior and mass cuts,
changing only how the likelihood is evaluated.

Compare the two effective sample sizes (ESS). A much higher full-frequency
ESS points to binning as a contributor. Low ESS with both likelihoods means
each weighted posterior is dominated by a few draws.
The optional CSV shows how the likelihood and weight changed for each draw.
"""

import argparse
import logging
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
from bilby.core.prior import Constraint
from bilby.gw.detector import InterferometerList
from bilby.gw.likelihood import GravitationalWaveTransient

from Pipeline import DINGO_pipeline, DingoModelType
from Pipeline.Dingo_NF_pipeline import JointImportanceSamplingResult, JointPosteriorSampler
from methods.JointLikelihoodlMethod import JointLikelihoodlMethod
from scenario import GWScenario
from scripts.Calibration_test import MASS_KEYS, pair_passes_mass_cuts


DETECTORS = ("H1", "L1")


class FullFrequencyJointLikelihood(GravitationalWaveTransient):
    """Evaluate the exact likelihood, including the cross term between A and B."""

    def log_likelihood_ratio(self, parameters=None):
        parameters = self.parameters if parameters is None else parameters
        # The flow samples t_A and the separation. Recover t_B for Bilby.
        a = {key[:-2]: value for key, value in parameters.items() if key.endswith("_A")}
        b = {key[:-2]: value for key, value in parameters.items() if key.endswith("_B")}
        b["geocent_time"] = a["geocent_time"] - parameters["delta_t_AB"]
        wave_a = self.waveform_generator.frequency_domain_strain(a)
        wave_b = self.waveform_generator.frequency_domain_strain(b)
        if wave_a is None or wave_b is None:
            return -np.inf

        log_ratio = 0.0
        for ifo in self.interferometers:
            # Sum the responses before squaring so both signals' cross term
            # contributes to the Gaussian noise likelihood.
            strain = ifo.get_detector_response(wave_a, a) + ifo.get_detector_response(wave_b, b)
            log_ratio += ifo.inner_product(strain).real - 0.5 * ifo.optimal_snr_squared(strain).real
        return float(log_ratio)


def load_proposals(args, scenario, logger):
    """Get paired draws and log q(theta | strain) in physical coordinates."""
    if args.proposals is not None:
        # A CSV must come from Dingo inference on the saved event selected below.
        return pd.read_csv(args.proposals.expanduser())

    import torch

    torch.manual_seed(args.seed)
    pipeline = DINGO_pipeline(
        logger, scenario, generateData=False, model_type=DingoModelType(args.model_type)
    )
    pipeline.local_settings["device"] = args.device
    model = pipeline.load_model(args.checkpoint.expanduser().resolve(strict=True))
    sampler = JointPosteriorSampler(model=model)
    context = pipeline.build_context_from_initialized_scenario()
    if set(sampler.detectors) != set(DETECTORS) or set(context["waveform"]) != set(DETECTORS):
        raise ValueError("This diagnostic requires a checkpoint and strain context for H1 and L1.")
    sampler.context = context
    # Keep every draw so each ESS is measured against the original draw count.
    sampler.run_sampler(num_samples=args.num_samples, batch_size=1000, isJoint=True)
    return sampler.samples


def compare_weights(proposals, scenario, ifos, logger):
    """Return one row per proposal with scores and weights from both methods."""
    # Use the calibration prior and its extra component-mass and duration cuts.
    prior = scenario.prior.getJointPriors(apply_scenario_controls=False)
    # Select the inputs for a fresh weighting pass, even when reusing a comparison CSV.
    columns = [key for key, value in prior.items() if not isinstance(value, Constraint)]
    columns.append("log_prob")
    missing = set(columns) - set(proposals.columns)
    if missing:
        raise ValueError(f"Missing proposal columns: {', '.join(sorted(missing))}")
    draws = proposals.loc[:, columns].reset_index(drop=True)
    if draws.empty or not np.isfinite(draws["log_prob"].to_numpy()).all():
        raise ValueError("Provide at least one proposal draw and a finite log_prob for every draw.")

    f_min = min(ifo.minimum_frequency for ifo in ifos)
    mass_support = np.array([
        pair_passes_mass_cuts(
            *masses, prior=prior, f_min=f_min, segment_duration=scenario.wg.duration
        )
        for masses in draws[MASS_KEYS].itertuples(index=False, name=None)
    ])
    joint = JointLikelihoodlMethod(scenario, logger, "joint_likl")
    # The injection is the binning reference. Give binning its own detector copy
    # because setup can modify the frequency mask.
    binned = joint.getLikelihood(deepcopy(ifos), prior=prior)
    full = FullFrequencyJointLikelihood(ifos, scenario.wg)
    print(f"Relative binning uses delta={binned.delta:g} and {binned.N_bins} bins.")

    summary = draws.copy()
    for label, likelihood in (("relative_binning", binned), ("full_frequency", full)):
        # Dingo calculates log w = log L + log prior - log q for each draw.
        # Rows outside the target support get zero weight in both calculations.
        result = JointImportanceSamplingResult(
            draws.copy(), likelihood, prior, support_mask=lambda samples: mass_support
        )
        result.importance_sample()
        samples = result.samples
        # With weights that sum to one, ESS = 1 / sum(weights**2).
        # An ESS near one means almost all the weight lands on one draw.
        weights = samples["weights"] / samples["weights"].sum()
        summary["log_prior"] = samples["log_prior"]
        summary[f"{label}_log_likelihood_ratio"] = samples["log_likelihood"] - result.log_noise_evidence
        summary[f"{label}_weight"] = weights
        print(
            f"{label}: ESS {result.n_eff:.2f}/{len(draws)}, "
            f"max weight {weights.max():.2%} (row {weights.idxmax()}), "
            f"prior-valid {np.isfinite(samples['log_prior']).sum()}"
        )

    # A positive difference means relative binning gave this draw a higher
    # log likelihood ratio than the full-frequency calculation.
    summary["binned_minus_full"] = (
        summary["relative_binning_log_likelihood_ratio"] - summary["full_frequency_log_likelihood_ratio"]
    )
    finite = summary.loc[np.isfinite(summary["binned_minus_full"]), "binned_minus_full"]
    if not finite.empty:
        print(f"Binned minus full log likelihood ratio: median {finite.median():+.4g}, "
              f"95th percentile absolute error {finite.abs().quantile(.95):.4g}")
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint", type=Path, help="Draw proposals from this Dingo checkpoint.")
    source.add_argument(
        "--proposals", type=Path,
        help="CSV of raw proposals for this same saved event, with joint parameters and log_prob.",
    )
    parser.add_argument("--model-type", choices=[m.value for m in DingoModelType], default="gauss")
    parser.add_argument("--scenario-id", help="Saved scenario ID. Defaults to the configured scenario.")
    parser.add_argument("--num-samples", type=int, default=65536, help="Draw count in checkpoint mode.")
    parser.add_argument("--seed", type=int, default=42, help="Sampling seed in checkpoint mode.")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--output", type=Path, help="Optional CSV with both weights and likelihoods per draw.")
    args = parser.parse_args(argv)
    if args.num_samples < 1:
        parser.error("--num-samples must be positive")

    logger = logging.getLogger(__name__)
    scenario = GWScenario(logger)
    scenario.scenarioId = args.scenario_id or scenario.scenarioId
    # Rebuild the same event from its saved detector noise and injection parameters.
    scenario.configs["scenario"]["generate_new_signal"] = False
    for path in (scenario.getScenarioPath(), scenario.getSignalPath()):
        if not path.is_file():
            raise FileNotFoundError(f"Missing saved scenario input: {path}")
    scenario.setUpScenario()
    ifos_by_name = {ifo.name: ifo for ifo in scenario.ifos}
    ifos = InterferometerList([ifos_by_name[name] for name in DETECTORS])
    print(f"Saved scenario {scenario.scenarioId!r}, detectors {', '.join(DETECTORS)}")
    summary = compare_weights(load_proposals(args, scenario, logger), scenario, ifos, logger)
    if args.output is not None:
        summary.to_csv(args.output.expanduser(), index_label="proposal_row")
    return summary


if __name__ == "__main__":
    main()
