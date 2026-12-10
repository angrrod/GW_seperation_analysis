from scenario.setUpLoggerScenario import setUpLoggerScenario
from Pipeline import DINGO_pipeline, DingoModelType
from dingo.core.result import Result, make_pp_plot
from pathlib import Path
import numpy as np
import pandas as pd
from bilby.core.prior import Prior, PriorDict
from bilby.gw.conversion import chirp_mass_and_mass_ratio_to_component_masses
from bilby.gw.utils import calculate_time_to_merger
from collections.abc import Mapping
import argparse
import os
import re

GROUP_SUFFIXES = {
    "waveFormA": "A",
    "waveFormB": "B",
}

MASS_KEYS = ["chirp_mass_A", "mass_ratio_A", "chirp_mass_B", "mass_ratio_B"]
INTRINSIC_PARAMETERS = (
    "chirp_mass", "mass_ratio", "a_1", "a_2", "tilt_1", "tilt_2", "phi_12", "phi_jl",
)

MODEL_TYPES = {
    **{model_type.value: model_type for model_type in DingoModelType},
    "gaussian": DingoModelType.GAUSS,
    "elliptical": DingoModelType.MIXTURE,
}

def to_1d_numpy(values, parameter_name: str) -> np.ndarray:
    """Convert NumPy or Torch posterior samples to a finite 1D NumPy array."""
    if hasattr(values, "detach"):
        values = values.detach().cpu().numpy()

    array = np.asarray(values)
    array = np.squeeze(array)

    if array.ndim != 1:
        raise ValueError(
            f"Samples for {parameter_name!r} must be one-dimensional after "
            f"squeezing, but have shape {array.shape}."
        )

    return array

def flatten_truth(
    theta_true,
    keys: list[str],
) -> dict[str, float]:
    """
    Convert the injected A/B parameter representation into a flat dictionary.

    Supported input formats
    -----------------------
    1. List or tuple:
        [
            {"chirp_mass": ..., "mass_ratio": ...},  # A
            {"chirp_mass": ..., "mass_ratio": ...},  # B
        ]

    2. Nested dictionary:
        {
            "waveFormA": {"chirp_mass": ..., "mass_ratio": ...},
            "waveFormB": {"chirp_mass": ..., "mass_ratio": ...},
        }

    Output
    ------
        {
            "chirp_mass_A": float(...),
            "mass_ratio_A": float(...),
            "chirp_mass_B": float(...),
            "mass_ratio_B": float(...),
        }
    """

    # Convert a two-element list into the expected named structure.
    if isinstance(theta_true, (list, tuple)):
        if len(theta_true) != 2:
            raise ValueError(
                "Expected theta_true to contain exactly two waveform "
                f"parameter dictionaries, but received {len(theta_true)}."
            )

        theta_true = {
            "waveFormA": theta_true[0],
            "waveFormB": theta_true[1],
        }

    if not isinstance(theta_true, Mapping):
        raise TypeError(
            "theta_true must be either a mapping or a two-element list/tuple, "
            f"not {type(theta_true).__name__}."
        )

    flattened = {}
    source_keys = set(keys)
    if "delta_t_AB" in source_keys:
        source_keys.update(("geocent_time_A", "geocent_time_B"))

    for group_name, suffix in GROUP_SUFFIXES.items():
        if group_name not in theta_true:
            raise KeyError(
                f"Truth input has no {group_name!r} entry. "
                f"Available entries: {list(theta_true)}"
            )

        parameter_dict = theta_true[group_name]

        if not isinstance(parameter_dict, Mapping):
            raise TypeError(
                f"theta_true[{group_name!r}] must be a dictionary, "
                f"not {type(parameter_dict).__name__}."
            )

        for parameter_name, value in parameter_dict.items():
            # Avoid adding a suffix twice.
            if parameter_name.endswith(f"_{suffix}"):
                flat_name = parameter_name
            else:
                flat_name = f"{parameter_name}_{suffix}"

            # Only retain parameters requested for the P–P plot.
            if flat_name not in source_keys:
                continue

            if hasattr(value, "detach"):
                value = value.detach().cpu()

                if value.numel() != 1:
                    raise ValueError(
                        f"Injected value for {flat_name!r} must be scalar, "
                        f"but has tensor shape {tuple(value.shape)}."
                    )

                value = value.item()

            value_array = np.asarray(value)

            if value_array.size != 1:
                raise ValueError(
                    f"Injected value for {flat_name!r} must be scalar, "
                    f"but has shape {value_array.shape}."
                )

            # Dingo checks isinstance(value, float), so force a Python float.
            flattened[flat_name] = float(value_array.item())

    if "delta_t_AB" in keys and {"geocent_time_A", "geocent_time_B"} <= flattened.keys():
        flattened["delta_t_AB"] = flattened["geocent_time_A"] - flattened["geocent_time_B"]

    missing = set(keys) - set(flattened)

    if missing:
        raise KeyError(
            "Injected truth is missing the following P–P parameters: "
            f"{sorted(missing)}. Flattened parameters were "
            f"{sorted(flattened)}."
        )

    return {key: flattened[key] for key in keys}

def posterior_to_dataframe(
    posterior_samples,
    keys: list[str],
) -> pd.DataFrame:
    """
    Accept one of:

    1. A flat DataFrame with columns such as chirp_mass_A.
    2. A flat dict mapping parameter names to sample arrays.
    3. A nested dict:
           {
               "waveFormA": DataFrame or dict,
               "waveFormB": DataFrame or dict,
           }
    """
    if isinstance(posterior_samples, pd.DataFrame):
        dataframe = posterior_samples.copy()

    elif isinstance(posterior_samples, Mapping):
        is_nested = any(
            group_name in posterior_samples
            for group_name in GROUP_SUFFIXES
        )

        if not is_nested:
            # Flat dict:
            # {"chirp_mass_A": samples, "mass_ratio_A": samples, ...}
            dataframe = pd.DataFrame(
                {
                    name: to_1d_numpy(values, name)
                    for name, values in posterior_samples.items()
                }
            )

        else:
            columns = {}

            for group_name, suffix in GROUP_SUFFIXES.items():
                if group_name not in posterior_samples:
                    raise KeyError(
                        f"Posterior output has no {group_name!r} entry. "
                        f"Available entries: {list(posterior_samples)}"
                    )

                group_samples = posterior_samples[group_name]

                if isinstance(group_samples, pd.DataFrame):
                    iterator = group_samples.items()
                elif isinstance(group_samples, Mapping):
                    iterator = group_samples.items()
                else:
                    raise TypeError(
                        f"posterior_samples[{group_name!r}] must be a "
                        f"DataFrame or dict, not "
                        f"{type(group_samples).__name__}."
                    )

                for parameter_name, values in iterator:
                    flat_name = (
                        parameter_name
                        if parameter_name.endswith(f"_{suffix}")
                        else f"{parameter_name}_{suffix}"
                    )

                    if flat_name in keys:
                        columns[flat_name] = to_1d_numpy(
                            values,
                            flat_name,
                        )

            dataframe = pd.DataFrame(columns)

    else:
        raise TypeError(
            "posterior_samples must be a pandas DataFrame or dictionary, "
            f"not {type(posterior_samples).__name__}."
        )

    missing = set(keys) - set(dataframe.columns)

    if missing:
        raise KeyError(
            f"Posterior output is missing the following columns: "
            f"{sorted(missing)}. Available columns: "
            f"{list(dataframe.columns)}"
        )

    dataframe = (
        dataframe.loc[:, keys]
        .replace([np.inf, -np.inf], np.nan)
        .dropna()
        .reset_index(drop=True)
    )

    if dataframe.empty:
        raise ValueError("No finite posterior samples remain.")

    return dataframe

def make_calibration_result(
    posterior_samples,
    theta_true,
    keys: list[str],
    plot_prior: PriorDict,
) -> Result:
    """Build one minimal Dingo Result for one calibration event."""
    sample_columns = keys
    if isinstance(posterior_samples, pd.DataFrame) and "weights" in posterior_samples:
        sample_columns = [*keys, "weights"]
    posterior_df = posterior_to_dataframe(
        posterior_samples=posterior_samples,
        keys=sample_columns,
    )
    
    # This conversion must not be commented out.
    injection_parameters = flatten_truth(
        theta_true=theta_true,
        keys=keys,
    )

    if not isinstance(injection_parameters, dict):
        raise TypeError(
            "flatten_truth must return a dictionary, "
            f"but returned {type(injection_parameters).__name__}."
        )

    result = Result(
        dictionary={
            "samples": posterior_df,
            "event_metadata": {
                # Use the flattened dictionary, not theta_true.
                "injection_parameters": injection_parameters,
            },
        }
    )

    result.prior = plot_prior

    # Fail here rather than after all inference runs have finished.
    if not isinstance(result.injection_parameters, dict):
        raise TypeError(
            "The constructed Result has non-dictionary injection parameters: "
            f"{type(result.injection_parameters).__name__}."
        )

    return result

def pair_passes_mass_cuts(chirp_mass_a, mass_ratio_a, chirp_mass_b, mass_ratio_b, *,
                          prior, f_min, segment_duration):
    """Check component-mass support and Bilby's in-band duration for both sources."""
    for suffix, chirp_mass, mass_ratio in (
        ("A", chirp_mass_a, mass_ratio_a),
        ("B", chirp_mass_b, mass_ratio_b),
    ):
        if not (np.isfinite(chirp_mass) and chirp_mass > 0
                and np.isfinite(mass_ratio) and mass_ratio > 0):
            return False
        mass_1, mass_2 = chirp_mass_and_mass_ratio_to_component_masses(chirp_mass, mass_ratio)
        if not (prior[f"mass_1_{suffix}"].prob(mass_1)
                and prior[f"mass_2_{suffix}"].prob(mass_2)):
            return False
        duration = calculate_time_to_merger(f_min, mass_1, mass_2)
        if not np.isfinite(duration) or np.round(duration, 1) > segment_duration:
            return False
    return True


def find_calibration_checkpoint(root: Path, filename: str, run_id: str | None) -> Path:
    """Find the requested training run or the newest run containing the checkpoint."""
    if run_id is not None:
        checkpoint = root / f"job_{run_id}" / filename
    else:
        candidates = [
            (int(match[1]), path)
            for path in root.glob(f"job_*/{filename}")
            if (match := re.fullmatch(r"job_([0-9]+)", path.parent.name)) and path.is_file()
        ]
        if candidates:
            return max(candidates)[1].resolve()
        checkpoint = root / filename

    if not checkpoint.is_file():
        raise FileNotFoundError(f"Calibration checkpoint not found: {checkpoint}")
    return checkpoint.resolve()


def Main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model-type", choices=MODEL_TYPES, default="full",
        help="Posterior architecture to calibrate (default: full joint NSF).",
    )
    checkpoint_options = parser.add_mutually_exclusive_group()
    checkpoint_options.add_argument(
        "--training-job-id",
        help="Training job ID. Defaults to GW_RUN_ID or the newest job with the expected checkpoint.",
    )
    checkpoint_options.add_argument(
        "--checkpoint", type=Path,
        help="Path to a specific Dingo model checkpoint.",
    )
    args = parser.parse_args(argv)
    run_id = args.training_job_id or os.environ.get("GW_RUN_ID")
    if args.checkpoint is None and run_id is not None and not re.fullmatch(r"[0-9]+", run_id):
        parser.error("Training job ID must contain only digits.")
    model_type = MODEL_TYPES[args.model_type]
    n_events            = 500
    n_posterior_samples = 5000
    
    keys = [
        f"{parameter}_{suffix}"
        for suffix in GROUP_SUFFIXES.values()
        for parameter in (*INTRINSIC_PARAMETERS, "luminosity_distance", "geocent_time")
    ]
    keys.append("delta_t_AB")
    
    scenario,logger,_,data_dir = setUpLoggerScenario()
    dataPipeline = DINGO_pipeline(logger, scenario, generateData=False, model_type=model_type)
    dataPipeline.local_settings["device"] = "cpu"
    if args.checkpoint is None:
        checkpoint = find_calibration_checkpoint(
            dataPipeline.base_train_dir,
            "best_model.pt" if model_type is DingoModelType.FULL else "model_latest.pt",
            run_id,
        )
    else:
        checkpoint = args.checkpoint.expanduser().resolve()
    model = dataPipeline.load_model(checkpoint)
    logger.info("Calibrating %s model from %s.", args.model_type, checkpoint)
    # Weight against the same base prior used to generate calibration injections.
    plot_prior = scenario.prior.getJointPriors(apply_scenario_controls=False)
    # Dingo's P–P plot looks up a prior label even for derived parameters.
    plot_prior["geocent_time_B"] = Prior(name="geocent_time_B", latex_label=r"$t_B$")
    settings = scenario.configs["dataset_settings"]
    f_min = min(ifo.minimum_frequency for ifo in scenario.ifos)
    segment_duration = settings["T"]

    def mass_cuts(*masses):
        return pair_passes_mass_cuts(
            *masses, prior=plot_prior, f_min=f_min, segment_duration=segment_duration
        )

    def pair_fits(pair):
        return mass_cuts(*(source[key] for source in pair for key in ("chirp_mass", "mass_ratio")))

    def support_mask(samples):
        # Apply the injection acceptance rule to the posterior target as well.
        return np.array([
            mass_cuts(*draw)
            for draw in samples[MASS_KEYS].itertuples(index=False, name=None)
        ], dtype=bool)
    
    results = []
    calibration_sample_count = 0
    for i in range(n_events):
        logger.info(
            "Generating calibration event %d/%d.",
            i + 1,
            n_events,
        )
        theta_true = scenario.prior.GetWaveFormParamsSampled(
            apply_scenario_controls=False,
            accept_pair=pair_fits,
        )
        scenario.ifos.set_strain_data_from_power_spectral_densities(
            sampling_frequency=settings["f_s"],
            duration=segment_duration,
            start_time=0.0,
        )
        for parameters in theta_true:
            scenario.ifos.inject_signal(
                waveform_generator=scenario.wg,
                parameters=parameters,
            )
        # Capture the current event's strain and use its injection as the RB fiducial.
        context = dataPipeline.build_context_from_initialized_scenario(theta_true)
        weighted_result = dataPipeline.infer(
            num_samples = n_posterior_samples,
            injection   = context,
            model       = model,
            importance_sample=True,
            support_mask=support_mask,
        )
        
        result = make_calibration_result(
            posterior_samples=weighted_result.samples,
            theta_true=theta_true,
            keys=keys,
            plot_prior=plot_prior,
        ) 
        
        results.append(result)
        event_sample_count = len(result.samples)
        calibration_sample_count += event_sample_count
        logger.info(
            "$$$ -- P–P calibration progress: %d/%d events ready for plotting, "
            "%d posterior samples from this event, %d total.",
            len(results),
            n_events,
            event_sample_count,
            calibration_sample_count,
        )
    output_directory = Path(data_dir) / "calibration"
    output_directory.mkdir(parents=True, exist_ok=True)

    output_file = output_directory / "pp_plot.pdf"

    # This must receive the complete list of results, not one Result.
    fig, pvals = make_pp_plot(
        results=results,
        keys=keys,
        filename=str(output_file),
        save=True,
        weighted=True,
    )
    return fig, pvals, results

###########################
###   Run actual Code   ###
###########################

if __name__ == "__main__":
    #TODO: remove
    Main()
