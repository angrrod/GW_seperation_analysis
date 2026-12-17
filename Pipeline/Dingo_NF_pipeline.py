### use 
from .Pipeline_Amortized import Pipeline_Amortized
from scenario import GWScenario
from enum import Enum
import yaml
from pathlib import Path
import subprocess
import os
from tempfile import mkdtemp
from unittest.mock import patch
import dingo.gw.training.train_pipeline as dingo_train_pipeline
from dingo.gw.training.train_pipeline import (
    prepare_training_resume,
    train_stages,
)
from dingo.core.utils.torchutils import set_float32_matmul_precision
from dingo.core.nn.nsf import FlowWrapper
from dingo.core.result import Result
from bilby.core.prior import Constraint
from bilby.gw.conversion import chirp_mass_and_mass_ratio_to_component_masses
from methods import JointLikelihoodlMethod
import numpy as np
from dingo.gw.domains import build_domain
from dingo.gw.noise.asd_dataset import ASDDataset
import torch
from dingo.gw.dataset.generate_dataset import _generate_dataset_main
# from dingo.core.posterior_models.vector_copula_Model import vector_copula_Model
from dingo.core.posterior_models.vector_copula_Model import CopulaNormalizingFlowModel
from dingo.gw.inference.gw_samplers import GWSampler
from threadpoolctl import threadpool_limits
from utils.paths import get_config_dir, get_dingo_dir_data, get_cosmic_explorer_psd_path,get_waveform_dataset_path, get_asd_dataset_path
from utils.utils import get_config_path, load_config
from copy import deepcopy
from numbers import Number
import wandb
from dingo.core.posterior_models.normalizing_flow import (
    NormalizingFlowPosteriorModel
)

WATCHED_TIME_PARAMETERS = {
    "delta_t_AB",
    "geocent_time_A",
    "geocent_time_B",
    
    # Intrinsic parameters we care about
    "chirp_mass_A",
    "mass_ratio_A",
    "mass_1_A",
    "mass_2_A",

    "chirp_mass_B",
    "mass_ratio_B",
    "mass_1_B",
    "mass_2_B",
}
BLAS_THREADS = int(os.environ.get("GW_BLAS_THREADS", "1"))


class DingoModelType(str, Enum):
    """Posterior architectures supported by the joint Dingo pipeline."""

    FULL = "full"
    GAUSS = "gauss"
    MIXTURE = "mixture"

    @property
    def posterior_model_type(self) -> str:
        return {
            DingoModelType.FULL: "normalizing_flow",
            DingoModelType.GAUSS: "copula_normalizing_flow",
            DingoModelType.MIXTURE: "copula_ellips_normalizing_flow",
        }[self]


def _collect_watched_scalars(
    obj,
    path="sample",
):
    """
    Recursively find selected scalar values in a nested
    Dingo sample dictionary.
    """
    found = []

    if isinstance(obj, dict):
        for key, value in obj.items():
            child_path = f"{path}.{key}"

            found.extend(
                _collect_watched_scalars(
                    value,
                    child_path,
                )
            )

    elif isinstance(obj, (list, tuple)):
        for index, value in enumerate(obj):
            found.extend(
                _collect_watched_scalars(
                    value,
                    f"{path}[{index}]",
                )
            )

    else:
        leaf_name = path.rsplit(".", 1)[-1]

        if leaf_name not in WATCHED_TIME_PARAMETERS:
            return found

        if torch.is_tensor(obj):
            if obj.numel() == 1:
                found.append(
                    (
                        path,
                        float(obj.detach().cpu()),
                    )
                )

        elif isinstance(obj, np.ndarray):
            if obj.size == 1:
                found.append(
                    (
                        path,
                        float(obj.reshape(-1)[0]),
                    )
                )

        elif isinstance(obj, Number):
            found.append(
                (
                    path,
                    float(obj),
                )
            )

    return found

def masses_to_chirp_mass_and_q(mass_1, mass_2):
    m1 = np.maximum(mass_1, mass_2)
    m2 = np.minimum(mass_1, mass_2)

    chirp_mass = (m1 * m2) ** (3.0 / 5.0) / (m1 + m2) ** (1.0 / 5.0)
    mass_ratio = m2 / m1

    return chirp_mass, mass_ratio

def columns_are_positive(columns:list[str],samples):
    for column in columns:
        if column in samples.columns:
            bad = samples[column] <= 0
            if bad.any():
                raise ValueError(
                    f"{column} must be strictly positive, but found "
                    f"{bad.sum()} / {len(samples)} non-positive samples. "
                    f"min={samples['delta_t_AB'].min()}"
                )

def add_derived_params_to_df(samples):
    for suffix in ["_A", "_B"]:
        m1_key = f"mass_1{suffix}"
        m2_key = f"mass_2{suffix}"

        if {m1_key, m2_key}.issubset(samples.columns):
            if (samples[[m1_key, m2_key]] <= 0).any().any():
                print(f"Warning: non-positive masses found for {suffix}; chirp/q may be invalid.")

            chirp, q = masses_to_chirp_mass_and_q(
                samples[m1_key].to_numpy(),
                samples[m2_key].to_numpy(),
            )

            samples[f"chirp_mass{suffix}"] = chirp
            samples[f"mass_ratio{suffix}"] = q
    return samples

class FullModelContextAdapter(FlowWrapper):
    """Pack context arguments for this checkout's full-model FlowWrapper.

    The parent unpacks its first context argument before embedding. Preserve
    the complete batch by supplying that argument as a tuple of tensors.
    """

    def log_prob(self, theta, *context):
        return super().log_prob(theta, context)

    def sample(self, *context, num_samples=1):
        return super().sample(context, num_samples=num_samples)

    def sample_and_log_prob(self, *context, num_samples=1):
        return super().sample_and_log_prob(context, num_samples=num_samples)


class JointPosteriorSampler(GWSampler):
    def _run_sampler(self, num_samples, context=None):
        samples = super()._run_sampler(num_samples, context)
        # A single strain context can leave a singleton axis on copula draws.
        # Remove it before Dingo concatenates batches of different sizes.
        return {key: values.reshape(num_samples) for key, values in samples.items()}


class JointRelativeBinningLikelihood:
    """Expose the joint Bilby likelihood through DINGO's result interface."""

    def __init__(self, likelihood):
        self.likelihood = likelihood
        self.log_Zn = float(likelihood.noise_log_likelihood())
        if not np.isfinite(self.log_Zn):
            raise ValueError("The joint relative-binning noise log likelihood is non-finite.")

    def log_likelihood_multi(self, theta, num_processes=1):
        if num_processes != 1:
            raise ValueError("Joint relative-binning evaluation currently runs serially.")
        values = np.asarray([
            self.likelihood.log_likelihood_ratio(parameters=parameters)
            for parameters in theta.to_dict(orient="records")
        ])
        if np.isnan(values).any() or np.isposinf(values).any():
            raise ValueError("The joint relative-binning likelihood returned an invalid log ratio.")
        if not np.isfinite(values).any():
            raise ValueError("No proposal draws have a finite joint log likelihood.")
        # RB returns log L - log L_noise. DINGO expects log L and stores
        # log L_noise separately for the Bayes factor.
        return values + self.log_Zn


class JointImportanceSamplingResult(Result):
    """A DINGO result with an explicit two-signal likelihood and target prior."""

    def __init__(self, samples, joint_likelihood, target_prior, support_mask=None):
        self.target_prior = target_prior
        self.joint_likelihood = JointRelativeBinningLikelihood(joint_likelihood)
        self.support_mask = support_mask
        self.proposal_count = len(samples)
        super().__init__(dictionary={"samples": samples})

    @property
    def sample_efficiency(self):
        if self.n_eff is None:
            return None
        return self.n_eff / self.proposal_count

    @property
    def log_evidence_std(self):
        if self.n_eff is None or self.log_evidence is None:
            return None
        return np.sqrt(max(0.0, 1.0 - self.sample_efficiency) / self.n_eff)

    def _build_prior(self):
        """Set DINGO's target prior and enable its component-mass constraints."""
        # Bilby checks constraints on converted parameters. The proposal has
        # chirp mass and mass ratio, while the bounds refer to component masses.
        self.prior = deepcopy(self.target_prior)
        convert = self.prior.conversion_function

        def add_component_masses(parameters):
            parameters = dict(convert(parameters))
            for suffix in ("_A", "_B"):
                chirp_key, ratio_key = f"chirp_mass{suffix}", f"mass_ratio{suffix}"
                mass_keys = (f"mass_1{suffix}", f"mass_2{suffix}")
                if chirp_key in parameters and ratio_key in parameters and any(
                    isinstance(self.prior.get(key), Constraint) and key not in parameters
                    for key in mass_keys
                ):
                    with np.errstate(divide="ignore", invalid="ignore"):
                        masses = chirp_mass_and_mass_ratio_to_component_masses(
                            parameters[chirp_key], parameters[ratio_key]
                        )
                    for key, mass in zip(mass_keys, masses):
                        parameters.setdefault(key, mass)
            return parameters

        self.prior.conversion_function = add_component_masses

    def _build_likelihood(self):
        # DINGO calls this hook before weighting the draws.
        self.likelihood = self.joint_likelihood

    def _log_prior(self):
        log_prior = super()._log_prior()
        # Give draws outside any additional event selection cuts zero weight.
        if self.support_mask is not None:
            mask = np.asarray(self.support_mask(self.samples))
            if mask.shape != log_prior.shape or mask.dtype != np.dtype(bool):
                raise ValueError("The target support mask must return one boolean per draw.")
            log_prior = np.where(mask, log_prior, -np.inf)
        if np.isnan(log_prior).any() or np.isposinf(log_prior).any():
            raise ValueError("The joint prior returned an invalid log density.")
        if not np.isfinite(log_prior).any():
            raise ValueError("No DINGO draws are within the target prior support.")
        return log_prior


class DINGO_pipeline(Pipeline_Amortized):
    def __init__(
        self,
        logger,
        scenario: GWScenario,
        generateData: bool,
        nbr_cores: int = 1,
        model_type: DingoModelType | str | bool | None = None,
        *,
        train_full: DingoModelType | bool | None = None,
    ):
        """Select the architecture used for training and checkpoint loading.

        `model_type` defaults to the Gaussian copula. The legacy `train_full`
        argument also accepts a model enum, or maps True to full and False to gauss.
        """
        super().__init__(logger, scenario)
        self.nbr_cores  = nbr_cores  #used for waveform generation
        if model_type is not None and train_full is not None:
            raise TypeError("Pass model_type or the legacy train_full argument, not both.")
        selection = model_type if model_type is not None else train_full
        if selection is None or isinstance(selection, bool):
            selection = DingoModelType.FULL if selection else DingoModelType.GAUSS
        self.model_type = DingoModelType(selection)

        config_name = "training_full" if self.model_type is DingoModelType.FULL else "training_copula"
        training_dir = "training_mixture" if self.model_type is DingoModelType.MIXTURE else config_name
        self.base_train_dir = get_dingo_dir_data() / training_dir
        from utils.paths import get_experiment_name
        training_name = get_experiment_name("GW_TRAINING_NAME")
        if training_name:
            self.base_train_dir = self.base_train_dir / training_name
        # Separate histories and checkpoints for independent Slurm jobs. Set
        # GW_RUN_ID to the original job number when loading or resuming a run.
        run_id = os.environ.get("GW_RUN_ID") or os.environ.get("SLURM_JOB_ID")
        self.train_dir = (
            self.base_train_dir / f"job_{run_id}"
            if run_id else self.base_train_dir
        )
        self.train_dir.mkdir(parents=True, exist_ok=True)
        self.waveform_settings = load_config("waveform_dataset_settings.yml")
        self.asd_settings = load_config("asd_dataset_settings.yml")
        self.train_settings = load_config(f"{config_name}.yml")
        
        #update dataset pointers depending on context
        self._set_asd_config_paths()
        self._set_training_dataset_paths()
        # Dingo treats `local` separately from the training settings. Work on a
        # private copy so that configuration dictionaries are never mutated.
        self.train_settings = deepcopy(self.train_settings)
        model_settings = self.train_settings["model"]
        model_settings["posterior_model_type"] = self.model_type.posterior_model_type
        if self.model_type is DingoModelType.MIXTURE:
            model_settings["posterior_kwargs"]["CopulaKwargs"].setdefault("J", 3)
        self.local_settings = self.train_settings.pop("local", {})

        # Dingo's waveform-dataset generator requires the original YAML path.
        # Resolve it through the same config utility used by load_config().
        self.waveform_settings_path = get_config_dir() / "waveform_dataset_settings.yml"
        

        # Dataset outputs are configuration-driven. If a path is absent, retain
        # the old Dingo/data fallback.
        waveform_dataset_path = (
            self.train_settings.get("data", {}).get("waveform_dataset_path")
        )
        asd_dataset_path = self._get_asd_dataset_path_from_training()
        self.artifact_paths = {
            "waveform_dataset": self._resolve_artifact_path(
                waveform_dataset_path, "waveform_dataset.hdf5"
            ),
            "asd_dataset": self._resolve_artifact_path(
                asd_dataset_path, "asd_dataset.hdf5"
            ),
        }
        
        local_cache = os.environ.get("GW_LOCAL_CACHE")
        if local_cache is not None:
            self.local_settings["local_cache_path"] = local_cache

        print(
            "Dingo local cache:",
            self.local_settings.get("local_cache_path")
        )
        if (
            self.local_settings.get("device", "cpu") == "cuda"
            and not torch.cuda.is_available()
        ):
            print(
                "CUDA requested but unavailable. "
                "Falling back to CPU."
            )
            self.local_settings["device"] = "cpu"
            
        if generateData:
            self.set_up() 
            
        self.model = None
        self.waveform_dataset = None
    
    def _set_asd_config_paths(self):
        """
        Replace machine-specific ASD/PSD paths in the loaded config
        with the canonical path for the current environment.
        """

        psd_path = get_cosmic_explorer_psd_path()

        if not psd_path.exists():
            raise FileNotFoundError(
                f"Cosmic Explorer PSD file does not exist: {psd_path}"
            )

        detectors = (
            self.asd_settings
            .get("dataset_settings", {})
            .get("detectors", [])
        )

        if not detectors:
            raise ValueError(
                "ASD configuration does not define any detectors."
            )

        asds = self.asd_settings.setdefault("asds", {})

        for detector in detectors:
            asds[detector] = str(psd_path)

        self.logger.info(
            f"$$$ using Cosmic Explorer PSD: {psd_path}"
        )
    
    def _set_training_dataset_paths(self):
        """
        Replace machine-specific dataset paths in the Dingo training
        configuration with canonical paths for the current environment.
        """

        waveform_path = get_waveform_dataset_path()
        asd_path      = get_asd_dataset_path()


        # ---------------------------------------------------------
        # Waveform dataset
        # ---------------------------------------------------------
        data_settings = self.train_settings.setdefault(
            "data",
            {},
        )

        data_settings[
            "waveform_dataset_path"
        ] = str(waveform_path)

        # ---------------------------------------------------------
        # ASD dataset used by every training stage
        # ---------------------------------------------------------
        training_settings = self.train_settings.get(
            "training",
            {},
        )

        for stage_name, stage_settings in (
            training_settings.items()
        ):
            stage_settings[
                "asd_dataset_path"
            ] = str(asd_path)

        self.logger.info(
            "$$$ Dingo waveform dataset: "
            f"{waveform_path}"
        )

        self.logger.info(
            "$$$ Dingo ASD dataset: "
            f"{asd_path}"
        )
    
    def run_cmd(self, cmd):
        cmd = [str(c) for c in cmd]
        self.logger.info("$$$ running: " + " ".join(cmd))
        subprocess.run(cmd, check=True)

    def _stage_debug_hook(
        self,
        wfd,
        stage,
    ):
        """
        Run one sample manually through every Dingo transform and
        log where the event-time variables occur.

        This executes in the main process before DataLoader workers
        are created.
        """
        transform_pipeline = wfd.transform

        transforms = getattr(
            transform_pipeline,
            "transforms",
            None,
        )

        if transforms is None:
            print(
                "Could not inspect transform pipeline: "
                f"{type(transform_pipeline)} has no "
                "'transforms' attribute."
            )
            return

        print("\n=== DINGO TRANSFORM CHAIN ===")

        transform_rows = []

        for index, transform in enumerate(transforms):
            transform_name = type(transform).__name__

            print(
                f"{index:02d}: {transform_name}"
            )

            transform_rows.append(
                [
                    index,
                    transform_name,
                ]
            )

        # Obtain a raw WaveformDataset item without applying the
        # transform pipeline automatically.
        original_transform = wfd.transform

        try:
            wfd.transform = None
            sample = deepcopy(wfd[0])
        finally:
            wfd.transform = original_transform

        parameter_rows = []

        # Apply each transform manually and inspect the result.
        for index, transform in enumerate(transforms):
            transform_name = type(transform).__name__

            sample = transform(sample)

            watched_values = _collect_watched_scalars(
                sample
            )

            for parameter_path, value in watched_values:
                print(
                    f"{index:02d} "
                    f"{transform_name:40s} "
                    f"{parameter_path} = {value}"
                )

                parameter_rows.append(
                    [
                        index,
                        transform_name,
                        parameter_path,
                        value,
                    ]
                )

        if wandb.run is not None:
            wandb.log(
                {
                    "epoch": self.model.epoch,
                    "debug/transform_chain": wandb.Table(
                        columns=[
                            "index",
                            "transform",
                        ],
                        data=transform_rows,
                    ),
                    "debug/time_parameter_path": (
                        wandb.Table(
                            columns=[
                                "index",
                                "transform",
                                "parameter_path",
                                "value",
                            ],
                            data=parameter_rows,
                        )
                    ),
                }
            )

    def _epoch_debug_hook(
        self,
        model,
        epoch,
        train_loader,
        test_loader,
        train_loss,
        test_loss,
        learning_rates,
    ):
        metrics = {}

        # ---------------------------------
        # Basic epoch information
        # ---------------------------------

        metrics["debug/train_loss"] = float(
            train_loss
        )

        metrics["debug/test_loss"] = float(
            test_loss
        )

        metrics["debug/loss_gap"] = float(
            test_loss - train_loss
        )

        # ---------------------------------
        # Optimizer parameter groups
        # ---------------------------------

        for index, group in enumerate(
            model.optimizer.param_groups
        ):
            group_name = group.get(
                "group_name",
                f"group_{index}",
            )

            metrics[
                f"debug/lr/{group_name}"
            ] = float(group["lr"])

        # ---------------------------------
        # Parameter norms
        # ---------------------------------

        total_norm_sq = 0.0

        for name, parameter in (
            model.network.named_parameters()
        ):
            if not parameter.requires_grad:
                continue

            value = parameter.detach()

            norm = torch.linalg.vector_norm(
                value
            )

            total_norm_sq += float(
                norm.cpu()
            ) ** 2

        metrics["debug/trainable_parameter_norm"] = (
            total_norm_sq ** 0.5
        )

        # ---------------------------------
        # Reduced-basis layer specifically
        # ---------------------------------

        for name, parameter in (
            model.network.named_parameters()
        ):
            if "layers_rb" in name:
                metrics[
                    f"debug/rb_norm/{name}"
                ] = float(
                    torch.linalg.vector_norm(
                        parameter.detach()
                    ).cpu()
                )

        return metrics

    def _resolve_input_file(self, filename: str) -> Path:
        base = os.environ.get("GW_INP_DIR")
        if base is not None:
            candidate = Path(base) / filename
            if candidate.exists():
                return candidate.resolve()

        candidate = Path(filename)
        if candidate.exists():
            return candidate.resolve()

        raise FileNotFoundError(f"Could not resolve input file: {filename}")

    def _resolve_artifact_path(self, configured_path, fallback_name: str) -> Path:
        """Resolve an output artifact path without depending on the working directory."""
        if configured_path:
            path = Path(configured_path)
            if path.is_absolute():
                path.parent.mkdir(parents=True, exist_ok=True)
                return path

            # Dingo configs historically use paths such as Dingo/data/foo.hdf5.
            # Keep only the configured filename and anchor it to the project's
            # canonical Dingo data directory.
            path = get_dingo_dir_data() / path.name
        else:
            path = get_dingo_dir_data() / fallback_name
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    def _get_asd_dataset_path_from_training(self):
        """Return the ASD dataset path declared by the first training stage."""
        for stage in self.train_settings.get("training", {}).values():
            path = stage.get("asd_dataset_path")
            if path:
                return path
        return None

    def _constrain_sample(self,samples,pos_columns):
        mask = (samples[pos_columns] > 0).all(axis=1)
        print(f"Kept {mask.sum()} / {len(mask)} samples; removed {(~mask).sum()} invalid samples")

        samples = samples.loc[mask].copy()
        return samples

    def _get_svd_cache_signature(self) -> str:
        from utils.embedding_svd import embedding_cache
        return embedding_cache(self.train_settings).signature

    def _prepare_training_new_with_svd_cache(self):
        """GPU training only loads a completed CPU-prepared embedding cache."""
        from utils.embedding_svd import training_embedding_cache
        svd = self.train_settings.get("model", {}).get("embedding_kwargs", {}).get("svd")
        if not svd or svd.get("no_init", False):
            return dingo_train_pipeline.prepare_training_new(
                train_settings=self.train_settings, train_dir=str(self.train_dir),
                local_settings=self.local_settings)
        cache = training_embedding_cache(self.train_settings, self.logger)
        # Check before loading the waveform bank or constructing the network.
        # The closure owns these arrays only until network initialization ends.
        matrices = cache.load_ready()
        self.logger.info(f"$$$ loading prepared embedding SVD: {cache.directory}")
        with patch.object(dingo_train_pipeline, "build_svd_for_embedding_network",
                          lambda *args, **kwargs: matrices):
            return dingo_train_pipeline.prepare_training_new(
                train_settings=self.train_settings, train_dir=str(self.train_dir),
                local_settings=self.local_settings)

    def generate_waveform_dataset(self):

        settings_file = str(self.waveform_settings_path)
        out_file = str(self.artifact_paths["waveform_dataset"])
        num_signals = 2

        self.logger.info(
            "$$$ generating DINGO waveform dataset directly: "
            f"settings={settings_file}, out_file={out_file}, "
            f"num_processes={self.nbr_cores}, num_signals={num_signals}"
        )

        _generate_dataset_main(
            settings_file=settings_file,
            out_file=out_file,
            num_processes=self.nbr_cores,
            num_signals=num_signals,
        )

    def generate_asd_dataset(self):
        """
        Create a DINGO-compatible ASDDataset HDF5 from a fixed custom PSD/ASD file.

        This does not download strain and does not estimate PSDs from an observing run.
        It simply packages the custom design curve into the ASDDataset format expected
        by DINGO training.
        """
        out_file = self.artifact_paths["asd_dataset"]
        out_file.parent.mkdir(parents=True, exist_ok=True)
        
        dataset_settings = deepcopy(self.asd_settings["dataset_settings"])
        detectors = list(dataset_settings["detectors"])
        if not detectors:
            raise ValueError("ASD config must define at least one detector.")

        asd_paths = self.asd_settings.get("asds", {})
        reference_detector = detectors[0]
        if reference_detector not in asd_paths:
            raise KeyError(
                f"No ASD/PSD file configured for detector {reference_detector!r}."
            )

        psd_file = self._resolve_input_file(asd_paths[reference_detector])
        raw = np.loadtxt(psd_file)

        # Common format: two columns [frequency, PSD or ASD].
        if raw.ndim == 2 and raw.shape[1] >= 2:
            f_raw = raw[:, 0]
            y_raw = raw[:, 1]
        else:
            raise ValueError(
                f"Expected {psd_file} to have at least two columns: frequency and PSD/ASD."
            )

        waveform_domain = self.waveform_settings["domain"]
        domain_dict = {
            "type": "UniformFrequencyDomain",
            "f_min": float(waveform_domain["f_min"]),
            "f_max": float(waveform_domain["f_max"]),
            "delta_f": float(waveform_domain["delta_f"]),
        }
        domain = build_domain(domain_dict)
        f_target = domain()

        # Interpolate onto DINGO's frequency grid.
        y_interp = np.interp(f_target, f_raw, y_raw)

        # IMPORTANT:
        # If your file is PSD, convert PSD -> ASD.
        # If your file is already ASD, remove the sqrt.
        asd = np.sqrt(y_interp)

        if not np.all(np.isfinite(asd)):
            raise ValueError("Custom ASD contains non-finite values after interpolation.")

        if np.any(asd <= 0):
            raise ValueError("Custom ASD must be strictly positive.")

        # DINGO expects shape (num_asd_samples, num_frequency_bins).
        asd_array = np.array([asd], dtype=np.float32)
        
        dataset_settings["source"] = "custom_fixed_design_psd"
        dataset_settings["psd_file"] = str(psd_file)

        dataset_dict = {
            "settings": {
                "dataset_settings": dataset_settings,
                "domain_dict": domain_dict,
            },
            "asds": {
                name: asd_array.copy()
                for name in detectors
            },
            "gps_times": {
                name: np.array([0.0])
                for name in detectors
            },
        }

        dataset = ASDDataset(dictionary=dataset_dict)
        dataset.to_file(str(out_file))

        self.logger.info(f"$$$ wrote custom DINGO ASD dataset: {out_file}")

    def set_up(self):        
        """
        generate the data
        """
        # if not self.artifact_paths["waveform_dataset"].exists():
        self.generate_waveform_dataset()
            
        # if not self.artifact_paths["asd_dataset"].exists():
        self.generate_asd_dataset()

    def _adapt_full_model(self):
        """Reuse the full model's modules and checkpoint keys in the adapter."""
        if self.model_type is not DingoModelType.FULL:
            return

        network = self.model.network
        if isinstance(network, FullModelContextAdapter):
            return
        if not isinstance(network, FlowWrapper) or network.embedding_net is None:
            raise TypeError(
                "Full-model context adaptation requires a FlowWrapper "
                "with an embedding network."
            )

        adapted = FullModelContextAdapter(network.flow, network.embedding_net)
        adapted.train(network.training)
        self.model.network = adapted

    def prepare_training(self):
        """
        Prepare a new Dingo training run.

        The expensive embedding SVD is cached between compatible
        training runs.
        """

        if (
            self.model is not None
            and self.waveform_dataset is not None
        ):
            self._adapt_full_model()
            return (
                self.model,
                self.waveform_dataset,
            )

        pm, wfd = (
            self._prepare_training_new_with_svd_cache()
        )

        self.model = pm
        self._adapt_full_model()
        self.waveform_dataset = wfd
        self.wfd = wfd

        return pm, wfd

    def _prepare_warm_start(self, checkpoint, resume_config):
        """Use checkpoint weights with a fresh optimizer and a configurable stage schedule."""
        resume_config = Path(resume_config or "training_resume.yml").expanduser()
        config_path = get_config_path(resume_config.resolve() if resume_config.is_file() else resume_config)
        with config_path.open() as config_file:
            settings = yaml.safe_load(config_file)
        allowed = {"start_stage", "training", "waveform_dataset_path", "asd_dataset_path"}
        if not isinstance(settings, dict) or settings.keys() - allowed:
            raise ValueError(f"Invalid warm-start settings in {config_path}")

        checkpoint = Path(checkpoint).expanduser().resolve(strict=True)
        model = self.load_model(checkpoint)
        training_settings = model.metadata["train_settings"]
        source_stages = training_settings["training"]
        stage_names = [f"stage_{i}" for i in range(len(source_stages))]
        start_stage = settings.get("start_stage", "stage_0")
        overrides = settings.get("training", {})
        if start_stage not in stage_names:
            raise ValueError(f"Unknown warm-start stage {start_stage!r}")
        selected = stage_names[stage_names.index(start_stage):]
        if not isinstance(overrides, dict) or overrides.keys() - set(selected):
            raise ValueError("Training overrides must refer to stages in the selected schedule.")

        stages = {}
        for i, name in enumerate(selected):
            stage = deepcopy(source_stages[name])
            stage_overrides = overrides.get(name, {})
            if not isinstance(stage_overrides, dict):
                raise ValueError(f"Overrides for {name} must be a mapping.")
            for key, value in stage_overrides.items():
                original = stage.get(key)
                if isinstance(original, dict) and isinstance(value, dict):
                    # Preserve unspecified settings when the optimizer or scheduler type stays the same.
                    if value.get("type", original.get("type")) == original.get("type"):
                        value = {**original, **value}
                stage[key] = value
            if type(stage["epochs"]) is not int or stage["epochs"] < 1:
                raise ValueError(f"{name} must have a positive number of epochs.")
            asd_path = settings.get("asd_dataset_path", stage["asd_dataset_path"])
            stage["asd_dataset_path"] = str(Path(asd_path).expanduser().resolve(strict=True))
            stages[f"stage_{i}"] = stage
        stages["stage_0"]["reuse_optimizer"] = False
        training_settings["training"] = stages

        data_settings = training_settings["data"]
        waveform_path = settings.get("waveform_dataset_path", data_settings["waveform_dataset_path"])
        data_settings["waveform_dataset_path"] = str(Path(waveform_path).expanduser().resolve(strict=True))

        model.metadata["warm_start"] = {
            "checkpoint": str(checkpoint), "epoch": model.epoch,
            "iteration": model.iteration, "start_stage": start_stage,
        }
        model.epoch = 0
        model.iteration = 0
        self.train_dir = Path(mkdtemp(prefix="warm_start_", dir=self.train_dir))
        self.logger.info("Training from %s with %s. Output directory %s.", checkpoint, config_path, self.train_dir)

        local_data = deepcopy(data_settings)
        leave_on_disk = self.local_settings.get("leave_waveforms_on_disk", True)
        local_data["waveform_dataset_path"] = dingo_train_pipeline.copy_files_to_local(
            file_path=data_settings["waveform_dataset_path"],
            local_dir=self.local_settings.get("local_cache_path"),
            leave_keys_on_disk=leave_on_disk,
            is_condor="condor" in self.local_settings,
        )
        self.waveform_dataset = dingo_train_pipeline.build_dataset(
            data_settings=local_data, leave_waveforms_on_disk=leave_on_disk,
        )
        if self.local_settings.get("wandb"):
            wandb.init(config=model.metadata, dir=str(self.train_dir), **self.local_settings["wandb"])

    def train(self, start_from_checkpoint=False, checkpoint_name="model_latest.pt", *,
              warm_start=None, resume_config=None):
        if start_from_checkpoint and warm_start is not None:
            raise ValueError("Choose either training-state resume or a warm start.")
        if resume_config is not None and warm_start is None:
            raise ValueError("A warm-start config requires a warm-start checkpoint.")
        # This custom entry point bypasses Dingo's run_training(), which normally
        # applies local.float32_matmul_precision. Apply it for new and resumed runs.
        set_float32_matmul_precision(self.local_settings)
        self.logger.info(
            "$$$ float32 matmul precision: %s",
            torch.get_float32_matmul_precision(),
        )
        if warm_start is not None:
            self._prepare_warm_start(warm_start, resume_config)
        elif start_from_checkpoint:

            checkpoint_path = (
                self.train_dir / checkpoint_name
            )

            model, waveform_dataset = (
                prepare_training_resume(
                    checkpoint_name=str(checkpoint_path),
                    local_settings=self.local_settings,
                    train_dir=str(self.train_dir),
                )
            )
            self._validate_model_type(model, checkpoint_path)
            if model.optimizer is None:
                raise ValueError("This checkpoint lacks training state. Load it with --warm-start.")
            self.model, self.waveform_dataset = model, waveform_dataset
            self._adapt_full_model()

        else:
            history = self.train_dir / "history.txt"
            if history.exists():
                history.unlink()
            self.prepare_training()

        # Keep the numerical setting with saved checkpoints, as Dingo's standard
        # training entry point does.
        self.model.metadata["float32_matmul_precision"] = torch.get_float32_matmul_precision()
            
        # self.model.stage_debug_hook = (
        #     self._stage_debug_hook
        # )
        # self.model.epoch_debug_hook = (
        #     self._epoch_debug_hook
        # )


        with threadpool_limits(limits=BLAS_THREADS, user_api="blas"):
            complete = train_stages(
                pm=self.model,
                wfd=self.waveform_dataset,
                train_dir=str(self.train_dir),
                local_settings=self.local_settings,
            )
        return complete

    def build_context_from_initialized_scenario(
        self,
        parameters = None
    ):
        """
        Build DINGO sampler context from an already initialized GWScenario.
        Assumes scenario.setUpScenario() has already been called in main.
        
        parameters : 
        """
        if parameters is None:
            parameters = self.scenario.injct_params_waves

        ifos_by_name = {ifo.name: ifo for ifo in self.scenario.ifos}
        waveform = {}
        asds = {}
        
        detectors = self.asd_settings["dataset_settings"]["detectors"]

        for name in detectors:
            ifo = ifos_by_name[name]
            waveform[name] = ifo.strain_data.frequency_domain_strain
            freqs = ifo.strain_data.frequency_array
            psd = ifo.power_spectral_density.get_power_spectral_density_array(freqs)
            asds[name] = np.sqrt(psd)

        return {
            "waveform": waveform,
            "asds": asds,
            "parameters" : parameters
        }

    def _validate_model_type(self, model, source):
        actual = model.model_kwargs["posterior_model_type"]
        expected = self.model_type.posterior_model_type
        if actual != expected:
            raise ValueError(
                f"{source} has posterior model type {actual!r}. "
                f"Model selection {self.model_type.value!r} requires {expected!r}."
            )

    def load_model(self, model_name: str | Path = "model_latest.pt"):
        checkpoint = self.train_dir / Path(model_name).expanduser()
        model_class = (
            NormalizingFlowPosteriorModel
            if self.model_type is DingoModelType.FULL
            else CopulaNormalizingFlowModel
        )
        model = model_class(
            device=self.local_settings.get("device", "cpu"),
            model_filename=str(checkpoint),
            load_training_info=False,
        )
        self._validate_model_type(model, checkpoint)
        self.model = model
        self._adapt_full_model()
        self.logger.info("$$$ loaded DINGO %s model: %s", self.model_type.value, checkpoint)
        return self.model

    def infer(
        self, num_samples: int, injection=None, model_name: str | Path = "model_latest.pt",
        *, model=None, importance_sample: bool = False, support_mask=None,
        use_all_scenario_ifos: bool = False,
    ):
        """Sample the joint posterior and optionally return a weighted DINGO Result.

        injection is the DINGO event context. Omit it to use the current scenario.
        model_name selects a checkpoint. Pass model to reuse a loaded checkpoint.
        importance_sample selects between a weighted Result and an unweighted DataFrame.
        support_mask optionally takes the draws and returns one boolean per row
        to apply additional target support cuts before likelihood evaluation.
        use_all_scenario_ifos evaluates the target likelihood on the full scenario
        detector network while conditioning the proposal on its trained detectors.
        """
        # Draw from the trained proposal once and keep its log density for DINGO.
        context = self.build_context_from_initialized_scenario() if injection is None else injection
        if model is None:
            model = self.load_model(model_name)
        else:
            self._validate_model_type(model, "The supplied model")
        sampler = JointPosteriorSampler(model=model)
        # Dingo pops "parameters" into its metadata. Keep it for the RB fiducial.
        sampler.context = context.copy()
        sampler.run_sampler(num_samples=num_samples, batch_size=1_000, isJoint=True)
        samples = sampler.samples

        if {"geocent_time_A", "delta_t_AB"}.issubset(samples.columns):
            samples["geocent_time_B"] = samples["geocent_time_A"] - samples["delta_t_AB"]

        if not importance_sample:
            pos_columns = ["mass_1_A", "mass_1_B", "mass_2_A", "mass_2_B", "delta_t_AB"]
            samples = self._constrain_sample(
                samples, [column for column in pos_columns if column in samples.columns]
            )
            if samples.isna().any().any():
                raise ValueError("NaNs found in DINGO posterior samples.")
            return samples

        # Keep all proposals here so zero-weight draws count toward sample efficiency.
        if not np.isfinite(samples["log_prob"].to_numpy()).all():
            raise ValueError("DINGO returned a non-finite joint proposal density.")

        # Use the same joint prior as calibration. The fixed-scenario controls
        # can introduce delta functions for parameters sampled by the flow.
        target_prior = self.scenario.prior.getJointPriors(apply_scenario_controls=False)
        # Build RB once from the current strain and known injection.
        self.logger.info("Preparing the joint relative-binning likelihood.")
        ifos_by_name = {ifo.name: ifo for ifo in self.scenario.ifos}
        event_ifos = [ifos_by_name[name] for name in context["waveform"]]
        for ifo in event_ifos:
            if not np.array_equal(
                ifo.strain_data.frequency_domain_strain, context["waveform"][ifo.name]
            ):
                raise ValueError("The inference context must match the current scenario strain.")
        method = JointLikelihoodlMethod(self.scenario, self.logger, "joint")
        likelihood_ifos = self.scenario.ifos if use_all_scenario_ifos else event_ifos
        joint_likelihood = method.getLikelihood(
            deepcopy(likelihood_ifos), fiducial=context["parameters"], prior=target_prior
        )

        # Supply the joint target and let DINGO calculate the weights and ESS.
        result = JointImportanceSamplingResult(
            samples, joint_likelihood, target_prior, support_mask
        )
        self.logger.info("Starting importance sampling for %d joint DINGO draws.", len(samples))
        result.importance_sample()

        weights = result.samples["weights"].to_numpy()
        if not np.isfinite(weights).all() or not (weights > 0).any():
            raise ValueError("Importance sampling produced no usable weights.")
        valid_draws = np.count_nonzero(np.isfinite(result.samples["log_prior"]))
        # DINGO used every proposal in the denominator and evaluated only draws
        # within the target support. Return only rows that carry posterior weight.
        result.samples = result.samples.loc[weights > 0].reset_index(drop=True)
        self.logger.info(
            "Importance sampling complete. Valid draws %d/%d, ESS %.1f, "
            "efficiency among valid draws %.2f%%.",
            valid_draws, result.proposal_count, result.n_eff,
            100 * result.n_eff / valid_draws,
        )
        return result

    def run(self):
        """
        High level function to be used for the general test pipeline
        """
        raise NotImplementedError
