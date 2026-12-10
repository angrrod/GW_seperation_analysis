import os
import re
import fcntl
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def joint_run_directories(mode="run", run_id=None):
    """Reserve matching numbered output directories and lock this run.

    Atomic mkdir assigns fresh IDs safely across simultaneous processes. Resume
    and reuse require an explicit ID so a job cannot pick another job's run.
    """
    logs = get_base_log_dir()
    results = get_postprocessing_dir()
    if run_id is not None and (not isinstance(run_id, int) or run_id < 1):
        raise ValueError("run_id must be a positive integer")
    if mode not in ("run", "checkpoint", "reuse"):
        raise ValueError(f"Unknown run mode: {mode}")
    if mode != "run" and run_id is None:
        raise ValueError("Joint checkpoint/reuse requires --run-id N")
    if mode == "run":
        logs.mkdir(parents=True, exist_ok=True)
        results.mkdir(parents=True, exist_ok=True)
        candidate = run_id or 1
        while True:
            log_dir = logs / f"joint_run_{candidate}"
            data_dir = results / f"joint_run_{candidate}"
            try:
                log_dir.mkdir()
            except FileExistsError:
                if run_id is not None:
                    raise FileExistsError(f"Run {candidate} already exists: {log_dir}")
                candidate += 1
                continue
            try:
                data_dir.mkdir()
            except FileExistsError:
                # This process just reserved an empty directory; release it
                # when an older result directory already occupies this ID.
                log_dir.rmdir()
                if run_id is not None:
                    raise FileExistsError(f"Run {candidate} already exists: {data_dir}")
                candidate += 1
                continue
            break
    else:
        candidate = run_id
        log_dir = logs / f"joint_run_{candidate}"
        data_dir = results / f"joint_run_{candidate}"
        if not log_dir.is_dir() or not data_dir.is_dir():
            raise FileNotFoundError(f"Run {candidate} requires {log_dir} and {data_dir}")

    with (log_dir / ".run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Joint run {candidate} is already in use") from exc
        try:
            yield candidate, log_dir, data_dir
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)

def get_base_log_dir() -> Path:
    return get_base_output_dir() / "logs"

def get_postprocessing_dir() -> Path:
    return get_base_output_dir() / "postProcessing"

def get_nested_sampling_results_path() -> Path:
    return get_postprocessing_dir() / "restricted_run_comparison" / "results_joint_close_good_2.hdf5"

def get_base_work_dir() -> Path:
    """
    Root directory for all generated artifacts (logs, postProcessing, results, …).
    """
    if "VSC_DATA" in os.environ:
        return Path(os.environ.get("GW_INP_DIR", os.environ["VSC_DATA"]))
    return Path(".")

def get_base_output_dir() -> Path:
    return get_base_work_dir() / "Output"

def get_dingo_dir() -> Path:
    return get_base_output_dir() / "Dingo"

def get_config_dir() -> Path:
    return get_base_work_dir() / "configs"

def get_scenario_data_dir() -> Path:
    return get_base_output_dir() / "scenarioData"


def get_vsc_scratch_dir():
    """Resolve this project's scratch mount explicitly for the allocated cluster.

    VSC_SCRATCH may retain the generic /scratch/leuven alias. Use the known
    filesystem mount for wICE/Mindwell instead; retain the alias for other sites.
    """
    cluster = os.environ.get("SLURM_CLUSTER_NAME", os.environ.get("VSC_CLUSTER_NAME", "")).lower()
    roots = {
        "wice": Path("/lustre1/scratch/371/vsc37106"),
        "mindwell": Path("/gpfs1/scratch/371/vsc37106"),
    }
    if cluster in roots:
        return roots[cluster]
    scratch = os.environ.get("VSC_SCRATCH")
    return Path(scratch) if scratch else None


def get_dingo_dir_data() -> Path:
    """Use an explicit override, then the current cluster's native scratch.

    get_vsc_scratch_dir selects GPFS on Mindwell and Lustre on wICE. Datasets must be
    transferred when switching filesystems; do not silently select old copies
    from the other cluster. VSC_SCRATCH_LUSTRE1 / VSC_SCRATCH_GPFS1 locate those
    filesystems for transfers.
    """
    if os.environ.get("GW_DATA_DIR"):
        data_dir = Path(os.environ["GW_DATA_DIR"])
    elif get_vsc_scratch_dir() is not None:
        data_dir = get_vsc_scratch_dir() / "GW_separation" / "data"
    else:
        data_dir = get_dingo_dir() / "data"

    data_dir.mkdir(parents=True, exist_ok=True)
    return data_dir

def get_cosmic_explorer_psd_path() -> Path:
    """
    Path to the Cosmic Explorer strain PSD file.

    Can be overridden explicitly with GW_PSD_FILE.
    """

    if "VSC_DATA" in os.environ:
        return (
            get_base_work_dir() / "cosmic_explorer_strain_PSD.txt"
        )

    return Path(
        "/root/phd/GW_seperation_analysis/"
        "cosmic_explorer_strain_PSD.txt"
    )
    
def get_waveform_dataset_path() -> Path:
    """
    Canonical path to the Dingo waveform dataset.

    GW_WAVEFORM_DATASET_PATH overrides the dataset file explicitly.
    On VSC this otherwise resolves through GW_DATA_DIR / VSC_SCRATCH.
    Locally it falls back to Output/Dingo/data.
    """
    explicit_path = os.environ.get("GW_WAVEFORM_DATASET_PATH")
    if explicit_path:
        return Path(explicit_path)
    return (
        get_dingo_dir_data()
        / "waveform_dataset.hdf5"
    )
    
def get_asd_dataset_path() -> Path:
    """
    Canonical path to the Dingo ASD dataset.

    On VSC this resolves through GW_DATA_DIR / VSC_SCRATCH.
    Locally it falls back to Output/Dingo/data.
    """
    return (
        get_dingo_dir_data()
        / "asd_dataset.hdf5"
    )


def get_copula_checkpoint_path(run_id: str | None = None) -> Path:
    """Select model_latest.pt from the newest numbered copula job by default."""
    root = get_dingo_dir_data() / "training_copula"
    if run_id is not None:
        if not re.fullmatch(r"[0-9]+", run_id):
            raise ValueError("Copula training job ID must contain only digits.")
        checkpoint = root / f"job_{run_id}" / "model_latest.pt"
        if checkpoint.is_file():
            return checkpoint
        raise FileNotFoundError(f"Copula checkpoint not found: {checkpoint}")

    candidates = []
    for checkpoint in root.glob("job_*/model_latest.pt"):
        match = re.fullmatch(r"job_([0-9]+)", checkpoint.parent.name)
        if match and checkpoint.is_file():
            candidates.append((int(match[1]), checkpoint))
    if not candidates:
        raise FileNotFoundError(f"No job_*/model_latest.pt checkpoints found under {root}")
    return max(candidates)[1]


def get_embedding_svd_cache_dir() -> Path:
    """Shared embedding preparation cache on the current cluster's scratch."""
    root = Path(os.environ.get(
        "GW_EMBEDDING_SVD_CACHE_DIR", get_dingo_dir_data() / "embedding_svd"))
    name = get_experiment_name("GW_EMBEDDING_SVD_NAME")
    return root / name if name else root


def get_experiment_name(variable):
    """Optional safe single-directory experiment label."""
    name = os.environ.get(variable, "")
    if name and (not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name)):
        raise ValueError(f"{variable} must contain only letters, digits, _, - or . "
                         "and start with a letter or digit.")
    return name

