
import json
import corner
import pandas as pd
import numpy as np
from scipy.stats import gaussian_kde,entropy
import yaml
from pathlib import Path
from .paths import get_config_dir, get_nested_sampling_results_path

### helper functions ###
def createCornerPlot(samps, params, color, fig, truths, **kwargs):
    settings = {
        "truth_color": "black",
        "plot_contours": True,
        "fill_contours": False,
        "hist_kwargs": {"density": True},
    }
    settings.update(kwargs)
    return corner.corner(samps, labels=params, color=color, truths=truths, fig=fig, **settings)

def addSuffixes(strings):
    suffixed_A = {s + "_A":s for s in strings}
    suffixed_B = {s + "_B":s for s in strings}
    return suffixed_A, suffixed_B

def exctractResults(h5_path,logger):
    logger.info("$$$ extract data")
    results   = {}
    with pd.HDFStore(h5_path, "r") as store:
        keys = store.keys()
        methods  = sorted({k.split("/")[2] for k in keys if k.startswith("/methods/")})
        
        for method_name in methods:
            posteriors, diagnostics = readMethodPosteriorInfo(store, method_name,logger)
            posteriors              = add_derived_times(posteriors)  #split for symmetry
            methodKey               = f"/methods/{method_name}/meta"
            methodInfo              = readMetaData(store,methodKey,'meta_json',logger)
            methodDict              = {'methodInfo' : methodInfo}
            results[method_name]    =  {'diagnostics' : methodDict | diagnostics,'posteriors': posteriors}
    return results


def load_nested_sampling_results(logger, h5_path=None):
    """Read the archived joint nested-sampling posterior and its diagnostics."""
    path = get_nested_sampling_results_path() if h5_path is None else Path(h5_path)
    results = exctractResults(path, logger)
    logger.info("Loaded nested-sampling results from %s.", path)
    return results
    
def add_derived_times(posteriors):
    for name, df in posteriors.items():
        if not hasattr(df, "columns"):
            continue

        # Case 1: joint posterior table still has suffixed columns
        # geocent_time_B = geocent_time_A - delta_t_AB
        if {"geocent_time_B", "delta_t_AB"}.issubset(df.columns):
            df["geocent_time_A"] = df["geocent_time_B"] + df["delta_t_AB"]

        # Case 2: already split posterior for A/B
        # Example: posterior B contains geocent_time, posterior A needs derived geocent_time
        if name in {"A", "waveform_A", "signal_A"}:
            dfA = df
            dfB = posteriors.get("B") or posteriors.get("waveform_B") or posteriors.get("signal_B")

            if (
                dfB is not None
                and "geocent_time" not in dfA.columns
                and "geocent_time" in dfB.columns
                and "delta_t_AB" in dfA.columns
            ):
                dfA["geocent_time"] = dfB["geocent_time"].to_numpy() + dfA["delta_t_AB"].to_numpy()
    return posteriors

def join_waveform_posteriors(
    results: dict,
    method_name: str = "joint_likl",
) -> pd.DataFrame:
    """
    Join the waveform-A and waveform-B posterior DataFrames.

    Expected structure
    ------------------
    results[method_name]["posteriors"]["waveFormA"]
    results[method_name]["posteriors"]["waveFormB"]

    Returns
    -------
    pd.DataFrame
        Joint posterior with columns suffixed by "_A" and "_B".
    """
    try:
        posteriors = results[method_name]["posteriors"]
        posterior_A = posteriors["waveFormA"]
        posterior_B = posteriors["waveFormB"]
    except KeyError as error:
        raise KeyError(
            "Expected the structure "
            f"results['{method_name}']['posteriors']"
            "['waveFormA'/'waveFormB']."
        ) from error

    if not isinstance(posterior_A, pd.DataFrame):
        raise TypeError(
            "waveFormA must be a pandas DataFrame, "
            f"got {type(posterior_A)}."
        )

    if not isinstance(posterior_B, pd.DataFrame):
        raise TypeError(
            "waveFormB must be a pandas DataFrame, "
            f"got {type(posterior_B)}."
        )

    if len(posterior_A) != len(posterior_B):
        raise ValueError(
            "waveFormA and waveFormB must contain the same number "
            f"of paired samples, but got {len(posterior_A)} and "
            f"{len(posterior_B)}."
        )

    posterior_A = (
        posterior_A
        .reset_index(drop=True)
        .add_suffix("_A")
    )

    posterior_B = (
        posterior_B
        .reset_index(drop=True)
        .add_suffix("_B")
    )

    joint_posterior = pd.concat(
        [posterior_A, posterior_B],
        axis=1,
    )

    return joint_posterior

def readMethodPosteriorInfo(store, method_name,logger):
    logger.info("$$$ read method info")
    posteriors  = {}
    diagnostics = {}
    for wf in ("waveFormA", "waveFormB"):
        key = f"/methods/{method_name}/posterior/{wf}"
        if key in store:
            waveformDict = {}
            posteriors[wf]  = store[key]
            waveformDict['information_gain'] = readMetaData(store,key,'information_gain',logger)
            diagnostics[wf] = waveformDict
    return posteriors, diagnostics

def readMetaData(store,key,attribute,logger):
    logger.info("$$$ read meta data")
    attrs = store.get_storer(key).attrs
    raw = getattr(attrs, attribute) 

    # 1) Numeric attributes: already a number → return as Python scalar
    if isinstance(raw, (int, float, np.integer, np.floating)):
        return raw.item() if hasattr(raw, "item") else raw
    
    # 2) Bytes-like: decode to str
    if isinstance(raw, (bytes, bytearray, np.bytes_)):
        raw = raw.decode("utf-8")
        
    # 3) NumPy string-like: convert to Python str
    if isinstance(raw, np.str_):
        raw = str(raw)
        
    # 4) If it's a normal string, optionally parse JSON if it looks like JSON
    if isinstance(raw, str):
        s = raw.strip()
        if s.startswith("{") or s.startswith("["):
            return json.loads(s)   # JSON payload
        return raw                # plain string payload
    
    raise TypeError(
        f"Unsupported attribute type {type(raw)} for {key}/{attribute}"
    )

def calculate_KL_between_joint(results,method_code:str,logger):
    logger.info("$$$ getting best KL divergence")
    jointRes   = results['joint_likl']['posteriors']
    methodRes  = results[method_code]['posteriors']
    meanKL     = []
    meanKL_rev = []
    combos     = _get_combinations(jointRes,methodRes,logger)
    for combo in combos:
        KL_div     = []  #joint is first -> we max over joint since joint is the default
        KL_div_rev = []  #method is first
        for KL_calc in combo:
            KL_div.append(_kl_divergence_kde(KL_calc[0],KL_calc[1],logger))
            KL_div_rev.append(_kl_divergence_kde(KL_calc[1],KL_calc[0],logger))
        meanKL.append(np.mean(KL_div))
        meanKL_rev.append(np.mean(KL_div_rev))
    KL_res     = min(meanKL)
    KL_res_rev = meanKL_rev[meanKL.index(KL_res)]
    return KL_res,KL_res_rev

def _kl_divergence_kde(p_samples, q_samples,logger):
    logger.info("$$$ getting KL divergence between 2 posteriors using KDE")
    p_samples = p_samples.copy()
    q_samples = q_samples.copy()
    p_samples = p_samples.loc[:, p_samples.nunique(dropna=False) > 1]
    q_samples = q_samples.loc[:, q_samples.nunique(dropna=False) > 1]
    
    rel_cols  = p_samples.columns.intersection(q_samples.columns)
    q_samples = q_samples[rel_cols]
    p_samples = p_samples[rel_cols]
    
    kde_p = gaussian_kde(p_samples.T)
    kde_q = gaussian_kde(q_samples.T)

    combined_sample = pd.concat([p_samples, q_samples], axis=0)
    return entropy(kde_p.pdf(combined_sample.T),kde_q.pdf(combined_sample.T))

def _get_combinations(jointRes:dict,methodRes:dict,logger):
    logger.info("$$$ getting all possible waveform combinations")
    #TODO: extend to more waves if computationaly feasable
    if len(methodRes.keys()) == 1:
        return [
            [
                (jointRes.get('waveFormA'),methodRes.get('waveFormA'))
            ],
            [
                (jointRes.get('waveFormB'),methodRes.get('waveFormA'))
            ]
            ]
    else:
        return [[
            (jointRes.get('waveFormA'),methodRes.get('waveFormA')),
            (jointRes.get('waveFormB'),methodRes.get('waveFormB'))
            ],
            [
            (jointRes.get('waveFormA'),methodRes.get('waveFormB')),
            (jointRes.get('waveFormB'),methodRes.get('waveFormA'))
            ],
                ]

def getMaximumLikelihood(result):
    posterior = result.posterior
    idx_ml    = posterior["log_likelihood"].idxmax()
    ml_sample = posterior.loc[idx_ml]
    return ml_sample 

def _merge_dicts(base: dict, new: dict, source: Path, path=""):
    """Recursively merge `new` into `base`, rejecting conflicting values."""
    for key, value in new.items():
        key_path = f"{path}.{key}" if path else key

        if key not in base:
            base[key] = value
            continue

        if isinstance(base[key], dict) and isinstance(value, dict):
            _merge_dicts(
                base[key],
                value,
                source=source,
                path=key_path,
            )
        elif base[key] != value:
            raise ValueError(
                f"Conflicting config value for '{key_path}' "
                f"while reading {source}:\n"
                f"  existing: {base[key]!r}\n"
                f"  new:      {value!r}"
            )

def get_config_path(filename: str | Path) -> Path:
    """
    Resolve one YAML config file.

    Relative paths are interpreted relative to get_config_dir().
    Absolute paths are used unchanged.
    """
    path = Path(filename)
    if not path.is_absolute():
        path = get_config_dir() / path

    path = path.resolve()

    if not path.is_file():
        raise FileNotFoundError(f"Config file does not exist: {path}")

    if path.suffix.lower() not in {".yml", ".yaml"}:
        raise ValueError(f"Config file must be YAML: {path}")

    return path

def load_config(
    scenario: str | Path | None = None,
    *filenames: str | Path,
) -> dict:
    """
    Load project configuration.

    Default:
        Load all shared configuration files, using training_copula.yml.

    scenario:
        Optionally add one scenario configuration.

    filenames:
        Optionally add specific extra YAML files.

    Passing training_full.yml or training_copula.yml explicitly selects that
    training configuration instead of merging it with the default. Other
    shared settings are still loaded, and conflicting values remain errors.
    """

    requested_files = [
        get_config_path(filename)
        for filename in (scenario, *filenames)
        if filename is not None
    ]
    training_files = {
        path for path in requested_files
        if path.stem in {"training_copula", "training_full"}
    }
    if len(training_files) > 1:
        raise ValueError(
            "Select only one training configuration: "
            "training_copula.yml or training_full.yml."
        )

    SHARED_CONFIG_FILES = [
        "waveform_dataset_settings.yml",
        "asd_dataset_settings.yml",
        "scenario_1_conf.yml",
    ]
    if not training_files:
        SHARED_CONFIG_FILES.insert(2, "training_copula.yml")
    
    config_files = [
        get_config_path(filename)
        for filename in SHARED_CONFIG_FILES
    ]

    config_files.extend(requested_files)

    config = {}

    for path in config_files:
        with open(path, "r") as f:
            data = yaml.safe_load(f)

        if data is None:
            continue

        if not isinstance(data, dict):
            raise TypeError(
                f"Config file {path} must contain a YAML mapping."
            )

        _merge_dicts(
            config,
            data,
            source=path,
        )

    return config
