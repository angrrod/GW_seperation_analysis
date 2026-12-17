import os
import sys
import csv
import time
import signal
import subprocess
from pathlib import Path
from contextlib import contextmanager
import argparse

def _monitor_cpu(root_pid, output_dir, job_id, interval=2.0):
    """
    Monitor CPU activity of the training process and its children.

    Runs in a separate process so PyTorch DataLoader workers
    are not affected by an additional monitoring thread.
    """
    import psutil

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    process_file = output_dir / f"cpu_{job_id}_processes.csv"
    summary_file = output_dir / f"cpu_{job_id}_summary.csv"

    root = psutil.Process(root_pid)

    stopped = False

    def stop_monitor(*args):
        nonlocal stopped
        stopped = True

    signal.signal(signal.SIGTERM, stop_monitor)
    signal.signal(signal.SIGINT, stop_monitor)

    previous = {}
    previous_time = None
    start_time = time.monotonic()

    with open(process_file, "w", newline="") as pf, \
         open(summary_file, "w", newline="") as sf:

        process_writer = csv.writer(pf)
        summary_writer = csv.writer(sf)

        process_writer.writerow([
            "elapsed_s",
            "pid",
            "role",
            "status",
            "cpu_cores",
            "threads",
            "rss_mb",
            "read_MB_per_s",
            "voluntary_ctx_per_s",
            "involuntary_ctx_per_s",
        ])

        summary_writer.writerow([
            "elapsed_s",
            "total_cpu_cores",
            "main_cpu_cores",
            "worker_cpu_cores",
            "num_workers",
            "num_running",
            "num_sleeping",
            "max_worker_cpu",
        ])

        while not stopped:
            try:
                processes = [root] + root.children(recursive=True)
            except psutil.Error:
                break

            now = time.monotonic()
            elapsed = now - start_time

            dt = (
                now - previous_time
                if previous_time is not None else None
            )

            current = {}
            measurements = []

            for p in processes:

                # Exclude the monitoring process itself
                if p.pid == os.getpid():
                    continue

                try:
                    with p.oneshot():
                        cpu = p.cpu_times()
                        ctx = p.num_ctx_switches()
                        memory = p.memory_info()
                        status = p.status()
                        threads = p.num_threads()

                        try:
                            read_bytes = p.io_counters().read_bytes
                        except (psutil.Error, NotImplementedError):
                            read_bytes = None

                        key = (p.pid, p.create_time())

                        current[key] = {
                            "cpu": cpu.user + cpu.system,
                            "read": read_bytes,
                            "voluntary": ctx.voluntary,
                            "involuntary": ctx.involuntary,
                        }

                    old = previous.get(key)

                    if old is None or dt is None or dt <= 0:
                        continue

                    def rate(name):
                        new = current[key][name]
                        before = old[name]

                        if new is None or before is None:
                            return None

                        return max(0.0, (new - before) / dt)

                    cpu_cores = rate("cpu")
                    read_rate = rate("read")

                    role = "main" if p.pid == root_pid else "worker"

                    measurements.append({
                        "pid": p.pid,
                        "role": role,
                        "status": status,
                        "cpu": cpu_cores,
                        "threads": threads,
                        "rss": memory.rss / 1e6,
                    })

                    process_writer.writerow([
                        elapsed,
                        p.pid,
                        role,
                        status,
                        cpu_cores,
                        threads,
                        memory.rss / 1e6,
                        read_rate / 1e6 if read_rate is not None else "",
                        rate("voluntary"),
                        rate("involuntary"),
                    ])

                except psutil.Error:
                    continue

            if measurements:
                main = [
                    x for x in measurements
                    if x["role"] == "main"
                ]

                workers = [
                    x for x in measurements
                    if x["role"] == "worker"
                ]

                main_cpu = sum(x["cpu"] for x in main)
                worker_cpu = sum(x["cpu"] for x in workers)

                summary_writer.writerow([
                    elapsed,
                    main_cpu + worker_cpu,
                    main_cpu,
                    worker_cpu,
                    len(workers),
                    sum(x["status"] == "running" for x in workers),
                    sum(x["status"] == "sleeping" for x in workers),
                    max((x["cpu"] for x in workers), default=0),
                ])

                pf.flush()
                sf.flush()

            previous = current
            previous_time = now

            time.sleep(interval)


# IMPORTANT: run the monitor before importing DINGO or PyTorch.
if (
    __name__ == "__main__"
    and len(sys.argv) == 6
    and sys.argv[1] == "--cpu-monitor"
):
    _monitor_cpu(
        root_pid=int(sys.argv[2]),
        output_dir=sys.argv[3],
        job_id=sys.argv[4],
        interval=float(sys.argv[5]),
    )
    sys.exit(0)
from Pipeline import DINGO_pipeline, DingoModelType
from scenario.setUpLoggerScenario import setUpLoggerScenario
import corner
import matplotlib.pyplot as plt
from dingo.core.posterior_models.normalizing_flow import NormalizingFlowPosteriorModel
from dingo.core.posterior_models.base_model import BasePosteriorModel
from pathlib import Path
import os
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

###########################
###   Run Debug Code    ###
###########################

def benchmark_svd(DP):
    import time
    import numpy as np
    from threadpoolctl import threadpool_info, threadpool_limits

    t0 = time.perf_counter()

    DP.prepare_training()

    print(
        f"Preparation completed in "
        f"{time.perf_counter() - t0:.2f} seconds",
        flush=True,
    )

    wfd = DP.waveform_dataset

    # Find the SVD decompression transform.
    transform = wfd.decompression_transform

    svd_transform = next(
        t for t in transform.transforms
        if hasattr(t, "svd_basis") and t.inverse
    )

    Vh = svd_transform.svd_basis.Vh

    # Fetch real compressed waveform coefficients.
    names = (
        "h_plus_A",
        "h_cross_A",
        "h_plus_B",
        "h_cross_B",
    )
    
    benchmark_batch_size = 128

    if wfd.polarizations is not None:
        coeffs = [
            np.ascontiguousarray(wfd.polarizations[n][:benchmark_batch_size])
            for n in names
        ]
    else:
        import h5py

        with h5py.File(wfd.file_name, "r") as f:
            coeffs = [
                np.ascontiguousarray(f["polarizations"][n][:benchmark_batch_size])
                for n in names
            ]

    print("\n=== ARRAY INFORMATION ===", flush=True)
    print("Vh:", Vh.shape, Vh.dtype, flush=True)

    for name, c in zip(names, coeffs):
        print(name, c.shape, c.dtype, flush=True)

    # Warm up the BLAS library.
    _ = coeffs[0][:1] @ Vh

    print("\n=== BLAS CONFIGURATION ===", flush=True)

    for pool in threadpool_info():
        print({
            "backend": pool.get("internal_api"),
            "num_threads": pool.get("num_threads"),
            "filepath": pool.get("filepath"),
        }, flush=True)

    # A2: four individual matrix multiplications.
    print("\n=== A2: SEPARATE MULTIPLICATIONS ===", flush=True)

    for nthreads in (1, 2, 4):
        times = []

        with threadpool_limits(limits=nthreads, user_api="blas"):
            for _ in range(3):
                t0 = time.perf_counter()

                outputs = [c @ Vh for c in coeffs]

                elapsed = time.perf_counter() - t0
                times.append(elapsed)
                del outputs

        print(
            f"{nthreads} BLAS threads: "
            f"median {np.median(times):.3f} s",
            flush=True,
        )

    # A3: combine all four arrays into one multiplication.
    print("\n=== A3: PACKED MULTIPLICATION ===", flush=True)

    packed = np.concatenate(coeffs, axis=0)
    times = []

    with threadpool_limits(limits=1, user_api="blas"):
        for _ in range(3):
            t0 = time.perf_counter()

            output = packed @ Vh

            elapsed = time.perf_counter() - t0
            times.append(elapsed)

            # Verify against the original operation.
            if len(times) == 1:
                reference = coeffs[0][:1] @ Vh
                print(
                    "Numerically equivalent:",
                    np.allclose(
                        output[:1],
                        reference,
                        rtol=1e-4,
                        atol=1e-5,
                    ),
                    flush=True,
                )

            del output

    print(
        f"Packed multiplication: "
        f"median {np.median(times):.3f} s",
        flush=True,
    )

def parse_args():
    parser = argparse.ArgumentParser(
        description="DINGO training and inference pipeline"
    )

    parser.add_argument(
        "--train",
        action=argparse.BooleanOptionalAction,
        default=True,
    )

    parser.add_argument(
        "--infer",
        action=argparse.BooleanOptionalAction,
        default=True,
    )

    parser.add_argument(
        "--plot",
        action=argparse.BooleanOptionalAction,
        default=True,
    )

    model_options = parser.add_mutually_exclusive_group()
    model_options.add_argument(
        "--model-type",
        choices=[model_type.value for model_type in DingoModelType],
        help="Posterior architecture (default: gauss).",
    )
    model_options.add_argument(
        "--train-full",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Legacy shorthand for --model-type full or gauss.",
    )
    parser.add_argument(
        "--checkpoint", type=Path, default=Path("best_model.pt"),
        help="Inference checkpoint name in the training directory, or an absolute path.",
    )
    training_checkpoint = parser.add_mutually_exclusive_group()
    training_checkpoint.add_argument(
        "--warm-start", type=Path,
        help="Start a new training schedule from a saved model's weights.",
    )
    training_checkpoint.add_argument(
        "--resume-training", type=Path,
        help="Resume from a checkpoint containing optimizer and scheduler state.",
    )
    parser.add_argument(
        "--resume-config", type=Path,
        help="Warm-start settings file. Defaults to training_resume.yml in the config directory.",
    )

    parser.add_argument(
        "--diagnose-io",
        action=argparse.BooleanOptionalAction,
        default=False,
    )

    parser.add_argument(
        "--num-samples-to-plot",
        type=int,
        default=20000,
    )

    args = parser.parse_args()
    if args.resume_config is not None and args.warm_start is None:
        parser.error("--resume-config requires --warm-start.")
    if not args.train and (args.warm_start is not None or args.resume_training is not None):
        parser.error("Training checkpoints require --train.")
    return args

def diagnose_dingo_io(
    DP,
    batch_size=64,
    repeats=2,
):
    """
    Diagnose Dingo input performance without modifying Dingo.

    Measures:
        1. HDF5 layout
        2. contiguous reads without transforms
        3. scattered reads without transforms
        4. scattered reads with Dingo transforms
    """

    import time
    import h5py
    import numpy as np

    print("\n========================================")
    print("DINGO I/O DIAGNOSTIC")
    print("========================================")

    print("local_settings:")
    print(DP.local_settings)

    # This will also perform the local-file copy if
    # local_cache_path has been configured.
    DP.prepare_training()

    wfd = DP.waveform_dataset

    print("\nWaveformDataset")
    print("file:", wfd.file_name)
    print("length:", len(wfd))
    print("transform:", type(wfd.transform))

    # -------------------------------------------------
    # Inspect HDF5 structure/chunking
    # -------------------------------------------------

    print("\n=== HDF5 LAYOUT ===")

    with h5py.File(wfd.file_name, "r") as f:

        def inspect(name, obj):
            if isinstance(obj, h5py.Dataset):
                print(
                    f"{name}\n"
                    f"    shape       = {obj.shape}\n"
                    f"    dtype       = {obj.dtype}\n"
                    f"    chunks      = {obj.chunks}\n"
                    f"    compression = {obj.compression}"
                )

        f.visititems(inspect)

    # -------------------------------------------------
    # Dataset-access timings
    # -------------------------------------------------

    rng = np.random.default_rng(12345)

    original_transform = wfd.transform

    contiguous_times = []
    scattered_raw_times = []
    scattered_transform_times = []

    def close_handle():
        if wfd.file_handle is not None:
            wfd.file_handle.close()
            wfd.file_handle = None

    try:

        for r in range(repeats):

            # Use different portions of the file for
            # different repetitions.
            start = (
                r * 10 * batch_size
            ) % (
                len(wfd) - batch_size
            )

            contiguous_idx = list(
                range(
                    start,
                    start + batch_size,
                )
            )

            # Sorted so the request is still spatially
            # scattered but friendly to h5py fancy indexing.
            scattered_idx = np.sort(
                rng.choice(
                    len(wfd),
                    size=batch_size,
                    replace=False,
                )
            ).tolist()

            # ---------------------------
            # Contiguous, no transforms
            # ---------------------------

            close_handle()
            wfd.transform = None

            t0 = time.perf_counter()

            data = wfd.__getitems__(
                contiguous_idx
            )

            dt = time.perf_counter() - t0

            contiguous_times.append(dt)

            del data

            print(
                f"repeat {r}: "
                f"contiguous/raw = {dt:.3f} s"
            )

            # ---------------------------
            # Scattered, no transforms
            # ---------------------------

            close_handle()
            wfd.transform = None

            t0 = time.perf_counter()

            data = wfd.__getitems__(
                scattered_idx
            )

            dt = time.perf_counter() - t0

            scattered_raw_times.append(dt)

            del data

            print(
                f"repeat {r}: "
                f"scattered/raw  = {dt:.3f} s"
            )

            # ---------------------------
            # Scattered + transformations
            # ---------------------------

            close_handle()
            wfd.transform = original_transform

            t0 = time.perf_counter()

            data = wfd.__getitems__(
                scattered_idx
            )

            dt = time.perf_counter() - t0

            scattered_transform_times.append(
                dt
            )

            del data

            print(
                f"repeat {r}: "
                f"scattered/full = {dt:.3f} s"
            )

    finally:

        wfd.transform = original_transform
        close_handle()

    print("\n=== SUMMARY ===")

    print(
        "contiguous / raw     : "
        f"{np.mean(contiguous_times):.3f} s"
    )

    print(
        "scattered / raw      : "
        f"{np.mean(scattered_raw_times):.3f} s"
    )

    print(
        "scattered / transforms: "
        f"{np.mean(scattered_transform_times):.3f} s"
    )

    print("========================================\n")

def chirp_q_to_component_masses(chirp_mass, mass_ratio):
    """
    Convert chirp mass and Bilby's q = m2 / m1 into ordered
    component masses. Supports scalars and NumPy arrays.
    """
    chirp_mass = np.asarray(chirp_mass, dtype=float)
    q = np.asarray(mass_ratio, dtype=float)

    chirp_mass, q = np.broadcast_arrays(chirp_mass, q)

    if np.any(chirp_mass <= 0.0):
        raise ValueError("chirp_mass must be strictly positive.")

    if np.any((q <= 0.0) | (q > 1.0)):
        raise ValueError(
            "Expected Bilby mass_ratio q=m2/m1 in (0, 1]."
        )

    mass_1 = (
        chirp_mass
        * (1.0 + q) ** (1.0 / 5.0)
        / q ** (3.0 / 5.0)
    )
    mass_2 = q * mass_1

    if mass_1.ndim == 0:
        return float(mass_1), float(mass_2)

    return mass_1, mass_2

def make_corner_plot(samples, truth_parameters, out_file,DP):
    """
    Make a corner plot for all truth parameters that are present in the samples.
    """

    parameter_names = [
        name
        for name in truth_parameters.keys()
        if name in samples.columns
    ]

    if len(parameter_names) == 0:
        raise ValueError(
            "None of the injected truth parameters are present in sampler.samples. "
            f"Truth keys: {list(truth_parameters.keys())}. "
            f"Sample columns: {list(samples.columns)}."
        )

    truth_parameters = {}

    for suffix, params in zip(
        ["_A", "_B"],
        DP.scenario.injct_params_waves,
    ):
        # Add the injection parameters as stored.
        for key, value in params.items():
            truth_parameters[f"{key}{suffix}"] = value

        # The posterior uses component masses, whereas the injection
        # is stored as chirp_mass and mass_ratio.
        if "chirp_mass" in params and "mass_ratio" in params:
            mass_1, mass_2 = chirp_q_to_component_masses(
                params["chirp_mass"],
                params["mass_ratio"],
            )

            truth_parameters[f"mass_1{suffix}"] = mass_1
            truth_parameters[f"mass_2{suffix}"] = mass_2
    
    # OLD, for full analysis
    # fig = corner.corner(
    #     samples[parameter_names].to_numpy(),
    #     labels=parameter_names,
    #     truths=truths,
    #     show_titles=True,
    # )
    # TEMP
    plot_columns = [
        "chirp_mass_A",
        "mass_ratio_A",
        "chirp_mass_B",
        "mass_ratio_B",
    ]
    fig = corner.corner(
        samples[plot_columns],
        weights=samples["weights"].to_numpy(),
        labels=plot_columns,
        truths=[
            truth_parameters["chirp_mass_A"],
            truth_parameters["mass_ratio_A"],
            truth_parameters["chirp_mass_B"],
            truth_parameters["mass_ratio_B"],
        ],
    )

    out_file = Path(out_file)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    fig.savefig(out_file, dpi=200, bbox_inches="tight")
    plt.close(fig)

    return out_file

def add_component_masses(samples):
    samples = samples.copy()

    valid = np.ones(len(samples), dtype=bool)

    for suffix in ("_A", "_B"):
        chirp_key = f"chirp_mass{suffix}"
        ratio_key = f"mass_ratio{suffix}"

        valid &= np.isfinite(samples[chirp_key])
        valid &= np.isfinite(samples[ratio_key])
        valid &= samples[chirp_key] > 0.0
        valid &= samples[ratio_key] > 0.0
        valid &= samples[ratio_key] <= 1.0

    print(
        f"Kept {valid.sum()} / {len(valid)} samples; "
        f"removed {(~valid).sum()} invalid mass samples"
    )

    samples = samples.loc[valid].copy()

    for suffix in ("_A", "_B"):
        chirp_key = f"chirp_mass{suffix}"
        ratio_key = f"mass_ratio{suffix}"

        mass_1, mass_2 = chirp_q_to_component_masses(
            samples[chirp_key].to_numpy(),
            samples[ratio_key].to_numpy(),
        )

        samples[f"mass_1{suffix}"] = mass_1
        samples[f"mass_2{suffix}"] = mass_2

    return samples

def run_minimal_symmetry_checks(samples, *, atol=1e-12):
    """Check only the conventions that remove the two relevant label swaps."""
    for suffix in ("_A", "_B"):
        q = samples[f"mass_ratio{suffix}"].to_numpy(dtype=float)
        m1 = samples[f"mass_1{suffix}"].to_numpy(dtype=float)
        m2 = samples[f"mass_2{suffix}"].to_numpy(dtype=float)

        assert np.all((q > 0.0) & (q <= 1.0 + atol)), (
            f"Invalid mass_ratio values for {suffix}: expected 0 < q <= 1."
        )
        assert np.all(m1 + atol >= m2), (
            f"Component ordering failed for {suffix}: found mass_2 > mass_1."
        )

    time_columns = {"geocent_time_A", "geocent_time_B", "delta_t_AB"}
    if time_columns.issubset(samples.columns):
        expected_time_b = (
            samples["geocent_time_A"].to_numpy(dtype=float)
            - samples["delta_t_AB"].to_numpy(dtype=float)
        )
        actual_time_b = samples["geocent_time_B"].to_numpy(dtype=float)

        assert np.all(samples["delta_t_AB"].to_numpy(dtype=float) > 0.0), (
            "Signal ordering failed: expected delta_t_AB > 0."
        )
        assert np.allclose(actual_time_b, expected_time_b, rtol=0.0, atol=atol), (
            "geocent_time_B is inconsistent with geocent_time_A - delta_t_AB."
        )

def test_A_B_analysis(result):
    df = result.copy()

    cut = 17.0

    df["mass_mode"] = np.select(
        [
            (df["chirp_mass_A"] < cut) & (df["chirp_mass_B"] < cut),
            (df["chirp_mass_A"] < cut) & (df["chirp_mass_B"] >= cut),
            (df["chirp_mass_A"] >= cut) & (df["chirp_mass_B"] < cut),
            (df["chirp_mass_A"] >= cut) & (df["chirp_mass_B"] >= cut),
        ],
        ["low-low", "low-high", "high-low", "high-high"],
        default="unclassified",
    )

    print(df.groupby("mass_mode")["weights"].sum() / df["weights"].sum())

    if "log_likelihood" in df:
        print(
            df.groupby("mass_mode")["log_likelihood"]
            .agg(["count", "median", "max"])
            .sort_values("max", ascending=False)
        )

def branch_table(samples):
    def get_branch(columns):
        x = samples[columns].to_numpy()

        km = KMeans(
            n_clusters=2,
            n_init=20,
            random_state=0,
        ).fit(x)

        labels = km.labels_

        # Label branches by increasing chirp mass:
        # 0 = low chirp mass, 1 = high chirp mass
        order = np.argsort(km.cluster_centers_[:, 0])
        mapping = {
            order[0]: "low",
            order[1]: "high",
        }

        return pd.Series(labels).map(mapping)

    branch_a = get_branch(
        ["chirp_mass_A", "mass_ratio_A"]
    )
    branch_b = get_branch(
        ["chirp_mass_B", "mass_ratio_B"]
    )

    return pd.crosstab(
        branch_a,
        branch_b,
        normalize="all",
        rownames=["A branch"],
        colnames=["B branch"],
    )

def Main(args):
    print('test')
    model_name = args.checkpoint
    scenario, logger, _, _ = setUpLoggerScenario()

    # If setUpLoggerScenario does not already call this, uncomment:
    # scenario.setUpScenario()

    DP = DINGO_pipeline(
        logger, scenario, generateData=False,
        model_type=args.model_type, train_full=args.train_full,
    )

    # ----------------------------------------------------
    # Optional node-local dataset cache.
    # This changes only our wrapper settings, not Dingo.
    # ----------------------------------------------------

    use_local_cache = (
        os.environ.get(
            "GW_USE_LOCAL_CACHE",
            "0",
        )
        == "1"
    )

    if use_local_cache:

        cache_dir = os.environ.get(
            "GW_LOCAL_CACHE"
        )

        if cache_dir is None:
            raise RuntimeError(
                "GW_USE_LOCAL_CACHE=1 but "
                "GW_LOCAL_CACHE is not defined."
            )

        DP.local_settings[
            "local_cache_path"
        ] = cache_dir

    else:

        DP.local_settings.pop(
            "local_cache_path",
            None,
        )

    print(
        "USE LOCAL CACHE:",
        use_local_cache,
    )

    print(
        "local_cache_path:",
        DP.local_settings.get(
            "local_cache_path"
        ),
    )

    if args.diagnose_io:
        diagnose_dingo_io(
            DP,
            batch_size=32,
            repeats=2,
        )
        return
    if os.environ.get("GW_BENCH_SVD", "0") == "1":
        benchmark_svd(DP)
        return
    #test for label switching
    # logger.info("$$$ begin Testing DINGO pipeline") 
    # posterior_samples_1 = DP.infer(
    #         num_samples=NUM_SAMPLES_TO_PLOT,
    #     )
    # posterior_samples_0 = DP.infer(
    #         num_samples=NUM_SAMPLES_TO_PLOT,
    #         model_name=model_name #model_270_1, best_model_1
    #     )
    
    # print("15 epochs after unfreezing")
    # print(branch_table(posterior_samples_0))

    # print("\nAfter copula training")
    # print(branch_table(posterior_samples_1))
    
    if args.train:
        logger.info("$$$ training DINGO pipeline")
        with profile_cpu(DP.train_dir):
            if args.resume_training is not None:
                DP.train(
                    start_from_checkpoint=True,
                    checkpoint_name=args.resume_training.expanduser().resolve(),
                )
            else:
                DP.train(warm_start=args.warm_start, resume_config=args.resume_config)

    if args.infer:
        logger.info("$$$ running DINGO inference on initialized scenario")

        result = DP.infer(
            num_samples=args.num_samples_to_plot,
            model_name=model_name,
            importance_sample=True,
        )
        samples = result.samples
        
        samples = add_component_masses(samples)
        run_minimal_symmetry_checks(samples)
        test_A_B_analysis(samples)
        logger.info(
            "$$$ minimal symmetry checks passed: "
            "q in (0, 1], mass_1 >= mass_2, and positive geocent-time ordering."
        )
        
        if args.plot:
            truth_parameters = {}

            for suffix, params in zip(["_A", "_B"], DP.scenario.injct_params_waves):
                for key, value in params.items():
                    truth_parameters[f"{key}{suffix}"] = value
            
            corner_path = make_corner_plot(
                samples          = samples,
                truth_parameters = truth_parameters,
                out_file         = Path(DP.train_dir) / "scenario_inference_corner.png",
                DP               = DP
            )

            logger.info(f"$$$ wrote corner plot to {corner_path}")

if __name__ == "__main__":
    @contextmanager
    def profile_cpu(train_dir):

        enabled = os.environ.get("GW_PROFILE_CPU", "1") == "1"

        if not enabled:
            yield
            return

        interval = float(
            os.environ.get("GW_CPU_PROFILE_INTERVAL", "2")
        )

        if interval <= 0:
            raise ValueError("CPU profiling interval must be positive")

        job_id = os.environ.get("SLURM_JOB_ID", str(os.getpid()))

        output_dir = Path(
            os.environ.get(
                "GW_CPU_PROFILE_DIR",
                os.environ.get("SLURM_SUBMIT_DIR", str(train_dir))
            )
        ).resolve()

        output_dir.mkdir(parents=True, exist_ok=True)

        command = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--cpu-monitor",
            str(os.getpid()),
            str(output_dir),
            str(job_id),
            str(interval),
        ]

        monitor = subprocess.Popen(command)

        print(f"CPU profiler started: {output_dir}", flush=True)

        try:
            yield

        finally:
            if monitor.poll() is None:
                monitor.terminate()

                try:
                    monitor.wait(timeout=interval + 5)
                except subprocess.TimeoutExpired:
                    monitor.kill()
                    monitor.wait()

            print("CPU profiler stopped", flush=True)
    
    args = parse_args()
    Main(args)
    print("End")
