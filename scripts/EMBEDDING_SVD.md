# CPU embedding SVD preparation

Run once before a new configuration's GPU training:

```bash
sbatch scripts/prepare_embedding_svd.sh
```

The default prepares both `training_full.yml` and `training_copula.yml`. Identical
preparation settings share a cache. To select one:

```bash
sbatch scripts/prepare_embedding_svd.sh --model full
```

After preparation finishes successfully, submit the existing training job:

```bash
sbatch scripts/Dingo_test.sh
```

The preparation job runs on Mindwell's CPU partition, without requesting a GPU.
The training wrapper requires a completed compatible cache and never silently
rebuilds it on the GPU allocation. Existing model-checkpoint resume is unchanged.

## Paths and configuration

Use `GW_EMBEDDING_SVD_NAME` to separate named basis experiments and
`GW_TRAINING_NAME` to label training output independently:

```bash
sbatch --job-name=svd_rank1000_n100k --export=ALL,GW_EMBEDDING_SVD_NAME=rank1000_n100k scripts/prepare_embedding_svd.sh
sbatch --export=ALL,GW_EMBEDDING_SVD_NAME=rank1000_n100k,GW_TRAINING_NAME=lr_low scripts/Dingo_test.sh
```

Preparation and training must use the same SVD name and compatible settings.
Different LR tests can share one SVD name while using distinct training names.
The configuration hash still prevents loading an incompatible basis within a named
directory. Names do not snapshot YAML settings: use separate `GW_INP_DIR` config
directories for concurrent runs with different settings. With no names, existing
cache and training paths remain unchanged; an old unnamed cache is not moved or
automatically copied into a named directory. `%x` adds the Slurm job name to
preparation log filenames.

Both processes use `utils/paths.py`. The cache root defaults to
`/gpfs1/scratch/371/vsc37106/GW_separation/data/embedding_svd` on Mindwell and
`/lustre1/scratch/371/vsc37106/GW_separation/data/embedding_svd` on wICE, or beneath
`GW_DATA_DIR` when that override is present. `GW_EMBEDDING_SVD_CACHE_DIR` overrides
only the cache root. `GW_WAVEFORM_DATASET_PATH` overrides the input waveform file.
Input waveforms and ASDs must already exist on the selected scratch filesystem.

Each preparation recipe has a separate hash-named directory. Its identity covers
data/preprocessing settings, SVD settings, initialization batch size and seed,
and input filenames, sizes, and modification times. Replacing an input file or
changing settings selects a new cache. This identifies inputs by filesystem
metadata, not by hashing the entire waveform bank. The recipe version must be
bumped if preparation semantics change. Old untagged per-job basis files and
the former `embedding_svd_V_rb_cache.pt` are not imported.

For training on a larger waveform bank from the same intrinsic distribution, set
`GW_EMBEDDING_SVD_SIGNATURE` to the full hash of an existing completed cache under
the chosen `GW_EMBEDDING_SVD_NAME`. This explicitly selects that basis and permits
only the waveform file identity (size/modification time/resolved file path) to
differ. The configured waveform input path, all data/prior settings, SVD settings,
seed, initialization batch size and ASD identity must still match. The saved recipe
must hash to the selected directory; both bases must still pass the existing
completion and validation checks. Preparation does not use this override.

The B200 training script defaults to the completed `narrow_time/af84c334...` cache.
Set `GW_EMBEDDING_SVD_SIGNATURE` to an empty string to restore exact-hash selection.
Training logs any waveform identity difference; it neither moves nor rewrites the
selected cache. Legacy recipes do not include the bank's intrinsic generation
settings, so the user must establish that the replacement bank has the same
waveform distribution. Increasing sample count alone does not invalidate a basis.

`GW_EMBEDDING_SVD_SEED` defaults to 42. Use the same environment overrides for
preparation and training. `GW_BLAS_THREADS` defaults to 1; this retains the prior
threading choice. Different threading/performance choices need cluster benchmarks.
`GW_CONDA_ENV` optionally selects the CPU preparation environment.

## Restart behavior

The same preparation command resumes its matching directory:

1. Save clean, projected, time-shifted, summed, whitened initialization examples
   without added noise as `.npy` files and labels. Publish the example manifest
   only after all files are complete. Restarts memory-map these exact examples.
2. Build each missing detector basis. Atomically save `svd_H1.hdf5` or
   `svd_L1.hdf5` with compatibility metadata before validation.
3. Validate bases whose validation is unfinished. Atomically replace their files
   with the validation results and completed status. A high mismatch is reported;
   it is not automatically rejected by a quality threshold.
4. Publish `ready.json` only after every detector has completed validation.
5. Verify that the completed cache loads, then remove the initialization example
   arrays, parameter labels, and example manifest. Keep all bases and validation
   results. Re-running preparation also cleans examples from an already-complete
   compatible cache; incomplete caches retain their examples for recovery.

If interrupted during L1 construction, H1 is reused. If interrupted during
validation, construction is not repeated. Incomplete temporary writes are never
used as completed checkpoints. A file lock prevents simultaneous writers to the
same recipe. GPU training reads the completed bases in configured detector order
and drops bins below the domain's minimum frequency, just like the original builder.

Preparation retains the same CPU SVD solver and waveform transformations. Splitting
the job does not itself accelerate the SVD. Initialization examples occupy about
23.4 GiB on disk for two detectors, 12,000 rows, 65,537 bins, and complex128;
bases and validation metadata require additional scratch space.
