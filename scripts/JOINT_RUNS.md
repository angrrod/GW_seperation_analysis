# Parallel joint-likelihood runs

Every fresh joint run reserves the next free numerical ID using atomic directory
creation. Launch the usual command repeatedly or in parallel:

```bash
sbatch scripts/run.sh --method joint_likl --run-mode run
```

For example, run 2 writes:

```text
Output/logs/joint_run_2/my_run.log
Output/logs/joint_run_2/log_dynesty_joint_likl_/joint_likl_result.json
Output/logs/joint_run_2/log_dynesty_joint_likl_/joint_likl_resume.pickle
Output/postProcessing/joint_run_2/results.hdf5
```

Sampler diagnostic plots and other checkpoint artifacts live alongside the
sampler result. Postprocessing plots created by scenario setup use the selected
run's `Output/postProcessing/joint_run_2/Plots` directory. The assigned number
and both output paths are printed at startup.

Use an explicit existing ID to resume or re-export a run:

```bash
sbatch scripts/run.sh --method joint_likl --run-mode checkpoint --run-id 2
sbatch scripts/run.sh --method joint_likl --run-mode reuse --run-id 2
```

A fresh run can request an unused number with `--run-id 10`; existing numbers
are rejected. A process lock prevents simultaneous checkpoint/reuse jobs for
the same ID. A completed or failed job releases the lock automatically; the
lock file itself can remain. Old unnumbered output directories are preserved.

Other sampling methods retain their previous paths. This change isolates run
outputs; scenario inputs, PSD files, and YAML configuration remain shared.
For repeat analyses of the same injection, prepare the scenario first and use
`generate_new_signal: False`. Do not edit shared inputs while jobs start.
