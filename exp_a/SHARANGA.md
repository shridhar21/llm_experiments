# Sharanga · scratch installation

Upload the ZIP via WinSCP to /scratch/spanda/llm_measurements and extract once in that directory. Do not merge with an older copy. The scripts require this exact location. The Conda prefix .conda311 is built on Linux. All project downloads, caches and results default to this folder. Slurm, drivers and Nsight are system tools.

## First login in Bash

    cd /scratch/spanda/llm_measurements
    unzip exp_a.zip
    cd exp_a
    source hpc/sharanga.sh
    bash hpc/setup.sh env-only
    source hpc/activate.sh
    which python
    JOB_TIME=00:05:00 sharanga_job probe
    squeue -u "$USER"

Read profile-JOBID.log with the actual numeric ID. Stop if no single A100 or if driver CUDA support is below 12.6. Missing nsys/ncu affects only deep profiling. If Conda or pip downloads are restricted use the approved site download service. No sudo needed.

## Install and check

    bash hpc/setup.sh
    python test_guard.py
    python bank.py
    sharanga_job discover

After the job completes inspect its log. Use an authorized Hugging Face account with Llama and Gemma access. Keep credentials out of the ZIP. Decline Git credential storage. Download one first.

    hf auth login
    python run.py download --model llama
    sharanga_job validate llama

Wait for Slurm COMPLETED, check profile-JOBID.log, then run a small energy job. Do not submit overlapping jobs. Each unit is a single prompt or one conversation.

    sharanga_job energy llama --rounds 1 --units 1 --out "$PROFILE_ROOT/smoke"

After success download remaining models. Keep the snapshot IDs printed during download. Keep config fixed once started. For pinned revisions use config.json revisions and a fresh output root before beginning a new study.

    for m in gemma qwen smol phi; do python run.py download --model "$m" || break; done
    PASSES=validate bash hpc/submit.sh

Wait for completion and inspect logs before each next stage. Chained jobs require successful predecessors. Default time per job is 2 hours. Choose JOB_TIME based on observed runtime within account limits. Repeating a stage resumes completed request files. If an upstream job fails inspect dependent jobs before resubmitting.

    PASSES=pilot bash hpc/submit.sh

Review pilot stability, runtime and storage before launching main measurements.

    PASSES="baseline energy" bash hpc/submit.sh

After successful completion:

    python report.py "$RESULTS"
    python power.py "$RESULTS"

Download results, environment.lock, config.json and job logs using WinSCP. Do not include .cache (may contain a token). Scratch is subject to deletion after 15 days without modification. Preserve outputs after each job. Recreate the environment if files expire. On every subsequent login:

    cd /scratch/spanda/llm_measurements/exp_a
    source hpc/activate.sh

## Optional traces

Check site permissions first. Run one at a time. Nsight Compute replays kernels and is limited to 20 eligible launches by default. No dynamic resource requests. Scheduler isolation is required. Do not run full traces until checking sizes.

    sharanga_job torch llama --rounds 1 --units 1 --out "$PROFILE_ROOT/smoke"
    sharanga_job nsys llama --rounds 1 --units 1 --out "$PROFILE_ROOT/smoke"
    sharanga_job ncu llama --rounds 1 --units 1 --out "$PROFILE_ROOT/smoke"

For phase definitions and limitations see research/protocol.md. CPU package counters and system RAM telemetry are disabled. Only process RSS/CPU and assigned GPU monitoring are enabled. No multi-GPU inference or cross-turn KV reuse. Full conversation history is replayed per turn. Sampled energy is approximate.
