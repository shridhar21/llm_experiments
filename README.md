# Desktop Qwen experiment

Copy this entire folder to the PC. Open a terminal inside it. Use 64-bit Python 3.11 or 3.12 and a fresh environment per machine.

## Windows PowerShell

    python -m venv .venv
    .\.venv\Scripts\Activate.ps1

If activation is restricted, use .\.venv\Scripts\python.exe in place of python below.

## macOS or Linux

    python3 -m venv .venv
    source .venv/bin/activate

## Install and run

For NVIDIA acceleration install a CUDA PyTorch build in this environment first using the selector at https://pytorch.org/get-started/locally/. CPU and Apple Silicon MPS use the platform PyTorch package.

    python -m pip install -r requirements.txt
    python run.py discover

For the full 70 measured requests install the Colab profiler version where supported.

    python -m pip install deepspeed==0.19.4

Start the experiment with one command.

    python run.py

Auto selects NVIDIA CUDA device 0, then Apple MPS, then CPU. To require a backend use python run.py --device cuda, --device mps or --device cpu. Default precision is native BF16 where supported on CUDA, otherwise FP16 on accelerators and FP32 on CPU. Four billion FP32 parameters alone require roughly 16 GB of RAM. Allow additional memory for inference. The first launch downloads Qwen/Qwen3-4B to the Hugging Face cache.

The same fixed ten prompts run three times in baseline and three times under monitoring. DeepSpeed runs one measured round plus a short profiler check. A missing profiler yields 60 measured requests and a status file. A failed profiling pass returns an error after exporting baseline and energy. Install a compatible profiler and repeat the same command to resume. Use --out results_second for a new experiment. Each pass also accepts a command such as python run.py energy --device cpu after python run.py download. Regenerate reports with python report.py results.

Open results/exports/requests.csv, tokens.csv and phases.csv in a spreadsheet. The same records are available in Parquet. Energy and timing CSVs, per-request JSON, session metadata and samples.jsonl follow METHODS.md. The short-window flags and timing differences are diagnostics. Original readings stay available. Use the session prefix of request IDs to locate the metadata.

## Device coverage

- Windows and Linux NVIDIA use NVML by CUDA UUID. GPU joules and integrated power depend on driver support. Linux powercap and Windows EMI expose available CPU or platform domains. Windows channel deltas in platform_energy_j use picowatt-hours converted to joules. Original counters are in host_raw. Access failures appear in sensor_diagnostics.
- macOS uses Apple Silicon MPS when available. The monitor tries sudo -n powermetrics using an existing authorization. To enable it with your permission, run sudo -v in the terminal before the experiment. The Python runner runs as your user. Estimated CPU and GPU power in mW is timestamped on receipt. The observed interval values in platform_energy_j cover only consecutive samples received inside a request. They can omit edges and include averaging delay. NVML-specific group and split energy fields require NVIDIA telemetry.
- CPU forwards use host time. Accelerator event timings depend on backend support. CUDA peak allocator statistics are CUDA-specific. CPU process statistics include the monitoring thread.
- Verify the printed backend and sensor availability on each PC. Missing hardware readings appear as blanks or empty channel maps. Raw platform readings and diagnostics remain in JSON. See the Windows SDK emi.h reference at https://learn.microsoft.com/en-us/windows/win32/api/emi/ and the installed macOS man powermetrics manual.
