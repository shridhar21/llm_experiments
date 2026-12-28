# Qwen desktop measurement protocol

Run python run.py in the desktop folder. Use a fresh results path for changed code, settings or hardware. The default question set includes five standalone prompts and one five-turn chain. Every repetition has independent history. The baseline and monitored passes visit the same seeded question order and repeat each turn consecutively. DeepSpeed profiles one round. Use the session prefix of each request to find the corresponding metadata JSON in the pass directory. Check GPU UUID, driver, environment, snapshot and code hash before combining sessions.

## Measurement windows

The model stays resident. Warm-up samples characterize observed changes under generation load. Session JSON stores polling intervals, combined power and counter query cost, intervals between observed changes, and idle power before and after the monitored pass. Idle intervals default to five seconds each. Identical readings can occur on successive updates. The observations provide diagnostics only. No external meter calibration is implied.

Each request starts before templating and ends after detokenization and CUDA synchronization. Power and counter reads bracket the request. Counter timestamps record API call midpoints. GPU joules use increasing NVML millijoule counters divided by 1000. Counter decreases invalidate the result. An unchanged or inaccessible counter gives a blank. Short windows retain the raw delta with a flag when duration is below twice the longest observed warm-up change interval. Unknown cadence gets its own flag. This is a conservative project heuristic.

Power integration uses actual monotonic timestamps and linearly interpolated boundaries. The default polling target is 20 ms. The project requires two interior readings, complete endpoints, increasing timestamps and gaps at most three polling intervals. A one-second flag warns about possible sensor averaging. Longer windows can also suffer from averaging, missing activity and boundary effects. Both methods observe device-wide energy and share NVIDIA telemetry. The counter minus pre-pass idle watts times duration gives the secondary net estimate. Inspect post-pass drift before using it.

The first-token split uses host receipt of the first generated ID. The first interval includes preparation, prompt processing and first token selection. The second includes later generation and output processing. Only intervals of at least one second passing integration checks receive estimates. These intervals cannot isolate GPU prefill or decode kernels. CUDA event phase timings remain available.

## Analysis

- energy_comparison.csv includes every monitored request. Check status, change counts and power_under_1s before using the measurements. For strict comparisons select counter_status and power_status equal to ok and power_under_1s false. Report exclusions. The general question summary includes all available numeric values, including flagged observations. Three repetitions support exploratory analysis only.
- energy_groups.csv spans first start to last finish for newly measured repetitions. Inspect n and gap_ms, especially on resume. Group means require matching input and generated token IDs. They include intervening bookkeeping and gaps. The group shares readings with its constituent requests. It is one observation, not an independent replication.
- timing_pairs.csv matches by model, question and round. The monitored minus baseline difference requires identical input and output IDs. Check session hardware and clock conditions. Run order, thermal state and other activity can contribute to differences.
- CPU time covers all threads of the Python process including telemetry. 100 percent corresponds to one fully occupied logical CPU. CPU time resolution depends on the OS. RSS and virtual memory are bytes. Host snapshots slightly enclose the GPU window. Linux powercap zones are discovered read-only. Package, core and DRAM readings cover exposed hardware domains, potentially including other workloads. Core energy can overlap package energy. Inspect session zone metadata and host_raw in request JSON. A high-to-low transition assumes one wrap given a known range. Counter resets and multiple wraps can be ambiguous. Missing data stays blank.
- samples.jsonl contains high-frequency power and counter data with slower optional telemetry (200 ms target). Endpoint samples are in request JSON. Data is buffered per question group. An interruption can require repeating unfinished work. Re-run the notebook with matching settings to resume.

## Sources

- [NVML power and cumulative energy semantics](https://docs.nvidia.com/deploy/nvml-api/latest/api/group__nvmlDeviceQueries.html)
- [Zeus synchronized windows and short counter intervals](https://ml.energy/zeus/reference/monitor/energy/)
- [Part-time Power Measurements](https://arxiv.org/abs/2312.02741)
- [ML.ENERGY Benchmark, section 3.2](https://arxiv.org/abs/2505.06371) discusses aggregate accounting in serving. These desktop groups run sequentially.
- [Linux powercap domains and ranges](https://docs.kernel.org/power/powercap/powercap.html)

Polling rates, flags, grouping and idle durations are experiment choices. Validate them on the assigned GPU before scaling.
