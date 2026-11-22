# VCORE

Measurements toward a representation of GPU work that carries cost and resource use, not
only dependence. The working question: where does a batch-1 LLM decode step lose time
relative to the memory-bandwidth floor, and which of those losses a better representation
could let an optimizer remove.

## Layout

- `bench/boundary/` is the dependency-edge microbenchmark. Self-contained (one `.cu`, a
  run script, a Slurm script, a standard-library analysis script) and portable.
- `bench/*.py`, `bench/run_*.sh` are the serving and megakernel measurements (vLLM 0.34 and
  Mirage MPK on Qwen3-8B). These have paths and environments specific to the `athena` node.
- `results/` holds one directory per run. Large raw files (profiler traces, MPK task graphs,
  per-block timestamp dumps) are not tracked.
- `logs/` holds the run logs.

## Boundary benchmark

A chain of 144 dependent matrix-vector products, each reading its own weights from device
memory, so the chain is bandwidth-bound like batch-1 decode. The same tile code runs under
each way of expressing the edge between layers:

| variant | edge mechanism |
|---|---|
| `launch` | one kernel launch per layer from the host |
| `graph` | the same launches in a CUDA graph |
| `mega` | one persistent kernel, an atomic counter per layer |
| `mega_pf64k`, `mega_pf256k` | as `mega`, each block touches part of its next tile's weights before waiting |
| `nodep` | one persistent kernel with no waits (wrong answer, same bytes): the no-boundary reference |
| `pdl_end`, `pdl`, `pdl_pf*`, `graph_pdl*` | programmatic dependent launch; built only on sm_90 and newer |

The cost of an edge is `(variant - nodep) / 144`.

### Run it on another cluster

From the repository root:

```
sbatch -A <allocation> -p <gpu partition> bench/boundary/boundary.sbatch
```

Add `--gres=gpu:<type>:1` or `-C <type>` if the site selects GPU models that way, and
`--export=ALL,CUDA_MODULE=<module>` if `nvcc` is not on `PATH` inside jobs. The job takes
about three minutes on one GPU and needs under 16 GB of GPU memory. Without Slurm,
`bench/boundary/run.sh` does the same thing on GPU 0 of the current machine.

The script reads the GPU's compute capability, builds for it, and turns the dependent-launch
variants on for Hopper and Blackwell. If the combined run fails it reruns each variant group
in its own process, so a failure in one group does not lose the others.

Output goes to `results/boundary-<gpu>-<host>-<jobid>/`:

- `summary.txt` is the table to read
- `bmb.jsonl` has the raw medians, `env.txt` the GPU, driver, compiler and CPU
- `run.log` and `build.log` matter only if something failed

To share a run: `git add results/boundary-* && git commit -m "boundary: <gpu>" && git push`.

The dependent-launch variants have been compiled for sm_90 and sm_100 but never executed
(no Hopper or Blackwell GPU was available). Check the `checksum` column in `summary.txt`:
every variant except `nodep` must say `ok`.

### A100 result (results/boundary-A100-SXM4-40GB-athena-1683285)

Cost of one edge in microseconds, by bytes of weights per layer:

| | 17 MB | 35 MB | 67 MB | 133 MB | 268 MB |
|---|---|---|---|---|---|
| `launch` | 8.9 | 7.6 | 12.1 | 16.2 | 16.2 |
| `graph` | 7.3 | 6.0 | 10.5 | 14.5 | 14.6 |
| `mega` | 4.3 | 4.4 | 5.3 | 7.2 | 7.8 |
| `mega_pf64k` | 0.7 | 3.1 | 4.2 | 5.6 | 8.5 |
| `mega_pf256k` | 5.6 | 7.5 | 8.4 | 11.4 | 17.4 |

## Serving and megakernel measurements (athena, Qwen3-8B, A100-40GB)

| script | measures | results |
|---|---|---|
| `run_athena.sh`, `analyze.py` | eager PyTorch step breakdown; vLLM decode and prefill at 1, 2, 4 GPUs | `2026-11-20-athena-bubblemap` |
| `run_mix.sh` | prefill and decode sharing one GPU inside vLLM | `2026-11-20-athena-phase-mix` |
| `run_pair.sh`, `analyze_pair.py`, `parse_trace.py` | two servers on one GPU (time slicing, MPS); per-kernel step profile | `2026-11-21-athena-pair` |
| `run_mpk.sh`, `mpk_profile_wrap.py`, `mpk_trace.py` | Mirage MPK decode step and per-task timeline | `2026-11-21-athena-mpk` |

The MPK runs used a locally modified Mirage checkout (`results/2026-11-21-athena-mpk/mirage_rev.txt`).
For reading the upstream source, clone it into `third_party/`:

```
git clone --depth 1 -b mpk https://github.com/mirage-project/mirage third_party/mirage-upstream
```
