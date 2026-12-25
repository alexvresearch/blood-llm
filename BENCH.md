# Speed bench

Same WSL Debian x86-64 machine, Blood 0.0.21 `--release`, `blas.Ref`, one thread.
Dependencies: desktop `blood-array` loaded. Desktop `blood-torch` failed to load
on this wrap-up (`graph.blood` / `extras8.blood` closure and move errors), so
the run used the last desktop `blood-torch` copy from earlier the same day that
did load. `blood-data` was not used.
Blood times are best / median microseconds. NumPy 2.2.4 times are milliseconds
from `python3 reference.py --bench`. The two benches use similar kernels and
sizes, not identical graphs, so the columns are a side-by-side measurement
rather than a matched microbenchmark.

| Case | Blood best | Blood median | NumPy |
|---|---:|---:|---:|
| BPE train + encode | 2138 µs | 2269 µs | train 101.7 ms, encode 33.7 ms |
| RoPE 8×64×32 | 23 µs | 23 µs | 13.3 ms |
| Decoder forward 1×32, 2 layers, d=32 | 782 µs | 807 µs | 3.84 ms |
| Prefill 32 + 8 cached steps | 1181 µs | 1276 µs | 32-step cache 12.4 ms |
| Cached greedy generate 8 | 360 µs | 374 µs | — |
| Cached beam 2 beams × 4 tokens | 328 µs | 338 µs | — |
| 2000 top-p draws, vocab 64 | 4434 µs | 4434 µs | — |

Blood BPE corpus is 200 repeats of a 45-character sentence; NumPy uses 400
repeats. RoPE and the decoder are the closest pair: Blood is faster on those
CPU kernels in this run.

Reproduce:

```sh
blood build llm.main --release -o llm-bench
./llm-bench
python3 reference.py --bench
```
