# Speed bench

Same WSL Debian x86-64 machine, Blood 0.0.21 `--release`, `blas.Ref`, one thread.
Dependencies: desktop `blood-torch` and `blood-array` checkouts, which loaded for this run.
Blood times are best / median microseconds. NumPy 2.2.4 times are milliseconds
from `python3 reference.py --bench`. The two benches use similar kernels and
sizes, not identical graphs, so the columns are a side-by-side measurement
rather than a matched microbenchmark.

| Case | Blood best | Blood median | NumPy |
|---|---:|---:|---:|
| BPE train + encode | 2221 µs | 2481 µs | train 89.2 ms, encode 30.2 ms |
| RoPE 8×64×32 | 22 µs | 23 µs | 13.0 ms |
| Decoder forward 1×32, 2 layers, d=32 | 741 µs | 752 µs | 3.47 ms |
| Prefill 32 + 8 cached steps | 1145 µs | 1228 µs | 32-step cache 12.5 ms |
| Cached greedy generate 8 | 324 µs | 347 µs | — |
| Cached beam 2 beams × 4 tokens | 316 µs | 338 µs | — |
| 2000 top-p draws, vocab 64 | 4101 µs | 4101 µs | — |

Blood BPE corpus is 200 repeats of a 45-character sentence; NumPy uses 400
repeats. RoPE and the decoder are the closest pair: Blood is faster on those
CPU kernels in this run.

Reproduce:

```sh
blood build llm.main --release -o llm-bench
./llm-bench
python3 reference.py --bench
```
