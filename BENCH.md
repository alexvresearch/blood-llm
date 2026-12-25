# Speed bench

Same WSL Debian x86-64 machine, Blood 0.0.21 `--release`, `blas.Ref`, one thread.
Dependencies: desktop `blood-torch` and `blood-array` checkouts, which loaded for this run.
Blood times are best / median microseconds. NumPy 2.2.4 times are milliseconds
from `python3 reference.py --bench`. The two benches use similar kernels and
sizes, not identical graphs, so the columns are a side-by-side measurement
rather than a matched microbenchmark.

| Case | Blood best | Blood median | NumPy |
|---|---:|---:|---:|
| BPE train + encode | 2042 µs | 2184 µs | train 83.4 ms, encode 29.2 ms |
| RoPE 8×64×32 | 22 µs | 22 µs | 12.3 ms |
| Decoder forward 1×32, 2 layers, d=32 | 742 µs | 790 µs | 3.47 ms |
| Prefill 32 + 8 cached steps | 1172 µs | 1218 µs | 32-step cache 11.7 ms |
| Cached greedy generate 8 | 324 µs | 344 µs | — |
| Cached beam 2 beams × 4 tokens | 321 µs | 336 µs | — |
| 2000 top-p draws, vocab 64 | 4169 µs | 4169 µs | — |

Blood BPE corpus is 200 repeats of a 45-character sentence; NumPy uses 400
repeats. RoPE and the decoder are the closest pair: Blood is faster on those
CPU kernels in this run.

Reproduce:

```sh
blood build llm.main --release -o llm-bench
./llm-bench
python3 reference.py --bench
```
