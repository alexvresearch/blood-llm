# Speed bench

Same WSL Debian x86-64 machine, Blood 0.0.21 `--release`, `blas.Ref`, one thread.
Dependencies: desktop `blood-torch` and `blood-array` checkouts, which loaded for this run.
Blood times are best / median microseconds. NumPy 2.2.4 times are milliseconds
from `python3 reference.py --bench`. The two benches use similar kernels and
sizes, not identical graphs, so the columns are a side-by-side measurement
rather than a matched microbenchmark.

| Case | Blood best | Blood median | NumPy |
|---|---:|---:|---:|
| BPE train + encode | 2078 µs | 2231 µs | train 90.5 ms, encode 33.0 ms |
| RoPE 8×64×32 | 22 µs | 22 µs | 16.2 ms |
| Decoder forward 1×32, 2 layers, d=32 | 773 µs | 828 µs | 3.52 ms |
| Prefill 32 + 8 cached steps | 1153 µs | 1281 µs | 32-step cache 11.7 ms |
| Cached greedy generate 8 | 346 µs | 371 µs | — |
| Cached beam 2 beams × 4 tokens | 311 µs | 337 µs | — |
| 2000 top-p draws, vocab 64 | 4330 µs | 4330 µs | — |

Blood BPE corpus is 200 repeats of a 45-character sentence; NumPy uses 400
repeats. RoPE and the decoder are the closest pair: Blood is faster on those
CPU kernels in this run.

Reproduce:

```sh
blood build llm.main --release -o llm-bench
./llm-bench
python3 reference.py --bench
```
