# Speed bench

Same WSL Debian x86-64 machine, Blood 0.0.21 `--release`, `blas.Ref`, one thread.
Blood times are best / median microseconds. NumPy 2.2.4 times are milliseconds
from `python3 reference.py --bench`. The two benches use similar kernels and
sizes, not identical graphs, so the columns are a side-by-side measurement
rather than a matched microbenchmark.

| Case | Blood best | Blood median | NumPy |
|---|---:|---:|---:|
| BPE train + encode | 1703 µs | 1883 µs | train 87.1 ms, encode 31.9 ms |
| RoPE 8×64×32 | 11 µs | 12 µs | 15.8 ms |
| Decoder forward 1×32, 2 layers, d=32 | 769 µs | 819 µs | 4.10 ms |
| Prefill 32 + 8 cached steps | 1172 µs | 1225 µs | 32-step cache 14.6 ms |
| Cached greedy generate 8 | 337 µs | 350 µs | — |
| Cached beam 2 beams × 4 tokens | 330 µs | 346 µs | — |
| 2000 top-p draws, vocab 64 | 4209 µs | 4209 µs | — |

Blood BPE corpus is 200 repeats of a 45-character sentence; NumPy uses 400
repeats. RoPE and the decoder are the closest pair: Blood is faster on those
CPU kernels in this run.

Reproduce:

```sh
blood build llm.main --release -o llm-bench
./llm-bench
python3 reference.py --bench
```
