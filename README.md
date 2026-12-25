# blood-llm

Decoder-only language-model building blocks on [`torch`](https://github.com/alexvresearch/blood-torch):

- byte-level BPE (train, encode/decode, save/load, BOS/EOS/PAD/UNK)
- RoPE with interleaved or half-split pairs, position offset, linear scale and NTK base scaling
- RMSNorm, SwiGLU, grouped-query / multi-query / multi-head attention
- KV cache for incremental decoding
- greedy, temperature, top-k, top-p and min-p sampling, repetition penalty, EOS stop
- beam search with optional KV cache and length penalty
- next-token loss, perplexity, tied embeddings, safetensors round-trip through `torch`

Depends on `torch` and `blas`. MIT license is in `LICENSE`.

## Check

From a workspace that also contains `torch` and `arr`:

```sh
blood check
blood test llm
```

`llm_cases.txt` holds answers recorded by `reference.py` (NumPy). The test
`recorded NumPy reference answers match ...` replays those cases.

## Bench

```sh
blood build llm.main --release -o llm-bench
./llm-bench
python3 reference.py --bench
```

Timings from one WSL Debian run are in `BENCH.md`. They are measurements, not a proof of speed.

## Gaps

- no GPU, no paged or multi-user serving cache
- no Hugging Face `tokenizer.json` or pretrained checkpoint importer beyond `torch` safetensors
- training is a single-graph AdamW loop, not a full trainer
- the reference is NumPy, not PyTorch: this machine has no PyTorch install
