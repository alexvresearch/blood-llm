# blood-llm

Decoder-only language-model building blocks on [`torch`](https://github.com/alexvresearch/blood-torch):

- byte-level BPE: train, word-split train, encode/decode, pad batches, save/load, Hugging Face `tokenizer.json` vocab/merges/added tokens, BOS/EOS/PAD/UNK
- RoPE with interleaved or half-split pairs, position offset, linear scale and NTK base scaling
- RMSNorm, SwiGLU, grouped-query / multi-query / multi-head attention
- causal padding masks for ragged batches, including the cached path
- KV cache with preallocated buffers, pad keys and an optional sliding window
- greedy, temperature, top-k, top-p, min-p, typical and top-k+top-p sampling
- repetition, frequency and presence penalties, logit bias, EOS, `min_new` and stop sequences
- beam search with optional KV cache and length penalty
- next-token loss (optional ignore index), perplexity, tied embeddings, weight snapshots
- sliding-window AdamW training, warmup-cosine learning rates, gradient clipping, finite-difference checks
- config JSON, native safetensors checkpoints, Hugging Face Llama-style name maps, and F16/BF16/F64 tensor reads

Depends on `torch` and `blas`. MIT license is in `LICENSE`.

This is a working CPU library with tests and a NumPy reference. It is not a finished port of a production LLM stack.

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
- `tokenizer.json` load reads vocab, merges and added tokens; it does not run a full Hugging Face normalizer / pre-tokenizer pipeline
- checkpoint load remaps common Llama names and reads F16/BF16/F32/F64; fused GPT-2 `c_attn` tensors and sharded indexes are not imported
- the sliding window still uses the RoPE table, so absolute positions cannot pass `max_seq`
- the trainer is a single-process next-token loop, not distributed training
- the reference is NumPy, not PyTorch: this machine has no PyTorch install
