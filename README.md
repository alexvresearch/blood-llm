# blood-llm

Decoder-only language-model building blocks on [`torch`](https://github.com/alexvresearch/blood-torch):

- byte-level BPE: train, word-split train, encode/decode, pad batches, save/load, Hugging Face `tokenizer.json` vocab/merges/added tokens, Lowercase, ByteLevel regex, prefix space and whitespace splits
- RoPE with interleaved or half-split pairs, position offset, linear scale, NTK base scaling, and positions past the precomputed table
- RMSNorm, SwiGLU, grouped-query / multi-query / multi-head attention
- causal padding masks for ragged batches, including the cached path
- KV cache with preallocated buffers, pad keys and an optional sliding window
- greedy, temperature, top-k, top-p, min-p, typical and top-k+top-p sampling
- repetition, frequency and presence penalties, logit bias, EOS, `min_new` and stop sequences
- beam search with optional KV cache and length penalty
- next-token loss (optional ignore index), perplexity, tied embeddings, weight snapshots
- sliding-window AdamW training, warmup-cosine learning rates, gradient clipping, finite-difference checks
- config JSON, native and sharded safetensors, Hugging Face Llama names, GPT-2 fused `c_attn` split, and F16/BF16/F64 tensor reads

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
- the tokenizer pipeline covers Lowercase, ByteLevel, GPT-2-style splits, prefix space and whitespace; it is not a full Unicode normalizer or SentencePiece stack
- GPT-2 `c_attn` is split and Conv1D weights are transposed, but this decoder is RMSNorm/SwiGLU/RoPE, so a GPT-2 checkpoint is not a drop-in architecture match
- the trainer is a single-process next-token loop, not distributed training
- the reference is NumPy, not PyTorch: this machine has no PyTorch install
