# blood-llm

Decoder-only language-model building blocks on [`torch`](https://github.com/alexvresearch/blood-torch):

- byte-level BPE: train, word-split train, encode/decode, pad batches, save/load, Hugging Face `tokenizer.json` vocab/merges/added tokens, Lowercase, NFC Latin composition, StripAccents, Prepend, Replace, Strip, ByteLevel regex, prefix space, whitespace and Metaspace splits, Digits, ByteFallback decode, ByteLevel prefix-space decode, TemplateProcessing BOS/EOS, truncation, `tokenizer_config.json` specials and `model_max_length`, and directory load of `tokenizer.json`, `tokenizer_config.json` and `generation_config.json`
- RoPE with interleaved or half-split pairs, position offset, linear scale, NTK base scaling, and positions past the precomputed table
- Llama-style decoder: RMSNorm, SwiGLU, grouped-query / multi-query / multi-head attention, and residual/attention dropout while training
- GPT-2 decoder: learned token and position embeddings, LayerNorm with bias, fused QKV, tanh GELU, tied head, KV cache, pad masks, embedding/attention/residual dropout while training, and Hugging Face Conv1D `[in, out]` load including square `c_proj`, single-file and sharded directories
- causal padding masks for ragged batches, including the cached path
- KV cache with preallocated buffers, pad keys and an optional sliding window
- greedy, temperature, top-k, top-p, min-p, typical and top-k+top-p sampling
- repetition, frequency and presence penalties, logit bias, no-repeat n-grams, suppress IDs, bad-word bans, EOS, `min_new`, stop sequences, stop strings, `generation_config.json` sampling fields, and optional skip-prompt output
- batched greedy/sampled generation for equal-length prompts, including the GPT-2 decoder
- beam search with optional KV cache, length penalty, GPT-2 beams, and the same generate penalties
- next-token loss (optional ignore index and label smoothing), perplexity, tied embeddings, weight snapshots
- sliding-window AdamW training with weight decay, gradient accumulation, window stride, packed batches, pad-aware rows, eval loss, keep-best eval restore, GPT-2 padded/eval loops, warmup-cosine learning rates, gradient clipping and finite-difference checks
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
- the tokenizer pipeline covers a useful Hugging Face subset, including Metaspace, Digits, ByteFallback and truncation; it is not a full Unicode normalizer or SentencePiece stack
- the GPT-2 path is a real LayerNorm/GELU/learned-position decoder with dropout; a downloaded GPT-2 checkpoint is not covered
- the trainer is a single-process next-token loop, not distributed training
- the reference is NumPy, not PyTorch: this machine has no PyTorch install
