"""Independent NumPy reference for the llm package.

Records answers for BPE, RoPE, RMSNorm, SwiGLU, GQA, a tiny decoder forward,
KV-cache incremental decode, sampling supports, and beam scores.

Usage:
  python3 reference.py > llm_cases.txt
  python3 reference.py --bench
"""
from __future__ import annotations

import math
import sys
import time

import numpy as np

EPS = 1e-6
ROPE_BASE = 10000.0


def f32(x):
    return np.asarray(x, dtype=np.float32)


def pair_key(left, right):
    return (int(left) << 32) | int(right)


def apply_merge(ids, left, right, merged):
    out = []
    i = 0
    while i < len(ids):
        if i + 1 < len(ids) and ids[i] == left and ids[i + 1] == right:
            out.append(merged)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


def bpe_train(corpus: str, target: int):
    vocab = [[b] for b in range(256)]
    merges = []
    ids = list(corpus.encode("utf-8"))
    limit = max(target, 256)
    while len(vocab) < limit and len(ids) >= 2:
        counts = {}
        for i in range(len(ids) - 1):
            key = pair_key(ids[i], ids[i + 1])
            counts[key] = counts.get(key, 0) + 1
        best_key = 0
        best_cnt = 0
        for k, c in counts.items():
            if c > best_cnt or (c == best_cnt and k < best_key):
                best_cnt = c
                best_key = k
        if best_cnt < 2:
            break
        left = best_key >> 32
        right = best_key & 0xFFFFFFFF
        new_id = len(vocab)
        vocab.append(vocab[left] + vocab[right])
        merges.append((left, right, new_id))
        ids = apply_merge(ids, left, right, new_id)
    return vocab, merges


def word_pieces(data: bytes):
    out = []
    i = 0
    while i < len(data):
        space = data[i] in (9, 10, 13, 32)
        piece = bytearray()
        while i < len(data) and ((data[i] in (9, 10, 13, 32)) == space):
            piece.append(data[i])
            i += 1
        out.append(bytes(piece))
    return out


def bpe_train_words(corpus: str, target: int):
    vocab = [[b] for b in range(256)]
    merges = []
    words = []
    freq = []
    index = {}
    for piece in word_pieces(corpus.encode("utf-8")):
        key = bytes(piece)
        if key in index:
            freq[index[key]] += 1
        else:
            index[key] = len(words)
            words.append(list(piece))
            freq.append(1)
    limit = max(target, 256)
    while len(vocab) < limit:
        counts = {}
        for w, ids in enumerate(words):
            if len(ids) < 2:
                continue
            for i in range(len(ids) - 1):
                key = pair_key(ids[i], ids[i + 1])
                counts[key] = counts.get(key, 0) + freq[w]
        best_key = 0
        best_cnt = 0
        for k, c in counts.items():
            if c > best_cnt or (c == best_cnt and k < best_key):
                best_cnt = c
                best_key = k
        if best_cnt < 2:
            break
        left = best_key >> 32
        right = best_key & 0xFFFFFFFF
        new_id = len(vocab)
        vocab.append(vocab[left] + vocab[right])
        merges.append((left, right, new_id))
        words = [apply_merge(ids, left, right, new_id) for ids in words]
    return vocab, merges


def bpe_encode_words(text: str, merges):
    ids = []
    for piece in word_pieces(text.encode("utf-8")):
        part = list(piece)
        for left, right, merged in merges:
            if len(part) < 2:
                break
            part = apply_merge(part, left, right, merged)
        ids.extend(part)
    return ids


def bpe_encode(text: str, merges):
    ids = list(text.encode("utf-8"))
    for left, right, merged in merges:
        if len(ids) < 2:
            break
        ids = apply_merge(ids, left, right, merged)
    return ids


def bpe_decode(ids, vocab):
    raw = []
    for i in ids:
        raw.extend(vocab[i])
    return bytes(raw).decode("utf-8")


def rope_tables(head_dim, max_seq, base=ROPE_BASE, scale=1.0, ntk_alpha=1.0):
    if ntk_alpha != 1.0:
        base = base * (ntk_alpha ** (head_dim / (head_dim - 2)))
    half = head_dim // 2
    cos = np.zeros((max_seq, half), dtype=np.float64)
    sin = np.zeros((max_seq, half), dtype=np.float64)
    for pos in range(max_seq):
        t = pos / scale
        for i in range(half):
            freq = 1.0 / (base ** ((2 * i) / head_dim))
            angle = t * freq
            cos[pos, i] = math.cos(angle)
            sin[pos, i] = math.sin(angle)
    return cos, sin


def apply_rope_interleaved(x, cos, sin, pos_offset=0):
    # x: [BH, S, D]
    out = np.array(x, dtype=np.float32, copy=True)
    bh, seq, d = out.shape
    half = d // 2
    for b in range(bh):
        for s in range(seq):
            for i in range(half):
                c = cos[pos_offset + s, i]
                sn = sin[pos_offset + s, i]
                x0 = float(out[b, s, 2 * i])
                x1 = float(out[b, s, 2 * i + 1])
                out[b, s, 2 * i] = np.float32(x0 * c - x1 * sn)
                out[b, s, 2 * i + 1] = np.float32(x0 * sn + x1 * c)
    return out


def apply_rope_half(x, cos, sin, pos_offset=0):
    out = np.array(x, dtype=np.float32, copy=True)
    bh, seq, d = out.shape
    half = d // 2
    for b in range(bh):
        for s in range(seq):
            for i in range(half):
                c = cos[pos_offset + s, i]
                sn = sin[pos_offset + s, i]
                x0 = float(out[b, s, i])
                x1 = float(out[b, s, i + half])
                out[b, s, i] = np.float32(x0 * c - x1 * sn)
                out[b, s, i + half] = np.float32(x0 * sn + x1 * c)
    return out


def rms_norm(x, weight, eps=EPS):
    x = f32(x)
    w = f32(weight)
    ms = np.mean(x.astype(np.float32) ** 2, axis=-1, keepdims=True)
    y = x * (1.0 / np.sqrt(ms + np.float32(eps)))
    return f32(y * w)


def silu(x):
    x = f32(x)
    return f32(x * (1.0 / (1.0 + np.exp(-x.astype(np.float32)))))


def linear(x, weight):
    # weight [out, in]
    return f32(f32(x) @ f32(weight).T)


def swiglu(x, w_gate, w_up, w_down):
    gate = silu(linear(x, w_gate))
    up = linear(x, w_up)
    return linear(gate * up, w_down)


def softmax(x, axis=-1):
    x = f32(x)
    m = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - m)
    return f32(e / np.sum(e, axis=axis, keepdims=True))


def gqa_forward(x, wq, wk, wv, wo, n_heads, n_kv_heads, rope_cos, rope_sin, pos_offset=0, cache=None, key_mask=None):
    # x: [B, S, D]
    x = f32(x)
    b, s, d = x.shape
    hd = d // n_heads
    q = linear(x, wq).reshape(b, s, n_heads, hd).transpose(0, 2, 1, 3)
    k = linear(x, wk).reshape(b, s, n_kv_heads, hd).transpose(0, 2, 1, 3)
    v = linear(x, wv).reshape(b, s, n_kv_heads, hd).transpose(0, 2, 1, 3)
    q_bh = q.reshape(b * n_heads, s, hd)
    k_bh = k.reshape(b * n_kv_heads, s, hd)
    q_bh = apply_rope_interleaved(q_bh, rope_cos, rope_sin, pos_offset)
    k_bh = apply_rope_interleaved(k_bh, rope_cos, rope_sin, pos_offset)
    q = q_bh.reshape(b, n_heads, s, hd)
    k = k_bh.reshape(b, n_kv_heads, s, hd)
    if cache is not None:
        old_k, old_v, old_len = cache
        if old_len:
            k = np.concatenate([old_k, k], axis=2)
            v = np.concatenate([old_v, v], axis=2)
        cache_out = (k.copy(), v.copy(), old_len + s)
    else:
        cache_out = None
        old_len = 0
    groups = n_heads // n_kv_heads
    if groups > 1:
        k_rep = np.repeat(k, groups, axis=1)
        v_rep = np.repeat(v, groups, axis=1)
    else:
        k_rep, v_rep = k, v
    scale = np.float32(1.0 / math.sqrt(hd))
    scores = f32(np.matmul(q, np.swapaxes(k_rep, -1, -2)) * scale)
    total = scores.shape[-1]
    q_len = scores.shape[-2]
    mask = np.zeros((b, 1, q_len, total), dtype=np.float32)
    for bi in range(b):
        for i in range(q_len):
            qpos = old_len + i
            visible = 0
            for j in range(total):
                keep = j <= qpos
                if key_mask is not None and key_mask[bi, j] == 0:
                    keep = False
                if keep:
                    visible += 1
                    mask[bi, 0, i, j] = 0.0
                else:
                    mask[bi, 0, i, j] = -np.inf
            if visible == 0:
                mask[bi, 0, i, min(qpos, total - 1)] = 0.0
    probs = softmax(scores + mask, axis=-1)
    ctx = np.matmul(probs, v_rep)
    merged = ctx.transpose(0, 2, 1, 3).reshape(b, s, n_heads * hd)
    return linear(merged, wo), cache_out


def decoder_forward(tokens, weights, cfg, cache=None, batch_tokens=None, key_mask=None):
    vocab, d_model, n_heads, n_kv, n_layers, hidden, max_seq = cfg
    hd = d_model // n_heads
    cos, sin = rope_tables(hd, max_seq)
    if batch_tokens is None:
        x = f32(weights["tok_embeddings.weight"][tokens]).reshape(1, len(tokens), d_model)
        mask_arr = None if key_mask is None else np.asarray(key_mask, dtype=np.int64).reshape(1, -1)
    else:
        rows = np.asarray(batch_tokens, dtype=np.int64)
        x = f32(weights["tok_embeddings.weight"][rows])
        mask_arr = None if key_mask is None else np.asarray(key_mask, dtype=np.int64).reshape(rows.shape)
    pos = 0 if cache is None else cache[0][2]
    new_cache = [] if cache is not None else None
    for layer in range(n_layers):
        h = rms_norm(x, weights[f"layers.{layer}.norm1"])
        layer_cache = None if cache is None else cache[layer]
        attn, updated = gqa_forward(
            h,
            weights[f"layers.{layer}.attn.wq.weight"],
            weights[f"layers.{layer}.attn.wk.weight"],
            weights[f"layers.{layer}.attn.wv.weight"],
            weights[f"layers.{layer}.attn.wo.weight"],
            n_heads,
            n_kv,
            cos,
            sin,
            pos,
            layer_cache,
            mask_arr,
        )
        if new_cache is not None:
            new_cache.append(updated)
        y = f32(x + attn)
        h2 = rms_norm(y, weights[f"layers.{layer}.norm2"])
        ff = swiglu(
            h2,
            weights[f"layers.{layer}.ffn.w_gate.weight"],
            weights[f"layers.{layer}.ffn.w_up.weight"],
            weights[f"layers.{layer}.ffn.w_down.weight"],
        )
        x = f32(y + ff)
    h = rms_norm(x, weights["norm"])
    if "lm_head.weight" in weights:
        logits = linear(h, weights["lm_head.weight"])
    else:
        logits = f32(h @ weights["tok_embeddings.weight"].T)
    return logits, new_cache


def greedy(logits):
    best = 0
    for i in range(1, len(logits)):
        if logits[i] > logits[best]:
            best = i
    return best


def log_softmax(logits):
    m = max(logits)
    lse = m + math.log(sum(math.exp(v - m) for v in logits))
    return [v - lse for v in logits]


def beam_search_scores(step_logits, prompt, max_new, num_beams):
    # step_logits(seq) -> list of vocab logits; used only for tiny deterministic checks
    beams = [(list(prompt), 0.0)]
    v = len(step_logits(prompt))
    prompt_len = len(prompt)
    for _ in range(max_new):
        cands = []
        for seq, score in beams:
            lp = log_softmax(step_logits(seq))
            order = sorted(range(v), key=lambda i: (-lp[i], i))
            for tok in order[: min(num_beams, v)]:
                cands.append((seq + [tok], score + lp[tok]))
        cands.sort(key=lambda item: -item[1])
        beams = cands[:num_beams]
    return beams


def fmt(vals):
    return " ".join(repr(float(v)) for v in np.asarray(vals, dtype=np.float64).ravel())


def emit_cases():
    lines = []
    corpus = "banana bandana banana bandana banana bandana"
    vocab, merges = bpe_train(corpus, 265)
    ids = bpe_encode(corpus, merges)
    lines.append("bpe_train 265")
    lines.append(corpus)
    lines.append(" ".join(str(i) for i in ids))
    lines.append(str(len(vocab)))
    tricky = "café 🚀 123\n"
    t_ids = bpe_encode(tricky, merges)
    lines.append("bpe_roundtrip")
    lines.append(tricky.encode("unicode_escape").decode("ascii"))
    lines.append(" ".join(str(i) for i in t_ids))

    rng = np.random.RandomState(7)
    head_dim, seq, bh = 4, 3, 2
    raw = rng.uniform(-2, 2, size=(bh, seq, head_dim)).astype(np.float32)
    cos, sin = rope_tables(head_dim, 8)
    rot = apply_rope_interleaved(raw, cos, sin, 1)
    lines.append("rope_interleaved 4 3 2 1")
    lines.append(fmt(raw))
    lines.append(fmt(rot))
    half = apply_rope_half(raw, cos, sin, 1)
    lines.append("rope_half 4 3 2 1")
    lines.append(fmt(raw))
    lines.append(fmt(half))
    ntk_cos, ntk_sin = rope_tables(head_dim, 8, ntk_alpha=2.0)
    ntk = apply_rope_interleaved(raw, ntk_cos, ntk_sin, 1)
    lines.append("rope_ntk 4 3 2 1")
    lines.append(fmt(raw))
    lines.append(fmt(ntk))
    word_vocab, word_merges = bpe_train_words(corpus, 270)
    word_ids = bpe_encode_words(corpus, word_merges)
    lines.append("bpe_words 270")
    lines.append(corpus)
    lines.append(" ".join(str(i) for i in word_ids))

    x = rng.uniform(-1, 1, size=(2, 3, 8)).astype(np.float32)
    w = rng.uniform(0.5, 1.5, size=(8,)).astype(np.float32)
    lines.append("rms_norm")
    lines.append(fmt(x))
    lines.append(fmt(w))
    lines.append(fmt(rms_norm(x, w)))

    w_gate = rng.uniform(-0.4, 0.4, size=(16, 8)).astype(np.float32)
    w_up = rng.uniform(-0.4, 0.4, size=(16, 8)).astype(np.float32)
    w_down = rng.uniform(-0.4, 0.4, size=(8, 16)).astype(np.float32)
    lines.append("swiglu")
    lines.append(fmt(x))
    lines.append(fmt(w_gate))
    lines.append(fmt(w_up))
    lines.append(fmt(w_down))
    lines.append(fmt(swiglu(x, w_gate, w_up, w_down)))

    cfg = (12, 8, 4, 2, 2, 16, 12)
    vocab_n, d_model, n_heads, n_kv, n_layers, hidden, max_seq = cfg
    weights = {
        "tok_embeddings.weight": rng.uniform(-0.3, 0.3, size=(vocab_n, d_model)).astype(np.float32),
        "norm": rng.uniform(0.5, 1.5, size=(d_model,)).astype(np.float32),
        "lm_head.weight": rng.uniform(-0.3, 0.3, size=(vocab_n, d_model)).astype(np.float32),
    }
    for layer in range(n_layers):
        weights[f"layers.{layer}.norm1"] = rng.uniform(0.5, 1.5, size=(d_model,)).astype(np.float32)
        weights[f"layers.{layer}.attn.wq.weight"] = rng.uniform(-0.3, 0.3, size=(n_heads * (d_model // n_heads), d_model)).astype(np.float32)
        weights[f"layers.{layer}.attn.wk.weight"] = rng.uniform(-0.3, 0.3, size=(n_kv * (d_model // n_heads), d_model)).astype(np.float32)
        weights[f"layers.{layer}.attn.wv.weight"] = rng.uniform(-0.3, 0.3, size=(n_kv * (d_model // n_heads), d_model)).astype(np.float32)
        weights[f"layers.{layer}.attn.wo.weight"] = rng.uniform(-0.3, 0.3, size=(d_model, n_heads * (d_model // n_heads))).astype(np.float32)
        weights[f"layers.{layer}.norm2"] = rng.uniform(0.5, 1.5, size=(d_model,)).astype(np.float32)
        weights[f"layers.{layer}.ffn.w_gate.weight"] = rng.uniform(-0.3, 0.3, size=(hidden, d_model)).astype(np.float32)
        weights[f"layers.{layer}.ffn.w_up.weight"] = rng.uniform(-0.3, 0.3, size=(hidden, d_model)).astype(np.float32)
        weights[f"layers.{layer}.ffn.w_down.weight"] = rng.uniform(-0.3, 0.3, size=(d_model, hidden)).astype(np.float32)

    tokens = [1, 4, 2, 7]
    logits, _ = decoder_forward(tokens, weights, cfg)
    lines.append("model_forward 12 8 4 2 2 16 12")
    lines.append(" ".join(str(t) for t in tokens))
    for name in sorted(weights):
        lines.append(name)
        lines.append(fmt(weights[name]))
    lines.append("logits")
    lines.append(fmt(logits))

    cache = [(None, None, 0) for _ in range(n_layers)]
    step_logits = []
    for t in tokens:
        out, cache = decoder_forward([t], weights, cfg, cache)
        step_logits.append(out[0, -1])
    lines.append("kv_incremental")
    lines.append(fmt(np.stack(step_logits)))

    sample_logits = [2.0, -2.0, 1.0, 0.5]
    lines.append("greedy")
    lines.append(fmt(sample_logits))
    lines.append(str(greedy(sample_logits)))
    freq_logits = [3.0, 3.0, 3.0]
    freq_seen = [1, 1]
    freq_out = freq_logits[:]
    freq_out[1] = freq_out[1] - 0.5 * 2
    lines.append("freq_penalty")
    lines.append(fmt(freq_logits))
    lines.append(" ".join(str(i) for i in freq_seen))
    lines.append(fmt(freq_out))

    def fake_step(seq):
        # deterministic toy logits from the last token
        last = seq[-1]
        return [((last + 3 * i) % 7) - 3.0 for i in range(6)]

    beams = beam_search_scores(fake_step, [1, 2], 3, 2)
    lines.append("beam_toy")
    for seq, score in beams:
        lines.append(" ".join(str(t) for t in seq) + " | " + repr(float(score)))

    pad_tokens = [[1, 4, 2, 7], [0, 4, 2, 7]]
    pad_mask = [[1, 1, 1, 1], [0, 1, 1, 1]]
    pad_logits, _ = decoder_forward(None, weights, cfg, batch_tokens=pad_tokens, key_mask=pad_mask)
    lines.append("pad_masked 2 4")
    lines.append(" ".join(str(t) for row in pad_tokens for t in row))
    lines.append(" ".join(str(t) for row in pad_mask for t in row))
    lines.append(fmt(pad_logits))
    return "\n".join(lines) + "\n"


def bench():
    rng = np.random.RandomState(1)
    corpus = ("the quick brown fox jumps over the lazy dog. " * 400)
    t0 = time.perf_counter()
    vocab, merges = bpe_train(corpus, 400)
    t1 = time.perf_counter()
    ids = bpe_encode(corpus, merges)
    t2 = time.perf_counter()
    raw = rng.standard_normal((8, 64, 32)).astype(np.float32)
    cos, sin = rope_tables(32, 64)
    t3 = time.perf_counter()
    rot = apply_rope_interleaved(raw, cos, sin)
    t4 = time.perf_counter()
    cfg = (64, 32, 4, 2, 2, 64, 64)
    weights = {
        "tok_embeddings.weight": rng.standard_normal((64, 32)).astype(np.float32) * 0.05,
        "norm": np.ones((32,), dtype=np.float32),
        "lm_head.weight": rng.standard_normal((64, 32)).astype(np.float32) * 0.05,
    }
    for layer in range(2):
        weights[f"layers.{layer}.norm1"] = np.ones((32,), dtype=np.float32)
        weights[f"layers.{layer}.attn.wq.weight"] = rng.standard_normal((32, 32)).astype(np.float32) * 0.05
        weights[f"layers.{layer}.attn.wk.weight"] = rng.standard_normal((16, 32)).astype(np.float32) * 0.05
        weights[f"layers.{layer}.attn.wv.weight"] = rng.standard_normal((16, 32)).astype(np.float32) * 0.05
        weights[f"layers.{layer}.attn.wo.weight"] = rng.standard_normal((32, 32)).astype(np.float32) * 0.05
        weights[f"layers.{layer}.norm2"] = np.ones((32,), dtype=np.float32)
        weights[f"layers.{layer}.ffn.w_gate.weight"] = rng.standard_normal((64, 32)).astype(np.float32) * 0.05
        weights[f"layers.{layer}.ffn.w_up.weight"] = rng.standard_normal((64, 32)).astype(np.float32) * 0.05
        weights[f"layers.{layer}.ffn.w_down.weight"] = rng.standard_normal((32, 64)).astype(np.float32) * 0.05
    tokens = [i % 64 for i in range(32)]
    t5 = time.perf_counter()
    logits, _ = decoder_forward(tokens, weights, cfg)
    t6 = time.perf_counter()
    cache = [(None, None, 0) for _ in range(2)]
    t7 = time.perf_counter()
    for tok in tokens:
        _, cache = decoder_forward([tok], weights, cfg, cache)
    t8 = time.perf_counter()
    print("case\tms")
    print(f"bpe_train\t{(t1 - t0) * 1000:.3f}")
    print(f"bpe_encode\t{(t2 - t1) * 1000:.3f}")
    print(f"rope\t{(t4 - t3) * 1000:.3f}")
    print(f"forward_32\t{(t6 - t5) * 1000:.3f}")
    print(f"cached_decode_32\t{(t8 - t7) * 1000:.3f}")
    print(f"check\t{float(logits[0, -1, 0]):.6f}\t{len(ids)}\t{float(rot[0, 0, 0]):.6f}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--bench":
        bench()
    else:
        sys.stdout.write(emit_cases())
