"""Shared helpers: tiny HF models -> GGUF (llama.cpp tensor names) + reference logits."""
import numpy as np, torch, gguf

E2M1 = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6], dtype=np.float32)

def mxfp4(w):
    """Quantize rows (last dim multiple of 32) to ggml MXFP4 bytes; return (bytes[..., nb*17], dequantized)."""
    w = np.asarray(w, np.float32)
    shp = w.shape
    b = w.reshape(-1, 32)
    amax = np.abs(b).max(1)
    # scale 2^(e-127) with amax/scale <= 6
    e = np.where(amax > 0, np.ceil(np.log2(np.maximum(amax, 1e-30) / 6.0)), -127).astype(np.int32) + 127
    e = np.clip(e, 1, 254)
    scale = np.exp2(e.astype(np.float32) - 127)
    v = b / scale[:, None]
    idx = np.abs(v[:, :, None] - E2M1[None, None, :]).argmin(-1).astype(np.uint8)
    deq = (E2M1[idx] * scale[:, None]).reshape(shp)
    qs = idx[:, :16] | (idx[:, 16:] << 4)
    raw = np.concatenate([e.astype(np.uint8)[:, None], qs], 1)
    return raw.reshape(*shp[:-1], shp[-1] // 32 * 17), deq

def writer(path, arch, n_vocab):
    w = gguf.GGUFWriter(path, arch)
    w.add_tokenizer_model("gpt2")
    w.add_token_list([f"t{i}" for i in range(n_vocab)])
    w.add_token_merges(["t 0"])
    return w

def t(x):
    return x.detach().float().numpy().astype(np.float32)

def save_logits(path, logits):
    np.asarray(logits, np.float32).tofile(path)
