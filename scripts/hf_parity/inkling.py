"""Tiny random Inkling 2 / Inkling 2 Loop -> GGUF (llama.cpp names) + reference logits.
usage: inkling.py OUT.gguf [--loop] [--nvfp4]"""
import sys, numpy as np, torch, gguf
from common import t, save_logits

out = sys.argv[1]
LOOP = "--loop" in sys.argv
NVFP4 = "--nvfp4" in sys.argv
torch.manual_seed(3)
V, VP, E, H, KV, HD, SH, SKV, SHD = 96, 104, 64, 4, 2, 16, 2, 1, 32
SW, DREL, REXT, NE, K, FF, BLK, NCONV = 6, 4, 10, 8, 2, (64 if NVFP4 else 32), 2, 4
if LOOP:
    L, START, END, PASSES, RANK = 8, 2, 6, 3, 8
    types = ["hybrid_sliding", "hybrid", "hybrid_sliding", "hybrid", "hybrid", "hybrid_sliding", "hybrid_sliding", "hybrid"]
else:
    L = 6
    types = ["hybrid_sliding", "hybrid", "hybrid_sliding", "hybrid_sliding", "hybrid", "hybrid_sliding"]
common_kw = dict(vocab_size=VP, unpadded_vocab_size=V, hidden_size=E, num_hidden_layers=L, num_attention_heads=H,
    num_key_value_heads=KV, head_dim=HD, swa_num_attention_heads=SH, swa_num_key_value_heads=SKV, swa_head_dim=SHD,
    sliding_window_size=SW, d_rel=DREL, rel_extent=REXT, log_scaling_n_floor=4, log_scaling_alpha=0.3, layer_types=types,
    moe_intermediate_size=FF, n_routed_experts=NE, num_experts_per_tok=K, n_layers_per_attn_res_block=BLK, pad_token_id=0,
    eos_token_id=1, conv_kernel_size=NCONV, qk_l2_clip_threshold=2.5, rel_l2_clip_threshold=1.5, route_scale=3.0)
if LOOP:
    from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig as C
    from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopForCausalLM as M
    cfg = C(**common_kw, loop_layer_index_start=START, loop_layer_index_end=END, loop_num_passes=PASSES, loop_gate_rank=RANK)
else:
    from transformers.models.inkling2.configuration_inkling2 import Inkling2TextConfig as C
    from transformers.models.inkling2.modeling_inkling2 import Inkling2ForCausalLM as M
    cfg = C(**common_kw)
cfg._attn_implementation = "eager"
m = M(cfg).eval()

E2M1 = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6], dtype=np.float32)
def e4m3(x):
    """round positive floats to UE4M3 codes (no NaN), return (codes, values)"""
    codes = np.arange(127, dtype=np.uint8)
    ex = (codes >> 3).astype(np.int32); mn = (codes & 7).astype(np.float32)
    vals = np.where(ex == 0, np.ldexp(mn, -9), np.ldexp(1 + mn / 8, ex - 7)).astype(np.float32)
    i = np.abs(x[..., None] - vals).argmin(-1)
    return codes[i], vals[i]
def nvfp4(w):
    """rows of w (cols % 64 == 0) -> (ggml NVFP4 bytes, per-tensor scale, dequantized w)"""
    w = np.asarray(w, np.float32)
    rows, cols = w.shape
    tscale = np.abs(w).max() / (6 * 448)  # like the amax / denominator outer scale
    b = (w / tscale).reshape(rows, cols // 16, 16)
    sc_c, sc_v = e4m3(np.abs(b).max(-1) / 6)
    sc_v = np.where(sc_v == 0, 1, sc_v)
    idx = np.abs(b[..., None] / sc_v[..., None, None] - E2M1).argmin(-1).astype(np.uint8)
    deq = (E2M1[idx] * sc_v[..., None]).reshape(rows, cols) * tscale

    # ggml decodes UE4M3 at half value and doubles the E2M1 table, so the codes are stored as they are
    nb = cols // 64
    sc_c = sc_c.reshape(rows, nb, 4)
    idx = idx.reshape(rows, nb, 4, 16)
    qs = (idx[..., :8] | (idx[..., 8:] << 4)).reshape(rows, nb, 32)
    raw = np.concatenate([sc_c, qs], -1).reshape(rows, nb * 36)
    return raw, np.float32(tscale), deq

with torch.no_grad():
    for n, p in m.named_parameters():
        if n.endswith("norm.weight") or n.endswith(".scale"):
            p.copy_(1 + 0.2 * torch.randn_like(p))
        elif n.endswith(".query"):
            p.copy_(torch.randn_like(p))
        elif "conv1d" in n or "static_weight" in n:
            p.copy_(0.4 * torch.randn_like(p))
        elif n.endswith("relative_position_bias.proj"):
            p.copy_(torch.randn_like(p))
        elif "gate_proj.weight" in n and "message" in n or "forget_gate_proj" in n:
            p.copy_(torch.randn_like(p) / p.shape[-1] ** 0.5)
        else:
            p.copy_(torch.randn_like(p) / p.shape[-1] ** 0.5)
    for n, b in m.named_buffers():
        if n.endswith("e_score_correction_bias"):
            b.copy_(0.3 * torch.randn_like(b))
    packed = {}
    if NVFP4:
        for n, p in m.named_parameters():
            if n.endswith(("experts.gate_up_proj", "experts.down_proj")):
                ws = p.numpy()
                raws, scs, deqs = zip(*[nvfp4(ws[x]) for x in range(ws.shape[0])])
                packed[n] = (np.stack(raws), np.array(scs, np.float32))
                p.copy_(torch.tensor(np.stack(deqs)))

tokens = [(i * 37 + 5) % V for i in range(24)]
with torch.no_grad():
    logits = m(torch.tensor([tokens])).logits[0]
save_logits(out + ".logits", t(logits))
np.array(tokens, np.int32).tofile(out + ".tokens")

arch = "inkling2_loop" if LOOP else "inkling2"
w = gguf.GGUFWriter(out, arch)
w.add_tokenizer_model("gpt2"); w.add_token_list([f"t{i}" for i in range(V)]); w.add_token_merges(["t 0"])
u32 = lambda k, v: w.add_uint32(f"{arch}.{k}", v)
f32 = lambda k, v: w.add_float32(f"{arch}.{k}", v)
u32("context_length", 4096); u32("embedding_length", E); u32("block_count", L)
w.add_array(f"{arch}.attention.head_count", [SH if s == "hybrid_sliding" else H for s in types])
w.add_array(f"{arch}.attention.head_count_kv", [SKV if s == "hybrid_sliding" else KV for s in types])
u32("attention.key_length", HD); u32("attention.value_length", HD)
u32("attention.key_length_swa", SHD); u32("attention.value_length_swa", SHD)
f32("attention.layer_norm_rms_epsilon", cfg.rms_norm_eps)
u32("vocab_size", VP); u32("vocab_size_unpadded", V)
u32("expert_count", NE); u32("expert_used_count", K); u32("expert_feed_forward_length", FF)
u32("attention.sliding_window", SW)
w.add_array(f"{arch}.attention.sliding_window_pattern", [s == "hybrid_sliding" for s in types])
u32("shortconv.l_cache", NCONV); f32("expert_weights_scale", cfg.route_scale)
f32("activation.situ_beta", cfg.mlp_gate_softcap); f32("activation.situ_linear_beta", cfg.mlp_up_softcap)
u32("attn_res.block_size", BLK); f32("final_logit_softcapping", cfg.final_logit_softcapping)
u32("attention.relative_length", DREL); u32("attention.relative_extent", REXT)
f32("attention.qk_clip", cfg.qk_l2_clip_threshold); f32("attention.relative_clip", cfg.rel_l2_clip_threshold)
u32("attention.log_scale_floor", cfg.log_scaling_n_floor); f32("attention.log_scale_alpha", cfg.log_scaling_alpha)
if LOOP:
    u32("loop.start", START); u32("loop.end", END); u32("loop.count", PASSES); u32("loop.gate_rank", RANK)
    w.add_bool(f"{arch}.loop.varying", False)

sd = {k: t(v) for k, v in m.state_dict().items()}
T = lambda name, x: w.add_tensor(name, np.ascontiguousarray(x, dtype=np.float32))
T("token_embd.weight", sd["model.embed_tokens.weight"])
T("token_embd_norm.weight", sd["model.embed_tokens.embed_norm.weight"])
T("output_norm.weight", sd["model.norm.weight"])
T("output_res_query.weight", sd["model.final_input.query"])
lm = np.zeros((VP, E), np.float32); lm[:V] = sd["lm_head.weight"]
T("output.weight", lm)
for i in range(L):
    p, b = f"model.layers.{i}.", f"blk.{i}."
    a = p + "self_attn."
    swa = types[i] == "hybrid_sliding"
    if swa:
        T(b + "attn_norm.weight", sd[p + "input_layernorm.weight"])
    else:
        for x in "qkv":
            T(b + f"attn_{x}_inp_norm.weight", sd[p + f"{x}_input_layernorm.weight"])
    T(b + "attn_q.weight", sd[a + "q_proj.linear.weight"])
    T(b + "attn_q_clip.weight", sd[a + "q_proj.norm.scale"])
    for x in "kv":
        T(b + f"attn_{x}.weight", sd[a + f"{x}_proj.linear.weight"])
        if swa:
            T(b + f"attn_{x}_conv.weight", sd[a + f"{x}_proj.sconv.conv1d.weight"][:, 0, :])
        else:
            T(b + f"attn_{x}_conv.weight", sd[a + f"{x}_proj.sconv.static_weight"][::-1].T)
            T(b + f"attn_{x}_conv_proj.weight", sd[a + f"{x}_proj.sconv.weight_proj.weight"])
    T(b + "attn_output.weight", sd[a + "o_proj.linear.weight"])
    T(b + "attn_gate.weight", sd[a + "o_proj.gate_proj.weight"])
    T(b + "attn_sink_proj.weight", sd[a + "sink_proj.weight"])
    T(b + "attn_rel.weight", sd[a + "relative_position_bias.linear.weight"])
    T(b + "attn_rel_bias.weight", sd[a + "relative_position_bias.proj"].T)
    T(b + "attn_rel_clip.weight", sd[a + "relative_position_bias.norm.scale"])
    T(b + "attn_post_conv.weight", sd[p + "post_attention_convolution.conv1d.weight"][:, 0, :])
    T(b + "ffn_post_conv.weight", sd[p + "post_mlp_convolution.conv1d.weight"][:, 0, :])
    if i > 0:
        T(b + "attn_res_query.weight", sd[p + "attention_input.query"].reshape(-1, E))
    T(b + "ffn_res_query.weight", sd[p + "mlp_input.query"])
    T(b + "ffn_norm.weight", sd[p + "post_attention_layernorm.weight"])
    T(b + "ffn_gate_inp.weight", sd[p + "mlp.gate.weight"])
    T(b + "exp_probs_b.bias", sd[p + "mlp.gate.e_score_correction_bias"])
    for hf, g in [("gate_up_proj", "ffn_gate_up_exps"), ("down_proj", "ffn_down_exps")]:
        name = p + "mlp.experts." + hf
        if name in packed:
            raw, sc = packed[name]
            w.add_tensor(b + g + ".weight", raw, raw_dtype=gguf.GGMLQuantizationType.NVFP4)
            T(b + g + ".scale", sc)
        else:
            T(b + g + ".weight", sd[name])
    if LOOP and START <= i < END:
        T(b + "loop_msg_query.weight", sd["model.message_input.query"][i - START])
        for hf, g in [("q", "q"), ("k", "k"), ("v", "v"), ("mlp", "ffn")]:
            mg = p + f"{hf}_message_gate."
            T(b + f"loop_{g}_ctrl_down.weight", sd[mg + "down_proj.weight"])
            T(b + f"loop_{g}_ctrl_gain.weight", sd[mg + "message_gate_proj.weight"])
            T(b + f"loop_{g}_ctrl_forget.weight", sd[mg + "forget_gate_proj.weight"])
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
print("wrote", out)
