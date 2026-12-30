import sys, numpy as np, torch
from common import *
from transformers import GptOssConfig, GptOssForCausalLM

out = sys.argv[1]
torch.manual_seed(0)
V, E, L, H, KV, HD, NE, K, FF, SW = 96, 64, 4, 4, 2, 16, 8, 2, 64, 8
cfg = GptOssConfig(vocab_size=V, hidden_size=E, num_hidden_layers=L, num_attention_heads=H, num_key_value_heads=KV,
    head_dim=HD, intermediate_size=FF, num_local_experts=NE, num_experts_per_tok=K, sliding_window=SW,
    max_position_embeddings=4096, rms_norm_eps=1e-5, tie_word_embeddings=False,
    rope_parameters={"rope_type": "yarn", "rope_theta": 150000.0, "factor": 32.0, "beta_fast": 32.0, "beta_slow": 1.0,
                     "original_max_position_embeddings": 64, "truncate": False})
cfg._attn_implementation = "eager"
m = GptOssForCausalLM(cfg).eval()
with torch.no_grad():
    for n, p in m.named_parameters():
        if p.dim() == 1 and "norm" in n:
            p.copy_(1 + 0.2 * torch.randn_like(p))
        elif "sinks" in n:
            p.copy_(torch.randn_like(p))
        else:
            p.copy_(torch.randn_like(p) * (0.5 if p.dim() == 1 else 1.0 / p.shape[-2 if "experts" in n else -1] ** 0.5))
    if "--mxfp4" in sys.argv:
        for l in m.model.layers:
            ex = l.mlp.experts
            for name in ["gate_up_proj", "down_proj"]:
                w = getattr(ex, name).data  # [ne, in, out]
                wt = t(w).transpose(0, 2, 1)
                _, deq = mxfp4(wt)
                getattr(ex, name).data.copy_(torch.from_numpy(deq.transpose(0, 2, 1).copy()))
tokens = [(i * 37 + 5) % V for i in range(24)]
with torch.no_grad():
    logits = m(torch.tensor([tokens])).logits[0]
save_logits(out + ".logits", t(logits))
np.array(tokens, np.int32).tofile(out + ".tokens")

w = writer(out, "gpt-oss", V)
a = "gpt-oss"
w.add_context_length(4096); w.add_embedding_length(E); w.add_block_count(L); w.add_feed_forward_length(FF)
w.add_head_count(H); w.add_head_count_kv(KV); w.add_key_length(HD); w.add_value_length(HD)
w.add_rope_freq_base(150000.0); w.add_layer_norm_rms_eps(1e-5); w.add_expert_count(NE); w.add_expert_used_count(K)
w.add_sliding_window(SW); w.add_expert_feed_forward_length(FF)
w.add_string(f"{a}.rope.scaling.type", "yarn"); w.add_float32(f"{a}.rope.scaling.factor", 32.0)
w.add_uint32(f"{a}.rope.scaling.original_context_length", 64); w.add_bool(f"{a}.rope.scaling.yarn_truncate", False)
sd = {k: t(v) for k, v in m.state_dict().items()}
w.add_tensor("token_embd.weight", sd["model.embed_tokens.weight"])
w.add_tensor("output_norm.weight", sd["model.norm.weight"])
w.add_tensor("output.weight", sd["lm_head.weight"])
mx = "--mxfp4" in sys.argv
for i in range(L):
    p = f"model.layers.{i}."
    b = f"blk.{i}."
    w.add_tensor(b + "attn_norm.weight", sd[p + "input_layernorm.weight"])
    w.add_tensor(b + "post_attention_norm.weight", sd[p + "post_attention_layernorm.weight"])
    for hf, g in [("q_proj", "attn_q"), ("k_proj", "attn_k"), ("v_proj", "attn_v"), ("o_proj", "attn_output")]:
        w.add_tensor(b + g + ".weight", sd[p + f"self_attn.{hf}.weight"])
        w.add_tensor(b + g + ".bias", sd[p + f"self_attn.{hf}.bias"])
    w.add_tensor(b + "attn_sinks.weight", sd[p + "self_attn.sinks"])
    w.add_tensor(b + "ffn_gate_inp.weight", sd[p + "mlp.router.weight"])
    w.add_tensor(b + "ffn_gate_inp.bias", sd[p + "mlp.router.bias"])
    gu = sd[p + "mlp.experts.gate_up_proj"].transpose(0, 2, 1)  # [ne, 2ff, E]
    gub = sd[p + "mlp.experts.gate_up_proj_bias"]
    dn = np.ascontiguousarray(sd[p + "mlp.experts.down_proj"].transpose(0, 2, 1))  # [ne, E, ff]
    for nm, arr in [("ffn_gate_exps", np.ascontiguousarray(gu[:, ::2])), ("ffn_up_exps", np.ascontiguousarray(gu[:, 1::2])), ("ffn_down_exps", dn)]:
        if mx:
            raw, _ = mxfp4(arr)
            w.add_tensor(b + nm + ".weight", raw, raw_dtype=gguf.GGMLQuantizationType.MXFP4)
        else:
            w.add_tensor(b + nm + ".weight", arr)
    w.add_tensor(b + "ffn_gate_exps.bias", np.ascontiguousarray(gub[:, ::2]))
    w.add_tensor(b + "ffn_up_exps.bias", np.ascontiguousarray(gub[:, 1::2]))
    w.add_tensor(b + "ffn_down_exps.bias", sd[p + "mlp.experts.down_proj_bias"])
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
print("wrote", out)
