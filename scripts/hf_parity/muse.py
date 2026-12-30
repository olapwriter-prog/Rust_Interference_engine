import sys, numpy as np, torch
from common import *
from transformers.models.muse_glimmer.modeling_muse_glimmer import MuseGlimmerTextModel
from transformers.models.muse_glimmer.configuration_muse_glimmer import MuseGlimmerTextConfig

out = sys.argv[1]
torch.manual_seed(1)
V, E, L, H, KV, HD, FF, SW = 96, 64, 8, 4, 2, 16, 96, 6
types = ["sliding_attention" if i % 4 < 3 else "full_attention" for i in range(L)]
theta = [5e5 if t == "sliding_attention" else 0 for t in types]
cfg = MuseGlimmerTextConfig(vocab_size=V, hidden_size=E, num_hidden_layers=L, num_attention_heads=H, num_key_value_heads=KV,
    head_dim=HD, intermediate_size=FF, sliding_window=SW, layer_types=types, layer_rope_theta=theta,
    rope_parameters={"rope_type": "default", "rope_theta": 5e5}, max_position_embeddings=4096, pad_token_id=0)
cfg._attn_implementation = "eager"
m = MuseGlimmerTextModel(cfg).eval()
lm = torch.randn(V, E) / E ** 0.5
with torch.no_grad():
    for n, p in m.named_parameters():
        if "layernorm" in n:
            p.copy_(0.2 * torch.randn_like(p))  # centered: (1 + w)
        elif "norm" in n:
            p.copy_(1 + 0.2 * torch.randn_like(p))
        else:
            p.copy_(torch.randn_like(p) / p.shape[-1] ** 0.5)
tokens = [(i * 37 + 5) % V for i in range(24)]
with torch.no_grad():
    h = m(torch.tensor([tokens])).last_hidden_state[0]
    logits = h @ lm.T
    # MuseGlimmerForConditionalGeneration.forward
    logits = logits * cfg.output_multiplier
    logits = torch.tanh(logits / cfg.final_logit_softcapping) * cfg.final_logit_softcapping
save_logits(out + ".logits", t(logits))
np.array(tokens, np.int32).tofile(out + ".tokens")

def unpermute(x, nh):
    d1 = x.shape[0]
    return x.reshape(nh, 2, d1 // nh // 2, *x.shape[1:]).swapaxes(1, 2).reshape(x.shape)

a = "muse-glimmer"
w = writer(out, a, V)
w.add_context_length(4096); w.add_embedding_length(E); w.add_block_count(L); w.add_feed_forward_length(FF)
w.add_head_count(H); w.add_head_count_kv(KV); w.add_key_length(HD); w.add_value_length(HD)
w.add_rope_freq_base(5e5); w.add_layer_norm_rms_eps(cfg.rms_norm_eps)
w.add_final_logit_softcapping(cfg.final_logit_softcapping); w.add_logit_scale(cfg.output_multiplier)
w.add_sliding_window(SW); w.add_sliding_window_pattern([t == "sliding_attention" for t in types])
sd = {k: t(v) for k, v in m.state_dict().items()}
w.add_tensor("token_embd.weight", sd["embed_tokens.weight"])
w.add_tensor("output_norm.weight", sd["norm.weight"])
w.add_tensor("output.weight", t(lm))
for i in range(L):
    p, b = f"layers.{i}.", f"blk.{i}."
    for hf, g in [("input_layernorm", "attn_norm"), ("post_attention_layernorm", "post_attention_norm"),
                  ("pre_feedforward_layernorm", "ffn_norm"), ("post_feedforward_layernorm", "post_ffw_norm")]:
        w.add_tensor(b + g + ".weight", sd[p + hf + ".weight"] + 1.0)
    w.add_tensor(b + "attn_q.weight", unpermute(sd[p + "self_attn.q_proj.weight"], H))
    w.add_tensor(b + "attn_k.weight", unpermute(sd[p + "self_attn.k_proj.weight"], KV))
    w.add_tensor(b + "attn_v.weight", sd[p + "self_attn.v_proj.weight"])
    w.add_tensor(b + "attn_output.weight", sd[p + "self_attn.o_proj.weight"])
    w.add_tensor(b + "attn_gate.weight", sd[p + "self_attn.gate_proj.weight"])
    w.add_tensor(b + "attn_q_norm.weight", np.full(HD, cfg.qk_scale_factor, np.float32))
    w.add_tensor(b + "attn_k_norm.weight", np.ones(HD, np.float32))
    for hf, g in [("gate_proj", "ffn_gate"), ("up_proj", "ffn_up"), ("down_proj", "ffn_down")]:
        w.add_tensor(b + g + ".weight", sd[p + f"mlp.{hf}.weight"])
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
print("wrote", out)
