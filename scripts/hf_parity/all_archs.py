"""Tiny random models of every architecture the engine reads, built with `transformers` and
converted by llama.cpp's own `convert_hf_to_gguf.py`, with reference logits:

    python all_archs.py LLAMA_CPP_DIR OUT_DIR [names...]
    RIE_PARITY=OUT_DIR cargo test --release --test hf_parity -- --ignored --nocapture

Needs torch, transformers, tokenizers and llama.cpp's gguf-py (used from the checkout).
"""
import json, os, struct, subprocess, sys

V = 320
# llama.cpp only knows the sigmoid gate, which is what the released Qwen4 configs set
q4 = dict(output_gate_type="sigmoid", hc_count=4, hc_lowrank=16, indexer_n_heads=2, indexer_kv_heads=1, indexer_head_dim=32, indexer_budget=8, indexer_compress_ratio=4)
ple = dict(ple_layer_ids=[1], ple_embed_dim=64, ple_conv_kernel_size=4, ngram_size=3, heads_per_ngram=2, ngram_vocab_size_base=50,
           make_ngram_vocab_size_divisible_by=16, split_ngram_parts=2)
base = dict(vocab_size=V, hidden_size=64, num_hidden_layers=4, intermediate_size=96, num_attention_heads=4, num_key_value_heads=2,
            rms_norm_eps=1e-6, max_position_embeddings=512, tie_word_embeddings=False, bos_token_id=None, eos_token_id=1, pad_token_id=1)
rope = dict(rope_parameters=dict(rope_type="default", rope_theta=10000.0))
hd = dict(head_dim=32)
moe = dict(num_experts=4, num_experts_per_tok=2, moe_intermediate_size=64)
lin = dict(linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=32, linear_value_head_dim=32, linear_conv_kernel_dim=4,
           layer_types=["linear_attention", "full_attention"] * 2,
           rope_parameters=dict(rope_type="default", rope_theta=10000.0, partial_rotary_factor=0.25, mrope_section=[2, 1, 1]))
llama3 = dict(rope_parameters=dict(rope_type="llama3", rope_theta=10000.0, factor=8.0, low_freq_factor=1.0, high_freq_factor=4.0,
                                   original_max_position_embeddings=64))
swa = ["sliding_attention", "full_attention"] * 2
# name: (config class, model class, config, `tokenizer.ggml.pre`)
MODELS = {
    "llama": ("LlamaConfig", "LlamaForCausalLM", {**base, **rope}, "llama-bpe"),
    "llama31": ("LlamaConfig", "LlamaForCausalLM", {**base, **llama3, "tie_word_embeddings": True}, "llama-bpe"),
    "mistral": ("MistralConfig", "MistralForCausalLM", {**base, **rope, **hd, "sliding_window": None}, "llama-bpe"),
    "mixtral": ("MixtralConfig", "MixtralForCausalLM", {**base, **rope, "num_local_experts": 4, "num_experts_per_tok": 2, "sliding_window": None}, "llama-bpe"),
    "qwen2": ("Qwen2Config", "Qwen2ForCausalLM", {**base, **rope}, "qwen2"),
    "qwen3": ("Qwen3Config", "Qwen3ForCausalLM", {**base, **rope, **hd}, "qwen2"),
    "qwen2moe": ("Qwen2MoeConfig", "Qwen2MoeForCausalLM", {**base, **rope, **moe, "shared_expert_intermediate_size": 96, "decoder_sparse_step": 1}, "qwen2"),
    "qwen3moe": ("Qwen3MoeConfig", "Qwen3MoeForCausalLM", {**base, **rope, **hd, **moe, "decoder_sparse_step": 1, "norm_topk_prob": True}, "qwen2"),
    "phi3": ("Phi3Config", "Phi3ForCausalLM", {**base, **rope, "sliding_window": None}, "gpt-4o"),
    "phi4mini": ("Phi3Config", "Phi3ForCausalLM", {**base, "sliding_window": None, "tie_word_embeddings": True, "rope_parameters": dict(rope_type="default", rope_theta=10000.0, partial_rotary_factor=0.75)}, "gpt-4o"),
    "gemma": ("GemmaConfig", "GemmaForCausalLM", {**base, **rope, **hd, "tie_word_embeddings": True, "hidden_act": "gelu_pytorch_tanh"}, None),
    "gemma2": ("Gemma2Config", "Gemma2ForCausalLM", {**base, **rope, **hd, "tie_word_embeddings": True, "sliding_window": 8, "layer_types": swa, "query_pre_attn_scalar": 32, "attn_logit_softcapping": 50.0, "final_logit_softcapping": 30.0}, None),
    "gemma3": ("Gemma3TextConfig", "Gemma3ForCausalLM", {**base, **hd, "num_hidden_layers": 7, "tie_word_embeddings": True, "sliding_window": 8, "query_pre_attn_scalar": 32, "layer_types": ["sliding_attention"] * 5 + ["full_attention", "sliding_attention"], "rope_parameters": dict(full_attention=dict(rope_type="default", rope_theta=1000000.0), sliding_attention=dict(rope_type="default", rope_theta=10000.0))}, None),
    "granite": ("GraniteConfig", "GraniteForCausalLM", {**base, **rope, "embedding_multiplier": 12.0, "residual_multiplier": 0.22, "attention_multiplier": 0.05, "logits_scaling": 8.0}, "refact"),
    "granitemoe": ("GraniteMoeConfig", "GraniteMoeForCausalLM", {**base, **rope, "embedding_multiplier": 12.0, "residual_multiplier": 0.22, "attention_multiplier": 0.05, "logits_scaling": 6.0, "num_local_experts": 4, "num_experts_per_tok": 2}, "refact"),
    "gptoss": ("GptOssConfig", "GptOssForCausalLM", {**base, **hd, "num_local_experts": 4, "num_experts_per_tok": 2, "sliding_window": 8, "layer_types": swa, "rope_parameters": dict(rope_type="yarn", rope_theta=10000.0, factor=32.0, original_max_position_embeddings=16, beta_fast=32.0, beta_slow=1.0, truncate=False)}, "gpt-4o"),
    "qwen35": ("Qwen3_5TextConfig", "Qwen3_5ForCausalLM", {**base, **hd, **lin}, "qwen35"),
    "qwen35moe": ("Qwen3_5MoeTextConfig", "Qwen3_5MoeForCausalLM", {**base, **hd, **lin, **moe, "shared_expert_intermediate_size": 64}, "qwen35"),
    "qwen4": ("Qwen4TextConfig", "Qwen4ForCausalLM", {**base, **hd, **lin, **q4}, "qwen35"),
    "qwen4moe": ("Qwen4MoeTextConfig", "Qwen4MoeForCausalLM", {**base, **hd, **lin, **q4, **moe, "shared_expert_intermediate_size": 64}, "qwen35"),
    "qwen4moe-ple": ("Qwen4MoeTextConfig", "Qwen4MoeForCausalLM", {**base, **hd, **lin, **q4, **ple, **moe, "shared_expert_intermediate_size": 64}, "qwen35"),
    "qwen4exp": ("Qwen4ExpTextConfig", "Qwen4ExpForCausalLM", {**base, **hd, **lin, **q4, **ple, **moe, "shared_expert_intermediate_size": 64}, "qwen35"),
}


def build(name, out):
    import numpy as np, torch, transformers
    from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers

    cc, mc, cfg, pre = MODELS[name]
    torch.manual_seed(sum(map(ord, name)))
    if name.startswith("qwen4"):
        # block scores are sums of ReLUs, so ties at 0 are common here and `topk` breaks them
        # arbitrarily; take transformers' stable order (earlier block first), as the engine does
        mod = sys.modules[getattr(transformers, mc).__module__]
        pick = mod.select_topk_indices
        mod.select_topk_indices = lambda scores, budget, deterministic=True: pick(scores, budget, deterministic=True)
    m = getattr(transformers, mc)(getattr(transformers, cc)(**cfg)).float().eval()
    with torch.no_grad():
        for n, p in m.named_parameters():
            r = torch.randn_like(p)
            if "conv" in n:
                p.copy_(0.5 * r)
            elif p.ndim >= 2 and "norm" not in n:
                p.copy_(r / p.shape[-1] ** 0.5 * (4.0 if "router" in n or ".gate.weight" in n else 1.0))
            else:
                p.add_(0.2 * r)
    os.makedirs(out, exist_ok=True)
    m.save_pretrained(out)
    corpus = ["the quick brown fox jumps over the lazy dog; 1234 times!\n"] * 20
    if pre:
        t = Tokenizer(models.BPE())
        t.pre_tokenizer, t.decoder = pre_tokenizers.ByteLevel(add_prefix_space=False), decoders.ByteLevel()
        tr = trainers.BpeTrainer(vocab_size=V - 20, special_tokens=["<|endoftext|>", "<|im_end|>", "<|im_start|>"], initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    else:
        t = Tokenizer(models.BPE(unk_token="<unk>", byte_fallback=True, fuse_unk=True))
        t.normalizer, t.decoder = normalizers.Replace(" ", "\u2581"), decoders.Sequence([decoders.Replace("\u2581", " "), decoders.ByteFallback(), decoders.Fuse()])
        tr = trainers.BpeTrainer(vocab_size=V - 20, special_tokens=["<pad>", "<eos>", "<bos>", "<unk>"] + [f"<0x{i:02X}>" for i in range(256)])
    t.train_from_iterator(corpus, tr)
    eos = "<|im_end|>" if pre else "<eos>"
    kw = {} if pre else dict(bos_token="<bos>", unk_token="<unk>")
    transformers.PreTrainedTokenizerFast(tokenizer_object=t, eos_token=eos, **kw).save_pretrained(out)
    ids = [(i * 37 + 5) % 300 for i in range(24)]
    with torch.no_grad():
        lg = m(torch.tensor([ids])).logits[0].numpy().astype("<f4")
    with open(f"{out}.gguf.tokens", "wb") as f:
        f.write(struct.pack(f"<{len(ids)}i", *ids))
    lg.tofile(f"{out}.gguf.logits")


def convert(name, llama, out):
    sys.path[:0] = [llama, llama + "/gguf-py"]
    import runpy
    from conversion.base import TextModel

    pre = MODELS[name][3]
    if pre:
        TextModel.get_vocab_base_pre = lambda self, tok: pre
        TextModel._set_vocab_sentencepiece = lambda self, *a, **k: self._set_vocab_gpt2()
    else:  # no tokenizer.model here: Gemma goes through the Hugging Face vocabulary
        TextModel._set_vocab_sentencepiece = lambda self, *a, **k: self._set_vocab_llama_hf()
        TextModel._set_vocab_gpt2 = TextModel._set_vocab_sentencepiece
    if name.startswith("phi"):  # insists on a tokenizer.model
        from conversion.phi import Phi3MiniModel

        Phi3MiniModel.set_vocab = lambda self: self._set_vocab_gpt2()
    extra = ["--no-mtp"] if name.startswith(("qwen35", "qwen4")) else []
    sys.argv = [llama + "/convert_hf_to_gguf.py", out, "--outtype", "f32", "--outfile", out + ".gguf"] + extra
    runpy.run_path(sys.argv[0], run_name="__main__")


if __name__ == "__main__":
    if sys.argv[1] == "--one":
        _, _, step, name, llama, out = sys.argv
        build(name, out) if step == "build" else convert(name, llama, out)
        sys.exit()
    llama, dst = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
    os.makedirs(dst, exist_ok=True)
    for name in sys.argv[3:] or MODELS:
        for step in ("build", "convert"):
            r = subprocess.run([sys.executable, __file__, "--one", step, name, llama, os.path.join(dst, name)], capture_output=True, text=True)
            if r.returncode:
                print(f"{name}: {step} failed\n" + "\n".join((r.stderr or r.stdout).splitlines()[-6:]))
                break
        else:
            print(f"{name}: ok", flush=True)
