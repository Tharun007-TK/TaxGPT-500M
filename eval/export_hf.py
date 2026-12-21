"""
Step 8a: checkpoint -> standard Hugging Face LlamaForCausalLM folder (safetensors).

    python eval/export_hf.py --ckpt /opt/dlami/nvme/run/final.pt --out ./taxgpt-500m-hf

No custom modeling code: anyone can load it with
    AutoModelForCausalLM.from_pretrained("Tharun007/TaxGPT-500M")
The script checks that HF logits match the training model before saving.
"""

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "model"))
from model_v2 import ModelConfig, TaxGPT  # noqa: E402


def to_llama_config(m: ModelConfig):
    from transformers import LlamaConfig
    return LlamaConfig(
        vocab_size=m.vocab_size, hidden_size=m.d_model, intermediate_size=m.ffn_hidden,
        num_hidden_layers=m.n_layers, num_attention_heads=m.n_heads,
        num_key_value_heads=m.n_kv_heads, head_dim=m.head_dim,
        max_position_embeddings=m.context_length, rope_theta=m.rope_theta,
        rms_norm_eps=m.norm_eps, hidden_act="silu", attention_bias=False, mlp_bias=False,
        tie_word_embeddings=m.tie_embeddings, bos_token_id=50256, eos_token_id=50256,
        torch_dtype="bfloat16",
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float32"])
    ap.add_argument("--tokenizer", default="openai-community/gpt2", help="'' to skip saving a tokenizer")
    args = ap.parse_args()

    from transformers import LlamaForCausalLM
    st = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    mcfg = ModelConfig.from_dict(st["model_config"])
    ours = TaxGPT(mcfg).eval()
    ours.load_state_dict(st["model"])

    hf = LlamaForCausalLM(to_llama_config(mcfg)).eval()
    sd = {k: v for k, v in ours.state_dict().items() if not k.startswith("rope_")}
    missing, unexpected = hf.load_state_dict(sd, strict=False)
    missing = [k for k in missing if k != "lm_head.weight" or not mcfg.tie_embeddings]
    assert not missing and not unexpected, f"key mismatch: missing={missing} unexpected={unexpected}"
    if mcfg.tie_embeddings:
        hf.tie_weights()

    # numerical check in fp32
    x = torch.randint(0, 50257, (2, min(64, mcfg.context_length)))
    with torch.no_grad():
        a, _ = ours(x)
        b = hf(input_ids=x).logits
    diff = (a - b).abs().max().item()
    print(f"max |logit diff| ours vs HF = {diff:.2e}")
    assert diff < 1e-3, "HF model does not match the training model -- do not upload"

    hf = hf.to(getattr(torch, args.dtype))
    hf.generation_config.do_sample = True
    hf.generation_config.temperature = 0.7
    hf.generation_config.top_k = 50
    hf.generation_config.pad_token_id = 50256
    hf.save_pretrained(args.out, safe_serialization=True)
    if args.tokenizer:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(args.tokenizer)
        tok.pad_token = tok.eos_token
        tok.save_pretrained(args.out)
    print(f"saved HF model (step {st.get('step')}) to {args.out}")


if __name__ == "__main__":
    main()
