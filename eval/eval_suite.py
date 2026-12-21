"""
Step 8b: evaluate an exported HF model (or any HF causal LM, e.g. your old 131M
or an open base model, for comparison).

    python eval/eval_suite.py ppl      --model ./taxgpt-500m-hf --shards /opt/dlami/nvme/shards
    python eval/eval_suite.py memorize --model ./taxgpt-500m-hf --docs /opt/dlami/nvme/shards/gst_docs
    python eval/eval_suite.py generate --model ./taxgpt-500m-hf
    python eval/eval_suite.py qa       --model ./taxgpt-500m-hf --qa eval/gst_qa.jsonl

ppl      : perplexity per bucket on held-out val shards (lower = better)
memorize : feed the first 64 tokens of train docs vs unseen val docs, decode 64
           greedily, count how many tokens match the real text. Train >> val
           means the model is reciting, not generalising.
generate : fixed GST prompts for a by-eye check
qa       : scores each answer option of multiple-choice GST questions by
           log-likelihood (works on a base model, no SFT needed)
"""

import argparse
import glob
import json
import math
import os

import numpy as np
import torch

PROMPTS = [
    "Under section 16(2) of the CGST Act, a registered person shall be entitled to input tax credit only if",
    "The place of supply of services by way of transportation of goods shall be",
    "In the present case, the Authority for Advance Ruling observes that the applicant",
    "A composition taxpayer is not eligible to",
    "Explain how a bicycle works.",
    "The capital of France is",
]


def load(model_path, device):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    m = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=dtype).to(device).eval()
    try:
        tok = AutoTokenizer.from_pretrained(model_path)
    except Exception:
        tok = None  # only "ppl" works without a tokenizer
    return m, tok


@torch.no_grad()
def cmd_ppl(a, m, tok, dev):
    ctx = min(a.ctx, m.config.max_position_embeddings)
    for bucket in sorted(os.listdir(a.shards)):
        files = sorted(glob.glob(os.path.join(a.shards, bucket, "val_*.bin")))
        if not files:
            continue
        data = np.memmap(files[0], dtype=np.uint16, mode="r")
        losses = []
        for k in range(min(a.windows, (len(data) - 1) // ctx)):
            x = torch.tensor(np.asarray(data[k * ctx:(k + 1) * ctx], dtype=np.int64), device=dev)[None]
            losses.append(m(input_ids=x, labels=x).loss.float().item())
        if losses:
            l = sum(losses) / len(losses)
            print(f"{bucket:10s} loss {l:.4f}  ppl {math.exp(l):8.2f}  ({len(losses)} windows of {ctx})")


@torch.no_grad()
def cmd_memorize(a, m, tok, dev):
    def run(path):
        scores = []
        with open(path, encoding="utf-8") as f:
            docs = [json.loads(l) for l in f][: a.n]
        for d in docs:
            ids = tok(d["text"], return_tensors="pt").input_ids[0]
            if len(ids) < 128:
                continue
            prefix, truth = ids[:64][None].to(dev), ids[64:128]
            out = m.generate(prefix, max_new_tokens=64, do_sample=False, pad_token_id=tok.eos_token_id)[0, 64:].cpu()
            n = min(len(out), len(truth))
            match = (out[:n] == truth[:n]).int()
            run_len = int(match.cumprod(0).sum())          # exact-prefix match length
            scores.append((match.float().mean().item(), run_len))
        return scores

    for split in ("train", "val"):
        s = run(os.path.join(a.docs, f"{split}.jsonl"))
        if s:
            acc = sum(x for x, _ in s) / len(s)
            exact = sum(r for _, r in s) / len(s)
            print(f"{split:5s}: token match {100*acc:5.1f}% | mean exact continuation {exact:5.1f} tokens | n={len(s)}")
    print("Healthy: train and val within a few points of each other. Train far above val = memorising.")


@torch.no_grad()
def cmd_generate(a, m, tok, dev):
    for p in PROMPTS:
        x = tok(p, return_tensors="pt").input_ids.to(dev)
        o = m.generate(x, max_new_tokens=a.tokens, do_sample=True, temperature=0.7, top_k=50,
                       repetition_penalty=1.1, pad_token_id=tok.eos_token_id)
        print(f"\n### {p}\n{tok.decode(o[0][x.shape[1]:], skip_special_tokens=True)}")


@torch.no_grad()
def cmd_qa(a, m, tok, dev):
    """jsonl lines: {"q": "...", "options": ["...", "..."], "answer": 0}"""
    right = total = 0
    for line in open(a.qa, encoding="utf-8"):
        item = json.loads(line)
        q_ids = tok(f"Question: {item['q']}\nAnswer:", return_tensors="pt").input_ids[0]
        scores = []
        for opt in item["options"]:
            o_ids = tok(" " + opt, return_tensors="pt").input_ids[0]
            ids = torch.cat([q_ids, o_ids])[None].to(dev)
            logp = torch.log_softmax(m(input_ids=ids).logits[0, :-1].float(), -1)
            tgt = ids[0, 1:]
            lp = logp[torch.arange(len(tgt)), tgt][-len(o_ids):]
            scores.append(lp.mean().item())             # length-normalised
        right += int(int(np.argmax(scores)) == item["answer"])
        total += 1
    print(f"GST multiple-choice accuracy: {right}/{total} = {100*right/max(1,total):.1f}%")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["ppl", "memorize", "generate", "qa"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--shards")
    ap.add_argument("--docs")
    ap.add_argument("--qa", default=os.path.join(os.path.dirname(__file__), "gst_qa.jsonl"))
    ap.add_argument("--ctx", type=int, default=1024)
    ap.add_argument("--windows", type=int, default=50)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--tokens", type=int, default=120)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m, tok = load(a.model, dev)
    {"ppl": cmd_ppl, "memorize": cmd_memorize, "generate": cmd_generate, "qa": cmd_qa}[a.cmd](a, m, tok, dev)


if __name__ == "__main__":
    main()
