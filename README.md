# TaxGPT-500M

A ~477M-parameter Llama-style language model for Indian GST / indirect-tax text,
pretrained from scratch on ~10B tokens on a single AWS H100:

| Bucket | Share | Source |
|---|---|---|
| General English | 85% | FineWeb-Edu (`sample-10BT`) |
| Indian legal | 10% | Indian court decisions (CC-BY-4.0), quality-filtered |
| GST | 5% (+ GST-heavy final anneal) | AAR rulings, CGST circulars, GST court judgments, Acts/Rules/notifications |

Successor to [TaxGPT-131M](https://huggingface.co/Tharun007/TaxGPT-131M) / [llms-from-scratch](https://github.com/Tharun007-TK/llms-from-scratch).
It exports to a standard Hugging Face `LlamaForCausalLM`, so it loads with no custom code.

**Start here: [RUNBOOK.md](RUNBOOK.md)**, which takes you from AWS budget setup to a published model, step by step.

## Layout

```
infra/     AWS: budget + alerts, region/quota check, S3 + IAM + security group, launch, bootstrap, run
data/      01_fineweb.py, 02_court_decisions.py, 03_gst_corpus.py, common.py, scrapers/
model/     model_v2.py  (RoPE, RMSNorm, SwiGLU, GQA; HF-Llama-compatible names)
train/     train.py + configs/ (tiny-cpu, smoke-gpu, taxgpt-500m)
eval/      export_hf.py, eval_suite.py (ppl / memorize / qa / generate), gst_qa.jsonl
tests/     make_synthetic_shards.py  (free CPU test, no data needed)
```

## Quick local test (CPU, ~4 min)

```bash
pip install torch numpy transformers
python tests/make_synthetic_shards.py
python train/train.py --config train/configs/tiny-cpu.json
```

## First push

```bash
cd TaxGPT-500M
git init -b main
git add .
git commit -m "TaxGPT-500M: AWS pipeline, data prep, Llama-style model, trainer, eval"
git remote add origin https://github.com/Tharun007-TK/TaxGPT-500M.git
git push -u origin main
```

Not tax or legal advice. This is a base language model for research.
