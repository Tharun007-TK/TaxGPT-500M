# TaxGPT-500M

A ~477M-parameter Llama-style language model for Indian GST / indirect-tax text,
pretrained from scratch on ~10B tokens on a single AWS H100.

| Bucket | Share | Source |
|---|---|---|
| General English | 85% | FineWeb-Edu (`sample-10BT`) |
| Indian legal | 10% | Indian court decisions (CC-BY-4.0), quality-filtered |
| GST | 5% (+ GST-heavy final anneal) | AAR rulings, CGST circulars, GST court judgments, Acts/Rules/notifications |

Successor to [TaxGPT-131M](https://huggingface.co/Tharun007/TaxGPT-131M) / [llms-from-scratch](https://github.com/Tharun007-TK/llms-from-scratch).
The trained model exports to a standard Hugging Face `LlamaForCausalLM`, so it loads with no custom code.

> Not tax or legal advice. This is a base language model for research.

## Contents

- [How it works](#how-it-works)
- [Repository layout](#repository-layout)
- [Option A: run locally](#option-a-run-locally)
  - [A1. CPU smoke test (no data, no GPU)](#a1-cpu-smoke-test-no-data-no-gpu)
  - [A2. Train on your own GPU](#a2-train-on-your-own-gpu)
  - [A3. Build the datasets locally](#a3-build-the-datasets-locally)
- [Option B: run on AWS](#option-b-run-on-aws)
- [Training configuration](#training-configuration)
- [Evaluation](#evaluation)
- [Using the trained model](#using-the-trained-model)
- [Troubleshooting](#troubleshooting)
- [License](#license)

## How it works

```
 data/01_fineweb.py ─────────┐
 data/02_court_decisions.py ─┼─► uint16 token shards ─► train/train.py ─► checkpoint (.pt)
 data/03_gst_corpus.py ──────┘   (GPT-2 tokenizer)       (mixture of buckets,   │
                                                          WSD schedule,         ▼
                                                          GST-heavy anneal)  eval/export_hf.py ─► HF Llama folder ─► eval/eval_suite.py
```

1. **Data prep** turns each source into memory-mapped token shards (`train_*.bin`, `val_*.bin`), one folder per bucket: `fineweb`, `legal`, `gst`, `gst_hq`.
2. **Training** samples random windows from the buckets according to a weighted mixture. For the last 10% of training (the learning-rate decay), it switches to a GST-heavy "anneal" mixture. Batches are deterministic from `(seed, step)`, so resuming is exact.
3. **Export** converts the checkpoint into a Hugging Face Llama model and checks that its logits match the training model.
4. **Eval** measures perplexity per bucket, memorization (train vs. unseen docs), multiple-choice GST QA, and free-form generation.

### Model sizes

All presets use RoPE, RMSNorm, SwiGLU and grouped-query attention, with HF-Llama-compatible parameter names, and the GPT-2 tokenizer (vocab 50,257).

| Preset | Params | d_model | Layers | Heads (KV) | Context | Used by |
|---|---|---|---|---|---|---|
| `tiny` | ~7M | 128 | 2 | 4 (2) | 256 | `tiny-cpu.json`, laptop test |
| `smoke` | ~29M | 384 | 6 | 6 (2) | 1024 | `smoke-gpu.json`, cheap GPU test |
| `taxgpt-500m` | ~477M | 1280 | 24 | 20 (4) | 2048 | `taxgpt-500m.json`, the real run |

## Repository layout

```
infra/      AWS scripts: env.sh (settings), 01_budget.sh, 02_check_region.sh,
            03_s3_iam_network.sh, 04_launch.sh, bootstrap_instance.sh, run_train.sh
data/       01_fineweb.py, 02_court_decisions.py, 03_gst_corpus.py, common.py (tokenizer, shard writer, filters)
data/scrapers/  fetch_gstcouncil_aar.py, fetch_indiacode_docs.py, extract_corpus.py (PDF → text → jsonl)
model/      model_v2.py (architecture + presets)
train/      train.py + configs/ (tiny-cpu, smoke-gpu, taxgpt-500m)
eval/       export_hf.py, eval_suite.py, gst_qa.jsonl (starter multiple-choice set)
tests/      make_synthetic_shards.py (fake data for the CPU test)
RUNBOOK.md  the full step-by-step AWS guide, with checks and costs for every step
```

Requirements are split by machine:

| File | For |
|---|---|
| `requirements-data.txt` | data prep (CPU box) |
| `requirements-scrape.txt` | scraping + PDF extraction/OCR (only for extra GST sources) |
| `requirements-train.txt` | GPU training box (expects PyTorch to be installed already) |

## Option A: run locally

### A1. CPU smoke test (no data, no GPU)

This trains the `tiny` model on synthetic data, exports it and evaluates it. It's free and catches most bugs before you pay for a GPU. It takes about 5–15 minutes, depending on your CPU.

**Requirements:** Python 3.10+ and git.

```bash
git clone https://github.com/Tharun007-TK/TaxGPT-500M.git
cd TaxGPT-500M

python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install torch numpy transformers safetensors
pip install tiktoken               # optional: prints sample text during training
```

Then run the four steps:

```bash
# 1. fake token shards for all four buckets → local_test/shards/
python tests/make_synthetic_shards.py

# 2. train the tiny model on CPU → local_test/run/ (latest.pt, final.pt, log.jsonl)
python train/train.py --config train/configs/tiny-cpu.json

# 3. export to a Hugging Face folder → local_test/hf/
python eval/export_hf.py --ckpt local_test/run/final.pt --out local_test/hf --tokenizer '' --dtype float32

# 4. perplexity per bucket on the held-out shards
python eval/eval_suite.py ppl --model local_test/hf --shards local_test/shards --ctx 128 --windows 20
```

**What success looks like:**
- Training ends with `TRAINING COMPLETE`. The loss drops well below its starting value of about 10.8, because synthetic data is easy to learn.
- The export prints `max |logit diff| ...` at `0.00e+00`, or below `1e-3`.
- The eval perplexities are in line with the trainer's last `eval` line.

Interrupt training with Ctrl+C and run the same command again to see it resume (`resumed from step ...`). To start over, delete `local_test/`. It's git-ignored.

### A2. Train on your own GPU

`train.py` picks CUDA automatically when it's available. It uses bf16 autocast and `torch.compile` on GPU, so you need a recent NVIDIA GPU (Ampere or newer) and a CUDA build of PyTorch.

1. Install PyTorch for your CUDA version from [pytorch.org](https://pytorch.org/get-started/locally/), then the rest:
   ```bash
   pip install -r requirements-train.txt
   ```
2. Build or copy the data shards (see [A3](#a3-build-the-datasets-locally)) into one folder with `fineweb/`, `legal/`, `gst/` and `gst_hq/` subfolders.
3. Run a config with local paths and S3 turned off:
   ```bash
   # small pipeline test (~29M params)
   python train/train.py --config train/configs/smoke-gpu.json \
       --set data_root=./shards out_dir=./run-smoke s3_uri=

   # the full 500M run
   python train/train.py --config train/configs/taxgpt-500m.json \
       --set data_root=./shards out_dir=./run s3_uri= max_hours=0
   ```

The full run is sized for one 80 GB H100: about 90–130k tokens/s, 25–35 hours. On a smaller card, lower `micro_batch` and raise `grad_accum` by the same factor. That keeps the batch size, and the results, the same. Example: `--set micro_batch=2 grad_accum=128`. See [Training configuration](#training-configuration).

### A3. Build the datasets locally

The data scripts run anywhere with Python and a fast internet connection. They need a lot of disk and time: about 17 GB and 1.5–3 hours for FineWeb on 32 cores, longer on a laptop. Each script has a `--help` flag.

```bash
pip install -r requirements-data.txt

# general English: ~8.5B tokens (lower --target-tokens for a quick try, e.g. 5e7)
python data/01_fineweb.py --out ./shards/fineweb --target-tokens 8.5e9

# Indian court decisions → legal bucket, plus GST judgments for the next step
# (add --limit 2000 for a quick try)
python data/02_court_decisions.py --out ./shards/legal --gst-out ./gst_raw/court_gst.jsonl --legal-tokens 1.0e9

# GST buckets (gst, gst_hq, gst_docs) from the HF GST corpus + the court judgments
python data/03_gst_corpus.py --out ./shards --jsonl ./gst_raw/court_gst.jsonl
```

**Extra GST sources (optional).** These scrapers download PDFs into `raw/<source_type>/`, and `extract_corpus.py` turns them into `processed/{train,val}.jsonl`:

```bash
pip install -r requirements-scrape.txt
python data/scrapers/fetch_gstcouncil_aar.py --dry-run          # AAR rulings from gstcouncil.gov.in
python data/scrapers/fetch_indiacode_docs.py --act-url <India Code Act URL> --section Notifications --source-type notifications
python data/scrapers/extract_corpus.py --raw-dir raw --out-dir processed
python data/03_gst_corpus.py --out ./shards --jsonl ./gst_raw/court_gst.jsonl processed/train.jsonl processed/val.jsonl
```

Documents whose `source_type` is `acts`, `rules`, `notifications`, `circulars` or `council_minutes` go into the `gst_hq` bucket, which the anneal phase leans on.

## Option B: run on AWS

The intended setup is a CPU box for data prep, a cheap GPU for a smoke test, then one H100 for the real run. Everything runs from your browser: AWS CloudShell for setup and Session Manager for the instances. You don't need SSH keys, open ports, or a local GPU.

**[RUNBOOK.md](RUNBOOK.md) is the full guide**, with a ✅ check after every step. This is the short version.

| Step | What | Where | Approx. cost |
|---|---|---|---|
| 1 | Budget + alerts | CloudShell | free |
| 2 | Region check + GPU quota request | CloudShell | free (approval 1–3 days) |
| 3 | S3 bucket, EC2 role, security group | CloudShell | ~$1/month |
| 4 | Data prep → S3 | `c7i.8xlarge` | ~$10–15 |
| 5 | GPU smoke test | `g6e.xlarge` Spot | ~$1–3 |
| 6 | Full 500M training (25–35 h) | `p5.4xlarge` (1× H100) | ~$170–240 |
| 7 | Export + eval | `g6e.xlarge` | ~$2–5 |

### 1–3. One-time account setup (CloudShell)

Use an IAM admin user with MFA, not the root user. Open CloudShell in your region, then:

```bash
git clone https://github.com/Tharun007-TK/TaxGPT-500M.git && cd TaxGPT-500M
nano infra/env.sh                    # set ALERT_EMAIL; check AWS_REGION and MONTHLY_BUDGET_USD
bash infra/01_budget.sh              # monthly budget, email alerts, auto-deny EC2 at 100%
bash infra/02_check_region.sh        # is p5.4xlarge offered here? what are your GPU quotas?
bash infra/03_s3_iam_network.sh      # private bucket taxgpt-<account>-<region>, EC2 role, no-inbound SG
```

New accounts usually have 0 GPU quota. Request the increases that `02_check_region.sh` prints early, because approval can take days. If `p5.4xlarge` isn't offered in your region, set `AWS_REGION=us-east-1` in `env.sh`.

### 4. Data prep (CPU box)

```bash
bash infra/04_launch.sh prep --hours 10        # in CloudShell
```

Connect with EC2 → Instances → `taxgpt-prep` → Connect → Session Manager. Then:

```bash
sudo su - ubuntu
git clone https://github.com/Tharun007-TK/TaxGPT-500M.git repo
bash repo/infra/bootstrap_instance.sh && source ~/.bashrc    # venv, deps, $DATA, $S3
tmux new -s prep                                             # reattach later: tmux attach -t prep

python data/01_fineweb.py --out $DATA/shards/fineweb --target-tokens 8.5e9
python data/02_court_decisions.py --out $DATA/shards/legal --gst-out $DATA/gst_raw/court_gst.jsonl --legal-tokens 1.0e9
python data/03_gst_corpus.py --out $DATA/shards --jsonl $DATA/gst_raw/court_gst.jsonl

aws s3 sync $DATA/shards $S3/shards && aws s3 sync $DATA/gst_raw $S3/gst_raw
```

Then terminate the prep box from CloudShell: `aws ec2 terminate-instances --instance-ids $(cat /tmp/taxgpt-prep.iid)`.

### 5–6. Smoke test, then the real run (GPU boxes)

```bash
bash infra/04_launch.sh smoke --spot --hours 2      # CloudShell; later: train --hours 40
```

On the box, after Session Manager → `sudo su - ubuntu`:

```bash
git clone https://github.com/Tharun007-TK/TaxGPT-500M.git repo
bash repo/infra/bootstrap_instance.sh && source ~/.bashrc
tmux new -s train
bash infra/run_train.sh train/configs/smoke-gpu.json      # later: train/configs/taxgpt-500m.json
```

`run_train.sh` pulls the shards from S3 to local NVMe and fills in your bucket name in the config. It trains with auto-resume, uploads checkpoints and logs to `$S3/runs/<name>/`, and **shuts the box down 5 minutes after finishing**. Run it with `AUTO_SHUTDOWN=0` to keep the box up.

**If a run stops early** (time cap, Spot interruption, crash), launch a new box and run the same commands. Training resumes from `latest.pt` in S3.

### 7. Export, evaluate and publish

On a cheap GPU box (`04_launch.sh smoke --spot --hours 3`, bootstrapped as above):

```bash
mkdir -p $DATA/run && aws s3 cp $S3/runs/taxgpt-500m/final.pt $DATA/run/
python eval/export_hf.py --ckpt $DATA/run/final.pt --out $DATA/taxgpt-500m-hf
aws s3 sync $S3/shards/gst_docs $DATA/shards/gst_docs
python eval/eval_suite.py ppl --model $DATA/taxgpt-500m-hf --shards $DATA/shards
# ...plus memorize / qa / generate, see Evaluation below

hf auth login                                                   # paste a Hugging Face write token
hf upload Tharun007/TaxGPT-500M $DATA/taxgpt-500m-hf .
```

### Cost safety

AWS has no true hard spending cap, so the project stacks several stops:
- **Budget action** (`01_budget.sh`): at 100% of the monthly budget, your IAM user loses permission to launch or start EC2.
- **Shutdown timer** (`04_launch.sh --hours N`): every instance powers off after N hours, whatever it's doing.
- **Idle alarm**: CloudWatch stops a box whose CPU stays below 2% for 60 minutes.
- **Self-shutdown**: `run_train.sh` shuts the box down when training ends.

Stopped instances still bill for their disk. **Terminate** boxes when you're done; RUNBOOK step 8 has a one-liner that terminates every `taxgpt` instance.

## Training configuration

Configs live in `train/configs/*.json`. Anything not set there falls back to `DEFAULTS` in `train/train.py`. Override any key from the command line with `--set key=value` (values are parsed as JSON where possible):

```bash
python train/train.py --config train/configs/taxgpt-500m.json --set lr=2e-4 max_hours=30
```

| Key | Meaning |
|---|---|
| `model` | preset: `tiny`, `smoke`, `taxgpt-500m` |
| `data_root` | folder with one subfolder of shards per bucket |
| `out_dir` | local checkpoints + `log.jsonl` |
| `s3_uri` | where checkpoints are mirrored; empty = local only |
| `mixture` / `anneal_mixture` | bucket weights for the main phase / the final decay phase |
| `seq_len`, `micro_batch`, `grad_accum` | tokens per step = `seq_len × micro_batch × grad_accum` (500M run: 2048 × 8 × 32 ≈ 524k) |
| `total_tokens` | training length (500M run: 10e9) |
| `lr`, `min_lr`, `warmup_steps`, `decay_frac` | warmup → stable → decay schedule; the last `decay_frac` uses `anneal_mixture` |
| `eval_every`, `ckpt_every`, `keep_milestones_every` | eval / checkpoint / kept-snapshot intervals, in steps |
| `compile`, `device` | `torch.compile` on GPU; `auto` picks CUDA if available |
| `max_hours`, `spot` | stop cleanly (with a checkpoint) after N hours (0 = no limit); watch for Spot interruption notices |

Signs of a healthy 500M run: loss ~10.8 → below 4 by step 2,000 → ~2.6–3.0 at the end. `gnorm` stays mostly between 0.2 and 1.0. The `gst` eval loss drops noticeably once the anneal starts.

## Evaluation

`eval/eval_suite.py` works on any Hugging Face causal LM, so you can compare against other base models.

```bash
python eval/eval_suite.py ppl      --model <hf-folder> --shards <shards>            # perplexity per bucket (lower is better)
python eval/eval_suite.py memorize --model <hf-folder> --docs <shards>/gst_docs     # train vs. unseen docs: is it reciting?
python eval/eval_suite.py qa       --model <hf-folder>                              # multiple-choice GST QA (eval/gst_qa.jsonl)
python eval/eval_suite.py generate --model <hf-folder>                              # fixed prompts, read by eye
```

`ppl` is only comparable between models that use the GPT-2 tokenizer. `eval/gst_qa.jsonl` is a 12-question starter set; grow it to 100–200 questions for a meaningful score.

## Using the trained model

After it's published to Hugging Face:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

tok = AutoTokenizer.from_pretrained("Tharun007/TaxGPT-500M")
model = AutoModelForCausalLM.from_pretrained("Tharun007/TaxGPT-500M")

ids = tok("Input tax credit under section 16 of the CGST Act", return_tensors="pt")
out = model.generate(**ids, max_new_tokens=80, do_sample=True, temperature=0.7, top_k=40)
print(tok.decode(out[0]))
```

It's a base model: it continues text rather than answering questions, and it gets facts wrong at this size. Instruction tuning (SFT) and retrieval over the Acts and notifications (RAG) are the planned next steps.

## Troubleshooting

| Problem | Fix |
|---|---|
| `p5.4xlarge` shows **NOT OFFERED** | set `AWS_REGION=us-east-1` in `infra/env.sh` and redo steps 1–3 there |
| Launch fails with a quota / `VcpuLimitExceeded` error | request the GPU quota increases printed by `02_check_region.sh` and wait for approval |
| `01_budget.sh` says you're the root user | create an IAM admin user with MFA and use that |
| Out of GPU memory | lower `micro_batch` and raise `grad_accum` by the same factor |
| Repeated `gnorm` spikes above 5 | resume with `--set lr=2e-4` |
| Box shut down mid-run | relaunch and rerun the same commands: it resumes from `latest.pt` |
| No sample text printed during local training | `pip install tiktoken` (optional) |
| `02_court_decisions.py` rejects most rows (`reject:not_english` / `reject:ocr_noise` > ~60%) | the quality filters are too strict for that slice; loosen them in `data/common.py` |

## License

Code: [MIT](LICENSE). The training data and the published model weights have their own terms (FineWeb-Edu: ODC-By; Indian court decisions: CC-BY-4.0); see the model card on Hugging Face.
