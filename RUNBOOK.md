# TaxGPT-500M on AWS — step-by-step runbook

Work through the steps in order. Each step ends with a **✅ check**. Don't move on until it passes.

| Step | What | Where | Cost |
|---|---|---|---|
| 0 | Local setup + push this code to GitHub | your laptop | free |
| 1 | IAM admin user + budget guardrails | CloudShell | free |
| 2 | Region check + GPU quota request | CloudShell | free (approval can take 1–3 days) |
| 3 | S3 bucket, EC2 role, security group | CloudShell | ~$1/month storage |
| 4 | Optional free CPU test of the training code | laptop | free |
| 5 | Data prep (FineWeb, court decisions, GST) → S3 | `c7i.8xlarge` | ~$10–15 |
| 6 | GPU smoke test (whole pipeline, tiny model) | `g6e.xlarge` Spot | ~$1–3 |
| 7 | Full 500M training (~25–35 h) | `p5.4xlarge` | ~$170–240 on-demand |
| 8 | Export to Hugging Face + evaluation | same box or `g6e.xlarge` | ~$2–5 |
| 9 | Publish model + model card | — | free |
| 10 | Next: SFT + RAG | later | — |

---

## Step 0 — Do I need anything locally?

**No GPU, no local PyTorch.** All training and data work happens on EC2. You need:

- **A browser.** AWS **CloudShell** (the `>_` icon in the console top bar) gives you a terminal with the AWS CLI already logged in. Run steps 1–3 there. **Session Manager** (EC2 → Connect) gives you a shell on the instances. You don't need SSH keys or open ports.
- **git** on your laptop, to push this folder to GitHub (step 4).
- *Optional:* Python 3.10+ with `pip install torch numpy transformers` to run the free CPU smoke test in step 4. It catches bugs before you pay for a GPU.
- *Optional:* AWS CLI v2 plus the Session Manager plugin, if you'd rather use your own terminal than CloudShell.
- A **Hugging Face write token** (step 9) and, optionally, a W&B account for training charts.

**Do now:** create the GitHub repo `TaxGPT-500M` and push this folder as its root (commands in `README.md`). Every machine (CloudShell included) gets the code with `git clone`.

---

## Step 1 — Account safety + budget

**1.1 Don't use the root user.** IAM → Users → Create user `tharun-admin` → attach `AdministratorAccess` → enable console access + **MFA**. Log in as that user from now on. (IAM deny policies can't restrict root, so the budget action below only protects an IAM user.)

**1.2** Open CloudShell **in your chosen region** (top-right region picker → *Asia Pacific (Mumbai)*), then:

```bash
git clone https://github.com/Tharun007-TK/TaxGPT-500M.git && cd TaxGPT-500M
nano infra/env.sh          # set ALERT_EMAIL, check AWS_REGION and MONTHLY_BUDGET_USD
bash infra/01_budget.sh
```

What it sets up:
- Monthly cost budget (default **$350**) with email alerts at 50%, 80%, 100% of actual spend and 100% of forecast.
- **Budget action at 100%:** automatically attaches a policy that blocks launching or starting EC2 for your IAM user.

AWS has **no true hard spending cap**, and billing data lags by hours. The real hard stops for GPU time are built into `04_launch.sh` (OS shutdown timer + idle alarm) and `run_train.sh` (shuts down when training ends).

✅ **Check:** Billing → Budgets shows `taxgpt-monthly` with 4 alerts and 1 action. Confirm the subscription email if AWS sends one.

---

## Step 2 — Region + GPU quota (do this early)

```bash
bash infra/02_check_region.sh
```

- If `p5.4xlarge` shows **NOT OFFERED** in Mumbai, set `AWS_REGION=us-east-1` in `env.sh` and use that region for everything.
- New accounts usually have **0** GPU quota. Request increases with the commands the script prints: **On-Demand P = 16**, **Spot G and VT = 8**, **On-Demand G and VT = 8**. In the request's use-case box, write "single-GPU training of a 500M-parameter language model for research".

✅ **Check:** Service Quotas → AWS services → Amazon EC2 shows the new values approved. Meanwhile, continue with steps 3–5; data prep doesn't need a GPU quota.

---

## Step 3 — S3 bucket, EC2 role, network

```bash
bash infra/03_s3_iam_network.sh
```

Creates a private bucket `taxgpt-<account>-<region>`, an EC2 role that can only access that bucket (plus Session Manager), and a security group with **no inbound ports**.

✅ **Check:** the script ends with `STEP 3 OK bucket=... role=... sg=...`.

Bucket layout used by everything later:

```
s3://taxgpt-.../
  shards/fineweb/{train,val}_*.bin
  shards/legal/{train,val}_*.bin
  shards/gst/{train,val}_*.bin
  shards/gst_hq/train_*.bin
  shards/gst_docs/{train,val}.jsonl, stats.json
  gst_raw/court_gst.jsonl
  runs/smoke/...   runs/taxgpt-500m/latest.pt, step_*.pt, final.pt, log.jsonl
  hf/taxgpt-500m/  (exported model)
```

---

## Step 4 — Optional free CPU test (laptop)

About 4 minutes on CPU, with synthetic data:

```bash
cd TaxGPT-500M
python tests/make_synthetic_shards.py
python train/train.py --config train/configs/tiny-cpu.json
python eval/export_hf.py --ckpt local_test/run/final.pt --out local_test/hf --tokenizer '' --dtype float32
python eval/eval_suite.py ppl --model local_test/hf --shards local_test/shards --ctx 128 --windows 20
```

✅ **Check:** training ends with `TRAINING COMPLETE`, export prints `max |logit diff| ... = 0.00e+00` (or < 1e-3), and the eval perplexities match the trainer's last eval line.

---

## Step 5 — Data prep (CPU box)

```bash
bash infra/04_launch.sh prep --hours 10        # in CloudShell
```

Connect via EC2 → Instances → `taxgpt-prep` → Connect → Session Manager. Then:

```bash
sudo su - ubuntu
git clone https://github.com/Tharun007-TK/TaxGPT-500M.git repo
bash repo/infra/bootstrap_instance.sh && source ~/.bashrc
tmux new -s prep            # if the browser tab closes, reconnect and run: tmux attach -t prep
```

**5a. FineWeb-Edu (~1.5–3 h, ~17 GB)**

```bash
python data/01_fineweb.py --out $DATA/shards/fineweb --target-tokens 8.5e9
```

**5b. Indian court decisions → legal bucket + GST judgments (~2–4 h)**

```bash
python data/02_court_decisions.py --out $DATA/shards/legal --gst-out $DATA/gst_raw/court_gst.jsonl --legal-tokens 1.0e9
```

Read the `Row outcomes:` summary at the end. If `reject:not_english` or `reject:ocr_noise` is above ~60%, send me the numbers and we'll loosen the filters.

**5c. GST buckets**

```bash
python data/03_gst_corpus.py --out $DATA/shards --jsonl $DATA/gst_raw/court_gst.jsonl
```

**5d. More GST sources (we do this one together).** The Acts, Rules, rate/central-tax notifications, GST Council minutes, AAAR rulings and state circulars aren't in the corpus yet, and `gst_hq` depends on them. Your scrapers (copied into `data/scrapers/`) cover AAR rulings and India Code. For the CBIC tax-information portal and the GST Council minutes, we'll inspect the live pages and write the fetchers together. The flow is: download PDFs into `raw/<source_type>/`, run your `02_corpus-extraction/extract_corpus.py`, then re-run 5c with `--jsonl court_gst.jsonl processed/train.jsonl processed/val.jsonl`. Use `source_type` values `acts`, `rules`, `notifications`, `circulars` or `council_minutes` so they land in `gst_hq`.

**5e. Upload and finish**

```bash
aws s3 sync $DATA/shards $S3/shards && aws s3 sync $DATA/gst_raw $S3/gst_raw
du -sh $DATA/shards/*; cat $DATA/shards/gst_docs/stats.json
exit; exit                                   # then in CloudShell:
aws ec2 terminate-instances --instance-ids $(cat /tmp/taxgpt-prep.iid)
```

✅ **Check:** `aws s3 ls $S3/shards/ --recursive --summarize` shows roughly fineweb ~17 GB, legal ~2 GB, gst ≥ 100 MB, and `gst_hq` is non-empty (after 5d).

---

## Step 6 — GPU smoke test (~$1–3)

```bash
bash infra/04_launch.sh smoke --spot --hours 2      # CloudShell
```

On the box (Session Manager → `sudo su - ubuntu`):

```bash
git clone https://github.com/Tharun007-TK/TaxGPT-500M.git repo
bash repo/infra/bootstrap_instance.sh && source ~/.bashrc
tmux new -s smoke
bash infra/run_train.sh train/configs/smoke-gpu.json
```

✅ **Check:**
- `bucket ... train ...M tok` is listed for all four buckets.
- Loss falls from ~10.8 to below ~6 within 300 steps.
- Eval lines appear and sample text starts looking word-like.
- `aws s3 ls $S3/runs/smoke/` shows `latest.pt`.
- **Resume test:** Ctrl+C, rerun the same command, and it prints `resumed from step ...`.

The box shuts itself down 5 minutes after finishing.

---

## Step 7 — The real run (p5.4xlarge, ~25–35 h)

```bash
bash infra/04_launch.sh train --hours 40            # CloudShell (add --spot to gamble on cheaper Spot)
```

On the box:

```bash
git clone https://github.com/Tharun007-TK/TaxGPT-500M.git repo
bash repo/infra/bootstrap_instance.sh && source ~/.bashrc
tmux new -s train
bash infra/run_train.sh train/configs/taxgpt-500m.json
```

What to watch (reattach any time with `tmux attach -t train`; `nvidia-smi` in a second tmux window):

| Signal | Healthy |
|---|---|
| `tok/s` | ~90–130k on H100; `MFU` 30–45% |
| GPU memory (`nvidia-smi`) | < 75 GB. If it's < 45 GB, you can restart with `--set micro_batch=16 grad_accum=16` for more speed |
| loss | ~10.8 → < 4 by step 2,000 → ~2.6–3.0 by the end (FineWeb-dominated) |
| eval `gst` | keeps falling and drops noticeably once the anneal starts (last 10%) |
| `gnorm` | mostly 0.2–1.0; repeated spikes > 5 mean you should lower `lr` to 2e-4 and resume |

- **If the box stops early** (time cap, Spot interruption, crash): relaunch with step 7's commands. It pulls `latest.pt` from S3 and continues.
- **Milestones** `step_005000.pt`, ... and `pre_anneal.pt` are weights-only snapshots in S3.

✅ **Check:** `TRAINING COMPLETE` and `$S3/runs/taxgpt-500m/final.pt` exists.

---

## Step 8 — Export + evaluate

Do this on a cheap box, not the H100. The train box shuts itself down after training, which is what you want. Launch `bash infra/04_launch.sh smoke --spot --hours 3`, bootstrap it as in step 6, then:

```bash
mkdir -p $DATA/run && aws s3 cp $S3/runs/taxgpt-500m/final.pt $DATA/run/
python eval/export_hf.py --ckpt $DATA/run/final.pt --out $DATA/taxgpt-500m-hf
aws s3 sync $DATA/taxgpt-500m-hf $S3/hf/taxgpt-500m
aws s3 sync $S3/shards/gst_docs $DATA/shards/gst_docs

python eval/eval_suite.py ppl      --model $DATA/taxgpt-500m-hf --shards $DATA/shards
python eval/eval_suite.py memorize --model $DATA/taxgpt-500m-hf --docs $DATA/shards/gst_docs
python eval/eval_suite.py qa       --model $DATA/taxgpt-500m-hf
python eval/eval_suite.py generate --model $DATA/taxgpt-500m-hf
```

For a baseline, run `ppl`, `qa` and `generate` again with `--model` pointing at a comparable open base model (e.g. a ~0.5B Qwen base). Note that `ppl` is only comparable between models that share the GPT-2 tokenizer.

✅ **Check (targets for v1):**
- `memorize`: train and val token-match within ~5 points of each other (the 131M recited training text).
- `qa`: clearly above 25% (chance) on `eval/gst_qa.jsonl`. **Grow that file to 100–200 questions**; 12 is only a starter.
- `generate`: fluent English on the bicycle and France prompts, and GST-flavoured, grammatical text on the tax prompts. Expect wrong facts at this size; SFT + RAG fix that.

Then terminate every instance: `aws ec2 describe-instances --filters Name=tag:Project,Values=taxgpt Name=instance-state-name,Values=running,stopped --query 'Reservations[].Instances[].InstanceId' --output text | xargs -r aws ec2 terminate-instances --instance-ids`

---

## Step 9 — Publish

```bash
pip install -U huggingface_hub && hf auth login          # paste your write token yourself
hf upload Tharun007/TaxGPT-500M $DATA/taxgpt-500m-hf .
```

It loads with plain `AutoModelForCausalLM.from_pretrained("Tharun007/TaxGPT-500M")`: it's a standard Llama architecture, with no `trust_remote_code`. Write a model card with the data mix, token counts, eval numbers from step 8, and a clear "base model, not tax advice" note.

---

## Step 10 — After this

1. **SFT**: 3–10k GST Q&A pairs generated from circulars and rulings (spot-checked), plus some general instruction data. Loss on answers only.
2. **RAG** over the Acts, Rules and notifications, with citations. This is what keeps rates and deadlines current.
3. v2 ideas: a custom tokenizer trained on the mix, a longer context, or continued pretraining of an open 1–2B base with this same data pipeline.

## Cost cheat-sheet (verify in your region before launching)

- `p5.4xlarge` (1× H100): ~$6.88/h on-demand in us-east-1; Capacity Blocks ~$4.33/h
- `g6e.xlarge` (1× L40S): ~$1.86/h on-demand; Spot is usually 50–70% less
- `c7i.8xlarge` (32 vCPU): roughly $1.4/h
- S3: ~$0.025/GB-month → ~$1/month for this project
- Stopped instances still bill for their EBS disk. **Terminate** when done.
