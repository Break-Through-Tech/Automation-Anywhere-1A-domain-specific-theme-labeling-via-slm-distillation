# Domain-Specific Theme Labeling via Parameter-Efficient Fine-Tuning (PEFT) on Small Language Models (SLMs) - Automation Anywhere

---

### 👥 **Team Members**

| Name               | GitHub Handle  | Contribution                                                                                                                         |
|--------------------|----------------|--------------------------------------------------------------------------------------------------------------------------------------|
| Helen Hoang        | @helenhhoang   | Llama-3.2-3B experiments, cross-model consolidation, statistical testing, model selection, key findings and lessons learned         |
| Kubra Sag          | @kubrasag      | Llama-3.2-3B 2,000-ticket experiments, data understanding and preparation, evaluation metric design, qualitative output analysis     |
| Harinandan Nisheed | @hari100m      | Phi-3.5-mini experiments and hyperparameter optimization, experimental scope across model families, cross-model comparison          |
| Maryam Tariq       | @ryamtari      | Gemma-3-4B and Qwen3-8B experiments, problem framing, project objectives and success criteria                                        |
| Daksh Kumar        | @Dakshkumar24  | Qwen2.5-3B and Mistral-7B experiments, business impact analysis (cost per label, throughput, data privacy)                           |
| Anna Arseienko     | @AAnna11       | Distillation pipeline design (teacher-student training data), QLoRA fine-tuning approach, future directions                         |
| Sue Wue            | @jaxropix       | Technical approach overview (SLM distillation), tooling and resources (Colab, Hugging Face, scikit-learn, Sentence-Transformers)     |

---

## 🎯 **Project Highlights**

- Fine-tuned **7 open-source model families (360M–8B parameters)** across **15 runs** with QLoRA on a free Colab GPU, distilling ticket labeling from Claude Haiku 4.5.
- Our best model, **Llama-3.2-3B trained on 2,000 tickets, improved from 4.19 → 4.54** (out of 5) on label quality (**p = 0.005**), close to the teacher's 4.72.
- The fine-tuned model was **~5× cheaper per label** than the frontier API and labeled **21% more clusters per minute**, with ticket data staying on company hardware.
- Found that **more training data mattered more than hyperparameter tuning**. Training on 4× the data gave the only significant gain, while changing epochs and learning rate did not.

---

## 👩🏽‍💻 **Setup and Installation**

### Repository structure

```
.
├── code/
│   ├── main.py                    ← entry point for the whole pipeline
│   ├── requirements.txt           ← dependencies (requirements_colab.txt adds GPU extras)
│   ├── configs/phase1_config.yaml ← all settings: data, model, LoRA, training, evaluation
│   └── phase1/                    ← data, prompts, labeling, fine-tuning, evaluation modules
├── notebooks/00_session_setup.ipynb  ← Colab setup, run at the start of every session
├── analysis/                      ← cross-team consolidation and statistics
├── results/                       ← consolidated predictions across all team runs
├── docs/figures/                  ← charts used in this README
└── data/                          ← dataset notes (raw data lives on Google Drive)
```

### Running the project

You'll need Python 3.10+, an [Anthropic API key](https://console.anthropic.com) and a [Hugging Face token](https://huggingface.co/settings/tokens). All reported results were run on **Google Colab with a T4 GPU**.

1. Clone the repo and install dependencies:
   ```bash
   git clone https://github.com/Break-Through-Tech/Automation-Anywhere-1A-domain-specific-theme-labeling-via-slm-distillation.git
   cd Automation-Anywhere-1A-domain-specific-theme-labeling-via-slm-distillation
   pip install -r code/requirements.txt          # on Colab, also: code/requirements_colab.txt
   ```
2. Add your API keys. On Colab, add `ANTHROPIC_API_KEY` and `HF_TOKEN` to Colab Secrets and run [`notebooks/00_session_setup.ipynb`](notebooks/00_session_setup.ipynb). Locally, put the same keys in a `.env` file in the project root.
3. Run the pipeline. The dataset downloads automatically from Hugging Face on the first run.
   ```bash
   cd code
   python main.py --phase 1 --config configs/phase1_config.yaml \
       --device_mode colab --model meta-llama/Llama-3.2-3B-Instruct
   ```
   Use `--device_mode local_cpu --model HuggingFaceTB/SmolLM2-360M-Instruct` for a quick local test.
4. To reproduce the cross-model analysis, run `bash analysis/rebuild_all.sh`

Detailed guides: [`COLAB_SETUP_README.md`](COLAB_SETUP_README.md) · [`LOCAL_SETUP_README.md`](LOCAL_SETUP_README.md)

---

## 🏗️ **Project Overview**

This project was completed through the **Break Through Tech AI Program's AI Studio** (Fall 2026), with **Automation Anywhere**, a leader in intelligent automation, as our host company.

Companies receive large volumes of IT, HR and customer support tickets. Grouping them into themes and naming each group (for example, "Delivery option availability inquiries") helps teams route requests and spot recurring issues. Frontier LLMs are good at this, but calling a paid API for every cluster is slow, gets expensive at scale, and sends customer data to a third party.

Our approach was **knowledge distillation**. A frontier "teacher" LLM (Claude Haiku 4.5) labels ticket clusters, and a small open-source "student" model is fine-tuned on those labels using **QLoRA**. Automation Anywhere's success criteria were for the student to:

1. Label themes with quality close to the frontier LLM
2. Cost less per label
3. Run faster
4. Be shown side by side with the LLM in a live demo

A small model that runs on one GPU makes ticket labeling cheaper and faster, and keeps sensitive data in-house. The same pipeline could also be reused for other narrow tasks, such as document categorization or workflow routing.

---

## 📊 **Data Exploration**

### Dataset

We used the public [**Bitext Customer Support dataset**](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset) from Hugging Face: about **27K synthetic customer messages** across 27 intents and 11 categories. We used only the message text (`instruction` column), as a stand-in for real enterprise tickets.

### Preprocessing

Since the task is to label groups of tickets, we clustered them first:

1. Sample 500 tickets (1,000–2,000 for the larger runs) and strip whitespace.
2. Embed each ticket with `all-MiniLM-L6-v2`, reduce to 20 dimensions with UMAP, and cluster with HDBSCAN, which finds the number of themes on its own. Outlier tickets are dropped.
3. Keep the 10 tickets closest to each cluster's center as that cluster's input.
4. Have Claude Haiku 4.5 label each cluster with 5 different prompts (short description, primary issue, knowledge-base category, common theme, routing label).
5. Split clusters 70/15/15 into train, validation and test, so no test cluster is seen during training.

We treated the teacher's labels as correct, so any mistakes the teacher made carry over to the student. Bitext is also cleaner and more repetitive than real ticket data.

### Insights

- Tickets within a theme are mostly rewordings of each other ("Can you help me see what options for delivery I have?" / "Wanna see what delivery options are there"), so 10 tickets are enough to represent a cluster.
- A 500-ticket sample produced only 4 test clusters, or 20 test predictions across the 5 prompts. This small test set limited what we could prove statistically. The 2,000-ticket run had 60 test predictions and was the only run with a significant gain.
- Most clusters line up with a single customer need, but account tickets (create, edit, switch, delete account) use such similar wording that they often end up in the same cluster.
- A cluster can have more than one good label, so exact-match accuracy doesn't work as a metric. We used several types of metrics instead.

![Tickets per category in the Bitext dataset](docs/figures/eda_category_counts.svg)

*The pipeline samples from the Account, Contact and Delivery categories. Account has three times as many messages as the other two, so about 60% of every sample is account-related tickets.*

![What each ticket cluster contains](docs/figures/eda_cluster_purity.svg)

*Clusters from a 500-ticket sample, run with the same settings as our pipeline. 13 of 21 clusters contain only one customer intent, such as delivery options or password recovery. The other 8 mix account intents like edit, switch and delete account, which use very similar wording. Only 3 tickets were dropped as outliers.*

**Example: one test cluster, three models**

| Model | Label | Quality (1–5) |
|---|---|---:|
| Llama-3.2-3B, before fine-tuning | "Customer Support Assistance with Delivery Options and Ordering Process" | 2.33 |
| Llama-3.2-3B, after fine-tuning | "Delivery option availability and viewing process inquiries" | 4.67 |
| Claude Haiku 4.5 (teacher) | "Customers seeking help accessing or viewing available delivery options" | 5.00 |

---

## 🧠 **Model Development**

### Approach

```
Tickets ─► Embed + UMAP + HDBSCAN ─► 10 tickets per cluster ─► Teacher (Claude Haiku 4.5) writes labels
                                                                          │
                                         Student SLM fine-tuned with QLoRA ◄┘
                                                      │
                          Evaluate: label quality · similarity to teacher · latency · cost
```

Why we chose these methods:
- We only need the frontier model to do one narrow task, so a small model trained for that task can replace it. That's the idea behind distillation.
- QLoRA keeps a 4-bit compressed copy of the model frozen and trains only small adapter layers. This let us fine-tune models up to 8B parameters on a free 16 GB Colab GPU.
- We used Claude Haiku 4.5 as both teacher and judge because it's the cheapest Claude model and follows instructions well, which kept API costs low.

### Models and training

We fine-tuned **7 student models**: SmolLM2-360M, Llama-3.2-3B, Qwen2.5-3B, Phi-3.5-mini (3.8B), Gemma-3-4B, Mistral-7B and Qwen3-8B, using Unsloth, PEFT and TRL.

| Setting | Value |
|---|---|
| LoRA rank / alpha | 32 / 32, all linear layers |
| Quantization | 4-bit NF4 |
| Learning rate | 1e-4 (2e-4 and 3e-4 also tested) |
| Epochs | 3–7 (3 vs 5 compared directly) |
| Effective batch size | 16 |
| Training data | 500, 1,000 or 2,000 tickets |

### Evaluation

Each student is compared against **itself before fine-tuning** and **the teacher**, on 9 metrics in 3 groups:

| Group | Metrics | Question |
|---|---|---|
| **Label quality** (LLM judge, 1–5) | Faithfulness, relevance, specificity, composite (average) | Is the label correct, on topic and specific? |
| **Similarity to teacher** | Cosine similarity, ROUGE-L, BERTScore | How close is it to the teacher's label? |
| **Business** | Latency (seconds per label), cost per label | Is it fast and cheap enough? |

We used paired Wilcoxon tests and 95% confidence intervals to check whether improvements were real.

### Code highlights

| File | What it does |
|---|---|
| [`code/phase1/pipeline.py`](code/phase1/pipeline.py) | Runs every step in order (cluster → label → fine-tune → evaluate), skipping steps that are already done |
| [`code/phase1/data/clustering.py`](code/phase1/data/clustering.py) | Downloads the dataset, embeds tickets, and clusters them with UMAP + HDBSCAN |
| [`code/phase1/labeling/frontier_llm.py`](code/phase1/labeling/frontier_llm.py) | Calls the teacher LLM to generate labels, with rate limiting and retries |
| [`code/phase1/finetuning/trainer.py`](code/phase1/finetuning/trainer.py) | Fine-tunes the student with QLoRA on GPU, or LoRA on Mac/CPU |
| [`code/phase1/evaluation/llm_judge.py`](code/phase1/evaluation/llm_judge.py) | Scores labels 1–5 using an LLM as judge |
| [`code/phase1/evaluation/business_eval.py`](code/phase1/evaluation/business_eval.py) | Measures latency and cost per label |
| [`code/phase1/inference_pipeline.py`](code/phase1/inference_pipeline.py) | Live side-by-side demo of teacher vs student on new tickets |
| [`analysis/consolidate.py`](analysis/consolidate.py) | Merges every teammate's results into one comparable table |


---

## 📈 **Results & Key Findings**

### Model comparison

| Model | Training tickets | Quality before → after (1–5) | Change | Seconds per label |
|---|---:|---|---:|---:|
| **Llama-3.2-3B** ⭐ | 2,000 | 4.19 → **4.54** | **+0.36** (p = 0.005) | **0.44** |
| Llama-3.2-3B | 500 | 3.63 → 3.98 | +0.35 | 0.61 |
| Qwen2.5-3B | 500 | 3.62 → 4.17 | +0.55 | 1.33 |
| Qwen3-8B | 500 | 2.92 → 3.95 | +1.03 | 5.43 |
| Gemma-3-4B | 500 | 3.68 → 3.89 | +0.21 | 1.56 |
| SmolLM2-360M | 500 | 3.00 → 3.55 | +0.55 | — |
| Phi-3.5-mini | 500 | 3.85 → 3.77 | −0.08 | 0.66 |
| Mistral-7B | 500 | 3.40 → 3.25 | −0.15 | — |
| *Claude Haiku 4.5 (teacher)* | — | *4.72* | — | *0.50–0.90* |

*The 2,000-ticket run was the only one with enough test data for a significant result. It also used a different judge setup, so its improvement is more comparable to the other rows than its raw score is.*

![Quality before and after fine-tuning for each model](docs/figures/baseline_to_finetuned.svg)

*Hollow dot = before fine-tuning, filled dot = after. Five of seven models improved; Phi-3.5 and Mistral-7B got slightly worse.*

Compared with the success criteria, the fine-tuned Llama model scored within 0.18 of the teacher on quality, cost about 5× less per label ($0.065 vs $0.329 per 1,000 labels), and produced 21% more labels per minute. We also built a working side-by-side demo.

### How we chose the winner

![Quality scores with confidence intervals](docs/figures/quality_tie.svg)

*Qwen2.5-3B and Llama-3.2-3B had similar quality scores, and their 95% confidence intervals overlap almost completely, so neither is clearly better.*

![Seconds per label for each model](docs/figures/latency_by_family.svg)

*Speed varied much more between models. Llama-3.2-3B was the fastest, and Qwen3-8B was over 12× slower.*

Because the top models were similar in quality but Llama-3.2-3B was much faster, we chose Llama-3.2-3B. We then trained it on 4× more data, which gave us our only statistically significant improvement.

### Key findings

1. More training data helped more than tuning hyperparameters. With 500 tickets, gains of +0.15 to +0.35 were not statistically significant. With 2,000 tickets, Llama gained +0.36 (p = 0.005). Changing the number of epochs (p = 0.45) or the learning rate (p = 0.51) did not make a significant difference.
2. Models that started weaker improved more. Across 13 runs, lower starting scores were linked to larger gains (r = −0.70, p = 0.008). The 2,000-ticket run was an exception: it had the highest starting score and still improved, which suggests more data can help strong models too.

   ![Starting score vs improvement from fine-tuning](docs/figures/baseline_vs_gain.svg)

3. The LLM judge's scores varied between runs. We scored the same unchanged model twice and the results differed by 0.167. Several improvements reported across the team were smaller than that, so we can't be sure they were real.

### What worked and what didn't

What worked:
- QLoRA made it possible to fine-tune models up to 8B parameters on free Colab GPUs. A 3B model took about 13 minutes to run.
- Using several types of metrics showed things a single metric would have missed. For Qwen3-8B, similarity to the teacher's labels went down after fine-tuning while the judge score went up by over a point, because the model wrote good labels in its own words.

What didn't work:
- We spent weeks tuning hyperparameters without a significant result. With only 20 test predictions per run, small effects were too hard to detect.
- Fine-tuned Llama was faster per label but about the same speed per word. Most of the speed-up came from the model learning to write shorter labels.
- Teammates ran experiments with different data sizes, judge setups and file formats, which made results hard to compare. We combined everything into one table near the end of the project, but agreeing on one setup at the start would have saved time and given us more usable data.

---

## 🚀 **Next Steps**

Our main limitations were that most runs had only 20 test predictions, the team used two different judge setups, each setting was run only once, and the data was synthetic rather than real company tickets.

With more time, we would:

1. Train on more data, and on real enterprise tickets, since data volume had the clearest effect on quality.
2. Standardize evaluation with one test set, a judge from a different model family, and repeated runs.
3. Add batched inference and test the model in a real ticketing workflow.
4. Apply the pipeline to other tasks, such as document categorization and workflow routing.
5. Write a research paper on our methods and findings.

---

## 📝 **License**

This repository is shared for educational and portfolio purposes as part of the Break Through Tech AI Studio program. Please contact the team before reusing any code.

---

## 🙏 **Acknowledgements** (Optional but encouraged)

Thank you to our Challenge Advisor **Archan Dutta** from **Automation Anywhere** for the project, the starter pipeline and his guidance throughout, and to our AI Studio Coach **Shaun Figueiro** for keeping us on track.