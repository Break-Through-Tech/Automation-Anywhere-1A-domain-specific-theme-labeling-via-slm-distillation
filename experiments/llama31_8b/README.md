# Llama 3.1 8B — Domain-Specific Theme Labeling

## 1. Experiment Overview

- **Project:** Automation Anywhere - Domain-Specific Theme Labeling via SLM Distillation
- **Model:** Llama 3.1 8B Instruct
- **Contributor:** Anna Arseienko
- **Experiment date:** September 2026
- **Environment:** Google Colab
- **Hardware:** NVIDIA Tesla T4 GPU
- **Method:** Knowledge Distillation and 4-bit QLoRA

## 2. Objective

The objective of this experiment was to investigate whether Llama 3.1 8B could be fine-tuned to generate domain-specific theme labels for clusters of customer support tickets using knowledge distilled from a larger teacher language model.

The experiment also explored the feasibility of fine-tuning an 8-billion-parameter model under limited GPU memory conditions.

## 3. Experimental Workflow

The experiment followed the shared project pipeline:

1. Customer support ticket clustering and preprocessing.
2. Reference label generation using the teacher LLM.
3. Preparation of the training, validation, and test datasets.
4. Loading the student model with 4-bit quantization.
5. Parameter-efficient fine-tuning using QLoRA.
6. Saving the trained LoRA adapter.
7. Baseline and fine-tuned model evaluation.

Teacher-label generation, dataset preparation, and fine-tuning were successfully completed. The subsequent evaluation stage encountered GPU memory limitations.

## 4. Training Configuration

| Parameter | Value |
|---|---|
| Student model | Llama 3.1 8B Instruct |
| Model parameters | 8B |
| Quantization | 4-bit |
| Fine-tuning method | QLoRA |
| LoRA rank (r) | 16 |
| LoRA alpha | 16 |
| LoRA dropout | 0.05 |
| Training batch size | 1 |
| Gradient accumulation steps | 16 |
| Effective batch size | 16 |
| Training epochs | 3 |
| GPU | NVIDIA Tesla T4 |

The effective batch size was maintained at 16 through gradient accumulation while using a per-device batch size of 1 to accommodate GPU memory constraints.

## 5. Implementation Challenges and Solutions

### 5.1 LoRA Target Module Configuration

During the initial setup, the pipeline used the following target module configuration:

```yaml
target_modules: "all-linear"
```

In my PEFT/Unsloth environment, this configuration resulted in a target-module error that prevented fine-tuning from starting.

To resolve this issue, I replaced the generic configuration with explicit Llama projection modules:

```yaml
target_modules:
  - q_proj
  - k_proj
  - v_proj
  - o_proj
  - gate_proj
  - up_proj
  - down_proj
```

The equivalent Python configuration is:

```python
target_modules = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj"
]
```

This modification allowed the QLoRA fine-tuning process to proceed successfully.

The selected modules include the attention projections and feed-forward network projections within the Llama architecture.

## 6. Training Results

| Metric | Result |
|---|---:|
| Initial reported validation loss | 1.5360 |
| Final reported validation loss | 0.9515 |
| Absolute loss reduction | 0.5845 |
| Relative loss reduction | 38.05% |
| Training status | Completed |
| LoRA adapter saving | Successful |
| Full evaluation | Incomplete |

The relative reduction in validation loss was calculated as:

```python
initial_loss = 1.536
final_loss = 0.9515

loss_reduction = (
    (initial_loss - final_loss) / initial_loss
) * 100

print(f"Validation loss reduction: {loss_reduction:.2f}%")
```

The decrease in validation loss indicates that the model improved its performance on the validation objective during fine-tuning.

However, validation loss alone does not establish an improvement in theme-labeling quality, semantic similarity, or business performance.

## 7. GPU Memory Limitations During Evaluation

After fine-tuning was completed, the pipeline attempted to load Llama 3.1 8B again during the evaluation stage.

The available GPU memory on the Tesla T4 was insufficient, resulting in modules being dispatched to CPU or disk and the evaluation process stopping.

The issue occurred after training rather than during fine-tuning.

At the time of the experiment, the trained LoRA adapter and labeled dataset were successfully saved.

### Proposed Recovery Approach

Instead of repeating the entire fine-tuning process, the proposed approach was to:

1. Release previously loaded model instances.
2. Clear unused CUDA memory.
3. Reload the saved LoRA adapter.
4. Run baseline and fine-tuned evaluations separately.
5. Collect quality and inference performance metrics.

This recovery approach was proposed but not fully validated during the original experiment.

## 8. Evaluation Status

| Evaluation metric | Status |
|---|---|
| Validation loss | Available |
| Cosine similarity | Not collected |
| LLM-as-a-Judge score | Not collected |
| Baseline inference latency | Not collected |
| Fine-tuned inference latency | Not collected |
| Throughput | Not collected |
| Deployment cost | Not calculated |

Because the evaluation stage was incomplete, no definitive comparison between the baseline and fine-tuned models can be reported.

## 9. Transition to Gemma 3 4B

Following the computational challenges encountered with Llama 3.1 8B, I shifted my experimental focus toward Gemma 3 4B.

The smaller model was selected as an alternative candidate for investigating the trade-off between model size, fine-tuning feasibility, theme-labeling quality, and computational efficiency.

Subsequent Gemma experiments are documented separately in the `gemma3_4b` experiment directory.

## 10. Key Findings

- Fine-tuning Llama 3.1 8B using 4-bit QLoRA was feasible on a Tesla T4.
- Explicit model-specific LoRA target modules resolved the configuration issue encountered during training.
- Validation loss decreased by approximately 38.1%.
- Successful training did not guarantee sufficient GPU memory for subsequent evaluation.
- Model-loading and memory-management strategies are important when evaluating larger student models under constrained computational resources.

## 11. Future Work

- Recover or reproduce the original training artifacts.
- Investigate GPU memory usage across pipeline stages.
- Evaluate baseline and fine-tuned models in separate sessions.
- Explore more memory-efficient inference configurations.
- Compare Llama 3.1 8B with smaller student models under consistent evaluation conditions.

## Documentation Note

This documentation was reconstructed in December 2026 based on my September 29, 2026 experimental update shared with the project team.

The original notebook, complete configuration, training logs, and saved adapter have not yet been recovered. Any subsequent reproduction experiments will be documented separately from the original run.
