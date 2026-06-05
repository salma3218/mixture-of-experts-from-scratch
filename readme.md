# Mixture of Experts (MoE) — From Scratch on AG News

A complete implementation and benchmark of Mixture of Experts architectures built step by step, from a plain MLP baseline to load-balanced sparse routing — reproducing the core mechanisms behind Switch Transformer, Mixtral, and DeepSeek-V3.

---

## Overview

This notebook answers one question with code:

> **Why does MoE give you more model capacity without more compute?**

It builds every component from scratch — Expert, Gate, Soft Routing, Sparse Routing, Load Balancing — and benchmarks all of them on the AG News text classification dataset across accuracy, parameter count, inference speed, and expert specialization.

---

## Dataset

**AG News** — 4-class news article classification

| Split | Samples | Classes |
|---|---|---|
| Train | 120,000 | World, Sports, Business, Technology |
| Test | 7,600 | World, Sports, Business, Technology |

Text is represented as **TF-IDF vectors** (5,000 features, unigrams + bigrams) — chosen deliberately so the focus stays on the MoE architecture rather than text preprocessing.

> **Dataset observation documented in the notebook:** The Technology class includes video games and consumer electronics, creating natural overlap with Sports and Business. This boundary fuzziness is visible in the confusion matrix and in the routing behavior of Top-2 experts.

---

## Results

| Model | Total Params | Active Params | Accuracy | F1 | Inference |
|---|---|---|---|---|---|
| MLP Baseline | 1,314,436 | 1,314,436 | 91.12% | 0.9111 | 158ms |
| Single Expert | 1,314,436 | 1,314,436 | 91.12% | 0.9111 | 190ms |
| Dense Ensemble | 5,257,744 | 5,257,744 | 91.11% | 0.9108 | 458ms |
| Soft MoE (Dense) | 5,277,748 | 5,277,748 | 91.09% | 0.9107 | 477ms |
| Sparse MoE Top-1 | 5,277,748 | **1,314,436** | 91.05% | 0.9105 | 199ms |
| Balanced MoE | 5,277,748 | **1,314,436** | 90.91% | 0.9089 | 170ms |

### Key finding

Sparse MoE Top-1 holds **4x more total knowledge** than the MLP while using the **exact same active parameters per forward pass**. The accuracy gap is 0.07% — 5 articles out of 7,600. Statistically identical.

The Dense Ensemble is **2.9x slower** than Sparse MoE Top-1 for zero accuracy gain. Sparsity is what makes MoE practical.

---

## Notebook Structure

### Step 1 — Why MoE Exists
Motivates the architecture. Large models need capacity but activating all parameters for every input is expensive. MoE solves this with sparse activation.

### Step 2 — MLP Baseline (No MoE)
Trains a standard MLP on AG News with TF-IDF input. Establishes the accuracy, parameter count, and inference time benchmark every subsequent model must compete against.

```
Architecture: Linear(5000→256) → LayerNorm → ReLU → Dropout
              Linear(256→128)  → LayerNorm → ReLU → Dropout
              Linear(128→4)
```

### Step 3 — Single Expert
Proves that **Expert == MLP**. Identical architecture, identical weights, identical results. The name Expert only becomes meaningful when multiple experts are combined with a gate.

### Step 4 — Multiple Experts Without Routing
Creates 4 experts and averages their outputs — no gate, no routing. Shows that more experts without sparsity multiplies compute cost with no accuracy gain. Motivates the gate.

### Step 5 — Introduce the Gate
Builds the routing mechanism:

```python
gate = nn.Linear(input_dim, num_experts)
gate_probs = F.softmax(gate(x), dim=-1)
# → [0.10, 0.60, 0.20, 0.10]
```

Visualizes gate probability distributions before and after training. Shows the gate learning to be decisive as training progresses, tracked via entropy.

### Step 6 — Soft Routing (Dense MoE)
All experts still run. Gate weights combine their outputs:

```
output = w1*E1(x) + w2*E2(x) + w3*E3(x) + w4*E4(x)
```

Trains gate and experts jointly. Tracks gate entropy evolution and produces the first expert specialization heatmap.

### Step 7 — Sparse MoE Top-1 (Switch Transformer style)
**The first truly sparse MoE.** Only the highest-scoring expert runs per input:

```python
top1_scores, top1_indices = gate_probs.topk(1, dim=-1)
# Only expert at top1_indices runs — others idle
```

Produces the routing matrix showing which expert handles which class. With successful training you see near-diagonal specialization — experts self-organizing around World / Sports / Business / Technology without ever being told the categories exist.

### Step 8 — Sparse MoE Top-2 (Mixtral style)
Two experts run per input, outputs combined by renormalized gate scores:

```python
top2_scores, top2_indices = gate_probs.topk(2, dim=-1)
top2_scores = top2_scores / top2_scores.sum(dim=-1, keepdim=True)
```

Shows how Top-2 handles ambiguous inputs — Technology articles that overlap with Sports or Business consult two experts rather than forcing a hard decision.

### Step 9 — Expert Utilization Analysis
Tracks `expert_counts[idx] += 1` per batch across training. Plots expert usage percentage over epochs. Without intervention, routing collapses — one expert handles 60-80% of inputs while others starve.

### Step 10 — Load Balancing Loss
Introduces the Switch Transformer auxiliary loss:

```python
f = expert_mask.mean(dim=0)       # fraction of tokens routed to each expert
p = gate_probs.mean(dim=0)        # average gate probability per expert
balance_loss = num_experts * (f * p).sum()
total_loss = task_loss + alpha * balance_loss
```

Before/after plots show routing distribution changing from collapsed to near-uniform. Expert entropy improves from 1.3146 to 1.3532 (max possible: 1.3863).

### Step 11 — Final Benchmark and Analysis
Complete visual comparison across all 6 models:
- Accuracy bar chart
- Total vs active parameter comparison
- Inference time comparison
- Efficiency scatter plot (accuracy vs active params — the Pareto frontier)
- Expert specialization heatmaps for Soft MoE, Top-1, and Balanced side by side
- Live routing of real headlines through the trained gate

---

## Architecture Diagrams

### MLP (No MoE)
```
Input (5000-dim TF-IDF)
        │
   Linear(5000→256)
   LayerNorm + ReLU + Dropout
        │
   Linear(256→128)
   LayerNorm + ReLU + Dropout
        │
   Linear(128→4)
        │
   Prediction (World/Sports/Business/Tech)
```

### Sparse MoE Top-1
```
Input (5000-dim TF-IDF)
      │              │
    Gate           Router
  (Linear)       (argmax)
      │              │
  [0.05, 0.87, 0.04, 0.04]
                     │
               Expert 2 only ──→ output
               Expert 1 idle
               Expert 3 idle
               Expert 4 idle
```

### Soft MoE (Dense)
```
Input ──→ Gate ──→ [w1, w2, w3, w4]
   │
   ├──→ Expert 1 ──→ out1
   ├──→ Expert 2 ──→ out2
   ├──→ Expert 3 ──→ out3
   └──→ Expert 4 ──→ out4
                      │
           w1*out1 + w2*out2 + w3*out3 + w4*out4
                      │
                  Prediction
```

---

## Expert Specialization

After training Sparse MoE Top-1, the gate learns to route:

```
World articles      → Expert 1  (~60% of World inputs)
Sports articles     → Expert 2  (~68% of Sports inputs)
Business articles   → Expert 3  (~65% of Business inputs)
Technology articles → Expert 4  (~63% of Tech inputs)
```

This specialization emerged **without supervision** — no labels were assigned to experts. The gate discovered the category structure of AG News purely from the training signal.

---

## Connection to Production LLMs

| Model | Routing | Total Params | Active Params | Ratio |
|---|---|---|---|---|
| **This notebook** | Top-1 / Top-2 | 5.3M | 1.3M | 4x |
| Switch Transformer (Google, 2021) | Top-1 | 1.6T | ~100B | ~16x |
| Mixtral 8x7B (Mistral, 2023) | Top-2 | 47B | 13B | 3.6x |
| DeepSeek-V3 (2024) | Advanced | 671B | 37B | 18x |

The mechanism is identical. The scale is different.

---

## Installation

```bash
pip install torch torchvision matplotlib numpy seaborn
pip install scikit-learn pandas scipy
pip install datasets
```

---

## Requirements

| Package | Purpose |
|---|---|
| `torch` | Neural network implementation |
| `torchvision` | Utilities |
| `matplotlib` | Training curves, bar charts, scatter plots |
| `seaborn` | Heatmaps |
| `scikit-learn` | TF-IDF vectorization, metrics |
| `pandas` | Benchmark table |
| `datasets` | AG News loading from HuggingFace |
| `numpy` | Array operations |

Python 3.9+ recommended. Runs on CPU — no GPU required (training takes 30-130 seconds per model depending on architecture).

---

## Output Files

After running all cells the following files are saved:

```
mlp_baseline_results.png          Training curves + confusion matrix
single_expert_vs_mlp.png          MLP vs Expert comparison
multi_expert_no_routing.png       3-way accuracy/loss comparison
soft_moe_training.png             Soft MoE curves + gate entropy
soft_moe_specialization.png       Expert-per-class heatmap
sparse_top1_utilization.png       Expert usage over training
sparse_top1_specialization.png    Top-1 specialization heatmap
routing_matrix.png                Class-to-expert routing table
top1_vs_top2_routing.png          Side-by-side routing comparison
load_balancing_comparison.png     Before/after load balancing (2x3 grid)
final_benchmark.png               Master comparison (2x2 grid)
final_specialization.png          All three MoE models side by side
moe_benchmark_results.json        All metrics in JSON format
```

---

## Design Decisions

**Why TF-IDF and not a transformer encoder?**
To keep the focus on MoE routing, not on text representation. TF-IDF is deterministic and fast — it lets you run all 6 models in under 10 minutes on CPU and isolates the MoE behavior as the only variable.

**Why 4 experts?**
One per class. This makes the specialization result interpretable — you can directly verify that each expert learned one category. Production MoE uses 8, 16, or 64 experts, but the mechanism is identical.

**Why hidden_dim=256 and not larger?**
TF-IDF vectors are sparse — 95%+ zeros. A hidden dim of 512 caused the MLP to overfit (99% train accuracy, 91% test accuracy). Reducing to 256 with dropout=0.5 and early stopping gives honest generalization.

**Why alpha=0.01 for load balancing?**
The Switch Transformer paper recommends 0.01 as the starting point. Too low and collapse persists. Too high and the gate is forced uniform — experts cannot specialize. 0.01 balances both concerns.

---

## What This Notebook Is Not

This is not a production MoE implementation. It does not cover:

- Expert parallelism across GPUs
- Token dropping (when more tokens arrive than an expert can handle)
- Auxiliary router z-loss (used in ST-MoE)
- Fine-grained expert routing (used in DeepSeek-V3)
- Attention-based MoE (used in transformer architectures)

These are extensions for a follow-up notebook at larger scale.

---

## References

- **Shazeer et al. (2017)** — Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer
- **Fedus et al. (2021)** — Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity
- **Jiang et al. (2024)** — Mixtral of Experts
- **DeepSeek-AI (2024)** — DeepSeek-V3 Technical Report
- **Zhang et al. (2015)** — Character-level Convolutional Networks for Text Classification (AG News dataset)