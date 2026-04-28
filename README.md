# Hinton (1986) — Learning Distributed Representations of Concepts

**Paper:** Hinton, G. E. (1986). Learning distributed representations of concepts.
*Proceedings of the Eighth Annual Conference of the Cognitive Science Society*, pp. 1–12.

---

## What This Is

A complete working reproduction of Hinton's 1986 family-relationships experiment — the paper that introduced the concept of learned embeddings using backpropagation. The network learns to predict family relationships (e.g., *Christopher* + *father* → *Andrew*) by passing input through a narrow 6-unit bottleneck, forcing it to compress people and relationships into dense internal codes.

Two implementations are included: a PyTorch version (`hinton1986_pytorch.py`) that follows the paper's exact training schedule, and a pure NumPy version (`hinton1986_numpy.py`) that implements the same architecture from scratch with manual backpropagation. Both save training curves and embedding weight visualizations to `outputs/`.

---

## Setup

```bash
pip install torch numpy matplotlib
```

---

## How to Run

| Script | What it does |
|---|---|
| `python hinton1986_pytorch.py` | Full reproduction with PyTorch — trains 1500 sweeps, saves 3 figures |
| `python hinton1986_numpy.py` | Same network in pure NumPy — manual backprop |
| `python family_tree.py` | Draws Figure 2 from the paper (two family trees) |
| `python architecture.py` | Draws the 5-layer network diagram |
| `python random_vs_learned.py` | Compares random vs learned similarity matrices |
| `python modern_connection.py` | Timeline from Hinton 1986 to ChatGPT 2022 |

On Windows, prefix commands with `PYTHONIOENCODING=utf-8` if you see encoding errors.

---

## Output Figures

| File | Description |
|---|---|
| `outputs/training_curves.png` | Loss and accuracy over 1500 training sweeps; shows the two-phase schedule (Phase 1: lr=0.005/momentum=0.5, Phase 2: lr=0.01/momentum=0.9) |
| `outputs/person_embeddings.png` | Reproduces Figure 6 of paper — bar charts of the 6 embedding unit weights across all 24 people (blue=excitatory, red=inhibitory) |
| `outputs/relationship_embeddings.png` | Reproduces Figure 7 — embedding weights for the 12 relationship types |
| `outputs/family_tree.png` | The two isomorphic family trees from Figure 2 (English left, Italian right) — shows the structural mirroring that tests generalization |
| `outputs/architecture.png` | Network diagram: input (24+12) → embedding bottleneck (6+6) → central (12) → penultimate (6) → output (24) |
| `outputs/random_vs_learned.png` | Left: 24×24 cosine-similarity matrix for random one-hot codes (identity matrix — no structure). Right: same matrix using learned 6-dim embeddings — clustering by nationality and generation becomes visible |
| `outputs/modern_connection.png` | Timeline from Hinton (1986) → Word2Vec (2013) → GloVe (2014) → BERT (2018) → GPT-3 (2020) → ChatGPT (2022) |

---

## Key Result: What the Network Discovered

The most striking finding from the paper is that the 6-unit person-embedding layer spontaneously developed interpretable structure **without being told what features to learn**. Examination of the weights (Figure 6 of the paper, reproduced in `outputs/person_embeddings.png`) shows:

- **Unit 1** separated English from Italian family members
- **Units 2–3** encoded generation (grandparent / parent / grandchild)
- **Other units** captured family branch membership

This was the first demonstration that a neural network trained only on input–output pairs can learn internal representations that mirror the actual structure of the domain — a principle that underpins every word embedding and language model in use today, from Word2Vec to GPT-4.

---

## Architecture Details

```
Person₁ input  (24 one-hot)  ──►  6-unit embedding  ─┐
                                                       ├─► 12 central ──► 6 penultimate ──► 24 output (Person₂)
Relation input (12 one-hot)  ──►  6-unit embedding  ─┘
```

- **Activation:** sigmoid (Equation 2 in paper)
- **Loss:** MSE, ½Σ(y − d)² (Equation 3)
- **Optimizer:** batch SGD + momentum (Equation 9)
- **Training:** 1500 sweeps, Phase 1 (lr=0.005, α=0.5), Phase 2 (lr=0.01, α=0.9)
- **Weight decay:** 0.2% per sweep
- **Data:** 24 people × 12 relationships = 104–112 triples, 4 held out for test
