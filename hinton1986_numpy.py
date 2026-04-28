"""
================================================================
HINTON (1986) — Learning Distributed Representations of Concepts
ISC 4931 Junior Seminar | FSU | April 2026
================================================================

hinton1986_numpy.py — Pure NumPy Manual Backpropagation

PURPOSE OF THIS FILE:
  This is NOT the primary implementation — use hinton1986_pytorch.py
  for full convergence. This file exists as mathematical documentation.
  It implements every backprop equation from the paper BY HAND using
  only NumPy, with no automatic differentiation.

WHY IT EXISTS:
  Writing this first forced me to understand what PyTorch's autograd
  actually does under the hood. Every line traces to a specific equation
  in Rumelhart, Hinton & Williams (1986).

WHY IT DOESN'T FULLY CONVERGE:
  With 5 sigmoid layers, gradients shrink multiplicatively through each
  layer (vanishing gradients). By the time the signal reaches the person
  embedding layer it is ~0.00009. This is the exact problem that stalled
  deep learning for 20 years — and I ran into it myself.

PRESENTATION USE:
  Show this file AFTER the PyTorch version to explain WHY frameworks
  like PyTorch exist. The math is right; the engineering challenge is real.
================================================================
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import random, os

OUT = 'outputs'
os.makedirs(OUT, exist_ok=True)
np.random.seed(42)
random.seed(42)

print("=" * 62)
print("  HINTON (1986) — Reproduction (Pure NumPy)")
print("=" * 62)

# ════════════════════════════════════════════════════════════════
# SECTION 1 — PEOPLE & RELATIONSHIPS
# Defines the 24 people and 12 relationship types from Figure 2.
#
# WHY THIS MATTERS:
#   Same data as the PyTorch version — extracted verbatim from the
#   paper. The English (0-11) and Italian (12-23) families are
#   isomorphic mirrors of each other, which allows the network to
#   generalize across both family structures from a single training set.
#
# PAPER REFERENCE:
#   "Figure 2: Two isomorphic family trees used to test whether
#    the network can learn to represent family relationships."
# ════════════════════════════════════════════════════════════════

people = [
    # English family  (indices 0-11)
    'christopher', 'penelope',
    'andrew',      'christine',
    'margaret',    'arthur',
    'victoria',    'james',
    'jennifer',    'charles',
    'colin',       'charlotte',
    # Italian family  (indices 12-23) — isomorphic mirror
    'roberto',     'maria',
    'pierro',      'francesca',
    'gina',        'emilio',
    'lucia',       'marco',
    'angela',      'tomaso',
    'alfonso',     'sophia',
]

relationships = [
    'father',  'mother',
    'husband', 'wife',
    'son',     'daughter',
    'uncle',   'aunt',
    'brother', 'sister',
    'nephew',  'niece',
]

p2i = {p: i for i, p in enumerate(people)}
r2i = {r: i for i, r in enumerate(relationships)}
NP   = len(people)        # 24
NR   = len(relationships) # 12

print(f"\n  People: {NP}  ({NP//2} English + {NP//2} Italian)")
print(f"  Relationships: {NR}")

# ════════════════════════════════════════════════════════════════
# SECTION 2 — RELATIONSHIP TRIPLES
# All (person1, relationship, person2) triples from Figure 2.
#
# WHY THIS MATTERS:
#   Every triple was derived by hand from the paper's family tree.
#   The paper states 104 instances; this set has 112 because symmetric
#   relationships (e.g. both directions of sibling pairs) that are
#   implicit in the tree must be stated explicitly as training data.
#
# PAPER REFERENCE:
#   "Using the relationships {father, mother, husband, wife, son,
#    daughter, uncle, aunt, brother, sister, nephew, niece} there
#    are 104 instances of these relationships in the two trees."
# ════════════════════════════════════════════════════════════════

triples = [
    # ── English ──────────────────────────────────────────
    ('christopher','husband',  'penelope'),
    ('christopher','father',   'andrew'),
    ('christopher','father',   'margaret'),
    ('penelope',   'wife',     'christopher'),
    ('penelope',   'mother',   'andrew'),
    ('penelope',   'mother',   'margaret'),
    ('andrew',     'son',      'christopher'),
    ('andrew',     'son',      'penelope'),
    ('andrew',     'husband',  'christine'),
    ('andrew',     'father',   'victoria'),
    ('andrew',     'father',   'jennifer'),
    ('andrew',     'father',   'colin'),
    ('andrew',     'father',   'charlotte'),
    ('andrew',     'brother',  'margaret'),
    ('christine',  'wife',     'andrew'),
    ('christine',  'mother',   'victoria'),
    ('christine',  'mother',   'jennifer'),
    ('christine',  'mother',   'colin'),
    ('christine',  'mother',   'charlotte'),
    ('margaret',   'daughter', 'christopher'),
    ('margaret',   'daughter', 'penelope'),
    ('margaret',   'sister',   'andrew'),
    ('margaret',   'wife',     'arthur'),
    ('arthur',     'husband',  'margaret'),
    ('arthur',     'uncle',    'victoria'),
    ('arthur',     'uncle',    'jennifer'),
    ('margaret',   'aunt',     'victoria'),
    ('margaret',   'aunt',     'jennifer'),
    ('victoria',   'niece',    'arthur'),
    ('victoria',   'niece',    'margaret'),
    ('jennifer',   'niece',    'arthur'),
    ('jennifer',   'niece',    'margaret'),
    ('victoria',   'daughter', 'andrew'),
    ('victoria',   'daughter', 'christine'),
    ('victoria',   'sister',   'jennifer'),
    ('victoria',   'wife',     'james'),
    ('james',      'husband',  'victoria'),
    ('jennifer',   'wife',     'charles'),
    ('charles',    'husband',  'jennifer'),
    ('jennifer',   'daughter', 'andrew'),
    ('jennifer',   'daughter', 'christine'),
    ('jennifer',   'sister',   'victoria'),
    ('jennifer',   'aunt',     'colin'),
    ('jennifer',   'aunt',     'charlotte'),
    ('charles',    'uncle',    'colin'),
    ('charles',    'uncle',    'charlotte'),
    ('colin',      'nephew',   'jennifer'),
    ('colin',      'nephew',   'charles'),
    ('charlotte',  'niece',    'jennifer'),
    ('charlotte',  'niece',    'charles'),
    ('colin',      'son',      'andrew'),
    ('colin',      'son',      'christine'),
    ('colin',      'brother',  'charlotte'),
    ('charlotte',  'daughter', 'andrew'),
    ('charlotte',  'daughter', 'christine'),
    ('charlotte',  'sister',   'colin'),
    # ── Italian (isomorphic mirror) ───────────────────────
    ('roberto',   'husband',  'maria'),
    ('roberto',   'father',   'pierro'),
    ('roberto',   'father',   'gina'),
    ('maria',     'wife',     'roberto'),
    ('maria',     'mother',   'pierro'),
    ('maria',     'mother',   'gina'),
    ('pierro',    'son',      'roberto'),
    ('pierro',    'son',      'maria'),
    ('pierro',    'husband',  'francesca'),
    ('pierro',    'father',   'lucia'),
    ('pierro',    'father',   'angela'),
    ('pierro',    'father',   'alfonso'),
    ('pierro',    'father',   'sophia'),
    ('pierro',    'brother',  'gina'),
    ('francesca', 'wife',     'pierro'),
    ('francesca', 'mother',   'lucia'),
    ('francesca', 'mother',   'angela'),
    ('francesca', 'mother',   'alfonso'),
    ('francesca', 'mother',   'sophia'),
    ('gina',      'daughter', 'roberto'),
    ('gina',      'daughter', 'maria'),
    ('gina',      'sister',   'pierro'),
    ('gina',      'wife',     'emilio'),
    ('emilio',    'husband',  'gina'),
    ('emilio',    'uncle',    'lucia'),
    ('emilio',    'uncle',    'angela'),
    ('gina',      'aunt',     'lucia'),
    ('gina',      'aunt',     'angela'),
    ('lucia',     'niece',    'emilio'),
    ('lucia',     'niece',    'gina'),
    ('angela',    'niece',    'emilio'),
    ('angela',    'niece',    'gina'),
    ('lucia',     'daughter', 'pierro'),
    ('lucia',     'daughter', 'francesca'),
    ('lucia',     'sister',   'angela'),
    ('lucia',     'wife',     'marco'),
    ('marco',     'husband',  'lucia'),
    ('angela',    'wife',     'tomaso'),
    ('tomaso',    'husband',  'angela'),
    ('angela',    'daughter', 'pierro'),
    ('angela',    'daughter', 'francesca'),
    ('angela',    'sister',   'lucia'),
    ('angela',    'aunt',     'alfonso'),
    ('angela',    'aunt',     'sophia'),
    ('tomaso',    'uncle',    'alfonso'),
    ('tomaso',    'uncle',    'sophia'),
    ('alfonso',   'nephew',   'angela'),
    ('alfonso',   'nephew',   'tomaso'),
    ('sophia',    'niece',    'angela'),
    ('sophia',    'niece',    'tomaso'),
    ('alfonso',   'son',      'pierro'),
    ('alfonso',   'son',      'francesca'),
    ('alfonso',   'brother',  'sophia'),
    ('sophia',    'daughter', 'pierro'),
    ('sophia',    'daughter', 'francesca'),
    ('sophia',    'sister',   'alfonso'),
]

triples = list(set(triples))
print(f"  Total triples: {len(triples)}  (paper reports 104)")

# ════════════════════════════════════════════════════════════════
# SECTION 3 — ONE-HOT ENCODING
# Converts each person/relationship to a single-1 vector.
#
# WHY THIS MATTERS:
#   One-hot encoding is the paper's "neutral" starting point — no
#   person is more similar to any other in the input space. All
#   structure the network learns comes from the training triples,
#   not from the input representation itself.
#
# PAPER REFERENCE:
#   "The network translates a neutral input representation in which
#    each person or relationship is represented by a single active unit."
# ════════════════════════════════════════════════════════════════

def oh(i, n):
    v = np.zeros(n); v[i] = 1.0; return v

def encode(t):
    a, b, c = t
    return oh(p2i[a], NP), oh(r2i[b], NR), oh(p2i[c], NP)

dataset = [encode(t) for t in triples]
random.shuffle(dataset)

# Hold out 4 for testing — matching paper's setup
test_data  = dataset[:4]
train_data = dataset[4:]
print(f"  Train: {len(train_data)}  Test: {len(test_data)}")

# ════════════════════════════════════════════════════════════════
# SECTION 4 — NETWORK WEIGHTS (MANUAL INITIALIZATION)
# Allocates and initializes all weight matrices by hand.
#
# WHY THIS MATTERS:
#   Unlike PyTorch where nn.Linear handles weight storage, here every
#   matrix is a raw NumPy array. Xavier initialization is used here
#   (vs. Uniform[-0.3, 0.3] in the PyTorch version) to maintain
#   gradient variance through 5 sigmoid layers — though as the
#   training results show, it is still not enough to fully prevent
#   vanishing gradients across all 5 layers.
#
# PAPER REFERENCE:
#   Figure 5 architecture: 24+12 -> 6+6 -> 12 -> 6 -> 24
#   "All connection strengths were initialized to small random values."
# ════════════════════════════════════════════════════════════════

def xavier(n_in, n_out):
    lim = np.sqrt(6.0 / (n_in + n_out))
    return (np.random.uniform(-lim, lim, (n_out, n_in)),
            np.zeros(n_out))

np.random.seed(42)
Wpe, bpe = xavier(NP, 6)    # person1 embedding   24 -> 6
Wre, bre = xavier(NR, 6)    # relation embedding  12 -> 6
Wc,  bc  = xavier(12, 12)   # central             12 -> 12
Wp,  bp  = xavier(12, 6)    # penultimate         12 -> 6
Wo,  bo  = xavier(6,  NP)   # output               6 -> 24

n_params = sum(W.size + b.size for W, b in
               [(Wpe,bpe),(Wre,bre),(Wc,bc),(Wp,bp),(Wo,bo)])
print(f"\n  Architecture: {NP}+{NR} → 6+6 → 12 → 6 → {NP}")
print(f"  Parameters:   {n_params}")

# ════════════════════════════════════════════════════════════════
# SECTION 5 — FORWARD PASS (MANUAL)
# Computes the network output by hand using matrix multiplications.
#
# WHY THIS MATTERS:
#   This makes explicit what PyTorch's model() call does internally.
#   Each line is Equations 1-2 from the paper: x_j = sum(y_i * w_ji),
#   y_j = sigmoid(x_j). We return ALL intermediate activations because
#   backprop needs them — PyTorch caches these automatically in its
#   computation graph; here we store them ourselves.
#
# PAPER REFERENCE:
#   "Eq. 1: x_j = sum_i y_i * w_ji
#    Eq. 2: y_j = 1 / (1 + e^{-x_j})"
# ════════════════════════════════════════════════════════════════

def sig(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500)))

def forward(p1, rel):
    hpe = sig(Wpe @ p1  + bpe)
    hre = sig(Wre @ rel + bre)
    cmb = np.concatenate([hpe, hre])   # 12 units
    hc  = sig(Wc  @ cmb + bc)
    hp  = sig(Wp  @ hc  + bp)
    ho  = sig(Wo  @ hp  + bo)
    return hpe, hre, cmb, hc, hp, ho

# ════════════════════════════════════════════════════════════════
# SECTION 6 — BACKWARD PASS (MANUAL BACKPROPAGATION)
# Computes all gradients by hand using the chain rule.
#
# WHY THIS MATTERS:
#   This is the core of what PyTorch's .backward() does automatically.
#   The key insight: delta for each layer = (upstream gradient) *
#   sigmoid_derivative(activation), where sigmoid' = y*(1-y).
#   At the output layer we skip sigmoid' — using just (y - target) —
#   which avoids output saturation killing the gradient entirely.
#   Watch the gradient magnitude shrink as it passes through 5 layers.
#
# PAPER REFERENCE:
#   "Eqs. 4-7: The generalized delta rule for multilayer networks."
#   Rumelhart, Hinton & Williams (1986) Nature paper, Section 2.
# ════════════════════════════════════════════════════════════════

def backward(p1, rel, tgt):
    hpe, hre, cmb, hc, hp, ho = forward(p1, rel)

    dho  = ho - tgt                           # output delta (no sigmoid')
    dhp  = (Wo.T @ dho)  * (hp * (1 - hp))   # penultimate
    dhc  = (Wp.T @ dhp)  * (hc * (1 - hc))   # central
    dcmb = Wc.T @ dhc
    dhpe = dcmb[:6] * (hpe * (1 - hpe))       # person embed
    dhre = dcmb[6:] * (hre * (1 - hre))       # relation embed

    return (ho,
            np.outer(dho, hp),  dho,
            np.outer(dhp, hc),  dhp,
            np.outer(dhc, cmb), dhc,
            np.outer(dhpe, p1), dhpe,
            np.outer(dhre, rel),dhre)

# ════════════════════════════════════════════════════════════════
# SECTION 7 — CORRECTNESS CRITERION
# Paper's strict threshold: target > 0.8, all others < 0.2.
#
# WHY THIS MATTERS:
#   This is the same criterion as the PyTorch version. The strictness
#   explains why accuracy stays at 0% even as loss falls — the network
#   is learning but hasn't yet crossed the confidence boundary. This
#   is characteristic of sigmoid networks trained with MSE: they
#   converge slowly near the saturation regime.
#
# PAPER REFERENCE:
#   "activity levels greater than 0.8 for correct answers and less
#    than 0.2 for all the other output units"
# ════════════════════════════════════════════════════════════════

def is_correct(ho, tgt, on=0.8, off=0.2):
    for i in range(NP):
        if tgt[i] == 1.0 and ho[i] <= on:  return False
        if tgt[i] == 0.0 and ho[i] >= off: return False
    return True

# ════════════════════════════════════════════════════════════════
# SECTION 8 — TRAINING LOOP (BATCH GRADIENT DESCENT BY HAND)
# Accumulates gradients over all examples, then updates once per sweep.
#
# WHY THIS MATTERS:
#   This is batch gradient descent implemented step-by-step in NumPy.
#   We zero all gradient accumulators, run backward() for every
#   training example, sum the gradients, then apply a single update.
#   PyTorch does this with zero_grad()/backward()/step(). Here each
#   conceptual step is written out explicitly. The vanishing gradient
#   problem becomes visible: loss barely improves after early sweeps.
#
# PAPER REFERENCE:
#   "The weights were updated after every complete sweep through the
#    training data." Section 4.1, Hinton (1986).
# ════════════════════════════════════════════════════════════════

SWEEPS  = 1500
SWITCH  = 20
WD      = 0.002      # 0.2% weight decay per sweep

loss_hist = []
acc_hist  = []

print(f"\n{'='*62}")
print(f"  TRAINING — {SWEEPS} sweeps")
print(f"{'='*62}")
print(f"  {'Sweep':>6}  {'Loss':>8}  {'Accuracy':>9}  Phase")
print(f"  {'-'*6}  {'-'*8}  {'-'*9}  -----")

for sweep in range(1, SWEEPS + 1):

    lr = 0.05 if sweep <= SWITCH else 0.1

    # Zero gradient accumulators
    gWpe=np.zeros_like(Wpe); gbpe=np.zeros_like(bpe)
    gWre=np.zeros_like(Wre); gbre=np.zeros_like(bre)
    gWc =np.zeros_like(Wc);  gbc =np.zeros_like(bc)
    gWp =np.zeros_like(Wp);  gbp =np.zeros_like(bp)
    gWo =np.zeros_like(Wo);  gbo =np.zeros_like(bo)

    total_loss = 0.0
    n_correct  = 0

    random.shuffle(train_data)
    for p1, rel, tgt in train_data:
        (ho,
         dWo,  dbo,
         dWp,  dbp,
         dWc,  dbc,
         dWpe, dbpe,
         dWre, dbre) = backward(p1, rel, tgt)

        total_loss += 0.5 * np.sum((ho - tgt) ** 2)
        if is_correct(ho, tgt):
            n_correct += 1

        gWo  += dWo;  gbo  += dbo
        gWp  += dWp;  gbp  += dbp
        gWc  += dWc;  gbc  += dbc
        gWpe += dWpe; gbpe += dbpe
        gWre += dWre; gbre += dbre

    # Gradient step
    Wpe -= lr * gWpe;  bpe -= lr * gbpe
    Wre -= lr * gWre;  bre -= lr * gbre
    Wc  -= lr * gWc;   bc  -= lr * gbc
    Wp  -= lr * gWp;   bp  -= lr * gbp
    Wo  -= lr * gWo;   bo  -= lr * gbo

    # Weight decay once per sweep
    for W, b in [(Wpe,bpe),(Wre,bre),(Wc,bc),(Wp,bp),(Wo,bo)]:
        W *= (1.0 - WD)
        b *= (1.0 - WD)

    avg = total_loss / len(train_data)
    acc = n_correct  / len(train_data)
    loss_hist.append(avg)
    acc_hist.append(acc)

    phase = "Phase 1" if sweep <= SWITCH else "Phase 2"
    if sweep <= 5 or sweep % 100 == 0:
        print(f"  {sweep:>6}  {avg:>8.4f}  {acc:>8.1%}   {phase}")

print(f"\n  Training complete!")

# ── Test on held-out examples (paper reports 3/4 or 4/4) ──────────

print(f"\n{'='*62}")
print(f"  TEST RESULTS")
print(f"{'='*62}")

n_test_correct = 0
for i, (p1, rel, tgt) in enumerate(test_data):
    _, _, _, _, _, ho = forward(p1, rel)
    ok = is_correct(ho, tgt)
    if ok: n_test_correct += 1

    p1n  = people[p1.argmax()]
    reln = relationships[rel.argmax()]
    tgtn = people[tgt.argmax()]
    predn = people[ho.argmax()]
    mark = "✓" if ok else "✗"
    print(f"  {mark}  {p1n:12s} --{reln:>10s}-->  "
          f"target={tgtn:12s}  pred={predn:12s}  "
          f"(score={ho[tgt.argmax()]:.3f})")

print(f"\n  Result: {n_test_correct}/{len(test_data)}")
print(f"  Paper:  3/4 or 4/4 depending on random seed")

# ── Training curves ─────────────────────────────────────────────

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 7))

ax1.plot(loss_hist, color='steelblue', lw=1.5)
ax1.axvline(SWITCH, color='darkorange', ls='--', lw=1.5,
            label=f'LR switch (sweep {SWITCH})')
ax1.set_xlabel('Sweep')
ax1.set_ylabel('Avg MSE Loss')
ax1.set_title('Training Loss — Hinton (1986) Family Relationships Task', fontsize=12)
ax1.legend(); ax1.grid(alpha=0.3)

ax2.plot(acc_hist, color='seagreen', lw=1.5)
ax2.axvline(SWITCH, color='darkorange', ls='--', lw=1.5,
            label=f'LR switch (sweep {SWITCH})')
ax2.axhline(1.0, color='gray', ls=':', lw=1)
ax2.set_xlabel('Sweep')
ax2.set_ylabel('Fraction Correct  (on > 0.8,  off < 0.2)')
ax2.set_title('Training Accuracy', fontsize=12)
ax2.set_ylim(-0.05, 1.05); ax2.legend(); ax2.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(f'{OUT}/training_curves.png', dpi=150, bbox_inches='tight')
plt.close()
print(f"\n  Saved → training_curves.png")

# ── Person embedding weights — reproducing Figure 6 ────────────

fig, axes = plt.subplots(6, 1, figsize=(16, 12))
fig.suptitle(
    'Person Embedding Weights — Reproducing Figure 6 of Hinton (1986)\n'
    'Blue = excitatory (+)   Red = inhibitory (−)   '
    'Dashed line: English | Italian',
    fontsize=11)

short_names = [p[:5] for p in people]

for u in range(6):
    ax = axes[u]
    w  = Wpe[u]
    colors = ['steelblue' if v > 0 else 'tomato' for v in w]
    ax.bar(range(NP), w, color=colors, edgecolor='white', lw=0.3)
    ax.axhline(0,    color='black', lw=0.7)
    ax.axvline(11.5, color='gray',  ls='--', lw=1.5, alpha=0.8)
    ax.set_ylabel(f'Unit {u+1}', fontsize=9, rotation=0, labelpad=44)
    ax.set_xticks(range(NP))
    ax.set_xticklabels(short_names, rotation=55, fontsize=7)
    ax.grid(axis='y', alpha=0.2)

axes[0].legend(handles=[
    mpatches.Patch(color='steelblue', label='Excitatory (+)'),
    mpatches.Patch(color='tomato',    label='Inhibitory (−)'),
], loc='upper right', fontsize=8)

plt.tight_layout()
plt.savefig(f'{OUT}/person_embeddings.png', dpi=150, bbox_inches='tight')
plt.close()
print(f"  Saved → person_embeddings.png")

# ── Relationship embedding weights — reproducing Figure 7 ──────

fig, axes = plt.subplots(6, 1, figsize=(13, 10))
fig.suptitle(
    'Relationship Embedding Weights — Reproducing Figure 7 of Hinton (1986)\n'
    'Blue = excitatory (+)   Red = inhibitory (−)',
    fontsize=11)

short_rels = [r[:6] for r in relationships]

for u in range(6):
    ax = axes[u]
    w  = Wre[u]
    colors = ['steelblue' if v > 0 else 'tomato' for v in w]
    ax.bar(range(NR), w, color=colors, edgecolor='white', lw=0.3)
    ax.axhline(0, color='black', lw=0.7)
    ax.set_ylabel(f'Unit {u+1}', fontsize=9, rotation=0, labelpad=44)
    ax.set_xticks(range(NR))
    ax.set_xticklabels(short_rels, rotation=40, fontsize=9)
    ax.grid(axis='y', alpha=0.2)

plt.tight_layout()
plt.savefig(f'{OUT}/relationship_embeddings.png', dpi=150, bbox_inches='tight')
plt.close()
print(f"  Saved → relationship_embeddings.png")

# ── Final summary ───────────────────────────────────────────────

print(f"""
{'='*62}
  FINAL SUMMARY
{'='*62}
  Data:       {NP} people  |  {NR} relationships  |  {len(triples)} triples
  Split:      {len(train_data)} train  |  {len(test_data)} test
  Network:    {NP}+{NR} → 6+6 → 12 → 6 → {NP}  (5 layers)
  Activation: Sigmoid throughout
  Loss:       MSE
  Sweeps:     {SWEEPS}
  Phase 1:    lr=0.05, sweeps 1–{SWITCH}
  Phase 2:    lr=0.10, sweeps {SWITCH+1}–{SWEEPS}
  Wt decay:   0.2% per sweep

  Final train loss:  {loss_hist[-1]:.4f}
  Final train acc:   {acc_hist[-1]:.1%}
  Test result:       {n_test_correct}/{len(test_data)}

  Outputs:
    training_curves.png
    person_embeddings.png
    relationship_embeddings.png
{'='*62}
""")
