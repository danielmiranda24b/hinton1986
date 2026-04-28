"""
Timeline: Hinton 1986 -> Word2Vec 2013 -> GloVe 2014 -> BERT 2018 -> GPT-3 2020 -> ChatGPT 2022
Saves to outputs/modern_connection.png
"""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
import os

os.makedirs('outputs', exist_ok=True)

milestones = [
    {
        'year': 1986,
        'name': 'Hinton (1986)',
        'contrib': 'First distributed\nrepresentations;\nback-prop + embeddings',
        'color': '#2166ac',
        'icon': '★',
    },
    {
        'year': 2013,
        'name': 'Word2Vec',
        'contrib': 'Efficient word embeddings\nfrom shallow network;\n"king - man + woman = queen"',
        'color': '#4dac26',
        'icon': '▼',
    },
    {
        'year': 2014,
        'name': 'GloVe',
        'contrib': 'Global co-occurrence\nstatistics + local context;\nstate-of-the-art NLP',
        'color': '#b8860b',
        'icon': '◆',
    },
    {
        'year': 2018,
        'name': 'BERT',
        'contrib': 'Bidirectional transformer;\ncontextualized embeddings;\npre-train + fine-tune',
        'color': '#d01c8b',
        'icon': '■',
    },
    {
        'year': 2020,
        'name': 'GPT-3',
        'contrib': '175B parameter LLM;\nfew-shot learning;\ngeneral-purpose text AI',
        'color': '#7b3294',
        'icon': '▲',
    },
    {
        'year': 2022,
        'name': 'ChatGPT',
        'contrib': 'RLHF alignment;\nmass-market AI assistant;\n"the ChatGPT moment"',
        'color': '#c51b07',
        'icon': '♥',
    },
]

fig, ax = plt.subplots(figsize=(18, 8))
ax.set_facecolor('#0d1117')
fig.patch.set_facecolor('#0d1117')
ax.axis('off')

# ── Timeline spine ────────────────────────────────────────────────────────────
n = len(milestones)
xs = np.linspace(1.5, 16.5, n)
SPINE_Y = 3.8

ax.set_xlim(0, 18)
ax.set_ylim(-0.5, 8.5)

# Gradient spine
for i in range(len(xs) - 1):
    ax.plot([xs[i], xs[i+1]], [SPINE_Y, SPINE_Y],
            color='#444', lw=3, zorder=1, solid_capstyle='round')

# Arrow head
ax.annotate('', xy=(17.5, SPINE_Y), xytext=(16.5 + 0.3, SPINE_Y),
            arrowprops=dict(arrowstyle='->', color='#888', lw=2.5))

# ── Node boxes ────────────────────────────────────────────────────────────────
for i, (m, x) in enumerate(zip(milestones, xs)):
    color = m['color']

    # Connector line
    node_y = SPINE_Y + 1.5 if i % 2 == 0 else SPINE_Y - 1.5
    ax.plot([x, x], [SPINE_Y, node_y], color=color, lw=2, alpha=0.8, zorder=2)

    # Year dot on spine
    circle = plt.Circle((x, SPINE_Y), 0.18, color=color, zorder=4,
                         ec='white', lw=1.5)
    ax.add_patch(circle)

    # Box
    box_h = 2.6
    box_w = 2.6
    bx = x - box_w / 2
    by = node_y - box_h / 2

    rect = FancyBboxPatch(
        (bx, by), box_w, box_h,
        boxstyle='round,pad=0.12',
        facecolor='#1a1f2e', edgecolor=color, lw=2.0, zorder=3, alpha=0.95)
    ax.add_patch(rect)

    # Year label
    ax.text(x, by + box_h - 0.35, str(m['year']),
            ha='center', va='center', fontsize=11, color=color,
            fontweight='bold', zorder=5)

    # Name
    ax.text(x, by + box_h - 0.85, m['name'],
            ha='center', va='center', fontsize=10.5, color='white',
            fontweight='bold', zorder=5)

    # Contribution (3 lines)
    ax.text(x, by + box_h * 0.30, m['contrib'],
            ha='center', va='center', fontsize=8.5, color='#b0b8cc',
            zorder=5, linespacing=1.5)

# ── Arrows between boxes ─────────────────────────────────────────────────────
for i in range(len(xs) - 1):
    x1, x2 = xs[i], xs[i+1]
    ax.annotate('', xy=(x2 - 1.3, SPINE_Y + 0.02), xytext=(x1 + 1.3, SPINE_Y + 0.02),
                arrowprops=dict(arrowstyle='->', color='#666', lw=1.5), zorder=2)

# ── Title ─────────────────────────────────────────────────────────────────────
ax.text(9, 8.1,
        'From Hinton (1986) to Modern AI—The Embedding Revolution',
        ha='center', va='center', fontsize=15, color='white',
        fontweight='bold')
ax.text(9, 7.5,
        'Every language model from Word2Vec to ChatGPT builds on the '
        'distributed representation idea from the 1986 family-tree experiment.',
        ha='center', va='center', fontsize=9.5, color='#aaa',
        style='italic')

# ── Founding annotation ───────────────────────────────────────────────────────
ax.text(xs[0], 0.15,
        '"Hidden units spontaneously learn\n'
        'nationality, generation, and family branch."\n'
        '— Hinton, 1986',
        ha='center', va='bottom', fontsize=8, color='#7fa8d0',
        style='italic', zorder=6)

plt.tight_layout()
plt.savefig('outputs/modern_connection.png', dpi=150, bbox_inches='tight',
            facecolor='#0d1117')
plt.close()
print("Saved -> outputs/modern_connection.png")
