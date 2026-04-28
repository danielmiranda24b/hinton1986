"""
Draw the 5-layer network architecture from Hinton (1986).
Saves to outputs/architecture.png
"""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch
import os

os.makedirs('outputs', exist_ok=True)

fig, ax = plt.subplots(figsize=(16, 7))
ax.set_xlim(-0.5, 14.5)
ax.set_ylim(-1.0, 7.5)
ax.axis('off')
ax.set_facecolor('#f8f9fa')
fig.patch.set_facecolor('#f8f9fa')

# ── Layer definitions ─────────────────────────────────────────────────────────
# Each layer: (x_center, n_units, label, sublabel, color)
layers = [
    # Input block: two sub-inputs side by side
    None,
    (3.0,  6,  'Embedding',   '6 person units',   '#aec6cf'),
    (3.0,  6,  '',            '6 relation units',  '#b5ead7'),
    (7.0, 12,  'Central',     '12 units',          '#ffd6a5'),
    (10.0, 6,  'Penultimate', '6 units',           '#ffb3ba'),
    (13.0,24,  'Output',      '24 units (person2)','#c9c9ff'),
]

# Input special: two stacked boxes
INPUT_X = 0.5

# ── Draw neurons as circles stacked vertically ────────────────────────────────
def draw_layer(ax, x, n, color, max_show=8, r=0.18):
    total_h = min(n, max_show) * 0.55
    ys = []
    if n <= max_show:
        for i in range(n):
            y = 3.5 - total_h / 2 + i * 0.55 + 0.27
            circle = plt.Circle((x, y), r, color=color,
                                 ec='#333', lw=1.0, zorder=3)
            ax.add_patch(circle)
            ys.append(y)
    else:
        # show top 3, dots, bottom 3
        shown = 3
        spacing = 0.55
        base = 3.5 - total_h / 2
        for i in range(shown):
            y = base + i * spacing + 0.27
            circle = plt.Circle((x, y), r, color=color,
                                 ec='#333', lw=1.0, zorder=3)
            ax.add_patch(circle)
            ys.append(y)
        ax.text(x, base + shown * spacing + 0.4, '...', ha='center',
                va='center', fontsize=14, color='#555')
        for i in range(shown):
            y = base + (max_show - shown + i) * spacing + 0.27
            circle = plt.Circle((x, y), r, color=color,
                                 ec='#333', lw=1.0, zorder=3)
            ax.add_patch(circle)
            ys.append(y)
    return ys

def draw_arrow(ax, x1, x2, y1=3.5, y2=3.5, color='#555'):
    ax.annotate('', xy=(x2 - 0.2, y2), xytext=(x1 + 0.2, y1),
                arrowprops=dict(arrowstyle='->', color=color, lw=1.8))

def layer_box(ax, x, y_center, width, height, color, label, sublabel):
    rect = mpatches.FancyBboxPatch(
        (x - width/2, y_center - height/2), width, height,
        boxstyle='round,pad=0.1',
        facecolor=color, edgecolor='#333', lw=1.5, alpha=0.85, zorder=1)
    ax.add_patch(rect)
    ax.text(x, y_center + height/2 + 0.25, label,
            ha='center', va='bottom', fontsize=10, fontweight='bold')
    ax.text(x, y_center - height/2 - 0.2, sublabel,
            ha='center', va='top', fontsize=8.5, color='#444')

# ── Input layer: two separate blocks ─────────────────────────────────────────
inp1_x, inp2_x = 0.5, 1.8
inp_y1, inp_y2 = 4.8, 2.0

layer_box(ax, inp1_x, inp_y1, 1.1, 1.3, '#d0e8f1',
          'Input', '24 units\n(person 1)')
layer_box(ax, inp2_x, inp_y2, 1.1, 1.3, '#d5f0d5',
          'Input', '12 units\n(relation)')

ax.text(-0.3, 6.2, 'Layer 1\n(Input)', ha='center', va='center',
        fontsize=9, color='#666', style='italic')

# ── Embedding layer ──────────────────────────────────────────────────────────
emb_x = 4.0
emb_y1, emb_y2 = 4.8, 2.0

layer_box(ax, emb_x, emb_y1, 1.1, 1.3, '#aec6cf',
          'Person\nEmbedding', '6 units')
layer_box(ax, emb_x, emb_y2, 1.1, 1.3, '#b5ead7',
          'Relation\nEmbedding', '6 units')

ax.text(emb_x, 6.2, 'Layer 2\n(Embeddings)', ha='center', va='center',
        fontsize=9, color='#666', style='italic')

# Arrows: input -> embedding
for (x1, y1, x2, y2) in [(inp1_x, inp_y1, emb_x, emb_y1),
                          (inp2_x, inp_y2, emb_x, emb_y2)]:
    ax.annotate('', xy=(x2 - 0.55, y2), xytext=(x1 + 0.55, y1),
                arrowprops=dict(arrowstyle='->', color='#555', lw=1.8))

# ── Central layer ─────────────────────────────────────────────────────────────
cen_x = 7.5
cen_y = 3.4

layer_box(ax, cen_x, cen_y, 1.3, 2.6, '#ffd6a5',
          'Central', '12 units\n(concatenated\nembeddings)')

ax.text(cen_x, 6.2, 'Layer 3\n(Central)', ha='center', va='center',
        fontsize=9, color='#666', style='italic')

# Arrows from both embedding boxes -> central
for src_y in [emb_y1, emb_y2]:
    ax.annotate('', xy=(cen_x - 0.65, cen_y), xytext=(emb_x + 0.55, src_y),
                arrowprops=dict(arrowstyle='->', color='#555', lw=1.8))

# ── Penultimate layer ─────────────────────────────────────────────────────────
pen_x = 10.5
pen_y = 3.4

layer_box(ax, pen_x, pen_y, 1.2, 1.6, '#ffb3ba',
          'Penultimate', '6 units')

ax.text(pen_x, 6.2, 'Layer 4\n(Penultimate)', ha='center', va='center',
        fontsize=9, color='#666', style='italic')

ax.annotate('', xy=(pen_x - 0.6, pen_y), xytext=(cen_x + 0.65, cen_y),
            arrowprops=dict(arrowstyle='->', color='#555', lw=1.8))

# ── Output layer ──────────────────────────────────────────────────────────────
out_x = 13.5
out_y = 3.4

layer_box(ax, out_x, out_y, 1.3, 3.0, '#c9c9ff',
          'Output', '24 units\n(person 2\nprobabilities)')

ax.text(out_x, 6.2, 'Layer 5\n(Output)', ha='center', va='center',
        fontsize=9, color='#666', style='italic')

ax.annotate('', xy=(out_x - 0.65, out_y), xytext=(pen_x + 0.6, pen_y),
            arrowprops=dict(arrowstyle='->', color='#555', lw=1.8))

# ── Sigmoid annotation ────────────────────────────────────────────────────────
for x in [emb_x, cen_x, pen_x, out_x]:
    ax.text(x, 0.2, 'sigmoid', ha='center', va='center',
            fontsize=7.5, color='#888', style='italic')

# ── Title ─────────────────────────────────────────────────────────────────────
ax.set_title(
    'Network Architecture — Hinton (1986)\n'
    r'Input: person$_1$ (24) + relation (12)  $\rightarrow$  '
    '6-dim embeddings  $\\rightarrow$  12 central  '
    r'$\rightarrow$  6 penultimate  $\rightarrow$  24 output (person$_2$)',
    fontsize=11, pad=10)

plt.tight_layout()
plt.savefig('outputs/architecture.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved -> outputs/architecture.png")
