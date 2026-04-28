"""
Draw the two family trees from Figure 2 of Hinton (1986).
Saves to outputs/family_tree.png
"""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import os

os.makedirs('outputs', exist_ok=True)

# ── Layout helpers ────────────────────────────────────────────────────────────

def draw_person(ax, x, y, name, color='#d0e8f1', fontsize=8):
    ax.add_patch(mpatches.FancyBboxPatch(
        (x - 0.45, y - 0.22), 0.90, 0.44,
        boxstyle="round,pad=0.05",
        facecolor=color, edgecolor='#333', linewidth=1.2,
        transform=ax.transData, clip_on=False))
    ax.text(x, y, name, ha='center', va='center',
            fontsize=fontsize, fontweight='bold', color='#111')


def draw_couple(ax, x1, x2, y, name1, name2, color='#d0e8f1', fontsize=8):
    """Draw two boxes connected by an = sign."""
    mid = (x1 + x2) / 2
    draw_person(ax, x1, y, name1, color=color, fontsize=fontsize)
    draw_person(ax, x2, y, name2, color=color, fontsize=fontsize)
    ax.text(mid, y, '=', ha='center', va='center',
            fontsize=fontsize + 2, color='#555', fontweight='bold')


def vline(ax, x, y_top, y_bot, color='#555'):
    ax.plot([x, x], [y_top, y_bot], color=color, lw=1.4, zorder=0)


def hline(ax, x1, x2, y, color='#555'):
    ax.plot([x1, x2], [y, y], color=color, lw=1.4, zorder=0)


def bracket_children(ax, parent_x, parent_y, child_xs, child_y):
    """Drop a vertical from parent to a horizontal bar, then drop to each child."""
    mid_y = (parent_y + child_y) / 2
    vline(ax, parent_x, parent_y - 0.22, mid_y)
    hline(ax, min(child_xs), max(child_xs), mid_y)
    for cx in child_xs:
        vline(ax, cx, mid_y, child_y + 0.22)


# ── English family ────────────────────────────────────────────────────────────
#
#        Christopher = Penelope         (gen 1)
#           /              \
#   Andrew = Christine   Margaret = Arthur   (gen 2)
#   /  |  |  \               /  \
# Victoria Jennifer Colin Charlotte  (gen 3)  Victoria=James  Jennifer=Charles
#
# Simplified layout:
#   gen1  y=3
#   gen2  y=2
#   gen3  y=1

ENG_COLOR  = '#cce5ff'
ITAL_COLOR = '#d4edda'

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 8))
fig.patch.set_facecolor('#fafafa')

for ax, title, bg in [(ax1, 'English Family', ENG_COLOR),
                      (ax2, 'Italian Family', ITAL_COLOR)]:
    ax.set_facecolor('#fafafa')
    ax.set_xlim(-0.5, 10.5)
    ax.set_ylim(0.2, 4.0)
    ax.axis('off')
    ax.set_title(title, fontsize=14, fontweight='bold', pad=12)

# ── English: Generation 1 ────
draw_couple(ax1, 3.5, 5.5, 3.5,
            'Christopher', 'Penelope', color=ENG_COLOR)
# parent drop-line from midpoint 4.5 down
bracket_children(ax1, 4.5, 3.5, [2.0, 7.5], 2.5)

# ── English: Generation 2 ────
draw_couple(ax1, 1.0, 3.0, 2.5, 'Andrew', 'Christine', color=ENG_COLOR)
draw_couple(ax1, 6.5, 8.5, 2.5, 'Margaret', 'Arthur', color=ENG_COLOR)

# Andrew-Christine children at y=1.5
bracket_children(ax1, 2.0, 2.5, [0.5, 2.0, 3.5, 5.0], 1.5)

# Victoria & James
draw_person(ax1, 0.5, 1.5, 'Victoria', color=ENG_COLOR)
draw_person(ax1, 1.3, 1.5, '=', color='none')   # hack: invisible box, text only
ax1.text(1.3, 1.5, '=', ha='center', va='center', fontsize=10, color='#555', fontweight='bold')
draw_person(ax1, 2.0, 1.5, 'James', color=ENG_COLOR)

# Jennifer & Charles
draw_person(ax1, 3.5, 1.5, 'Jennifer', color=ENG_COLOR)
ax1.text(4.3, 1.5, '=', ha='center', va='center', fontsize=10, color='#555', fontweight='bold')
draw_person(ax1, 5.0, 1.5, 'Charles', color=ENG_COLOR)

# Margaret-Arthur children
bracket_children(ax1, 7.5, 2.5, [6.5, 8.5], 1.5)
draw_person(ax1, 6.5, 1.5, 'Colin', color=ENG_COLOR)
draw_person(ax1, 8.5, 1.5, 'Charlotte', color=ENG_COLOR)

# Gen label
ax1.text(0.0, 3.5, 'Gen 1', fontsize=8, color='#666', style='italic')
ax1.text(0.0, 2.5, 'Gen 2', fontsize=8, color='#666', style='italic')
ax1.text(0.0, 1.5, 'Gen 3', fontsize=8, color='#666', style='italic')

# ── Italian family ────────────────────────────────────────────────────────────
#
#        Roberto = Maria
#           /          \
#   Pierro = Francesca   Gina = Emilio
#   / | | \                /  \
# Lucia Angela Alfonso Sophia
# Lucia=Marco  Angela=Tomaso
#

draw_couple(ax2, 3.5, 5.5, 3.5, 'Roberto', 'Maria', color=ITAL_COLOR)
bracket_children(ax2, 4.5, 3.5, [2.0, 7.5], 2.5)

draw_couple(ax2, 1.0, 3.0, 2.5, 'Pierro', 'Francesca', color=ITAL_COLOR)
draw_couple(ax2, 6.5, 8.5, 2.5, 'Gina', 'Emilio', color=ITAL_COLOR)

bracket_children(ax2, 2.0, 2.5, [0.5, 2.0, 3.5, 5.0], 1.5)

draw_person(ax2, 0.5, 1.5, 'Lucia', color=ITAL_COLOR)
ax2.text(1.3, 1.5, '=', ha='center', va='center', fontsize=10, color='#555', fontweight='bold')
draw_person(ax2, 2.0, 1.5, 'Marco', color=ITAL_COLOR)

draw_person(ax2, 3.5, 1.5, 'Angela', color=ITAL_COLOR)
ax2.text(4.3, 1.5, '=', ha='center', va='center', fontsize=10, color='#555', fontweight='bold')
draw_person(ax2, 5.0, 1.5, 'Tomaso', color=ITAL_COLOR)

bracket_children(ax2, 7.5, 2.5, [6.5, 8.5], 1.5)
draw_person(ax2, 6.5, 1.5, 'Alfonso', color=ITAL_COLOR)
draw_person(ax2, 8.5, 1.5, 'Sophia', color=ITAL_COLOR)

ax2.text(0.0, 3.5, 'Gen 1', fontsize=8, color='#666', style='italic')
ax2.text(0.0, 2.5, 'Gen 2', fontsize=8, color='#666', style='italic')
ax2.text(0.0, 1.5, 'Gen 3', fontsize=8, color='#666', style='italic')

# ── Legend & title ────────────────────────────────────────────────────────────
fig.suptitle(
    'Figure 2 — Two Isomorphic Family Trees  (Hinton, 1986)\n'
    'Boxes = people   Lines = parent-child   = indicates married couple',
    fontsize=12, y=0.97)

legend_patches = [
    mpatches.Patch(facecolor=ENG_COLOR, edgecolor='#333', label='English family'),
    mpatches.Patch(facecolor=ITAL_COLOR, edgecolor='#333', label='Italian family'),
]
fig.legend(handles=legend_patches, loc='lower center',
           ncol=2, fontsize=10, framealpha=0.8,
           bbox_to_anchor=(0.5, 0.01))

plt.tight_layout(rect=[0, 0.05, 1, 0.95])
plt.savefig('outputs/family_tree.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved -> outputs/family_tree.png")
