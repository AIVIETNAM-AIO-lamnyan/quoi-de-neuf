"""Plot frozen test predictions. Run with python -m src.analyze.visual_cluster_3d."""

import numpy as np
from matplotlib.ticker import MaxNLocator

from src.analyze.visual_cluster_2d import GRID, MUTED, run


def draw_3d(fig, coords, colors, sizes):
    ax = fig.add_axes([0.02, 0.093, 0.60, 0.733], projection="3d")
    ax.view_init(elev=23, azim=-53)
    ax.set_proj_type("ortho")
    ax.set_box_aspect(np.ptp(coords, axis=0), zoom=1.03)
    for i, axis in enumerate((ax.xaxis, ax.yaxis, ax.zaxis), start=1):
        axis.set_major_locator(MaxNLocator(nbins=4))
        axis.set_pane_color((0.965, 0.978, 0.99, 1))
        axis.line.set_color(GRID)
        axis.set_label_text(f"t-SNE {i}", color=MUTED)
    ax.tick_params(colors=MUTED, labelsize=9, pad=1)
    ax.scatter(*coords.T, s=sizes, c=colors, edgecolors="white", linewidths=0.8,
               depthshade=False, alpha=0.9)


if __name__ == "__main__":
    run(3, draw_3d)
