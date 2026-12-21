"""Figures for the README. All inputs are computed by analysis.py."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import StrMethodFormatter
import numpy as np

INK = "#162F44"
TEAL = "#007E76"
RUST = "#BF511E"
BLUE = "#415FA8"
MUTED = "#536B7D"
GROUPS = {"Adelie": (BLUE, "o"), "Chinstrap": (RUST, "^"), "Gentoo": (TEAL, "s")}
LABELS = ["Adélie", "Chinstrap", "Gentoo"]
plt.rcParams.update({"font.size": 11, "axes.labelcolor": INK, "text.color": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": "#BBCBD0",
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.labelpad": 7, "xtick.major.size": 0, "ytick.major.size": 0})


def panels(left, right, widths=(1.15, 1)):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.25), width_ratios=widths)
    fig.subplots_adjust(left=.085, right=.98, bottom=.22, top=.86, wspace=.37)
    for ax, title in zip(axes, [left, right]):
        ax.set_title(title, fontsize=14, fontweight="bold", loc="left", pad=15)
        ax.set_axisbelow(True)
        ax.grid(color="#E3EBEE", lw=.8)
        ax.tick_params(pad=6)
    return fig, *axes


def export(fig, dest):
    keys = [Line2D([], [], linestyle="", marker=m, color=c, markersize=8)
            for c, m in GROUPS.values()]
    fig.legend(keys, LABELS, loc="lower center", ncol=3, frameon=False,
               handletextpad=.3, columnspacing=2, bbox_to_anchor=(.5, .005))
    fig.savefig(dest, dpi=175, facecolor="white")
    plt.close(fig)


def points(ax, data, x, y, trends=False):
    for species, (color, marker) in GROUPS.items():
        subset = data.species == species
        a, b = x[subset], y[subset]
        ax.scatter(a, b, color=color, marker=marker, alpha=.72, s=37,
                   edgecolors="white", linewidths=.45)
        if trends:
            xx = np.array([a.min(), a.max()])
            ax.plot(xx, np.polyval(np.polyfit(a, b, 1), xx), color=color, lw=2)


def grid(ax, values, names, count=False):
    ax.grid(False)
    cmap = LinearSegmentedColormap.from_list("scale", [RUST, "#F3F7F9", TEAL])
    normalized = values / values.sum(axis=1, keepdims=True) if count else values
    ax.imshow(normalized, cmap=cmap, vmin=-1, vmax=1, aspect="auto")
    ticks = np.arange(len(names))
    ax.set_xticks(ticks, names)
    ax.set_yticks(ticks, names)
    ax.spines[:].set_visible(False)
    for (i, j), val in np.ndenumerate(values):
        label = str(val) if count else f"{val:.2f}".replace("-", "−")
        ax.text(j, i, label, ha="center", va="center", fontsize=15 if count else 12,
                color="white" if abs(normalized[i, j]) > .72 else INK, weight="bold")


def draw(data, pcs, spectrum, lds, matrix, errors, out):
    fig, ax, right = panels("Flipper length and body mass", "Pearson correlations")
    points(ax, data, data.flipper_length_mm, data.body_mass_g, True)
    ax.set(xlabel="Flipper length (mm)", ylabel="Body mass (g)")
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    names = ["Bill length", "Bill depth", "Flipper", "Mass"]
    grid(right, data[["bill_length_mm", "bill_depth_mm", "flipper_length_mm",
                      "body_mass_g"]].corr().values, names)
    export(fig, out / "measurements.png")

    fig, ax, right = panels("PCA scores for all 342 birds", "Observed and shuffled eigenvalues")
    points(ax, data, pcs.PC1, pcs.PC2)
    ax.set(xlabel=f"PC1  ({spectrum.share.iloc[0]:.1%} of variance)",
           ylabel=f"PC2  ({spectrum.share.iloc[1]:.1%})")
    ticks = np.arange(1, 5)
    right.plot(ticks, spectrum.eigenvalue, "o-", color=INK, lw=2, ms=8, label="Observed")
    right.plot(ticks, spectrum.null95, "o--", color=RUST, lw=1.6,
               label="Shuffled data, 95th percentile")
    for pos, val in zip(ticks, spectrum.eigenvalue):
        right.text(pos + (.23 if pos == 2 else 0), val+.13, f"{val:.2f}",
                   ha="center", weight="bold")
    right.set(xticks=ticks, xticklabels=spectrum.index, ylim=(0, 3.2),
              xlim=(.7, 4.3), ylabel="Eigenvalue", xlabel="Principal component")
    right.legend(frameon=False, loc="upper right", fontsize=10)
    export(fig, out / "pca.png")

    fig, ax, right = panels("2009 birds on the two LDA axes", "2009 classification counts")
    test = data.loc[data.year == 2009]
    points(ax, test, lds.loc[test.index].LD1, lds.loc[test.index].LD2)
    ax.scatter(lds.loc[errors].LD1, lds.loc[errors].LD2, s=155, facecolors="none",
               linewidth=1.6, edgecolors=INK, zorder=5)
    ax.set(xlabel="First discriminant (LD1)", ylabel="Second discriminant (LD2)")
    grid(right, matrix.values, LABELS, count=True)
    right.set(xlabel="Predicted species", ylabel="Observed species")
    export(fig, out / "lda.png")
