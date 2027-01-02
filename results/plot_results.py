"""Draw the charts of the report from results/rules.txt, batch.txt and blocks.txt.

Usage: python3 scripts/plot_results.py   (from the project root, needs matplotlib)

Each chart has two panels with the same scale: linear search and tuple space search.
A method has the same color in both. Every value is the median of the runs in the file.
"""
import re
from collections import defaultdict
from statistics import median

import matplotlib
matplotlib.use("Agg")  # no window needed
import matplotlib.pyplot as plt

# (label, name with linear search, name with TSS, color, line style, marker)
# naive and pinned are often equal: pinned is dashed, so both stay visible
METHODS = [
    ("CPU single", "cpu-single", "cpu-tss-single", "#257de0", "-", "o"),
    ("CPU parallel", "cpu-parallel", "cpu-tss-parallel", "#6a4ce2", "-", "s"),
    ("GPU naive", "gpu-naive", "gpu-tss-naive", "#f2a600", "-", "o"),
    ("GPU pinned", "gpu-pinned", "gpu-tss-pinned", "#191919", "--", ""),
    ("GPU constant", "gpu-constant", "gpu-tss-constant", "#00b894", "-", "^"),
    ("GPU streams", "gpu-streams", "gpu-tss-streams", "#ec4647", "-", "D"),
]
GPU = METHODS[2:]
RULES, PACKETS, THREADS = 1, 2, 3  # position in the line "1024 rules, 1048576 packets ..."


def read(path, by):
    """Return {version: {x: median total time}}, where x is the value that changes in the file."""
    runs = defaultdict(lambda: defaultdict(list))
    for line in open(path):
        header = re.match(r"(\d+) rules, (\d+) packets .*, (\d+) threads", line)
        if header:
            x = int(header.group(by))
        elif re.match(r"[cg]pu-", line) and "not available" not in line:
            columns = line.split()  # version, copy in, kernel, copy out, total, ...
            runs[columns[0]][x].append(float(columns[4]))
    return {name: {x: median(t) for x, t in points.items()} for name, points in runs.items()}


def chart(file, title, xlabel, ylabel, data, methods, value, ticks=None, yticks=None, one=False):
    """value(version, x, naive) is the y to draw, naive is the naive version of that panel."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), sharey=True)
    for panel, ax in enumerate(axes):
        for label, *names, color, style, marker in methods:
            xs = sorted(data[names[panel]])
            naive = METHODS[2][1 + panel]
            ax.plot(xs, [value(names[panel], x, naive) for x in xs], style, label=label,
                    color=color, marker=marker, markersize=5, linewidth=2)
        if one:
            ax.axhline(1, color="grey", linewidth=1, linestyle=":")  # above it = faster
        ax.set_title(["Linear search", "Tuple space search"][panel])
        ax.set_xscale("log", base=2)
        xs = sorted(data["gpu-naive"])
        ax.set_xticks(xs, ticks or xs)
        ax.set_xlabel(xlabel)
        ax.grid(axis="y", color="#e7e7e7")
        ax.spines[["top", "right"]].set_visible(False)
    if yticks:
        ax.set_yscale("log")
        ax.set_yticks(yticks, [str(y) for y in yticks])
    else:
        ax.set_ylim(bottom=0)
    for ax in axes:
        ax.minorticks_off()
    axes[0].set_ylabel(ylabel)
    fig.suptitle(title, fontweight="bold", y=1.02)
    fig.legend(*ax.get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.5, 0),
               ncol=len(methods), frameon=False)
    fig.savefig("results/" + file, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    rules = read("results/rules.txt", RULES)
    batch = read("results/batch.txt", PACKETS)
    blocks = read("results/blocks.txt", THREADS)
    sizes = ["1k", "4k", "16k", "64k", "256k", "1M"]

    chart("rules.png", "Time to classify 1M packets", "Number of rules", "Time (ms, log scale)",
          rules, METHODS, lambda v, x, _: rules[v][x], yticks=[1, 10, 100, 1000])

    chart("speedup.png", "Speedup over CPU parallel with linear search, 1M packets",
          "Number of rules", "Times faster (log scale)", rules, METHODS,
          lambda v, x, _: rules["cpu-parallel"][x] / rules[v][x], yticks=[0.1, 1, 10, 100], one=True)

    chart("batch.png", "Throughput with 1024 rules", "Packets per batch", "Million packets/s",
          batch, METHODS, lambda v, x, _: x / batch[v][x] / 1000, sizes)

    chart("optimizations.png", "Speedup of each GPU optimization over GPU naive, 1024 rules",
          "Packets per batch", "Times faster", batch, GPU,
          lambda v, x, naive: batch[naive][x] / batch[v][x], sizes, one=True)

    chart("blocks.png", "Total time of the GPU versions, 1024 rules, 1M packets",
          "Threads per block", "Time (ms)", blocks, GPU, lambda v, x, _: blocks[v][x])


if __name__ == "__main__":
    main()