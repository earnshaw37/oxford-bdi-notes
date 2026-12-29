"""Render the four public figures from saved JSON, without running experiments."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
import numpy as np
from PIL.PngImagePlugin import PngInfo
from scipy.special import ndtr, ndtri

ROOT = Path(__file__).resolve().parents[1]
INK, MUTED, RULE = "#152D40", "#475F71", "#D0DDE4"
BLUE, ORANGE, TEAL, PURPLE = "#006FA6", "#BC5000", "#007563", "#835486"
STYLE = {
    "font.family": "DejaVu Sans", "font.size": 11, "text.color": INK,
    "axes.labelcolor": INK, "axes.edgecolor": RULE, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelsize": 10,
    "ytick.labelsize": 10, "xtick.major.size": 0, "ytick.major.size": 0,
    "grid.color": "#E1E9ED", "grid.linewidth": .8, "lines.linewidth": 2.1,
    "legend.frameon": False, "legend.fontsize": 10.5, "legend.handlelength": 2,
    "legend.handletextpad": .6, "legend.borderaxespad": 0,
}


def label(panel, x, y, text, *, color=INK, size=11, bold=False, align="left"):
    panel.text(x, y, text, fontsize=size, color=color, ha=align, va="center",
               fontweight="bold" if bold else "normal")


def rule(panel, y, left=.035, right=.965):
    panel.add_artist(Line2D([left, right], [y, y], color=RULE, lw=1,
                            transform=panel.transSubfigure))


def panels(left, right):
    """Use the same physical margins, type and row spacing in all four plates."""
    fig = Figure(figsize=(14, 7), dpi=200)
    FigureCanvasAgg(fig)
    a, b = fig.subfigures(1, 2, wspace=0)
    for panel, key, (title, subtitle) in zip((a, b), "ab", (left, right)):
        label(panel, .035, .95, key, color=BLUE, size=19, bold=True)
        label(panel, .094, .95, title, size=16, bold=True)
        label(panel, .035, .892, subtitle, color=MUTED, size=11.5)
        rule(panel, .854)
    fig.add_artist(Line2D([.5, .5], [.04, .97], color=RULE, lw=1, transform=fig.transFigure))
    return fig, a, b


def number(value, digits=3, signed=False):
    sign = "+" if signed and value > 0 else ""
    return f"{sign}{value:.{digits}f}".replace("-", "−")


def row(panel, y, name, xs, values, *, header=False, left=.035, colors=None, size=11):
    """Left-aligned stub and centered, fixed-width numeric columns."""
    label(panel, left, y, name, size=size, bold=header, color=MUTED if header else INK)
    for i, (x, value) in enumerate(zip(xs, values, strict=True)):
        color = colors[i] if colors else (MUTED if header else INK)
        label(panel, x, y, value, align="center", color=color, size=size, bold=header)


def matrix(panel, rect, values, names, columns, *, rates=False):
    """Print the numbers as well as their colors. Cap negative R² shading at −1."""
    ax = panel.add_axes(rect)
    cmap = LinearSegmentedColormap.from_list("score", ["#F2BE93", "#F6F8FA", "#80BEDD"])
    ax.imshow(values, cmap=cmap, norm=TwoSlopeNorm(0, -1, 1), aspect="auto",
              interpolation="nearest")
    ax.set_xticks(range(len(columns)), columns, fontweight="bold")
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(names)), names, fontsize=11)
    ax.tick_params(pad=7)
    ax.spines[:].set_visible(False)
    for i, line in enumerate(values):
        if i:
            ax.axhline(i - .5, color="white", lw=3 if i == 4 and not rates else 1)
        for j, value in enumerate(line):
            if rates:
                text = f"{value:.0%}" if value in (0, 1) else f"{value:.1%}"
            else:
                text = number(value)
            ax.text(j, i, text, ha="center", va="center", fontsize=11,
                    weight="bold" if rates or i in (2, 3) else "normal")
    for j in range(1, len(columns)):
        ax.axvline(j - .5, color="white", lw=4 if j == 3 else 1)


def energy_panel(panel, data):
    ax = panel.add_axes([.117, .568, .54, .251])
    for key, color, name in (("finite", BLUE, "Finite"), ("unconstrained", ORANGE, "Free")):
        rows = data["perturbations"][key]["by_disruption"]
        for metric, style in (("median", "-o"), ("q99", "--^")):
            ax.plot([r["k"] for r in rows], [r[metric] for r in rows], style, color=color,
                    ms=5, label=f"{name} · {metric}")
    ax.set(xlabel="Disrupted genes, k", ylabel="Fitness loss",
           xticks=range(11), yticks=[0, .25, .5, .75, 1], ylim=(-.04, 1.05))
    ax.grid(axis="y")
    ax.legend(loc="center left", bbox_to_anchor=(1.03, .5), labelspacing=.95)
    label(panel, .035, .424, "Outcome accuracy on held-out genotypes", size=12.5, bold=True)
    core, skew = data["held_out"]["all"], data["skewed_noisy"]
    curve = skew["noise_sweep"]
    ax = panel.add_axes([.115, .135, .36, .228])
    ax.plot([r["sigma_obs"] for r in curve], [r["dynamic_accuracy"]["all"] for r in curve],
            "-o", color=TEAL, ms=5)
    ax.set(xlabel="Early assay noise, σ", xticks=[0, .25, .5, .75, 1],
           yticks=[.92, .94, .96, .98, 1], ylim=(.915, 1.005))
    ax.grid(axis="y")
    for value, color in [(core["paired_accuracy_ceiling"], BLUE),
                         (skew["static_accuracy_ceiling"]["all"], PURPLE)]:
        ax.axhline(value, color=color, ls="--", lw=1.6)
    cols = [.751, .905]
    row(panel, .344, "Static", cols, ["Balanced", "Skewed"], header=True, left=.525,
        colors=[BLUE, PURPLE], size=10.5)
    rule(panel, .31, .525)
    for i, (name, key) in enumerate([("Logistic", "static_accuracy"), ("MLP", "mlp_accuracy"),
                                     ("Ceiling", "static_accuracy_ceiling")]):
        balanced = core["paired_accuracy_ceiling" if i == 2 else key]
        row(panel, .269 - .065*i, name, cols, [f"{balanced:.4f}", f"{skew[key]['all']:.5f}"],
            left=.525, size=10.5)
    low = skew["history_weights"]["low"]
    label(panel, .035, .036, f"Early assay at {low:.0%} low history (skew)   ·   Dashed lines mark static Bayes limits.",
          size=10.5, color=MUTED)


def gi_panel(panel, lines):
    hosts = ["K562", "Jurkat"]
    scores = [lines[h]["prediction"]["gene_disjoint"] for h in hosts]
    rows = [s[k] for s in scores for k in ("all", "top_5pct", "top_1pct")]
    keys = ["additive", "linear", "quadratic", "mlp"]
    values = [[r["models"][k]["r2"] for r in rows] for k in keys]
    values += [[r[k] for r in rows] for k in ("mean_reliability_r2", "replicate_r2")]
    for x, host in zip((.444, .791), hosts):
        label(panel, x, .809, host, align="center", bold=True, size=12.5)
    matrix(panel, [.27, .415, .695, .322], values,
           ["Additive", "Linear", "Quadratic", "MLP", "Mean reliability", "Single replicate"],
           ["All", "Top 5%", "Top 1%"] * 2)
    label(panel, .035, .37, "Reliability assumes independent errors in the two-replicate mean.",
          color=MUTED, size=10.5)
    rule(panel, .329)
    label(panel, .354, .282, "Top 1% · cross-replicate MLP R²", bold=True, align="center", size=12)
    label(panel, .783, .282, "Directed sign-flip rescues", bold=True, align="center", size=12)
    cols = [.255, .453, .696, .87]
    thresholds = sorted(lines[hosts[0]]["rescue"]["thresholds"])
    row(panel, .222, "Cell line", cols, ["R1 → R2", "R2 → R1", *(f"≥ +{t}" for t in thresholds)],
        header=True, size=10.5)
    rule(panel, .194)
    for y, host, score in zip((.153, .097), hosts, scores):
        tails = score["replicate_selected_tails"]
        rescue = lines[host]["rescue"]["thresholds"]
        row(panel, y, host, cols,
            [number(tails[k]["top_1pct"]["mlp"]["r2"], signed=True) for k in sorted(tails)] +
            [rescue[t]["directed"] for t in thresholds])
    label(panel, .035, .036, "R1 → R2 selects on the first replicate and scores on the second. Rescues require both.",
          color=MUTED, size=10)


def energy_and_gi(energy, gi):
    fig, a, b = panels(
        ("Resource limits and hidden history", "Synthetic cell   ·   Finite pool versus unconstrained supply (free)"),
        ("Human CRISPRi pairs   ·   GSE116198", "Gene-disjoint R²   ·   Tails ranked by absolute quadratic residual"))
    energy_panel(a, energy)
    gi_panel(b, gi["cell_lines"])
    return fig


def paired_plot(panel, names, headings, pairs, ticks, xlabel, *, signed=False):
    """Connect paired estimates on a common axis and align the exact labels alongside."""
    xs = [.727, .9]
    colors = [BLUE, ORANGE]
    row(panel, .797, headings[0], xs, headings[1:], header=True, colors=colors)
    ax = panel.add_axes([.218, .452, .416, .30])
    ax.set(ylim=(3.5, -.5), yticks=[], xticks=ticks, xlabel=xlabel)
    ax.set_xlim(ticks[0] - .08 * np.ptp(ticks), ticks[-1] + .08 * np.ptp(ticks))
    ax.grid(axis="x")
    ax.spines["left"].set_visible(False)
    ax.axvline(0, color=MUTED, lw=1)
    for i, (name, pair) in enumerate(zip(names, pairs, strict=True)):
        ax.plot(pair, [i, i], color="#9BB0BF", lw=3)
        ax.plot(pair[0], i, "o", ms=11, color=BLUE, mfc="white", mew=2)
        ax.plot(pair[1], i, "D", ms=6, color=ORANGE)
        row(panel, .7145 - i * .075, name, xs, [number(v, signed=signed) for v in pair],
            colors=colors)


def fit_table(panel, title, rows):
    label(panel, .035, .318, title, bold=True, size=12.5)
    xs = [.402, .625, .866]
    row(panel, .253, "Model", xs, ["Primary R²", "Transfer RMSE", "Transfer R²"],
        header=True, size=10.5)
    rule(panel, .222)
    for y, (name, data, model) in zip((.175, .111), rows):
        primary = data["id"][model]
        transfer = data["transfer"][model]
        row(panel, y, name, xs, [number(primary["r2"]), number(transfer["rmse"]),
                                 number(transfer["r2"], 2 if transfer["r2"] < 0 else 3, True)])


def niche_and_deconvolution(niche):
    a_data = niche["regimes"]["sign_aligned_mimicry"]
    b_data = niche["regimes"]["simpson_reversal"]
    sigma = niche["design"]["assay_noise_sd"]
    fig, a, b = panels(
        ("Paired interventions in a mixed biopsy", "A   Sign-aligned mimicry      /      B   Simpson reversal"),
        ("Assay error and niche deconvolution",
         f"Known niche gate N   ·   Clean adhesion versus measurement noise σ = {sigma}"))
    pairs = [(r[k]["truth_mean_delta"], r[k]["static"]["mean_delta"])
             for k in ("do_k", "do_m") for r in (a_data, b_data)]
    paired_plot(a, ["A   ·   do_k", "B   ·   do_k", "A   ·   do_m", "B   ·   do_m"],
                ["Intervention", "○  Truth", "◆  Static"], pairs, [-.1, 0, .1, .2],
                "Mean change in proliferation", signed=True)
    fit_table(a, "Bulk model under transfer", [
        ("A   Sign-aligned", a_data, "static"), ("B   Reversal", b_data, "static")])
    label(a, .035, .042, "Halve keratinocyte (K) or melanoma (M) adhesion. Transfer removes the K niche.",
          size=10.5, color=MUTED)

    weights = a_data["fitted_weights"]
    paired_plot(b, [r"$N\,g(d_K)$", "Intercept", "Burden U", r"$g(d_M)$"],
                ["Term", "○  Clean", "◆  Noisy"],
                [(weights["repair"][i], weights["noisy_repair"][i]) for i in (3, 0, 1, 2)],
                [-.1, 0, .2, .4, .6], "Fitted coefficient")
    fit_table(b, "Resolved model in both sampling regimes", [
        ("Clean assay", a_data, "repair"), ("Noisy assay", a_data, "noisy_repair")])
    label(b, .035, .042, "At transfer, N falls to zero. The fitted field term vanishes but the intercept persists.",
          size=10.5, color=MUTED)
    return fig


def single_cells(panel, sc):
    groups = ("KRT-like", "MEL-like")
    metrics = ["DES_mean_per_cell", "DES_mean_per_cell_per_10000"]
    ratios = sc["pooled"]["KRT_over_MEL_mean_ratio"]
    samples = [(key.split("_", 1)[1].replace("_rep", " r"), val)
               for key, val in sc["samples"].items()] + [("Pooled", sc["pooled"])]
    label(panel, .035, .795, "Pooled ratio of mean DES per cell", size=12.5, bold=True)
    for x, metric, name in zip((.035, .502), metrics, ("raw", "depth-normalized")):
        label(panel, x, .714, f"{ratios[metric]:.2f}×", color=BLUE, size=20, bold=True)
        label(panel, x + .167, .71, name, color=MUTED, size=11.5)
    xs = [.305, .416, .547, .682, .814, .935]
    for i, text in enumerate(["Cells", "Raw mean", "Per 10,000"]):
        label(panel, np.mean(xs[2*i:2*i+2]), .617, text, align="center", bold=True)
    row(panel, .564, "Matrix", xs, ["KRT", "MEL"] * 3, header=True, colors=[BLUE, ORANGE] * 3)
    rule(panel, .535)
    for i, (sample, tab) in enumerate(samples):
        values = []
        for metric in ("n", *metrics):
            for group in groups:
                num = tab["groups"][group][metric]
                values.append("—" if num is None else num if metric == "n" else number(num, 2))
        row(panel, .5 - .057 * i, sample, xs, values, size=10.5)
    rule(panel, .301)
    # Put both per-cell measures on separate log axes so differences are visible at both scales.
    for x, metric, ticks, title in zip((.077, .567), metrics, ([.1, .3, 1, 3], [1, 3, 10, 30]),
                                       ("Raw mean", "Depth-normalized mean")):
        ax = panel.add_axes([x, .112, .375, .094])
        ax.set(xscale="log", ylim=(-3.5, .5), yticks=[], xticks=ticks,
               xticklabels=[str(t) for t in ticks])
        ax.minorticks_off()
        ax.set_xlim(ticks[0] / 1.85, ticks[-1] * 1.7)
        ax.spines["left"].set_visible(False)
        ax.grid(axis="x")
        for i, (_, tab) in enumerate(samples[:-1]):
            for group, marker, color in zip(groups, "os", [BLUE, ORANGE]):
                mean = tab["groups"][group][metric]
                if mean is not None:
                    ax.plot(mean, -i, marker, color=color, ms=6, clip_on=False)
        ax.set_title(title + " (log)", fontsize=10, color=MUTED)
    label(panel, .035, .032, "●  KRT-like", color=BLUE, size=10.5)
    label(panel, .174, .032, "■  MEL-like", color=ORANGE, size=10.5)
    label(panel, .324, .032, "Matrix order as above. SKCMHs0 has no KRT-like cells.",
          color=MUTED, size=10.5)


def spatial_regions(panel, sp):
    strata = sp["strata"]
    rows = [("All ROIs", sp["pooled"]), ("KRT-rich", strata["KRT-rich"]),
            ("MEL-rich", strata["MEL-rich"]), ("Interface", strata["interface"]),
            ("Low signal", strata["low_signal"]),
            ("Combined", sp["mixed_combined"])]
    label(panel, .035, .796, "Region", bold=True)
    label(panel, .247, .796, "n", bold=True, align="center")
    for i, (name, data) in enumerate(rows):
        row(panel, .716 - i * .068, name, [.247], [data["n"]])
    for x, key, title, color in ((.303, "DES_KRT_rho", "DES–KRT", BLUE),
                                 (.653, "DES_PROL_rho", "DES–PROL", ORANGE)):
        label(panel, x + .145, .796, title, bold=True, align="center", color=color)
        ax = panel.add_axes([x, .342, .19, .408])
        ax.set(xlim=(-1, 1), ylim=(5.5, -.5), xticks=[-1, 0, 1], yticks=[])
        ax.spines["left"].set_visible(False)
        ax.axvline(0, lw=1, color=MUTED)
        values = [r[key] for _, r in rows]
        ax.barh(range(len(rows)), values, height=.38, color=color)
        for i, value in enumerate(values):
            label(panel, x + .26, .716 - i * .068, number(value, signed=True), align="center")
    rule(panel, .75)
    rule(panel, .41)
    label(panel, .035, .253, "Combined pools interface and low-signal ROIs. The positive DES–PROL",
          color=MUTED)
    label(panel, .035, .212, "correlation disappears when the interface is examined separately.", color=MUTED)
    rule(panel, .174)
    near = sp["nearest"]
    label(panel, .035, .122, f"Nearest KRT → MEL   ·   {near['n_pairs']} pairs", size=12.5, bold=True)
    blocked = near["blocked"]
    label(panel, .035, .056, f"Pooled ρ = {number(near['pooled_rho'])}      "
          f"Within-cluster r = {number(blocked['within_cluster_rank_correlation'], signed=True)}      "
          f"Exact p = {number(blocked['exact_two_sided_p'])}")


def geo_spatial(geo):
    cells, sp = geo["GSE291160"], geo["GSE291159"]
    fig, a, b = panels(
        ("Single-cell DES enrichment", f"GSE291160   ·   {cells['pooled']['n_cells']:,} cells   ·   KRT-like relative to MEL-like"),
        ("GeoMx regions and spatial pairing", "GSE291159   ·   Spearman ρ across regions of interest (ROIs)"))
    single_cells(a, cells)
    spatial_regions(b, sp)
    return fig


def debate_panel(panel, debate):
    skeptic = debate["adversarial_skepticism"]
    oracle = debate["counterfactual_oracle"]
    grid = [r for r in oracle["grid"] if r["T"] == skeptic["T"]]
    tau = oracle["tau_order"][-1]
    ax = panel.add_axes([.122, .49, .497, .328])
    ax.plot([0, 1], [0, 1], "--", color="#95A9B6", lw=1.3)
    # Equal-variance Gaussian ROC. Recover the standardized separation from
    # the saved operating point at zero offset, then vary the common threshold.
    z = np.linspace(-7, 7, 500)
    for r, index, color, style in [(grid[-1], -1, TEAL, "-"), (grid[-1], 0, BLUE, "-"),
                                    (grid[0], 0, ORANGE, "--")]:
        _, fpr, tpr = r["acceptance"][index]
        separation = ndtri(tpr) - ndtri(fpr)
        name = f"Oracle, τ = {tau:.1f}" if index else "Verbal only"
        ax.plot(ndtr(z), ndtr(z + separation), style, color=color,
                label=f"{name}\nρ = {r['rho']:g}")
        if index:
            ax.plot(fpr, tpr, "D", color=color, ms=7)
        else:
            dots = [c for c in skeptic["curve"] if c["rho"] == r["rho"]]
            ax.plot([c["coherent_decoy_fpr"] for c in dots],
                    [c["true_cross_scale_tpr"] for c in dots], "o", ms=4.5, color=color)
    ax.set(xlim=(-.025, 1.025), ylim=(-.035, 1.035), xlabel="Coherent decoy FPR",
           ylabel="True mechanism TPR", yticks=[0, .25, .5, .75, 1])
    ax.grid()
    ax.legend(loc="center left", bbox_to_anchor=(1.02, .51), labelspacing=1)
    label(panel, .035, .373, "Dots show the skepticism sweep (δ ≥ 0). The diamond marks the oracle at δ = 0.",
          size=10.5, color=MUTED)
    rule(panel, .328)
    label(panel, .035, .282, "Critical oracle precision", size=12.5, bold=True)
    label(panel, .965, .282, "Both FPRs ≤ 10% and TPR ≥ 90%", align="right", color=MUTED)
    ax = panel.add_axes([.122, .105, .798, .126])
    ax.plot([r["rho"] for r in grid], [r["tau_c"] for r in grid], "-o", color=TEAL, ms=6)
    for r, offset in ((grid[0], (4, 8)), (grid[-1], (-22, -18))):
        ax.annotate(number(r["tau_c"]), (r["rho"], r["tau_c"]), xytext=offset,
                    textcoords="offset points", color=TEAL, weight="bold")
    ax.set(xlabel="Vote correlation, ρ", ylabel=r"$\tau_c$", xticks=[0, .25, .5, .75, .98],
           yticks=[2.6, 2.8, 3], ylim=(2.53, 3.15))
    ax.grid(axis="y")


def benchmark_panel(panel, data):
    auditors = {
        "coherence_single_agent": "Single-agent coherence",
        "symmetric_verbal_consensus": "Verbal consensus",
        "adversarial_verbal_skeptic": "Verbal skeptic",
        "in_distribution_metric_critic": "In-distribution critic",
        "restricted_probe_auditor": "Familiar probes",
        "counterfactual_probe_auditor": "Counterfactual probes",
    }
    metrics = ["random_decoy_fpr", "coherent_misattribution_fpr", "true_mechanism_tpr"]
    values = [[data["auditors"][k][m] for m in metrics] for k in auditors]
    matrix(panel, [.353, .504, .612, .266], values, list(auditors.values()),
           ["Random FPR", "Coherent FPR", "True TPR"], rates=True)
    auc = data["verbal_roc"]["auc_true_vs_coherent"]
    label(panel, .035, .459, f"Verbal AUC = {auc:g}    ·    Every coherent misattribution outranks every true mechanism.",
          size=10.5, color=MUTED)
    rule(panel, .417)
    curve = data["probe_sensitivity"]["curve"]
    for x, metric, title in zip((.095, .58), metrics[1:], ("Coherent FPR", "True mechanism TPR")):
        ax = panel.add_axes([x, .167, .365, .175])
        for budget, color, marker in [(2, BLUE, "o"), (3, ORANGE, "s"), (4, TEAL, "^")]:
            rows = [r for r in curve if r["probes_per_case"] == budget]
            ax.plot([r["reliability"] for r in rows], [r[metric] for r in rows],
                    marker=marker, color=color, ms=5, label=f"{budget} probes")
        ax.set(xlim=(.48, 1.02), ylim=(-.05, 1.05), yticks=[0, .5, 1], xlabel="Probe reliability",
               xticks=[.5, .6, .7, .8, .9, 1])
        ax.set_title(title, fontsize=11, weight="bold", pad=9)
        ax.grid(axis="y")
    panel.legend(*ax.get_legend_handles_labels(), ncol=3, loc="center", bbox_to_anchor=(.51, .034))


def rebuttal_and_audit(audit, benchmark):
    debate = audit["debate"]
    rounds = debate["adversarial_skepticism"]["T"]
    fig, a, b = panels(
        ("Gaussian debate and the ROC curve", f"{rounds} rounds   ·   Verbal skepticism and independent counterfactual evidence"),
        ("Frozen structured audit", f"{benchmark['n_cases']} authored cases   ·   {benchmark['evaluation_mode']}"))
    debate_panel(a, debate)
    benchmark_panel(b, benchmark)
    return fig


FIGURES = {
    "fig1_energy_and_gi.png": (energy_and_gi, "exp1_energy_hierarchy", "exp1_gi_confrontation"),
    "fig2_niche_and_deconvolution.png": (niche_and_deconvolution, "exp2_niche_toy"),
    "fig3_geo_spatial_stratification.png": (geo_spatial, "exp2_geo_confrontation"),
    "fig4_rebuttal_roc_and_audit.png": (rebuttal_and_audit, "exp3_agentic_audit",
                                         "exp3_structured_benchmark"),
}


def make_figures(results_dir=ROOT / "results", output_dir=ROOT / "figures"):
    """Read only the six published summaries. Use fixed fonts and an empty PNG text header."""
    output_dir.mkdir(exist_ok=True, parents=True)
    with matplotlib.rc_context():
        matplotlib.rcdefaults()
        matplotlib.rcParams.update(STYLE)
        for name, (draw, *inputs) in FIGURES.items():
            data = [json.loads((results_dir / f"{key}.json").read_text(encoding="utf-8"))
                    for key in inputs]
            fig = draw(*data)
            # Without pnginfo, Matplotlib adds a Software tag even for metadata={}.
            fig.savefig(output_dir / name, dpi=200, metadata={}, pil_kwargs={"pnginfo": PngInfo()})
            fig.clear()
            print(name)


if __name__ == "__main__":
    make_figures()
