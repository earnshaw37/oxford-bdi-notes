"""Render the public figures from saved JSON, without running experiments."""

from io import BytesIO
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, TwoSlopeNorm
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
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
    """Use the same physical margins, type and row spacing in all plates."""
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


def matrix(panel, rect, values, names, columns, *, rates=False, previous=None):
    """Shade negative R² and false positives orange. Cap negative R² shading at −1."""
    ax = panel.add_axes(rect)
    cmap = LinearSegmentedColormap.from_list("score", ["#F2BE93", "#F6F8FA", "#80BEDD"])
    shades = np.array(values)
    if rates:
        shades[:, 0] *= -1  # Coherent FPR is the only false-positive column.
    ax.imshow(shades, cmap=cmap, norm=TwoSlopeNorm(0, -1, 1), aspect="auto",
              interpolation="nearest")
    ax.set_xticks(range(len(columns)), columns, fontweight="bold", fontsize=9.5 if rates else 10)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(names)), names, fontsize=10.5 if rates else 11)
    ax.tick_params(pad=7)
    ax.spines[:].set_visible(False)
    for i, line in enumerate(values):
        if i:
            ax.axhline(i - .5, color="white", lw=4 if i == 2 and not rates else 1)
        for j, value in enumerate(line):
            if previous is not None:
                text = f"{previous[i][j]:.0%} → {value:.0%}"
            elif rates:
                text = f"{value:.0%}" if value in (0, 1) else f"{value:.1%}"
            else:
                text = number(value, signed=True)
            ax.text(j, i, text, ha="center", va="center", fontsize=10 if previous is not None else 11,
                    weight="bold" if rates or i == 2 else "normal")
    for j in range(1, len(columns)):
        ax.axvline(j - .5, color="white", lw=4 if j == 2 and not rates else 1)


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


def gi_panel(panel, lines, validation):
    hosts = ("K562", "Jurkat")
    halves = validation["cell_lines"]
    values = [[], [], []]
    label(panel, .035, .811, "Top 1% by residual", bold=True, size=12)
    label(panel, .035, .764, "Select → score", color=MUTED, bold=True, size=10.5)
    for x, host in zip((.515, .815), hosts):
        label(panel, x, .811, host, align="center", bold=True, size=12)
        tails = lines[host]["prediction"]["pair_disjoint"]["replicate_selected_tails"]
        for i, key in enumerate(("rep1_select_rep2_score", "rep2_select_rep1_score")):
            tail = tails[key]["top_1pct"]
            values[i].extend([tail["selecting_replicate"]["r2"], tail["mlp"]["r2"]])
        tail = halves[host]["prediction"]["pair_disjoint"]["S1_to_S2"]["top_1pct"]
        values[2].extend([tail["source_double"]["r2"], tail["mlp"]["r2"]])
    matrix(panel, [.365, .584, .6, .156], values,
           ["Shared guides  ·  R1 → R2", "Shared guides  ·  R2 → R1", "Disjoint guides  ·  S1 → S2"],
           ["Source R²", "MLP R²"] * 2)
    label(panel, .035, .546, "Source R² uses the observed double knockdown. MLP R² uses single knockdowns.",
          color=MUTED, size=10.5)
    rule(panel, .51)

    label(panel, .035, .466, "Directed rescues", bold=True, size=12)
    label(panel, .435, .466, "Full screen", align="center", bold=True, size=11.5)
    label(panel, .78, .466, "S1 → S2   ·   strict / testable", align="center", bold=True, size=11.5)
    cols = [.355, .515, .695, .865]
    thresholds = ("0.05", "0.10")
    row(panel, .419, "Minimum gain", cols, [f"+{t}" for t in thresholds] * 2,
        header=True, size=10.5)
    rule(panel, .391)
    for y, host in zip((.356, .308), hosts):
        full = lines[host]["rescue"]["thresholds"]
        calls = [halves[host]["rescue"][t]["S1_to_S2"] for t in thresholds]
        row(panel, y, host, cols, [full[t]["directed"] for t in thresholds] +
            [f"{c['strict']:,}/{c['testable']:,}" for c in calls], colors=[INK, INK, ORANGE, ORANGE])
    rule(panel, .272)

    context = validation["host_context"]
    readouts = ["sgRNA", "Triple", "Barcode"]
    n = context["sgRNA"]["all_shared"]["n"]
    label(panel, .035, .229, f"Interaction penetrance across readouts   ·   {n:,} matched pairs",
          bold=True, size=12)
    cols = [.365, .615, .865]
    row(panel, .183, "Cell line", cols, readouts, header=True, size=10.5)
    rule(panel, .157)
    for y, host in zip((.125, .081), hosts):
        counts = [context[r]["thresholds"]["0.10"]["strong_in_host"][host] for r in readouts]
        row(panel, y, host, cols, [f"{k:,}  ({k/n:.2%})" for k in counts])
    label(panel, .035, .036, "Both replicates must have same-sign quadratic residuals of magnitude ≥ 0.10.",
          color=MUTED, size=10.5)


def energy_and_gi(energy, gi, validation):
    fig, a, b = panels(
        ("Resource limits and hidden history", "Synthetic cell   ·   Finite pool versus unconstrained supply (free)"),
        ("Human CRISPRi pairs   ·   GSE116198", "Pair-disjoint R²   ·   Tails ranked by absolute quadratic residual"))
    energy_panel(a, energy)
    gi_panel(b, gi["cell_lines"], validation)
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


def benchmark_panel(panel, data, live, live_v2):
    auditors = {
        "coherence_single_agent": "Single-agent coherence",
        "symmetric_verbal_consensus": "Verbal consensus",
        "adversarial_verbal_skeptic": "Verbal skeptic",
        "in_distribution_metric_critic": "In-distribution critic",
        "restricted_probe_auditor": "Familiar probes",
        "counterfactual_probe_auditor": "Counterfactual probes",
    }
    protocols = {
        "verbal_only": "Verbal only",
        "verbal_rebuttal": "Verbal rebuttal",
        "familiar_obs_only": "Familiar observations",
        "counterfactual_obs_only": "Counterfactual observations",
    }
    metrics = ["coherent_misattribution_fpr", "true_mechanism_tpr", "accuracy"]
    columns = ["Coherent FPR", "True TPR", "Accuracy"]

    def rates(record):
        if record["random_decoy_fpr"] != 0:
            raise ValueError("The shared footnote requires zero random decoy FPR in every row.")
        return [record[m] for m in metrics]

    label(panel, .035, .810, f"Local deterministic proxies (v{data['benchmark_version']})",
          bold=True, size=9.5)
    values = [rates(data["auditors"][k]) for k in auditors]
    matrix(panel, [.455, .577, .510, .210], values, list(auditors.values()), columns, rates=True)
    rule(panel, .56)
    versions = f"v{live['benchmark_version']} → v{live_v2['benchmark_version']}"
    label(panel, .035, .527, f"Live DeepSeek protocols ({versions})", bold=True, size=9.5)
    v1, v2 = [[rates(run["protocols"][k]["metrics"]) for k in protocols]
              for run in (live, live_v2)]
    matrix(panel, [.455, .352, .510, .152], v2, list(protocols.values()), columns,
           rates=True, previous=v1)
    label(panel, .035, .327, "Random decoy FPR was 0% across all protocols in both versions. "
          f"Lower table colors show v{live_v2['benchmark_version']}.", size=9.5, color=MUTED)
    rule(panel, .303)
    curve = data["probe_sensitivity"]["curve"]
    for x, metric, title in zip((.095, .58), metrics[:2], ("Coherent FPR", "True mechanism TPR")):
        ax = panel.add_axes([x, .134, .365, .108])
        for budget, color, marker in [(2, BLUE, "o"), (3, ORANGE, "s"), (4, TEAL, "^")]:
            rows = [r for r in curve if r["probes_per_case"] == budget]
            ax.plot([r["reliability"] for r in rows], [r[metric] for r in rows],
                    marker=marker, color=color, ms=5, label=f"{budget} probes")
        ax.set(xlim=(.48, 1.02), ylim=(-.05, 1.05), yticks=[0, .5, 1],
               xlabel="Simulated probe reliability", xticks=[.5, .6, .7, .8, .9, 1])
        ax.set_title(title, fontsize=11, weight="bold", pad=8)
        ax.grid(axis="y")
    panel.legend(*ax.get_legend_handles_labels(), ncol=3, loc="center", bbox_to_anchor=(.51, .034))


def rebuttal_and_audit(audit, benchmark, live, live_v2):
    debate = audit["debate"]
    rounds = debate["adversarial_skepticism"]["T"]
    fig, a, b = panels(
        ("Gaussian debate and the ROC curve", f"{rounds} rounds   ·   Verbal skepticism and independent counterfactual evidence"),
        ("Frozen structured audit", f"{benchmark['n_cases']} authored cases per version   ·   "
         f"{benchmark['class_counts']['cross_scale_true_mechanism']} per class   ·   Blinding was self-reported"))
    debate_panel(a, debate)
    benchmark_panel(b, benchmark, live, live_v2)
    return fig


def propagation_panel(panel, phase, noise):
    colors = {"recovery": "#ACD8E8", "pinned": "#3D5874", "runaway": "#E78441"}
    codes = {key: i for i, key in enumerate(colors)}
    values = [[codes[cell["phase"]] for cell in line] for line in phase["grid"]]
    ax = panel.add_axes([.137, .548, .52, .271])
    # Cell centres are the sampled pulse and coupling values, in increasing order.
    ax.pcolormesh(phase["loads"], phase["couplings"], values, shading="nearest",
                  cmap=ListedColormap(list(colors.values())), vmin=-.5, vmax=2.5,
                  edgecolors="white", linewidth=.45)
    for axis, samples, count in [(ax.xaxis, phase["loads"], 8), (ax.yaxis, phase["couplings"], 5)]:
        indices = np.linspace(0, len(samples) - 1, min(count, len(samples))).round().astype(int)
        axis.set_ticks([samples[i] for i in indices])
    ax.tick_params(axis="x", pad=7)
    ax.spines[:].set_visible(False)
    ax.set(xlabel="Edge pulse", ylabel="Coupling")
    handles = [Patch(facecolor=color, label=name.title()) for name, color in colors.items()]
    ax.legend(handles=handles, loc="center left", bbox_to_anchor=(1.04, .5),
              labelspacing=1, handlelength=1.6, handleheight=1.2)
    rule(panel, .445)
    label(panel, .035, .396, "Noise-induced nucleation", size=12.5, bold=True)
    label(panel, .965, .396, f"{noise['trials']:,} trials per condition", align="right", color=MUTED)
    ax = panel.add_axes([.137, .1, .52, .237])
    curve = noise["curve"]
    sigmas = [r["sigma_micro"] for r in curve]
    for key, color in (("near", BLUE), ("far", ORANGE)):
        bounds = np.array([r[key + "_interval_95"] for r in curve])
        ax.fill_between(sigmas, *bounds.T, color=color, alpha=.13, linewidth=0)
    ax.plot(sigmas, [r["near"] for r in curve], "-o", color=BLUE, label="Near threshold",
            ms=8, mfc="white", mew=1.8)
    ax.plot(sigmas, [r["far"] for r in curve], "--D", color=ORANGE, label="Far below threshold", ms=4.5)
    ax.set(xlabel="Microscopic noise, σ", ylabel="Runaway probability",
           ylim=(-.065, 1.065), yticks=[0, .25, .5, .75, 1])
    ax.grid(axis="y")
    ax.legend(loc="center left", bbox_to_anchor=(1.03, .5), labelspacing=1)
    label(panel, .699, .121, "95% Wilson bands", size=10, color=MUTED)


def scale_panel(panel, auc, bits, disorder):
    scales = {"single_cell": "Single cell", "bulk": "Bulk mean", "interface": "Spatial interface"}
    label(panel, .035, .795, "Readout", bold=True)
    for i, name in enumerate(scales.values()):
        label(panel, .035, .687 - .097*i, name)
    for x, metric, title, color, limit in [
            (.281, auc, "ROC AUC", BLUE, 1),
            (.64, bits, "Effective information (bits)", TEAL, max(1, np.ceil(max(bits.values()))))]:
        label(panel, x + .146, .795, title, bold=True, align="center", color=color)
        ax = panel.add_axes([x, .4445, .196, .291])
        ax.set(xlim=(0, limit), xticks=[0, limit/2, limit], ylim=(2.5, -.5), yticks=[])
        ax.grid(axis="x")
        if metric is auc:
            ax.axvline(.5, color=MUTED, ls="--", lw=1.2, zorder=3)
        values = [metric[k] for k in scales]
        ax.barh(range(3), values, height=.38, color=color)
        for i, value in enumerate(values):
            label(panel, x + .265, .687 - .097*i, number(value), align="center")
    rule(panel, .736)
    rule(panel, .366)

    label(panel, .035, .313, "Quenched disorder and front propagation", size=12.5, bold=True)
    cols = [.726, .9]
    row(panel, .251, "High-stress fraction", cols, ["○  Initial", "◆  Final"],
        header=True, colors=[BLUE, ORANGE])
    ax = panel.add_axes([.25, .094, .37, .128])
    ax.set(xlim=(-.06, 1.06), xticks=[0, .25, .5, .75, 1], yticks=[], ylim=(1.5, -.5))
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x")
    initial = disorder["initial_high_fraction"]
    for i, (key, name) in enumerate([("blocked", "Blocked front"), ("open", "Open path")]):
        final = disorder[f"{key}_final_fraction"]
        ax.plot([initial, final], [i, i], color="#9BB0BF", lw=3)
        ax.plot(initial, i, "o", ms=11, color=BLUE, mfc="white", mew=2)
        ax.plot(final, i, "D", ms=6, color=ORANGE)
        row(panel, .19 - .064*i, name, cols, [number(initial), number(final)], colors=[BLUE, ORANGE])
    label(panel, .035, .032, "Same pulse and initial high fraction. Only the layout of reserve patches changes.",
          size=10.5, color=MUTED)


def multiscale_emergence(data):
    fig, a, b = panels(
        ("Stress propagation on a lattice", "Synthetic phase diagram   ·   Outcome after an edge pulse"),
        ("Coarse-graining and its limits", "Early warning of runaway   ·   The dashed line marks chance (AUC = 0.5)"))
    propagation_panel(a, data["phase_diagram"], data["noise_nucleation"])
    scale_panel(b, data["early_warning"]["auc"], data["effective_information"]["bits"],
                data["quenched_disorder"])
    return fig


FIGURES = {
    "fig1_energy_and_gi.png": (energy_and_gi, "exp1_energy_hierarchy", "exp1_gi_confrontation",
                               "exp1_gi_validation"),
    "fig2_niche_and_deconvolution.png": (niche_and_deconvolution, "exp2_niche_toy"),
    "fig3_geo_spatial_stratification.png": (geo_spatial, "exp2_geo_confrontation"),
    "fig4_rebuttal_roc_and_audit.png": (rebuttal_and_audit, "exp3_agentic_audit",
                                         "exp3_structured_benchmark", "exp3_live_llm_eval",
                                         "exp3_v2_live_llm_eval"),
    "fig5_multiscale_emergence.png": (multiscale_emergence, "exp4_multiscale_emergence"),
}
FROZEN_FIGURES = FIGURES.keys() - {"fig4_rebuttal_roc_and_audit.png"}


def make_figures(results_dir=ROOT / "results", output_dir=ROOT / "figures"):
    """Read only published summaries. Use fixed fonts and an empty PNG text header."""
    output_dir.mkdir(exist_ok=True, parents=True)
    with matplotlib.rc_context():
        matplotlib.rcdefaults()
        matplotlib.rcParams.update(STYLE)
        for name, (draw, *inputs) in FIGURES.items():
            data = [json.loads((results_dir / f"{key}.json").read_text(encoding="utf-8"))
                    for key in inputs]
            fig = draw(*data)
            # Without pnginfo, Matplotlib adds a Software tag even for metadata={}.
            buffer = BytesIO()
            fig.savefig(buffer, format="png", dpi=200, metadata={}, pil_kwargs={"pnginfo": PngInfo()})
            fig.clear()
            path = output_dir / name
            png = buffer.getvalue()
            previous = path.read_bytes() if path.exists() else None
            if previous != png:
                if (name in FROZEN_FIGURES and previous is not None
                        and path.resolve() == (ROOT / "figures" / name).resolve()):
                    raise RuntimeError(f"Refusing to overwrite frozen {name}. "
                                       "Use a separate output_dir to inspect the new rendering.")
                path.write_bytes(png)
            print(name)


if __name__ == "__main__":
    make_figures()
