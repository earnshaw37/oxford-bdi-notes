# Energy, hierarchy and observability

## From genotype to state

DCell organized a visible neural network (VNN) around a hierarchy of cellular subsystems. The Multimodal Cell Map integrated interaction and imaging evidence to resolve molecular assemblies. MutationProjector mapped tumor mutations to pathway states for treatment-response prediction. These studies motivate a question about the inputs to a model. Which histories remain distinguishable once genotype and assembly activity are fixed?

- Ma et al. (2018) · [PMID 29505029](https://pubmed.ncbi.nlm.nih.gov/29505029/) · [DOI 10.1038/nmeth.4627](https://doi.org/10.1038/nmeth.4627)
- Schaffer et al. (2025) · [PMID 40205054](https://pubmed.ncbi.nlm.nih.gov/40205054/) · [DOI 10.1038/s41586-025-08878-3](https://doi.org/10.1038/s41586-025-08878-3)
- Kong et al. (2026) · [PMID 42188872](https://pubmed.ncbi.nlm.nih.gov/42188872/) · [DOI 10.1158/2159-8290.CD-25-1735](https://doi.org/10.1158/2159-8290.CD-25-1735)

## A local rule and a finite pool

In the [synthetic model](../src/exp1_energy_hierarchy.py), 24 binary genes feed six essential assemblies. Total request $L$ competes for a pool of 0.8 after housekeeping. Each assembly receives fraction $f=\min(1,0.8/L)$ of its request. Its activity is $a_j=\exp(-\mathrm{lesion}_j)f^3$. Serial fitness is $\prod_j a_j$.

The [perturbation results](../results/exp1_energy_hierarchy.json) show a sharp but bounded response. From six to seven disruptions, median loss rose from 0.120146621 to 0.708362356. The largest median step with unlimited supply was 0.020410323. At four disruptions the finite-pool upper percentile (q99) was 11.42260919 times the median. Loss lies in $[0,1]$. This amplification establishes no power law.

A costly client illustrates sign epistasis. Removing it changed fitness by −0.024690088 alone and +0.593302295 after three costly lesions. With unlimited supply, the latter effect was −0.022906068. Resource relief accounts for the sign change in this construction.

## Relaxation near the fold

A slow stress variable follows $\dot x=x-x^3+4[b+2(L-b) - 0.78]$, where the recruited buffer $b$ saturates at capacity. The low branch loses stability at load 0.838112522. At each fixed load we displaced the low equilibrium by −0.01, then stepped by 0.06 until the absolute error was at most $10^{-6}$.

| Load | Euler steps to settle | Local relaxation time $1/(3x_*^2-1)$ |
| --- | --- | --- |
| 0.74 | 58 | 0.408538714 |
| 0.83 | 203 | 1.352904673 |
| 0.838 | 1872 | 12.5 |
| 0.8381 | 5476 | 37.792432863 |

The weakening restoring force produces critical slowing down. This time scale describes the stress dynamics separately from the magnitude of fitness loss.

## A paired observability bound

We split by genotype before conditioning at low or high load. After equilibration, a drug adds 0.07 to load. The target is positive asymptotic stress. Logistic regression and a seeded tanh MLP see the same pre-drug genes and assemblies. A shallow tree sees post-drug load and early stress after three steps.

Of 1000 held-out genotypes, 151 yielded opposite outcomes from identical snapshots. With equal history weights a deterministic rule must miss one member of each discordant pair. The empirical Bayes ceiling is therefore $1-151/(2\times1000)=0.9245$.

| Balanced subset | Ceiling | Logistic | MLP | Early measurement |
| --- | --- | --- | --- | --- |
| All | 0.9245 | 0.9245 | 0.9245 | 1.0 |
| Bistable | 0.729390681 | 0.729390681 | 0.729390681 | 1.0 |
| Discordant | 0.5 | 0.5 | 0.5 | 1.0 |

Weighting low and high histories by 0.85 and 0.15 in fitting and scoring raised overall logistic accuracy to 0.95635 and MLP accuracy to 0.96025. The weighted ceiling rose to 0.97735. On discordant pairs the respective accuracies were only 0.710927152 and 0.743377483.

With this skew fixed, the tree was refitted at each Gaussian noise level on early $x$. Accuracy averaged over 64 test draws per history declined from 1.0 without noise to 0.995978906 at $\sigma_{\rm obs}=0.5$ and 0.984552344 at $\sigma_{\rm obs}=1.0$. The corresponding discordant-pair accuracies were 1.0, 0.980484272 and 0.897697641. These are illustrative assay units.

The static models separated both monostable strata perfectly. A general objection to hierarchical prediction therefore fails here. The narrower limitation follows from the observational equivalence of the two histories, independent of readout complexity.

## Empirical confrontation: human CRISPRi pairs (`GSE116198`)

Horlbeck et al. screened paired knockdowns in K562 and Jurkat cells ([GSE116198](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE116198), *Cell* 2018, [PMID 30033366](https://pubmed.ncbi.nlm.nih.gov/30033366/), [DOI 10.1016/j.cell.2018.06.010](https://doi.org/10.1016/j.cell.2018.06.010)). Our [reanalysis](../src/exp1_gi_confrontation.py) and [results](../results/exp1_gi_confrontation.json) use gene-level fitness effects $\gamma$ centered on double-negative controls.

### Full-screen estimates with shared guides

Using only single-gene effects, quadratic regression and an MLP reached nearly the same overall R² whether we held out pairs or entire genes.

We counted a directed rescue candidate when the effect of B changed sign in both replicates. B had to impair fitness alone ($\gamma_B\leq-0.15$) and improve it on background A ($\gamma_{AB}-\gamma_A$ at or above threshold).

| Cell line | Pair holdout R², quadratic | Pair holdout R², MLP | Eligible directions, full screen | Candidates ≥ +0.05 | Candidates ≥ +0.10 |
| --- | ---: | ---: | ---: | ---: | ---: |
| K562 | 0.811088964 | 0.810604795 | 192,280 | 748 | 191 |
| Jurkat | 0.975078199 | 0.973311218 | 84,084 | 8 | 2 |

Interaction penetrance differed sharply between lines. Among 104,196 shared pairs, 19,601 in K562 and 2,021 in Jurkat had same-sign quadratic residuals of magnitude at least 0.05 in both replicates. Only 60 of the 799 pairs strong in both lines reversed sign between them.

We matched pairs by binning their sorted single-gene effects at width 0.025, retaining boxes with at least 50 pairs and the lower bin ending at or below −0.15. In 331 of 355 K562 boxes and 157 of 194 Jurkat boxes, different pairs had strong residuals of opposite sign.

### What the screen narrowed

Single-gene effects predicted much of the variation in double knockdowns. The MLP explained about 81%–97% of the variance in mean fitness on held-out pairs. Median loss $\max(0,-\gamma)$ rose from one to two knockdowns, but the raw q99/median ratio fell in both lines. The screen cannot test the synthetic spike at $k=4$.

Selecting extreme residuals on the outcomes used for scoring invites a winner’s curse. We selected the largest 1% of absolute quadratic residuals among held-out pairs in one replicate and scored against the other. MLP R² was higher in Jurkat (0.626671669 and 0.692176925) than in K562 (0.195674458 and 0.274861888) in both directions. At 5%, the MLP outperformed the selecting replicate in both directions in Jurkat, but only when replicate 1 selected the pairs in K562.

In both lines the median within-box spread (q95 − q05) of mean fitness was smaller than that of raw replicate differences. The opposite tails warrant follow-up, but nearby baselines cannot establish an irreducible prediction limit, resource competition or hidden history.

### Guide-disjoint and cross-readout validation (`GSE116198`)

The [validation](../src/exp1_gi_validation.py) split guides within genes into S1 and S2. Each half used only its own guide pairs, singles and eight negative-control guides (`shared_guide_ids = 0`). The [results](../results/exp1_gi_validation.json) cover 362 K562 and 365 Jurkat genes with at least two complete guides each. The halves shared 65,341 K562 and 66,402 Jurkat gene pairs.

**Rescue rarely replicated.** Strict confirmation required both criteria in both S2 replicates. Denominators include all S1 discoveries testable in S2. Among directions with harmful B in both halves, we computed the exact expected overlap under permutations of S2 B labels within each A and 0.05-wide bin of S2 B severity. This matched-B null (`permuted`) assumes exchangeability within bins. Expected divided by observed confirmations gives an exploratory FDR proxy.

| Gain | K562 confirmed in S2 (fraction) | Jurkat confirmed in S2 | K562 expected under null | K562 FDR proxy |
| --- | ---: | ---: | ---: | ---: |
| ≥ +0.05 | 17/1,022 (0.016634051) | 0/23 | 11.462720602 | 0.674277682 |
| ≥ +0.10 | 2/245 (0.008163265) | 0/1 | 0.671690953 | 0.335845477 |

None of the seven Batch 2 examples passed strict confirmation. Two failed directly. In `MRPS11+MRPL16` (K562) and `C9orf114+BDP1` (Jurkat), the B guide driving the apparent gain failed the harm criterion alone. The other five had only one usable A guide, making both halves untestable (`S1 = null`, `S2 = null`) for `MFAP1+UBA2`, `BNIP1+MED10`, `BNIP1+SNAPC1`, `NUDC+MRPL16` and `GEMIN2+BDP1`.

**The extreme doubles transferred poorly.** We selected the top 1% of held-out absolute quadratic residuals in S1 alone. Using the observed S1 double to predict the S2 double gave negative R² throughout. The MLP trained in S2 retained access to S2 single-gene effects.

| Cell line | Held out | Direct S1 → S2 R² | S2 MLP R² |
| --- | --- | ---: | ---: |
| K562 | Pairs | −9.090823601 | 0.585339101 |
| K562 | Genes | −8.366984534 | 0.583301045 |
| Jurkat | Pairs | −0.406857583 | 0.936944298 |
| Jurkat | Genes | −0.644094326 | 0.935320112 |

On held-out K562 pairs, the selected doubles varied much more in S1 (`source_sd` 0.490078443) than in S2 (`target_sd` 0.165690758), with Pearson $r=0.226349895$. The noisy S1 extremes make shared-guide replicate correlation an overestimate of gene-level reproducibility. Selection and differences in guide efficacy prevent either comparison from establishing a biological prediction ceiling.

**Readout agreement and the cell-line difference persisted.** Restricting to rows complete across all nine channels left 100,128 K562 and 95,266 Jurkat gene pairs. Across sgRNA, Triple and Barcode, Pearson correlations ranged from 0.973988865 to 0.994653309 for doubles and 0.853795735 to 0.951880053 for quadratic residuals.

Among 90,951 pairs matched across lines, same-sign residuals of magnitude at least 0.10 in both replicates were more frequent in K562 than Jurkat for sgRNA (3,009 vs 79), Triple (3,168 vs 249) and Barcode (1,834 vs 116). All three readouts share constructs and screen material, so their agreement cannot establish independent biological replication.

![Synthetic fitness loss and observability alongside the human CRISPRi pair results](../figures/fig1_energy_and_gi.png)
