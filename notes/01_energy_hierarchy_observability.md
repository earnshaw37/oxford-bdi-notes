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
