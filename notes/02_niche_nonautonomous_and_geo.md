# Cell of origin, niche effects and melanoma expression data

Baron et al. (*Nature Genetics*, 2025) associated higher desmosome mutation burden with lower desmosome expression in primary melanoma biopsies. The association was absent in metastatic biopsies. Spatial evidence implicated keratinocytes. Desmosome knockdown in keratinocytes increased melanoma proliferation in coculture and conditioned-medium experiments. [PMID 40240879](https://pubmed.ncbi.nlm.nih.gov/40240879/) · [DOI 10.1038/s41588-025-02163-9](https://doi.org/10.1038/s41588-025-02163-9)

## Two sampling regimes, one growth rule

The [synthetic model](../src/exp2_niche_nonautonomous.py) mixes keratinocyte (K) and melanoma (M) adhesion into $B=\phi_K d_K+(1-\phi_K)d_M$. With $g(d)=1-d^2$, the proliferation index is

$$p_M=0.10+0.15U+0.60N g(d_K)+\epsilon.$$

$U$ is observed burden, $N$ indicates a local K niche and $\phi_K$ is the sampled K fraction. Sampling alone leaves growth unchanged. The bulk model fits a linear readout of $U$, $g(d_M)$ and $g(B)$ with an intercept. Paired interventions halve one adhesion value and recompute the mixture. Transfer removes K from both the biopsy and the niche by setting $\phi_K=N=0$.

**A · Sign-aligned mimicry.** Sampling varies independently of K adhesion and shares a source of variation with M adhesion. The inverse bulk association captures the direction suggested by the primary-biopsy and perturbation evidence.

**B · Composition-confounded Simpson reversal.** A common tissue state lowers K adhesion while increasing the sampled K fraction. The bulk association reverses although the biological rule is unchanged.

| [Held-out results](../results/exp2_niche_toy.json) | A | B |
| --- | --- | --- |
| Bulk–proliferation Spearman ρ | −0.708531541 | +0.390451998 |
| Primary bulk model R² | 0.953795221 | 0.973444735 |
| Predicted mean `do_k` change, truth +0.206723132 | +0.21431297 | −0.077668048 |
| Fraction of wrong `do_k` signs | 0 | 1 |
| Predicted mean `do_m` change, truth 0 | +0.073182066 | −0.005330518 |
| Transfer R² | −171.065762145 | −25.985492366 |

In A, the bulk model correctly predicted the direction of the K intervention but also predicted a response to the M intervention, whose true effect was zero. In B, it predicted the wrong direction for every K intervention. Both models extrapolated poorly when the niche disappeared. Transfer RMSE was 0.589788642 in A and 0.23356854 in B.

Replacing $g(B)$ with $N g(d_K)$ gave primary and transfer R² of 0.981326163 and 0.949085579 in both regimes. To assess sensitivity to measurement error, we added Gaussian noise with an assumed standard deviation of 0.08 to $d_K$ and clipped the result to $[0,1]$. Each subject retained the same error across paired interventions. After refitting, primary and transfer R² fell to 0.726237405 and −23.401217121. The estimated coefficient of $N g(d_K)$ fell from 0.597399898 to 0.195552558 while the intercept rose from 0.097738189 to 0.370601031. All training samples had $N=1$. Setting $N=0$ at transfer removes the niche term but leaves the inflated intercept in place.

![Figure 2. Synthetic niche effects under two sampling regimes and sensitivity to error in keratinocyte adhesion.](../figures/fig2_niche_and_deconvolution.png)

## Expression evidence

The [analysis](../src/exp2_geo_confrontation.py) and [results](../results/exp2_geo_confrontation.json) use separate keratinocyte (KRT), melanocytic (MEL), desmosome (DES) and proliferation (PROL) panels. MEL is a lineage proxy. Expression alone cannot establish malignancy or genotype.

### [GSE291160](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE291160) · Single cells

[Baron et al. (PMC12204749, Fig. 2a–b and scRNA-seq methods)](https://pmc.ncbi.nlm.nih.gov/articles/PMC12204749/) and the [GEO series design](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE291160) describe two patients and inDrop library preparation. In the [authors’ project](https://figshare.com/projects/Baron_Tagore_2025_Desmosomes/234914), [Figshare 28281845](https://api.figshare.com/v2/articles/28281845) lists four expression matrices and describes two tumors profiled with 10x. The four GEO records carry three donor labels.

| GEO sample | Label in sample title | Batch date | KRT-like cells | MEL-like cells |
| --- | --- | --- | --- | --- |
| [GSM8830227](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM8830227) | Donor 1 | 2018-08-17 | 0 | 886 |
| [GSM8830228](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM8830228) | Donor 2 | 2019-04-02 | 91 | 31 |
| [GSM8830229](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM8830229) | Donor 3, replicate 1 | 2019-08-29 | 107 | 34 |
| [GSM8830230](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM8830230) | Donor 3, replicate 2 | 2019-09-26 | 92 | 31 |

[UNVERIFIED / 待核] The donor count, mapping of matrices to patients and library platform require reconciliation. We report each GEO matrix separately and pool cells for descriptive summaries only. We make no donor-level inference.

Across the four matrices, we scored 8,000 cells. Classification required at least two detected lineage genes and a score above twice the opposing score. Per-cell means include DES zeros. Normalization divides each cell’s panel count by its library size before averaging.

| Group | Cells | Raw DES share | Mean counts per cell | Mean per 10,000 |
| --- | --- | --- | --- | --- |
| KRT-like | 290 | 0.519568151 | 2.655172414 | 37.630419335 |
| MEL-like | 982 | 0.084345479 | 0.127291242 | 0.808849585 |
| KRT-like / MEL-like mean ratio | — | — | 20.859034483 | 46.523383362 |

In each of the three matrices containing both groups, KRT-like cells had higher mean DES expression. GSM8830227 contributed 886 of the 982 MEL-like cells and no KRT-like cells, so its ratio is undefined. This imbalance makes the pooled ratio sensitive to sample composition. Across all 982 MEL-like cells, DES–PROL ρ was 0.009818547. Only 24 had detectable expression of both panels, limiting interpretation of this correlation.

### [GSE291159](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE291159) · Spatial regions

[Baron et al. (PMC12204749, Fig. 4 and GeoMx methods)](https://pmc.ncbi.nlm.nih.gov/articles/PMC12204749/) report bulk whole-exome sequencing (WES) of 18 primary melanomas. Nine carried desmosome mutations and nine were wild type. GeoMx profiled 48 regions of interest (ROIs) from eight of these tumors. The authors report tumor mutation status in Supplementary Table 2 and provide annotated WES data separately in [Figshare 28281854](https://api.figshare.com/v2/articles/28281854).

[UNVERIFIED / 待核] The expression data in `GSE291159_All_Data_WTA.xlsx` lack matched mutation burden. We could not verify a link between each GeoMx segment and its tumor’s WES result. The correlations below therefore cannot test the paper’s genotype-stratified comparison or establish a causal niche effect.

We averaged standardized log-transformed Q3 expression within each panel. We defined our own strata from these scores. A positive lineage score exceeding its counterpart by at least 0.5 defined dominance. Among remaining ROIs, any positive lineage score defined `interface` and two nonpositive scores defined `low_signal`.

| Stratum | ROIs | DES–KRT ρ | DES–PROL ρ |
| --- | --- | --- | --- |
| KRT-rich | 20 | 0.227067669 | 0.081203008 |
| MEL-rich | 17 | 0.806372549 | −0.107843137 |
| Interface | 7 | 0.071428571 | −0.035714286 |
| Low signal | 4 | 0.8 | −0.8 |

DES tracked KRT across ROIs (ρ = 0.881350413) and within MEL-rich regions, consistent with partial-volume spillover from keratinocytes. Pooling interface and low-signal regions gave DES–PROL ρ = 0.654545455 across 11 ROIs. The positive association disappeared in the interface subset alone. All seven had both scores positive. All four low-signal regions came from the same slide. These labels cannot establish physical contact or stromal identity.

![Figure 3. Desmosome and proliferation scores across spatial regions stratified by lineage expression.](../figures/fig3_geo_spatial_stratification.png)

**No consistent inverse spatial association emerged.** Pooled DES–PROL ρ was 0.177920104. We paired each of the 17 MEL-rich ROIs with the nearest KRT-rich ROI in its coordinate cluster. KRT-region DES versus MEL-region PROL gave ρ = −0.024615613. The within-cluster rank correlation was 0.026726124 (exact two-sided permutation $p=0.925925926$). Reused neighbors and only three informative clusters limit inference.
