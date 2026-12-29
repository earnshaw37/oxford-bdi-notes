# Falsification ledger

## Surviving methodological insights

| Claim | Decisive observation | Evidence |
| --- | --- | --- |
| Hidden history limits snapshot prediction. | Both static readouts attained 0.9245 overall and 0.5 on discordant pairs. | [exp1_energy_hierarchy.json](../results/exp1_energy_hierarchy.json) · `held_out` |
| A finite pool permits sign epistasis. | The relief effect changed from −0.024690088 to +0.593302295 under stress. | [exp1_energy_hierarchy.json](../results/exp1_energy_hierarchy.json) · `epistasis` |
| GSE116198 contains replicate-concordant rescue candidates. | With B alone at or below −0.15 and a gain of at least 0.05 over A in both replicates, 748 directions qualified in K562 and 8 in Jurkat. At a gain of 0.10, the counts fell to 191 and 2. The mechanism remains open. | [exp1_gi_confrontation.json](../results/exp1_gi_confrontation.json) · `rescue` |
| Prediction from single-gene effects reaches a similar plateau with quadratic regression and an MLP. | In GSE116198, overall R² changed little between models when holding out pairs or genes. On held-out pairs, quadratic and MLP R² were 0.811088964 and 0.810604795 in K562, and 0.975078199 and 0.973311218 in Jurkat. | [exp1_gi_confrontation.json](../results/exp1_gi_confrontation.json) · `prediction` |
| Predictive fit and one correct sign leave the responding compartment ambiguous. | In A, primary R² was 0.953795221 and the spurious M effect was +0.073182066. In B, the K wrong-sign rate was 1. | [exp2_niche_toy.json](../results/exp2_niche_toy.json) · `regimes` |
| Keratinocyte enrichment persists within mixed tissue. | The normalized per-cell KRT-like to MEL-like DES ratio was 46.523383362. MEL-rich ROI DES–KRT ρ was 0.806372549. | [exp2_geo_confrontation.json](../results/exp2_geo_confrontation.json) · `pooled` and `strata` |
| Baron et al. profiled mutation status separately from spatial expression. | [PMC12204749](https://pmc.ncbi.nlm.nih.gov/articles/PMC12204749/) places the eight primary GeoMx melanomas within an 18-tumor cohort with bulk whole-exome sequencing (WES). Supplementary Table 2 and [Figshare 28281854](https://api.figshare.com/v2/articles/28281854) document mutation metadata outside the GSE291159 WTA workbook. | [exp2_geo_confrontation.json](../results/exp2_geo_confrontation.json) · `scope` |
| Verbal thresholds preserve a biased ranking. | With independent votes, eight rounds and offset 0.5, the coherent false positive rate was 0.5 and power was 0.000992962. | [exp3_agentic_audit.json](../results/exp3_agentic_audit.json) · `adversarial_skepticism` |
| Probe choice determines detection. | Strict ID detection fell from 0.75 to 0 under skew. Paired history detection stayed at 1.0. | [exp3_agentic_audit.json](../results/exp3_agentic_audit.json) · `audit` |
| The frozen benchmark separates random decoys from coherent errors. | All six proxies rejected all random decoys. Coherent errors outranked every true mechanism on the verbal score (AUC = 0). Only the four-probe rule rejected all coherent errors in these [authored cases](../benchmarks/exp3_audit_cases.json). | [exp3_structured_benchmark.json](../results/exp3_structured_benchmark.json) · `local_deterministic_proxy` |

## Overturned or narrowed initial suspicions

| Initial suspicion | What changed |
| --- | --- |
| Static hierarchies generally fail. | Both monostable strata had accuracy 1.0. The remaining ambiguity is specific to the assay and conditioning history. |
| A sharp loss curve implies a power law. | The maximum median step was 0.588215735, but loss is bounded. Slowing down concerns a separate time scale. |
| The relative loss tail amplifies from k = 1 to k = 2. | In [GSE116198](../results/exp1_gi_confrontation.json), median loss rose while q99/median fell from 2.016014351 to 1.577107626 in K562 and from 4.145387725 to 2.3637016 in Jurkat. |
| Matching single effects reveals a typical spread greater than replicate variation. | Across [matched boxes](../results/exp1_gi_confrontation.json), the median q95–q05 spread of mean double effects was smaller than that of replicate differences in both lines. The values were 0.184395908 versus 0.20441031 in K562 and 0.087740507 versus 0.134288267 in Jurkat. |
| The Jurkat tail always favors the replicate over the MLP. | Among held-out pairs with the [largest absolute quadratic residuals](../results/exp1_gi_confrontation.json) on the mean outcome (top 1%), replicate R² exceeded MLP R². Selecting on one replicate and scoring on the other reversed the ranking in one direction at 1% and in both directions at 5%. |
| A bulk model must reverse the K sign. | Sampling alone changed the wrong-sign rate from 1 to 0. |
| Resolving the compartment guarantees transfer. | Gaussian error of 0.08 reduced transfer R² from 0.949085579 to −23.401217121 even with known niche presence. |
| The mixed-region positive association describes an interface effect. | DES–PROL ρ changed from 0.654545455 to −0.035714286 after separating low-signal regions. |
| An inverse expression association should be apparent across neighboring regions. | Nearest-pair ρ was −0.024615613. The blocked test gave p = 0.925925926. Mutation-stratified effects remain open. |
| The four GSE291160 matrices identify four independent donors. | [Baron et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC12204749/) and the series design describe two patients and inDrop. [Figshare 28281845](https://api.figshare.com/v2/articles/28281845) lists two tumors and 10x. The [GEO titles](../results/exp2_geo_confrontation.json) list three donor labels, including two replicates of donor 3. |
| Stricter ID checks are always ineffective. | The R² < 0.84 rule detected 0.75 of balanced energy failures. Its performance depended on prevalence. |
| Perfect separation with four probes is robust to measurement error. | Under [independent probe errors](../results/exp3_structured_benchmark.json), requiring all four results to pass reduces expected sensitivity from 1 to 0.6561 at 90% per-probe reliability. |

## Explicitly unverified and external checks

| Status | Open check |
| --- | --- |
| [UNVERIFIED / 待核] | Determine whether the rescue candidates and tail prediction gaps persist with independent measurements. Shared guide effects and selection on observed outcomes limit mechanistic interpretation. |
| [UNVERIFIED / 待核] | Reconcile the platform and donor mapping for [GSE291160](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE291160) samples GSM8830227–GSM8830230 with the authors before donor-level inference. |
| [UNVERIFIED / 待核] | Link the WES mutation burden to individual [GSE291159](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE291159) segments. The expression inputs lack that mapping. |
| [UNVERIFIED / 待核] | Evaluate an external live LLM API on the frozen cases. Use the [scorer](../src/exp3_structured_benchmark.py) with `--export-inputs` and `--predictions` under matching `verbal_only` or `grounded` protocols. The local proxy scores establish no live model performance. |
| [UNVERIFIED / 待核] | Check detailed architectures and training choices beyond the verified abstracts before attributing properties of these synthetic models to published systems. |
