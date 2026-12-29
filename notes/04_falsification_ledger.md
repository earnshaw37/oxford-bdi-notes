# Falsification ledger

## Surviving methodological insights

| Claim | Decisive observation | Evidence |
| --- | --- | --- |
| Hidden history limits snapshot prediction. | Both static readouts attained 0.9245 overall and 0.5 on discordant pairs. | [exp1_energy_hierarchy.json](../results/exp1_energy_hierarchy.json) · `held_out` |
| A finite pool permits sign epistasis. | The relief effect changed from −0.024690088 to +0.593302295 under stress. | [exp1_energy_hierarchy.json](../results/exp1_energy_hierarchy.json) · `epistasis` |
| The five anchor studies constrain different parts of the argument. | DCell propagates a static genotype through a hierarchy. The Multimodal Cell Map resolves assemblies. MutationProjector includes tumor-level inputs and TIL supervision but lacks compartment-resolved genotypes. Hu et al. tested random contamination. Baron et al. directly perturbed keratinocytes. | [Primary-source architecture audit](05_anchor_architecture_audit.md) |
| GSE116198 interaction penetrance differs by cell line across readouts. | Among 90,951 matched pairs, K562 versus Jurkat counts at 0.10 were 3,009 vs 79 (sgRNA), 3,168 vs 249 (Triple) and 1,834 vs 116 (Barcode). Residual Pearson correlations across readouts ranged from 0.853795735 to 0.951880053. The readouts share constructs and screen material. | [exp1_gi_validation.json](../results/exp1_gi_validation.json) · `cross_readout` and `host_context` |
| Prediction from single-gene effects reaches a similar plateau with quadratic regression and an MLP. | In GSE116198, overall R² changed little between models when holding out pairs or genes. On held-out pairs, quadratic and MLP R² were 0.811088964 and 0.810604795 in K562, and 0.975078199 and 0.973311218 in Jurkat. | [exp1_gi_confrontation.json](../results/exp1_gi_confrontation.json) · `prediction` |
| Predictive fit and one correct sign leave the responding compartment ambiguous. | In A, primary R² was 0.953795221 and the spurious M effect was +0.073182066. In B, the K wrong-sign rate was 1. | [exp2_niche_toy.json](../results/exp2_niche_toy.json) · `regimes` |
| Keratinocyte enrichment persists within mixed tissue. | The normalized per-cell KRT-like to MEL-like DES ratio was 46.523383362. MEL-rich ROI DES–KRT ρ was 0.806372549. | [exp2_geo_confrontation.json](../results/exp2_geo_confrontation.json) · `pooled` and `strata` |
| Baron et al. profiled mutation status separately from spatial expression. | [PMC12204749](https://pmc.ncbi.nlm.nih.gov/articles/PMC12204749/) places the eight primary GeoMx melanomas within an 18-tumor cohort with bulk whole-exome sequencing (WES). Supplementary Table 2 and [Figshare 28281854](https://api.figshare.com/v2/articles/28281854) document mutation metadata outside the GSE291159 WTA workbook. | [exp2_geo_confrontation.json](../results/exp2_geo_confrontation.json) · `scope` |
| Verbal thresholds preserve the assumed Gaussian ranking. | With independent votes, eight rounds and offset 0.5, the coherent false positive rate was 0.5 and power was 0.000992962. | [exp3_agentic_audit.json](../results/exp3_agentic_audit.json) · `adversarial_skepticism` |
| Probe choice determines detection. | Strict ID detection fell from 0.75 to 0 under skew. Paired history detection stayed at 1.0. | [exp3_agentic_audit.json](../results/exp3_agentic_audit.json) · `audit` |
| The frozen benchmark separates random decoys from coherent errors. | All six proxies rejected all random decoys. Coherent errors outranked every true mechanism on the verbal score (AUC = 0). Only the four-probe rule rejected all coherent errors in these [authored cases](../benchmarks/exp3_audit_cases.json). | [exp3_structured_benchmark.json](../results/exp3_structured_benchmark.json) · `local_deterministic_proxy` |
| Familiar observations can reinforce an incorrect mechanism. | All four DeepSeek protocols rejected every random decoy. Two familiar observations flipped `c_9c83cb57` from rejection to false acceptance. The explicit discrepancy rule caught this error. | [Archived decisions](../results/external_runs/) · [protocol changes](../results/exp3_live_llm_eval.json) |

## Overturned or narrowed initial suspicions

| Initial suspicion | What changed |
| --- | --- |
| Static hierarchies generally fail. | Both monostable strata had accuracy 1.0. The remaining ambiguity is specific to the assay and conditioning history. |
| A sharp loss curve implies a power law. | The maximum median step was 0.588215735, but loss is bounded. Slowing down concerns a separate time scale. |
| The relative loss tail amplifies from k = 1 to k = 2. | In [GSE116198](../results/exp1_gi_confrontation.json), median loss rose while q99/median fell from 2.016014351 to 1.577107626 in K562 and from 4.145387725 to 2.3637016 in Jurkat. |
| Matching single effects reveals a typical spread greater than replicate variation. | Across [matched boxes](../results/exp1_gi_confrontation.json), the median q95–q05 spread of mean double effects was smaller than that of replicate differences in both lines. The values were 0.184395908 versus 0.20441031 in K562 and 0.087740507 versus 0.134288267 in Jurkat. |
| The Jurkat tail always favors the replicate over the MLP. | Among held-out pairs with the [largest absolute quadratic residuals](../results/exp1_gi_confrontation.json) on the mean outcome (top 1%), replicate R² exceeded MLP R². Selecting on one replicate and scoring on the other reversed the ranking in one direction at 1% and in both directions at 5%. |
| Shared-guide agreement establishes gene-level rescues and a ceiling for top-1% prediction. | The [full screen](../results/exp1_gi_confrontation.json) yielded 748 K562 and 8 Jurkat candidates at +0.05. With [disjoint guides](01_energy_hierarchy_observability.md), S1 → S2 confirmed 17/1,022 and 0/23 at +0.05, then 2/245 and 0/1 at +0.10. Of seven examples, two failed directly and five lacked a second usable A guide. Across both lines and both holdouts, direct top-1% transfer R² was negative while target-half MLP R² stayed positive. |
| A bulk model must reverse the K sign. | Sampling alone changed the wrong-sign rate from 1 to 0. |
| Resolving the compartment guarantees transfer. | Gaussian error of 0.08 reduced transfer R² from 0.949085579 to −23.401217121 even with known niche presence. |
| The mixed-region positive association describes an interface effect. | DES–PROL ρ changed from 0.654545455 to −0.035714286 after separating low-signal regions. |
| An inverse expression association should be apparent across neighboring regions. | Nearest-pair ρ was −0.024615613. The blocked test gave p = 0.925925926. Mutation-stratified effects remain open. |
| The four GSE291160 matrices identify four independent donors. | [Baron et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC12204749/) and the series design describe two patients and inDrop. [Figshare 28281845](https://api.figshare.com/v2/articles/28281845) lists two tumors and 10x. The [GEO titles](../results/exp2_geo_confrontation.json) list three donor labels, including two replicates of donor 3. |
| Stricter ID checks are always ineffective. | The R² < 0.84 rule detected 0.75 of balanced energy failures. Its performance depended on prevalence. |
| The v1.0 verbal proxy (AUC = 0) predicts live model failure, and debate or probe prose will fix it. | [DeepSeek](03_agentic_rebuttal_and_digital_cell_audit.md) got 34/36 right from claims alone under self-reported blinding. Wording leaked class information. Ungrounded `verbal_rebuttal` fixed one false positive at the cost of eight true accepts. With `counterfactual_obs_only`, 2/12 coherent errors survived explicit prose refutations, consistent with rationalization. Only the verdicts are archived. |
| Perfect separation with four probes is robust to measurement error. | Under [independent probe errors](../results/exp3_structured_benchmark.json), requiring all four results to pass reduces expected sensitivity from 1 to 0.6561 at 90% per-probe reliability. |

## Explicitly unverified and external checks

| Status | Open check |
| --- | --- |
| [UNVERIFIED / 待核] | Reconcile the platform and donor mapping for [GSE291160](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE291160) samples GSM8830227–GSM8830230 with the authors before donor-level inference. |
| [UNVERIFIED / 待核] | Link individual [GSE291159](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE291159) segments to WES mutation burden. Direct retrieval of Supplementary Table 2 from [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC12204749/) returned HTTP 403. [Figshare 28281854](https://api.figshare.com/v2/articles/28281854) lists no reuse license. |
| [UNVERIFIED / 待核] | Test multiple model families on a v2 structured benchmark with phrasing matched across classes. |
| [UNVERIFIED / 待核] | Replicate the cell-line difference, rescue calls and extreme-tail predictions in independent biological material outside GSE116198. |
