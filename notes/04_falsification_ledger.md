# Falsification ledger

## Surviving methodological insights

| Claim | Decisive observation | Evidence |
| --- | --- | --- |
| Hidden history limits snapshot prediction. | Both static readouts attained 0.9245 overall and 0.5 on discordant pairs. | [exp1_energy_hierarchy.json](../results/exp1_energy_hierarchy.json) · `held_out` |
| A finite pool permits sign epistasis. | The relief effect changed from −0.024690088 to +0.593302295 under stress. | [exp1_energy_hierarchy.json](../results/exp1_energy_hierarchy.json) · `epistasis` |
| Predictive fit and one correct sign leave the responding compartment ambiguous. | In A, primary R² was 0.953795221 and the spurious M effect was +0.073182066. In B, the K wrong-sign rate was 1. | [exp2_niche_toy.json](../results/exp2_niche_toy.json) · `regimes` |
| Keratinocyte enrichment persists within mixed tissue. | The normalized per-cell KRT-like to MEL-like DES ratio was 46.523383362. MEL-rich ROI DES–KRT ρ was 0.806372549. | [exp2_geo_confrontation.json](../results/exp2_geo_confrontation.json) · `pooled` and `strata` |
| Verbal thresholds preserve a biased ranking. | With independent votes, eight rounds and offset 0.5, the coherent false positive rate was 0.5 and power was 0.000992962. | [exp3_agentic_audit.json](../results/exp3_agentic_audit.json) · `adversarial_skepticism` |
| Probe choice determines detection. | Strict ID detection fell from 0.75 to 0 under skew. Paired history detection stayed at 1.0. | [exp3_agentic_audit.json](../results/exp3_agentic_audit.json) · `audit` |

## Overturned or narrowed initial suspicions

| Initial suspicion | What changed |
| --- | --- |
| Static hierarchies generally fail. | Both monostable strata had accuracy 1.0. The remaining ambiguity is specific to the assay and conditioning history. |
| A sharp loss curve implies a power law. | The maximum median step was 0.588215735, but loss is bounded. Slowing down concerns a separate time scale. |
| A bulk model must reverse the K sign. | Sampling alone changed the wrong-sign rate from 1 to 0. |
| Resolving the compartment guarantees transfer. | Gaussian error of 0.08 reduced transfer R² from 0.949085579 to −23.401217121 even with known niche presence. |
| The mixed-region positive association describes an interface effect. | DES–PROL ρ changed from 0.654545455 to −0.035714286 after separating low-signal regions. |
| An inverse expression association should be apparent across neighboring regions. | Nearest-pair ρ was −0.024615613. The blocked test gave p = 0.925925926. Mutation-stratified effects remain open. |
| Stricter ID checks are always ineffective. | The R² < 0.84 rule detected 0.75 of balanced energy failures. Its performance depended on prevalence. |

## Explicitly unverified and external checks

| Status | Open check |
| --- | --- |
| [UNVERIFIED / 待核] | Reconcile the [GSE291160](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE291160) design with donor labels and replicates before donor-level inference. |
| [UNVERIFIED / 待核] | Establish a sample-to-genotype link for [GSE291159](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE291159). The WTA table lacks mutation burden. |
| [UNVERIFIED / 待核] | Evaluate live LLM APIs against coherent decoys and true claims. The present estimates use Gaussian and bootstrap surrogates. |
| [UNVERIFIED / 待核] | Check detailed architectures and training choices beyond the verified abstracts before attributing properties of these synthetic models to published systems. |
