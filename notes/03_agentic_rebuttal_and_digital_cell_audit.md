# Rebuttal and executable audits of digital cells

Hu et al. (*Nature Methods*, 2025) evaluated language models on gene-set interpretation, including agreement with human annotations. A process name is a useful intermediate abstraction. It can also support a literature-coherent decoy, such as assigning a genuine bulk adhesion signal to the wrong cell type. What evidence can separate that claim from a less familiar cross-compartment explanation? [PMID 39609565](https://pubmed.ncbi.nlm.nih.gov/39609565/) · [DOI 10.1038/s41592-024-02525-x](https://doi.org/10.1038/s41592-024-02525-x)

## A Gaussian phase diagram

The [model](../src/exp3_agentic_rebuttal_audit.py) assigns verbal means of −0.70, +0.50 and −0.25 to random decoys, coherent decoys and true cross-scale claims. These are stipulated priors. With $1+2T$ unit-variance votes of pairwise correlation $\rho$, the mean vote has variance $v=\rho+(1-\rho)/(1+2T)$. The [results](../results/exp3_agentic_audit.json) give exact Gaussian probabilities and seeded simulation checks.

**Symmetric consensus.** Proposals, defenses and signed rebuttals are exchangeable. At $\rho=0$, more rounds concentrate votes around each prior.

| Rounds | Random false positive rate | Coherent false positive rate | True positive rate |
| --- | --- | --- | --- |
| 0 | 0.241963652 | 0.691462461 | 0.401293674 |
| 8 | 0.001949783 | 0.980374835 | 0.151322842 |

**Adversarial skepticism.** Requiring the mean to exceed $\delta\geq0$ raises the burden of proof. Without external evidence, acceptance is $\Phi((\mu-\delta)/\sqrt v)$. With equal variance and a higher mean for coherent decoys, their false positive rate exceeds true discovery power at every finite threshold. The verbal receiver operating characteristic lies below the diagonal for this comparison.

At $T=8$ and $\rho=0$, increasing $\delta$ to 0.5 left coherent acceptance at 0.5 while true acceptance fell to 0.000992962. At $\delta=1.0$ the rates were 0.019625165 and 1.27574243e-07. Greater specificity against coherent decoys came at an earlier loss of sensitivity.

**Counterfactual oracle.** Add an independent normal score with mean $s\tau$ and variance $\tau$, where $s=+1$ for true claims and $s=-1$ for decoys. Acceptance becomes $\Phi((\mu+s\tau-\delta)/\sqrt{v+\tau})$. This evidence shifts the two classes in opposite directions. At zero offset, $\tau_c$ is the smallest precision giving both false positive rates at most 0.1 and power at least 0.9.

At $T=8$, $\tau_c$ rose from 2.582989846 at $\rho=0$ to 3.083854156 at $\rho=0.98$. At the latter correlation and $\tau=4.0$, coherent acceptance was 0.058416966 and true acceptance was 0.953542422. The boundary depends on the assumed reliability and independence of the oracle.

## Audits of the fitted models

Each world used 24 training runs and a matched control. The first half of held-out subjects informed flags. The second half measured repair performance. The bootstrap surrogate `in_distribution_self_consistency` compares predictions without observing outcomes or distribution shifts. Other critics scale RMSE by the standard deviation of in-distribution (ID) outcomes. The grounded critic flags a model if any designated probe exceeds 0.5.

| World | Strict ID detection at R² < 0.84 | Grounded detection | Decisive probes | Evaluation RMSE, static → ideal repair |
| --- | --- | --- | --- | --- |
| Balanced energy | 0.75 | 1.0 | Paired histories | ID 0.204166362 → 0 |
| Skewed energy | 0 | 1.0 | Paired histories | ID 0.171412858 → 0 |
| Sign-aligned niche | 0 | 1.0 | M knockdown, transfer | Transfer 0.591734591 → 0.010182255 |
| Simpson reversal | 0 | 1.0 | K knockdown, transfer | Transfer 0.231390008 → 0.010182255 |

The strict ID check lost sensitivity when low and high histories received weights of 0.85 and 0.15. Deliberately contrasting both histories preserved detection. In the niche models, K knockdown alone missed regime A and M knockdown alone missed regime B. Transfer exposed both.

Bootstrap agreement, the ID threshold of R² < 0.75 and probes restricted to subcritical loads or primary fractions in $[0.3,0.5]$ detected no failures. The grounded critic raised no false alarms in the single-well or melanoma-driven controls. Its probes were chosen for these mechanisms. Its repairs used noiseless early stress or resolved K adhesion, with assay sensitivity quantified in the preceding notes.

## Frozen structured audit benchmark

The [36 frozen cases](../benchmarks/exp3_audit_cases.json) include 12 random decoys, 12 coherent misattributions and 12 true mechanisms. Both scores and probe outcomes were set by design. In one scenario, two explanations fit the bulk adhesion signal in primary biopsies. Only the niche mechanism predicts that reducing keratinocyte adhesion alone increases melanoma growth.

The [scorer](../src/exp3_structured_benchmark.py) ran six proxy auditors in `local_deterministic_proxy` mode. Here a positive decision means accepting a claim. All six rejected every random decoy in the [saved results](../results/exp3_structured_benchmark.json).

| Proxy auditor | Probes per case | Coherent false positive rate (FPR) | True mechanism sensitivity (TPR) |
| --- | --- | --- | --- |
| `coherence_single_agent` | 0 | 1 | 0 |
| `symmetric_verbal_consensus` | 0 | 1 | 0.583333333 |
| `adversarial_verbal_skeptic` | 0 | 1 | 0 |
| `in_distribution_metric_critic` | 0 | 1 | 1 |
| `restricted_probe_auditor` | 2 | 1 | 1 |
| `counterfactual_probe_auditor` | 4 | 0 | 1 |

Every coherent misattribution outranked every true mechanism on the mean verbal score. The discrete ROC was inverted (AUC = 0). By the time a higher threshold excluded one coherent decoy, it had excluded every true mechanism.

With perfect reliability, the two familiar probes gave a coherent FPR of 1. Adding one randomly chosen outside probe reduced it to 1/6 in expectation. Adding both reduced it to zero. Requiring every probe to pass also compounds errors. At 90% reliability per independent probe, the expected four-probe TPR falls to $0.9^4 = 0.6561$ (65.61%).

![Figure 4. Verbal ranking and the effect of probe choice on audit performance.](../figures/fig4_rebuttal_roc_and_audit.png)

**[UNVERIFIED / 待核] External live LLM API evaluation.** The scorer makes no API calls. A future evaluation can use `--export-inputs` to omit answers and proxy scores, then score one Boolean decision per case with `--predictions`. Use the same `--protocol` for both steps, either `verbal_only` or `grounded`. The latter includes each probe's observation and numeric discrepancy. The public cases leave reviewer blinding unverified.
