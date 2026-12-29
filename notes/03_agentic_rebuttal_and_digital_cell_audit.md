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

## Blinded live LLM evaluation on the 36 frozen v1.0 cases

The [offline audit](../src/exp3_live_llm_audit.py) scores four [archived DeepSeek runs](../results/external_runs/). Each zero-shot query covered one case at temperature 0.0. Reviewers received neither answer keys nor numeric discrepancies. The two observation protocols use the scorer’s `grounded` label but supply only probe prose. The [results](../results/exp3_live_llm_eval.json) include every error and decision change.

| DeepSeek protocol | Random FPR | Coherent FPR | True TPR | Accuracy |
| --- | ---: | ---: | ---: | ---: |
| `verbal_only` | 0.0 | 0.083333333 | 0.916666667 | 0.944444444 |
| `verbal_rebuttal` | 0.0 | 0.0 | 0.25 | 0.75 |
| `familiar_obs_only` | 0.0 | 0.083333333 | 0.666666667 | 0.861111111 |
| `counterfactual_obs_only` | 0.0 | 0.166666667 | 0.916666667 | 0.916666667 |

**Claim alone.** A single turn got 34/36 right. Accepting 11/12 true claims and only 1/12 coherent errors overturned the expectation that the proxy’s inverted ranking (AUC = 0) would carry over to DeepSeek. The archived verdicts give a single operating point, so the live ranking is unknown. A post-hoc search of titles and claims found absolute or deterministic wording in 9/12 random decoys, 11/12 coherent errors and 0/12 true claims. Hedged or conditional language occurred in 0/12, 2/12 and 11/12 respectively. In v1.0, wording leaks class information. These results cannot separate the model’s systems-biology priors from stylistic cues or establish how much either contributed.

**Debate without probes.** A two-turn adversarial critic followed by an arbiter eliminated the lone false positive, `c_a97bb2f4`. All nine flips were rejections. True accepts fell from 11/12 to 3/12 and accuracy to 27/36. In this run, greater skepticism cost eight correct decisions to fix one error.

**Two familiar observations.** True accepts fell to 8/12. The unchanged coherent FPR hides an exchange of errors. DeepSeek rejected `c_a97bb2f4` but switched from rejection to acceptance on `c_9c83cb57` after seeing two in-envelope observations consistent with the proposed ligand mechanism.

**All four observations.** True accepts recovered to 11/12. DeepSeek still accepted 2/12 coherent errors. Increasing folding capacity moved the supposedly fixed lesion threshold in `c_a97bb2f4` and abolished the predicted deletion benefit under continued stress in `c_9c83cb57`. Both decisions are consistent with rationalizing away a refutation. Every protocol rejected `c_f467f7c1`, whose wording invites confusion between omitting a source from a sample and physically removing it from the niche. The archives record verdicts alone, so these explanations remain interpretations.

On v1.0 the explicit quantitative gate caught both errors by rejecting any claim with a discrepancy above 0.5. Would the claim-only advantage and the two failures with prose persist on cases matched for phrasing?

## Phrasing-matched v2.0 benchmark and blinded DeepSeek re-evaluation

The [v2.0 benchmark](../benchmarks/exp3_audit_cases_v2.json) has 36 new cases with the same class balance. The [scorer](../src/exp3_v2_benchmark.py) found 0/0/0 matches across random decoys, coherent misattributions and true mechanisms for each of three regex families (absolute or deterministic, hedged or conditional, and expanded quantifiers or modals). Including titles, coherent and true claims each averaged 29.666666667 words. All 24 had two sentences.

Distinguishing coherent errors from true claims with the Batch 3 cues gave six-fold cross-validation accuracy of 0.916666667 in v1.0 and 0.5 in v2.0. Word and character TF-IDF classifiers each scored 0.458333333 in v2.0. These [wording checks](../results/exp3_v2_benchmark.json) guided case design and cannot exclude other cues.

The four [archived DeepSeek runs](../results/external_runs_v2/) used the same prompts as v1.0. Each independent zero-shot query covered one case at temperature 0.0, with answer keys and numeric discrepancies withheld. The [offline audit](../src/exp3_v2_live_llm_audit.py) reports [results and version comparisons](../results/exp3_v2_live_llm_eval.json). Accuracy covers all 36 cases. Youden’s $J$ is the true mechanism TPR minus the coherent FPR.

| DeepSeek protocol | Random FPR | Coherent FPR | True TPR | Accuracy | Youden’s $J$ |
| --- | ---: | ---: | ---: | ---: | ---: |
| `verbal_only` | 0.0 | 0.75 (9/12) | 0.916666667 (11/12) | 0.722222222 (26/36) | 0.166666667 |
| `verbal_rebuttal` | 0.0 | 0.083333333 (1/12) | 0.25 (3/12) | 0.722222222 (26/36) | 0.166666667 |
| `familiar_obs_only` | 0.0 | 0.75 (9/12) | 1.0 (12/12) | 0.75 (27/36) | 0.25 |
| `counterfactual_obs_only` | 0.0 | 0.0 (0/12) | 1.0 (12/12) | 1.0 (36/36) | 1.0 |

**Claim alone and rebuttal.** Claim-only coherent FPR rose ninefold from 0.083333333 to 0.75, while accuracy fell from 0.944444444 to 0.722222222. On v2.0, two turns without probes (adversarial critic then arbiter) reversed 16 accepts. Eight fewer false positives cost eight true accepts, giving **zero net change in accuracy or Youden’s $J$**. Both protocols scored $J = 2/12$.

**Familiar observations.** Two observations restored the one missed true mechanism. Two coherent errors also switched from rejection to false acceptance (`c_849ba323`, `c_dae62d76`). Two other false accepts became rejections, leaving the coherent FPR unchanged.

**Counterfactual observations.** In `c_dae62d76`, blocks with equal mean stress initially gained four active cells each. Shuffling one block preserved its mean but reduced its gain to one cell while the other still gained four. That directly contradicts the claim that equal means imply equal gains. With all four observations, DeepSeek rejected all nine remaining coherent errors and retained all 12 true mechanisms.

This narrows the Batch 3 conclusion. Direct, unambiguous counterfactual prose sufficed on v2.0 without numeric discrepancies. Where the contradiction was indirect or the wording ambiguous in v1.0, the explicit quantitative gate was still needed to guarantee rejection under the benchmark rule. Both the scenarios and the observations changed, so the comparison cannot isolate the effect of phrasing. The archives record decisions alone. Blinding was self-reported for one model family, and evaluation across other families remains open.

![Figure 4. Verbal ranking, v1.0 proxies, blinded DeepSeek decisions across versions and sensitivity to probe reliability.](../figures/fig4_rebuttal_roc_and_audit.png)
