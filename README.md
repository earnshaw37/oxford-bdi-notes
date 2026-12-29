# oxford-bdi-notes

A methodological research notebook on what hierarchical digital cell models and agentic discovery workflows can infer from a given assay. The central question is whether strong predictive accuracy under familiar conditions identifies what will change under perturbation, host-context shift, or compartment removal.

**Lineage A** follows DCell, the Multimodal Cell Map and MutationProjector from subcellular hierarchies to genotype-to-phenotype prediction. We compare a dynamical cell with finite resources to human combinatorial CRISPRi pairs ([GSE116198](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE116198)).

**Lineage B** links gene-set interpretation to non-cell-autonomous melanoma biology. We compare a two-compartment niche model to public single-cell ([GSE291160](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE291160)) and spatial ([GSE291159](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE291159)) melanoma expression data.

A [primary-source audit](notes/05_anchor_architecture_audit.md) maps the five studies to these experiments. The two lines of work meet in audits of fitted digital cells and in a [synthetic tissue](notes/06_multiscale_emergence_and_coarse_graining.md) where a transient niche signal can initiate a spreading stress response.

## Key findings and boundaries

| Question | Finding | Boundary / revision |
| --- | --- | --- |
| Can a nonlinear readout recover hidden history? | Both static models reached the [synthetic Bayes ceiling](results/exp1_energy_hierarchy.json) of 0.9245. In [GSE116198](results/exp1_gi_confrontation.json), quadratic and MLP R² were similar on held-out pairs (0.811088964 vs 0.810604795 in K562, 0.975078199 vs 0.973311218 in Jurkat). | Monostable synthetic strata were predictable. The bound applies when two histories give the same measured inputs and different outcomes. |
| Do extreme interactions replicate? | With [disjoint guides](results/exp1_gi_validation.json), just 17/1,022 K562 and 0/23 Jurkat rescue calls replicated at +0.05. Direct transfer R² on the top 1% was negative in both lines and both holdouts. Target-half MLP R² stayed positive. | None of seven examples was confirmed. Two failed directly and five lacked enough guides. Strong interactions remained more frequent in K562 across all three readouts, which share experimental material. |
| Does strong primary-biopsy fit identify the causal compartment? | In [Regime A](results/exp2_niche_toy.json), primary R² was 0.953795221 and keratinocyte (`do_k`) signs were right, yet melanoma knockdown (`do_m`) predicted +0.073182066 against truth 0 and transfer R² fell to −171.065762145. Regime B reversed every `do_k` sign. | Even with compartment resolution and a known niche gate, adding $\sigma=0.08$ adhesion error drove transfer R² from 0.949085579 to −23.401217121 via intercept attenuation bias. |
| What survives in public melanoma expression data? | In [GSE291160](results/exp2_geo_confrontation.json), pooled KRT-like / MEL-like per-cell DES ratios were 20.859034483 raw and 46.523383362 depth-normalized. In GSE291159, DES tracked KRT across all ROIs (ρ = 0.881350413) and inside MEL-rich ROIs (ρ = 0.806372549). | Spatial nearest KRT→MEL pairing showed no inverse proliferation link (ρ = −0.024615613, exact blocked $p=0.925925926$). Separating low-signal ROIs collapsed the apparent mixed-region DES–PROL correlation from 0.654545455 to −0.035714286. Donor/platform reconciliation and GeoMx mutation linkage remain `[UNVERIFIED / 待核]`. |
| Does verbal debate improve discrimination on v1.0? | The [synthetic verbal ranking](results/exp3_structured_benchmark.json) had AUC = 0. [DeepSeek](results/exp3_live_llm_eval.json) got 34/36 right from claims alone. Debate removed one false positive but reduced true accepts from 11/12 to 3/12. | Wording in v1.0 leaks class information. Four prose observations restored 11/12 true accepts but left 2/12 coherent false accepts. The quantitative gate rejected both. |
| Do the known wording cues persist in v2.0? | All three cue sets had 0/0/0 matches across classes in the [36 phrasing-matched cases](benchmarks/exp3_audit_cases_v2.json). Coherent errors and true claims had two sentences each and averaged 29.666666667 words in both groups. On these two classes, cross-validated accuracy using the original cues fell from 0.916666667 in v1.0 to 0.5 in v2.0. | Word and character TF-IDF each reached 0.458333333 accuracy on these 24 v2.0 cases. The [local checks](results/exp3_v2_benchmark.json) guided case design. The scenarios also changed, so the comparison cannot isolate the effect of wording. |
| How did DeepSeek’s judgments change from [v1.0](results/exp3_live_llm_eval.json) to [v2.0](results/exp3_v2_live_llm_eval.json)? | With matched prompts, the claim-only false positive rate for coherent errors rose from 0.083333333 to 0.75. On v2.0, ungrounded rebuttal left accuracy at 0.722222222 and Youden’s J at 0.166666667. Four observations in prose yielded 36/36 correct without numeric discrepancies. | Blinding was self-reported for one model. Replication across independent LLM families remains `[UNVERIFIED / 待核]`. |
| When does an edge pulse spread? | In [Experiment 4](results/exp4_multiscale_emergence.json), 76 settings gave recovery, 51 pinning and 68 runaway. At σ = 0.25, runaway occurred in 126/128 trials near threshold and 0/128 far below it. | With identical reserve histograms and the same initial stress field, a spanning band limited the final high fraction to 0.3 while an open path allowed 1.0. |
| Which measurement gives early warning? | At t = 6, [interface and bulk AUCs](notes/06_multiscale_emergence_and_coarse_graining.md) were 0.902716752 and 0.776038121. At dose 2 the interface also carried more information about the intervention (1.462999471 vs 1.184222307 bits). | The bulk mean carried more information at doses 1, 3 and 4. The ranking depends on the interventions. |

## Visual overview

### 1. Host resource limits, hidden history, and human CRISPRi pairs

![Figure 1. Synthetic resource limits and observability alongside GSE116198 human CRISPRi pairs.](figures/fig1_energy_and_gi.png)

A shared folding pool produces a bounded fitness cliff and sign-flip rescue in the synthetic cell (left). For the top 1% of held-out human pairs, the better predictor depended on which shared-guide replicate selected the tail. With disjoint guides, the target-half MLP won in both cell lines. In K562, direct S1 → S2 R² was −9.090823601 versus 0.585339101 for the S2 MLP. Only 17/1,022 and 2/245 K562 rescues replicated at +0.05 and +0.10. K562 still had more strong interactions than Jurkat across all readouts on 90,951 matched pairs (right). See [Note 1](notes/01_energy_hierarchy_observability.md).

### 2. Mixed-biopsy interventions and deconvolution noise

![Figure 2. Two niche sampling regimes and transfer breakdown under noisy keratinocyte adhesion measurement.](figures/fig2_niche_and_deconvolution.png)

High primary-biopsy R² coexists with spurious melanoma-autonomous predictions in sign-aligned mimicry (Regime A), complete keratinocyte sign reversal in Simpson reversal (Regime B), and severe transfer failure in both (left). Resolving keratinocyte adhesion with $\sigma=0.08$ measurement error attenuates the field slope from 0.597399898 to 0.195552558 and inflates the intercept from 0.097738189 to 0.370601031, breaking $N=0$ transfer (right). See [Note 2](notes/02_niche_nonautonomous_and_geo.md).

### 3. Single-cell enrichment and spatial stratification in melanoma GEO data

![Figure 3. Desmosome enrichment in GSE291160 single cells and lineage-stratified spatial associations in GSE291159.](figures/fig3_geo_spatial_stratification.png)

Desmosome expression concentrates in keratinocyte-like single cells across matrices containing both lineages, while `SKCMHs0` contains no KRT-like cells (left). In GeoMx ROIs, DES tracks KRT even within MEL-rich volumes, pooling low-signal and interface ROIs creates a spurious positive DES–PROL correlation that vanishes on the interface subset, and nearest KRT→MEL pairing shows no inverse proliferation association (right). See [Note 2](notes/02_niche_nonautonomous_and_geo.md).

### 4. Verbal ranking, proxy auditors and blinded DeepSeek judgments

![Figure 4. Gaussian ROC curves, six v1.0 proxies, four live DeepSeek protocols across v1.0 and v2.0, and simulated probe reliability.](figures/fig4_rebuttal_roc_and_audit.png)

The [Gaussian model](results/exp3_agentic_audit.json) gives coherent errors a higher verbal prior than true mechanisms (left). The tables show six v1.0 proxy rules and compare four DeepSeek protocols across versions (right). From v1.0 to v2.0, claim-only accuracy fell from 0.944444444 to 0.722222222. On v2.0, rebuttal cut coherent false accepts from 9/12 to 1/12 and true accepts from 11/12 to 3/12. Adding counterfactual observations to the familiar pair raised accuracy from 27/36 to 36/36. The curves below simulate probe errors. At 90% independent probe reliability, the four-probe rule’s expected sensitivity falls to 0.6561. See [Note 3](notes/03_agentic_rebuttal_and_digital_cell_audit.md).

### 5. Stress propagation and the limits of coarse-graining

![Figure 5. Recovery, pinning and runaway after an edge pulse, with early warning, intervention information at dose 2 and the effect of reserve geometry.](figures/fig5_multiscale_emergence.png)

Near threshold, the runaway fraction crossed one half between noise levels 0.15 and 0.175. The weaker pulse produced no runaway at any tested noise level (left). Combining edge stress with the size of the largest connected high-stress cluster gave the highest early warning AUC and, at dose 2, the most information about which action was taken (upper right). Moving the same 40 high-capacity cells from a spanning band to a patch left the initial high fraction at 0.1 but changed the final fraction from 0.3 to 1.0 (lower right). See [Note 6](notes/06_multiscale_emergence_and_coarse_graining.md).

## Repository map

- Six [notes](notes/) cover [energy and CRISPRi](notes/01_energy_hierarchy_observability.md), [niche models and melanoma](notes/02_niche_nonautonomous_and_geo.md), [rebuttal and auditing](notes/03_agentic_rebuttal_and_digital_cell_audit.md), the [falsification ledger](notes/04_falsification_ledger.md), the [five anchor studies](notes/05_anchor_architecture_audit.md) and [multiscale emergence and coarse-graining](notes/06_multiscale_emergence_and_coarse_graining.md).
- Two frozen benchmarks, [v1.0](benchmarks/exp3_audit_cases.json) and [phrasing-matched v2.0](benchmarks/exp3_audit_cases_v2.json), each contain 12 random decoys, 12 coherent misattributions, 12 true mechanisms and 144 probes.
- [Source scripts](src/) include the [guide and readout validation](src/exp1_gi_validation.py), [v1.0 scorer](src/exp3_structured_benchmark.py), [v2.0 scorer and wording checks](src/exp3_v2_benchmark.py), offline audits of [v1.0](src/exp3_live_llm_audit.py) and [v2.0](src/exp3_v2_live_llm_audit.py) live predictions, the [lattice model](src/exp4_multiscale_emergence.py) and [figure renderer](src/make_figures.py).
- Eleven [JSON summaries](results/) report the experiments and supply the data for all five [200 DPI figures](figures/). The plots contain no embedded text metadata.
- The [v1.0](results/external_runs/) and [v2.0](results/external_runs_v2/) archives each contain four immutable DeepSeek JSONL files with one Boolean verdict per case per protocol. Both versions used matched prompts and independent, zero-shot, single-case queries at temperature 0.0.
- The [test suite](tests/test_suite.py) checks the experiments, archive integrity, public numbers and links, figure regeneration and portability.

## Reproduce

From the repository root, install the pinned dependencies in an isolated Python environment. The following run uses the archived predictions and saved GEO summaries. It requires no network access after installation.

```sh
pip install -r requirements.txt
python3 src/run_all.py --skip-geo
pytest -v
```

- `--skip-geo` (alias `--skip-external`) regenerates eight JSON summaries and renders all five PNGs. It preserves the three GEO summaries, including the [guide-disjoint validation](results/exp1_gi_validation.json).
- To regenerate all eleven JSON summaries and five PNGs, run `python3 src/run_all.py` with the public inputs in `data_cache/` or supply `--data-dir`. Use `--download` to fetch missing files for GSE116198, GSE291160 and GSE291159.
- `python3 src/exp3_live_llm_audit.py` and `python3 src/exp3_v2_live_llm_audit.py` rebuild the [v1.0](results/exp3_live_llm_eval.json) and [v2.0](results/exp3_v2_live_llm_eval.json) live evaluations from the corresponding benchmarks and archived predictions. The v2.0 audit also reads the v1.0 summary to compute changes. `python3 src/exp3_v2_benchmark.py` rebuilds the [v2.0 proxy and wording checks](results/exp3_v2_benchmark.json) from both frozen benchmarks. These commands run offline.
- `python3 src/exp4_multiscale_emergence.py` reruns the [lattice experiment](results/exp4_multiscale_emergence.json). `python3 src/make_figures.py` renders all five figures from JSON alone and checks existing Figures 1–3 and 5 byte for byte before leaving them in place.

To score a separate reviewer on v2.0, export blinded inputs, collect one `case_id` and Boolean `accept` per line in `predictions.jsonl`, then score with the same protocol.

```sh
python3 src/exp3_v2_benchmark.py --export-inputs --protocol verbal_only > prompts.jsonl
python3 src/exp3_v2_benchmark.py --predictions predictions.jsonl --protocol verbal_only > scores.json
```

The `grounded` export includes all four observations and numeric discrepancies. In v2.0, `familiar_obs_only` and `counterfactual_obs_only` withhold discrepancies and supply two familiar observations or all four, respectively. For v1.0, use `src/exp3_structured_benchmark.py` in both commands with `verbal_only` or `grounded`.

## License

This repository is source-available under the MIT + No Capture License (MITNC-1.1), `LicenseRef-MITNC-1.1`. See [LICENSE](LICENSE).
