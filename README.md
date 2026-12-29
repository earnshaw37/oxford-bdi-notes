# oxford-bdi-notes

A methodological research notebook on what hierarchical digital cell models and agentic discovery workflows can infer from a given assay. The central question is whether strong predictive accuracy under familiar conditions identifies what will change under perturbation, host-context shift, or compartment removal.

**Lineage A** follows DCell, the Multimodal Cell Map and MutationProjector from subcellular hierarchies to genotype-to-phenotype prediction. We compare a dynamical cell with finite resources to human combinatorial CRISPRi pairs ([GSE116198](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE116198)).

**Lineage B** links gene-set interpretation to non-cell-autonomous melanoma biology. We compare a two-compartment niche model to public single-cell ([GSE291160](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE291160)) and spatial ([GSE291159](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE291159)) melanoma expression data.

A [primary-source audit](notes/05_anchor_architecture_audit.md) maps the five studies to these experiments. The two lines of work meet in audits of fitted digital cells and a frozen 36-case benchmark with [archived DeepSeek judgments](results/exp3_live_llm_eval.json).

## Key findings and boundaries

| Question | Finding | Boundary / revision |
| --- | --- | --- |
| Can a nonlinear readout recover hidden history? | Both static models reached the [synthetic Bayes ceiling](results/exp1_energy_hierarchy.json) of 0.9245. In [GSE116198](results/exp1_gi_confrontation.json), quadratic and MLP R² were similar on held-out pairs (0.811088964 vs 0.810604795 in K562, 0.975078199 vs 0.973311218 in Jurkat). | Monostable synthetic strata were predictable. The bound applies when two histories give the same measured inputs and different outcomes. |
| Do extreme interactions replicate? | With [disjoint guides](results/exp1_gi_validation.json), just 17/1,022 K562 and 0/23 Jurkat rescue calls replicated at +0.05. Direct transfer R² on the top 1% was negative in both lines and both holdouts. Target-half MLP R² stayed positive. | None of seven examples was confirmed. Two failed directly and five lacked enough guides. Strong interactions remained more frequent in K562 across all three readouts, which share experimental material. |
| Does strong primary-biopsy fit identify the causal compartment? | In [Regime A](results/exp2_niche_toy.json), primary R² was 0.953795221 and keratinocyte (`do_k`) signs were right, yet melanoma knockdown (`do_m`) predicted +0.073182066 against truth 0 and transfer R² fell to −171.065762145. Regime B reversed every `do_k` sign. | Even with compartment resolution and a known niche gate, adding $\sigma=0.08$ adhesion error drove transfer R² from 0.949085579 to −23.401217121 via intercept attenuation bias. |
| What survives in public melanoma expression data? | In [GSE291160](results/exp2_geo_confrontation.json), pooled KRT-like / MEL-like per-cell DES ratios were 20.859034483 raw and 46.523383362 depth-normalized. In GSE291159, DES tracked KRT across all ROIs (ρ = 0.881350413) and inside MEL-rich ROIs (ρ = 0.806372549). | Spatial nearest KRT→MEL pairing showed no inverse proliferation link (ρ = −0.024615613, exact blocked $p=0.925925926$). Separating low-signal ROIs collapsed the apparent mixed-region DES–PROL correlation from 0.654545455 to −0.035714286. Donor/platform reconciliation and GeoMx mutation linkage remain `[UNVERIFIED / 待核]`. |
| Does verbal debate improve discrimination? | The [synthetic verbal ranking](results/exp3_structured_benchmark.json) had AUC = 0. [DeepSeek](results/exp3_live_llm_eval.json) got 34/36 right from claims alone. Debate removed one false positive but reduced true accepts from 11/12 to 3/12. | Wording in v1.0 leaks class information. Four prose observations restored 11/12 true accepts but left 2/12 coherent false accepts. The quantitative gate rejected both. Blinding was self-reported for one model family. |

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

![Figure 4. Gaussian ROC curves, six local proxies, four live DeepSeek protocols and simulated probe reliability.](figures/fig4_rebuttal_roc_and_audit.png)

The [Gaussian model](results/exp3_agentic_audit.json) gives coherent errors a higher verbal prior than true mechanisms (left). The upper and lower tables compare six deterministic rules and four live protocols on the same 36 cases (right). The claim-only run reached 0.944444444 accuracy, which fell to 0.75 after rebuttal. Only the local four-probe gate combined perfect sensitivity with zero false positives. At 90% independent probe reliability its expected sensitivity falls to 0.6561. See [Note 3](notes/03_agentic_rebuttal_and_digital_cell_audit.md).

## Repository map

- Five [notes](notes/) cover [energy and CRISPRi](notes/01_energy_hierarchy_observability.md), [niche models and melanoma](notes/02_niche_nonautonomous_and_geo.md), [rebuttal and auditing](notes/03_agentic_rebuttal_and_digital_cell_audit.md), the [falsification ledger](notes/04_falsification_ledger.md) and the [five anchor studies](notes/05_anchor_architecture_audit.md).
- The [frozen benchmark](benchmarks/exp3_audit_cases.json) contains 12 random decoys, 12 coherent misattributions, 12 true mechanisms and 144 probes.
- [Source scripts](src/) include the [guide and readout validation](src/exp1_gi_validation.py), [structured scorer](src/exp3_structured_benchmark.py), [offline live audit](src/exp3_live_llm_audit.py) and [figure renderer](src/make_figures.py).
- Eight [JSON summaries](results/) supply the results for the experiments and all four [200 DPI figures](figures/). The plots contain no embedded text metadata.
- [Archived predictions](results/external_runs/) contain four immutable DeepSeek JSONL files with one Boolean verdict per case.
- The [test suite](tests/test_suite.py) checks the experiments, archive integrity, public numbers and links, figure regeneration and portability.

## Reproduce

From the repository root, install the pinned dependencies in an isolated Python environment. The following run uses the archived predictions and saved GEO summaries. It requires no network access after installation.

```sh
pip install -r requirements.txt
python3 src/run_all.py --skip-geo
pytest -v
```

- `--skip-geo` (alias `--skip-external`) regenerates five JSON summaries and all four figures. It preserves the three GEO summaries, including the [guide-disjoint validation](results/exp1_gi_validation.json).
- For all eight summaries, run `python3 src/run_all.py` with the public inputs in `data_cache/` or supply `--data-dir`. Use `--download` to fetch missing files for GSE116198, GSE291160 and GSE291159.
- `python3 src/exp3_live_llm_audit.py` rebuilds only the [live evaluation](results/exp3_live_llm_eval.json) from the benchmark and four archives. It never contacts a model. `python3 src/make_figures.py` redraws the figures from JSON alone.

To score a separate reviewer, export blinded inputs, collect one `case_id` and Boolean `accept` per line in `predictions.jsonl`, then score with the same protocol.

```sh
python3 src/exp3_structured_benchmark.py --export-inputs --protocol verbal_only > prompts.jsonl
python3 src/exp3_structured_benchmark.py --predictions predictions.jsonl --protocol verbal_only > scores.json
```

The standard `grounded` export includes all four observations and numeric discrepancies. The archived observation runs withheld every discrepancy and used either the two familiar observations or all four.

## License

This repository is source-available under the MIT + No Capture License (MITNC-1.1), `LicenseRef-MITNC-1.1`. See [LICENSE](LICENSE).
