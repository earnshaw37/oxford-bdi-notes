# oxford-bdi-notes

An open methodological research notebook on what hierarchical digital cell models and agentic discovery workflows can infer from a given assay. The central question is whether strong predictive accuracy under familiar conditions identifies what will change under perturbation, host-context shift, or compartment removal.

**Lineage A** follows DCell, the Multimodal Cell Map, and MutationProjector from subcellular hierarchies to genotype-to-phenotype prediction, confronting a minimal finite-pool dynamical cell against human combinatorial CRISPRi pairs ([GSE116198](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE116198)). **Lineage B** links gene-set interpretation to non-cell-autonomous melanoma biology, confronting a two-compartment niche model against public single-cell ([GSE291160](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE291160)) and spatial ([GSE291159](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE291159)) melanoma expression data. They intersect in analytical debate phase diagrams, live audits of fitted digital cells, and a frozen 36-case structured audit benchmark.

## Key findings and boundaries

| Question | Finding | Boundary / revision |
| --- | --- | --- |
| Can a nonlinear readout overcome hidden state or missing context? | In the synthetic cell, logistic regression and an MLP both hit the exact balanced Bayes ceiling of 0.9245. In [GSE116198](results/exp1_gi_confrontation.json), quadratic OLS and an MLP plateaued together on held-out pairs (0.811088964 vs 0.810604795 in K562; 0.975078199 vs 0.973311218 in Jurkat). | Static models succeeded on monostable synthetic strata (1.0) and smooth human pair averages. Relative raw loss tails (`q99/median`) fell from $k=1$ to $k=2$ rather than spiking, and cross-replicate tail selection exposed winner's-curse asymmetry. |
| Does strong primary-biopsy fit identify the causal compartment? | In [Regime A](results/exp2_niche_toy.json), primary R² was 0.953795221 and keratinocyte (`do_k`) signs were right, yet melanoma knockdown (`do_m`) predicted +0.073182066 against truth 0 and transfer R² fell to −171.065762145. Regime B reversed every `do_k` sign. | Even with compartment resolution and a known niche gate, adding $\sigma=0.08$ adhesion error drove transfer R² from 0.949085579 to −23.401217121 via intercept attenuation bias. |
| What survives in public melanoma expression data? | In [GSE291160](results/exp2_geo_confrontation.json), pooled KRT-like / MEL-like per-cell DES ratios were 20.859034483 raw and 46.523383362 depth-normalized. In GSE291159, DES tracked KRT across all ROIs (ρ = 0.881350413) and inside MEL-rich ROIs (ρ = 0.806372549). | Spatial nearest KRT→MEL pairing showed no inverse proliferation link (ρ = −0.024615613, exact blocked $p=0.925925926$). Separating low-signal ROIs collapsed the apparent mixed-region DES–PROL correlation from 0.654545455 to −0.035714286. Donor/platform reconciliation and GeoMx mutation linkage remain `[UNVERIFIED / 待核]`. |
| Can verbal rebuttal suppress coherent misattributions? | In the [Gaussian debate](results/exp3_agentic_audit.json) and [frozen 36-case proxy benchmark](results/exp3_structured_benchmark.json), verbal thresholds yield an inverted ROC (coherent FPR exceeds true TPR; discrete AUC = 0). External counterfactual evidence breaks that ceiling. | Familiar-envelope probes miss coherent errors (0% detection in fitted audits; 1.0 coherent FPR in the benchmark). With four independent probes at 90% per-probe reliability, requiring all four to pass reduces expected sensitivity to 0.6561. Live LLM evaluation remains `[UNVERIFIED / 待核]`. |

## Visual overview

### 1. Host resource limits, hidden history, and human CRISPRi pairs

![Figure 1. Synthetic resource limits and observability alongside GSE116198 human CRISPRi pairs.](figures/fig1_energy_and_gi.png)

A finite shared folding pool creates a bounded fitness cliff, sign-flip rescue, and an assay-specific static Bayes limit (left). On 106,030 K562 and 106,953 Jurkat CRISPRi gene pairs, quadratic and MLP models plateau together on smooth averages while diverging from replicate references in the K562 tail, accompanied by 748 K562 and 8 Jurkat replicate-concordant directed rescue candidates at $\ge +0.05$ (right). See [Note 1](notes/01_energy_hierarchy_observability.md).

### 2. Mixed-biopsy interventions and deconvolution noise

![Figure 2. Two niche sampling regimes and transfer breakdown under noisy keratinocyte adhesion measurement.](figures/fig2_niche_and_deconvolution.png)

High primary-biopsy R² coexists with spurious melanoma-autonomous predictions in sign-aligned mimicry (Regime A), complete keratinocyte sign reversal in Simpson reversal (Regime B), and severe transfer failure in both (left). Resolving keratinocyte adhesion with $\sigma=0.08$ measurement error attenuates the field slope from 0.597399898 to 0.195552558 and inflates the intercept from 0.097738189 to 0.370601031, breaking $N=0$ transfer (right). See [Note 2](notes/02_niche_nonautonomous_and_geo.md).

### 3. Single-cell enrichment and spatial stratification in melanoma GEO data

![Figure 3. Desmosome enrichment in GSE291160 single cells and lineage-stratified spatial associations in GSE291159.](figures/fig3_geo_spatial_stratification.png)

Desmosome expression concentrates in keratinocyte-like single cells across matrices containing both lineages, while `SKCMHs0` contains no KRT-like cells (left). In GeoMx ROIs, DES tracks KRT even within MEL-rich volumes, pooling low-signal and interface ROIs creates a spurious positive DES–PROL correlation that vanishes on the interface subset, and nearest KRT→MEL pairing shows no inverse proliferation association (right). See [Note 2](notes/02_niche_nonautonomous_and_geo.md).

### 4. Verbal ROC inversion and structured counterfactual auditing

![Figure 4. Gaussian debate ROC curves and frozen 36-case structured audit proxy results.](figures/fig4_rebuttal_roc_and_audit.png)

When canonical priors favor coherent misattributions over counterintuitive cross-scale mechanisms, verbal skepticism sweeps remain strictly below the diagonal until external counterfactual evidence ($\tau > \tau_c$) rotates the decision axis (left). On the 36 frozen synthetic cases (`local_deterministic_proxy`), only outside-envelope counterfactual probes reject all coherent errors, with sensitivity trading off against per-probe reliability when every probe must pass (right). See [Note 3](notes/03_agentic_rebuttal_and_digital_cell_audit.md).

## Repository map

- [notes/](notes/): Four concise methodological notes covering [energy/observability and GSE116198](notes/01_energy_hierarchy_observability.md), [niche models and melanoma GEO data](notes/02_niche_nonautonomous_and_geo.md), [rebuttal dynamics and structured auditing](notes/03_agentic_rebuttal_and_digital_cell_audit.md), and the [falsification ledger](notes/04_falsification_ledger.md).
- [benchmarks/exp3_audit_cases.json](benchmarks/exp3_audit_cases.json): Frozen 36-case synthetic audit suite (12 random decoys, 12 surface-coherent misattributions, 12 cross-scale mechanisms; 144 probes).
- [figures/](figures/): Four deterministic 200 DPI PNG figures rendered solely from `results/*.json` with stripped metadata.
- [src/](src/): Reproducible modeling, GEO confrontation, structured benchmark scoring, and plotting scripts.
- [results/](results/): Six canonical deterministic JSON summaries backing all tables and figures.
- [tests/test_suite.py](tests/test_suite.py): Automated verification of mechanistic invariants, prose-to-JSON decimal consistency, figure determinism, and repository portability.

## Reproduce

From the top-level directory in an isolated Python environment, install the pinned dependencies and choose a run mode:

```sh
pip install -r requirements.txt
python3 src/run_all.py --skip-external
python3 src/run_all.py --download
python3 src/make_figures.py
pytest
```

- `--skip-external` (alias `--skip-geo`) runs all synthetic models, the local structured benchmark, and figure regeneration without network access, preserving saved external-data summaries.
- `--download` fetches missing public NCBI GEO inputs (`GSE116198`, `GSE291160`, `GSE291159`) into gitignored `data_cache/` and refreshes all six summaries and four figures.
- Live retrieval from NCBI GEO FTP into an empty directory has been verified separately for all three public datasets to match the saved JSON summaries byte-for-byte; unit tests mock network retrieval for offline reliability.
- To evaluate an external model or live LLM API on the frozen structured benchmark (leaving local proxy summaries untouched):

```sh
python3 src/exp3_structured_benchmark.py --export-inputs --protocol verbal_only > prompts.jsonl
python3 src/exp3_structured_benchmark.py --predictions predictions.jsonl --protocol verbal_only > scores.json
```

Use `--protocol grounded` to include per-probe observations and discrepancy scores. Live LLM API evaluations have not yet been run (`[UNVERIFIED / 待核]`).

## License

The repository plans to adopt the `MITNC-1.0` non-commercial license. Adoption is pending.
