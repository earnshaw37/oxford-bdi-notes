# oxford-bdi-notes

An open methodological research notebook on what digital cell models can infer from a given assay. The central question is whether a model that predicts well under familiar conditions can identify what will change after an intervention.

**Lineage A** follows DCell, the Multimodal Cell Map and MutationProjector from biological hierarchies to predictions from genotype. **Lineage B** links gene-set interpretation to the melanoma niche, where assigning a process to the correct cell type matters. They intersect in an executable audit that asks which observation could distinguish competing mechanisms.

## Findings

| Question | Result | Scope |
| --- | --- | --- |
| Can a nonlinear readout recover hidden history? | Logistic regression and an MLP both reached the balanced snapshot ceiling of 0.9245. | Identical snapshots with discordant outcomes limit any static rule on this assay. |
| Does the correct intervention sign suffice? | In regime A, primary R² was 0.953795221. The bulk model predicted a melanoma knockdown effect of +0.073182066 when the true effect was zero. | Regime B also reversed every keratinocyte knockdown sign. |
| Where is the desmosome signal? | The pooled ratio of mean raw counts per cell in KRT-like versus MEL-like cells was 20.859034483. | The spatial data showed no consistent inverse association with proliferation. |
| Which audits detect the error? | At R² < 0.84, detection fell from 0.75 to 0 under skewed histories. The paired history probe detected every failure. | These are simulated audits with matched controls. |

## Repository map

- [Energy, hierarchy and observability](notes/01_energy_hierarchy_observability.md) examines resource limits and hidden state.
- [Niche effects and GEO](notes/02_niche_nonautonomous_and_geo.md) compares the synthetic interventions with expression evidence from [GSE291160](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE291160) and [GSE291159](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE291159).
- [Rebuttal and digital cell audits](notes/03_agentic_rebuttal_and_digital_cell_audit.md) separates verbal agreement from experimental evidence.
- [Falsification ledger](notes/04_falsification_ledger.md) records surviving claims, revisions and open checks.
- [Source](src/), [JSON results](results/) and [tests](tests/test_suite.py) contain the implementations, numerical evidence and consistency checks.

## Reproduce

From the top-level directory in an isolated Python environment, install the pinned dependencies and choose a run mode.

```sh
pip install -r requirements.txt
python3 src/run_all.py --skip-geo
python3 src/run_all.py --download
pytest
```

`--skip-geo` runs the synthetic experiments and preserves the GEO summary. `--download` runs everything and fetches missing public inputs into `data_cache/`. With both files cached, `python3 src/run_all.py` refreshes all summaries offline. Unit tests mock network retrieval for offline reliability, and live retrieval from NCBI GEO FTP into an empty directory has been verified separately to match `results/exp2_geo_confrontation.json` byte-for-byte.

## License

The repository plans to adopt the `MITNC-1.0` non-commercial license. Adoption is pending.
