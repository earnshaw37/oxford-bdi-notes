# What the five anchor studies can resolve

Which variables reach each model, and which comparisons did the authors test? The papers below supply the architecture, measurements and reported performance. The links to Experiments 1–3 identify where this notebook changes the question.

## DCell · Ma et al. (*Nature Methods*, 2018)

[PMID 29505029](https://pubmed.ncbi.nlm.nih.gov/29505029/) · [PMC5882547](https://pmc.ncbi.nlm.nih.gov/articles/PMC5882547/) · [DOI 10.1038/nmeth.4627](https://doi.org/10.1038/nmeth.4627)

DCell maps a binary gene-disruption vector $X_i \in \{0,1\}^M$ to a steady-state phenotype. Its 12-layer visible neural network follows a directed acyclic hierarchy of 2,526 eukaryotic subsystems from Gene Ontology (GO). In the alternative data-driven CliXO hierarchy, 236 undocumented subsystems scored highly on RLIPP.

Within the hierarchy, each subsystem $t$ receives input only from its children and sends its state only to its parents. The state has 20 to 1,075 neurons.

$$O_i(t) = \mathrm{BatchNorm}(\tanh(W^{(t)} I_i(t) + b^{(t)}))$$

$$L_O(t) = \max(20, \lceil 0.3 \times \text{genes in } t \rceil)$$

Ma et al. trained on the Costanzo yeast single- and double-deletion growth and genetic interaction compendia from 2010 (about 3 million examples) and 2016 (about 8 million). Comparisons included FBA, MNMC, GBA and neural networks with permuted hierarchies.

**Experiment 1.** The feedforward graph has no explicit conserved pool shared across branches or slow recurrent state for history absent from the inputs. Our [synthetic cell](01_energy_hierarchy_observability.md) adds both. The [human pair screen](../results/exp1_gi_validation.json) tests reproducibility of double perturbations, leaving conditioning history unresolved.

## Multimodal Cell Map · Schaffer et al. (*Nature*, 2025)

[PMID 40205054](https://pubmed.ncbi.nlm.nih.gov/40205054/) · [PMC12137143](https://pmc.ncbi.nlm.nih.gov/articles/PMC12137143/) · [DOI 10.1038/s41586-025-08878-3](https://doi.org/10.1038/s41586-025-08878-3)

In U2OS osteosarcoma cells, 2,174 Flag–HA AP–MS baits yielded 36,842 interactions among 7,543 proteins. Confocal immunofluorescence covered 10,348 proteins in 20,660 images with nuclear, endoplasmic reticulum and microtubule landmarks. A self-supervised multimodal autoencoder combined reconstruction and triplet contrastive losses to embed the 5,147 proteins common to both modalities in 128 dimensions.

Multiscale community detection resolved 275 assemblies. Thirteen reference structures calibrated physical diameters. GPT-4 informed the Annotation Jamborees for 144 undocumented assemblies. Orthogonal, triplicate 40-fraction U2OS SEC–MS validated 89 assemblies at 5% FDR, including 76/175 (43%) with more than five proteins and 59/96 (61%) with more than fifteen.

**Experiments 1 and 2.** The map describes physical assemblies at equilibrium in one cell line. Perturbation dynamics, [resource reallocation across hosts](01_energy_hierarchy_observability.md) and [tissue microenvironment coupling](02_niche_nonautonomous_and_geo.md) require additional measurements.

## MutationProjector · Kong et al. (*Cancer Discovery*, 2026)

[PMID 42188872](https://pubmed.ncbi.nlm.nih.gov/42188872/) · [PMC13367315](https://pmc.ncbi.nlm.nih.gov/articles/PMC13367315/) · [DOI 10.1158/2159-8290.CD-25-1735](https://doi.org/10.1158/2159-8290.CD-25-1735)

Pretraining used 30,328 solid tumors across 10 cancer types from AACR GENIE and TCGA. Inputs included somatic mutations, copy-number amplifications and deletions in 468 panel genes, plus tumor mutational burden (TMB), aneuploidy and genome mutational signatures. Transformer-style `GATv2Conv` layers propagated information across eight networks covering physical binding, transcriptional regulation, phosphorylation, ubiquitination, genetic interactions, DNA repair protein interactions and functional associations including STRING.

The three-term binary cross-entropy loss combined masked gene reconstruction with supervised cancer type and tumor-infiltrating lymphocyte (TIL) status prediction. Downstream classifiers used the 10-dimensional pretreatment embedding across 3,362 patients. Selected cohorts are shown below.

| Task | Training | Independent testing |
| --- | ---: | --- |
| Anti-PD-1/PD-L1 response | 94 | Bladder 130, lung 229, melanoma 144 |
| Cisplatin response | 237 | Bladder 42 |
| Lung adenocarcinoma metastasis | 1,974 | 128 |

**Experiments 1 and 2.** Calling MutationProjector purely cell-autonomous would overlook the tumor-level covariates and TIL supervision. It compresses baseline bulk alterations over static cell-intrinsic graphs. The embedding has no explicit [conditioning history](01_energy_hierarchy_observability.md) or [separate tumor and niche genotypes](02_niche_nonautonomous_and_geo.md).

## LLM gene set evaluation · Hu et al. (*Nature Methods*, 2025)

[PMID 39609565](https://pubmed.ncbi.nlm.nih.gov/39609565/) · [PMC11725441](https://pmc.ncbi.nlm.nih.gov/articles/PMC11725441/) · [DOI 10.1038/s41592-024-02525-x](https://doi.org/10.1038/s41592-024-02525-x)

A seven-section prompt at temperature 0.0 asked GPT-4, GPT-3.5, Gemini Pro, Llama2 and Mixtral for a process name, supporting essay and confidence in $[0,1]$. Zero meant “system of unrelated proteins”. A separate prompt checked citations.

Task 1 tested GO naming. At the 95th similarity percentile, GPT-4 recovered 642/1,000 GO-CC and 757/1,000 GO-MF names. Task 2 covered omics gene clusters. The confidence set ($n=300$) included real sets, 50/50 mixtures with random genes and fully random sets. GPT-4 assigned zero confidence to 87% of random sets and at least medium confidence to 96% of real sets. At BH-adjusted $P \le 0.05$, g:Profiler rejected 73% of random sets but called nearly all mixtures significant.

**Experiment 3.** Naming a process and recognizing random contamination leave a different error untested. A fully coherent process can be assigned to the wrong compartment. The [frozen claims and blinded evaluation](03_agentic_rebuttal_and_digital_cell_audit.md) test that distinction.

## Melanoma desmosomes and the microenvironment · Baron et al. (*Nature Genetics*, 2025)

[PMID 40240879](https://pubmed.ncbi.nlm.nih.gov/40240879/) · [PMC12204749](https://pmc.ncbi.nlm.nih.gov/articles/PMC12204749/) · [DOI 10.1038/s41588-025-02163-9](https://doi.org/10.1038/s41588-025-02163-9)

Alongside the primary versus metastatic TCGA-SKCM comparison, the authors profiled 18 primary melanomas by bulk whole-exome sequencing (WES), nine desmosome-mutant and nine wild type. Eight underwent NanoString GeoMx WTA spatial transcriptomics and ten underwent DSP/SOX10/JUP immunofluorescence. Supplementary Table 2 and [Figshare 28281854](https://api.figshare.com/v2/articles/28281854) place mutation data outside the [GSE291159](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE291159) expression workbook.

The single-cell methods describe inDrop on two primary tumors, about 1,000 cells each. Figure 2b shows 1,109 cells from melanoma 1. [GSE291160](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE291160) titles use donor labels 1, 2 and 3 across matrices totaling 8,000 cells. [Figshare 28281845](https://api.figshare.com/v2/articles/28281845) specifies 10x. The donor and platform records remain inconsistent.

**Experiment 2.** Stable `DSP` shRNA knockdown in HaCaT keratinocytes stimulated melanoma proliferation through paracrine signaling in coculture and keratinocyte-conditioned medium. This motivates separate [`do_k` and `do_m` interventions](02_niche_nonautonomous_and_geo.md). Without a segment-to-WES link, the [expression reanalysis](../results/exp2_geo_confrontation.json) cannot evaluate the mutation-stratified claim.
