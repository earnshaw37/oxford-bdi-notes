# Multiscale emergence and coarse-graining

After a transient niche signal disappears, does stress recede, remain at the interface or spread across the tissue? Experiment 4 asks which measurements distinguish these outcomes and which distinguish the interventions that preceded them. The [model](../src/exp4_multiscale_emergence.py) is a dimensionless synthetic tissue. Its length and time scales have no calibration to the melanoma samples.

## A local rule on a square lattice

Each site of an $N \times N$ lattice ($N=20$) carries the slow stress variable $x_i$ from [Experiment 1](01_energy_hierarchy_observability.md). Demand $L_i$ recruits a buffer $b_i=\min(L_i,C_i)$ up to local capacity $C_i$. Unserved demand enters the drive twice as strongly as served demand. Coupling of strength $D$ acts along the four nearest-neighbor bonds, with no flux across the exterior.

$$h_i=4[b_i+2(L_i-b_i) - 0.78], \qquad
\dot x_i=x_i-x_i^3+h_i+D\sum_{j\sim i}(x_j-x_i).$$

We represent the keratinocyte niche of [Experiment 2](02_niche_nonautonomous_and_geo.md) as an edge pulse. At distance $r$ columns from the exposed edge, demand rises from 0.77 by $A\exp(-r/1.6)$ for 8 time units. At the background capacity of 0.71, the basal drive is 0.2 and the low equilibrium is −0.878885066. We initialized the lattice at this equilibrium except in the unlimited-capacity control, which starts at its own low equilibrium. A site counts as high when $x_i>0$.

We integrated with Euler steps of $dt=0.2$ and allowed up to 320 time units after withdrawal to classify the outcome. In stochastic trials, each cell also received an independent Gaussian increment of standard deviation $\sigma\sqrt{dt}$ at each step during the pulse. Both the excess demand and the noise ceased at withdrawal.

## Recovery, pinning and propagation

With uniform capacity and no noise, every row follows the same trajectory. We therefore integrated one row for each of 15 pulse amplitudes and 13 coupling strengths. In the [phase diagram](../results/exp4_multiscale_emergence.json), depth counts consecutive high columns from the exposed edge at the end of follow-up.

| Outcome | Defining depth at follow-up | Grid points |
| --- | ---: | ---: |
| Recovery | 0 | 76 |
| Pinned front | 1–19 | 51 |
| Runaway | 20 | 68 |

Halving the time step left all depths unchanged (`half_step_depth_changes = 0`). The largest absolute change in $x$ between the start and end of the final 40 time units was `max_late_change = 3.10862447e-15`. The counts describe this finite grid of parameters.

At $A=0.048$ and $D=0.36$, the high fraction rose from 0.1 at withdrawal to 1.0. The front reached columns 5 and 15 at 10.6 and 59.0 time units after withdrawal. The `isolated` control set $D=0$. Only the exposed column was high at withdrawal and at the end of follow-up (fraction 0.05). With coupling restored and capacity unlimited (`unconstrained`), basal drive fell to −0.04 and the high fraction was 0.0 at both measurements.

At the same amplitude and $D=0.12$, the first two columns remained high. To check whether pinning depended on row symmetry, we perturbed the full lattice during the pulse with $\sigma=0.04$ (`pinned_check`). All 32 trials ended with high fraction 0.1 and none extended beyond column 2.

## Noise-induced nucleation

The isolated low branch ends at drive 0.384900179. A transient excursion past this fold at the edge need not sustain a front in the coupled tissue. At $D=0.36$ we compared a pulse near the propagation threshold ($A=0.032$) with a weaker pulse ($A=0.008$). We used the same Gaussian draws across amplitudes and noise levels, with 128 tissues per condition. After withdrawal we required all cells to settle within 0.001 of the same stable root.

Neither pulse produced runaway without noise. Near threshold, 60/128 tissues ran away at $\sigma=0.15$ and 93/128 at $\sigma=0.175$. The interval [0.15, 0.175] brackets the first sampled crossing of half probability. It is a grid estimate. The pointwise 95% Wilson interval at the lower endpoint already includes one half. At $\sigma=0.25$, the fraction reached 126/128 (0.984375).

Far below threshold the tissue remained buffered. The observed runaway fraction was 0.0 at all nine noise levels, with a pointwise 95% Wilson upper bound of 0.029137996 at each level.

![Figure 5. Phase diagram and noise-induced nucleation, early warning and intervention readouts at the reference dose, and front propagation under two reserve layouts.](../figures/fig5_multiscale_emergence.png)

## Early warning before withdrawal

In a separate set of 256 tissues at $A=0.032$, $D=0.36$ and $\sigma=0.15$, we read out stress at $t=6$, two time units before withdrawal. At most 0.02 of any tissue was high at that point. Eventually 143 tissues reached the high equilibrium throughout.

The mesoscale interface score adds the exposed column's mean stress to $N$ times the fraction of tissue in the largest four-connected high cluster. This expresses cluster area in units of one edge column. The score has no fitted weights. For the single-cell AUC, we compared one uniformly sampled cell from a runaway tissue with one from a recovered tissue. We averaged these rankings over all possible pairs of sites, giving half credit for ties and equal weight to each tissue.

| Readout at $t=6$ | ROC AUC for subsequent runaway |
| --- | ---: |
| Uniformly sampled cell (`single_cell`) | 0.504841717 |
| Tissue mean (`bulk`) | 0.776038121 |
| Edge mean alone | 0.882480352 |
| Largest cluster alone | 0.802989046 |
| Edge and cluster (`interface`) | 0.902716752 |
| Same score after shuffling positions (`shuffled_interface`) | 0.765703323 |

Permuting sites within each tissue preserves its stress histogram while removing the original spatial arrangement. The interface advantage over the bulk mean disappeared under this control. Resampling whole tissues in 1,000 paired bootstrap draws gave a 95% percentile interval of [0.074527779, 0.174250917] for interface minus bulk AUC. This interval addresses only that comparison. The edge mean alone retained much of the discrimination.

## Interventional effective information

How much does the same early measurement reveal about which action we took? We retained the early warning settings ($A=0.032$, $D=0.36$, $\sigma=0.15$). From pulse onset we either removed the edge pulse (niche repair), reduced demand beyond the first two columns, raised capacity throughout the lattice or left the tissue untreated. The four actions had equal probability. We paired the noise draws across actions and used 192 trials per action. Dose measures the total drive removed by each of the two distributed interventions relative to niche repair.

At $t=6$ we pooled the four arms separately for each readout and divided its values into quartiles. The empirical frequencies of the output bins $Y$ under each action $a$ give the plug-in estimate of $I(\mathrm{do}(a);Y)$ in bits. The single-cell distribution again integrates over all sites.

| Dose | Interface (bits) | Bulk (bits) | Single cell (bits) |
| --- | ---: | ---: | ---: |
| 1 | 1.128047298 | 1.194049479 | 0.009967094 |
| 2 (reference) | 1.462999471 | 1.184222307 | 0.02862527 |
| 3 | 1.508841696 | 1.694902158 | 0.062110389 |
| 4 | 1.514221665 | 1.831354967 | 0.105859273 |

At the reference dose the interface score separated niche repair particularly well. All 192 repaired tissues fell in its lowest quartile and no other action reached that bin. The bulk mean carried slightly more information at dose 1 and overtook the interface again at the stronger distributed doses 3 and 4. Using eight bins preserved this ordering at each dose. These estimates compare how well three summaries distinguish the actions. They establish neither intervention efficacy nor a gain over observing the full field.

## A counterexample with quenched disorder

We held the reserve map fixed in time and varied its geometry. Both tissues had 40 cells at capacity 0.77 and the remaining cells at 0.71. In one tissue the extra reserve formed a band two columns wide spanning the lattice. In the other it formed a patch 10 rows by 4 columns with open paths around it. The reserve histograms were identical. Both received a pulse of amplitude 0.05 at $D=0.36$ without noise.

| Measurement | Spanning band (blocked) | Bypassable patch (open) |
| --- | ---: | ---: |
| Initial high fraction at withdrawal | 0.1 | 0.1 |
| Largest cluster fraction at withdrawal | 0.1 | 0.1 |
| Mean stress at withdrawal | −0.641687992 | −0.641226892 |
| Final high fraction | 0.3 | 1.0 |
| Final fraction with sustained capacity boost | 0.1 | 0.1 |
| Boost effect on final fraction | −0.2 | −0.9 |
| Final fraction after identical restart, without boost | 0.3 | 1.0 |

The withdrawal means were close but differed slightly. To remove even this difference, we restarted both geometries from the spanning band's entire withdrawal field. The two final fractions persisted. In the separate intervention comparison, adding 0.05 to capacity everywhere from withdrawal onward gave the same treated endpoint in both tissues. The effects differed because the untreated fronts traveled different distances.

Thus even an exact match on the initial stress field and the reserve histogram leaves the path of the front unresolved. A scalar bulk state that discards the location of reserve cannot determine the outcome here. The early warning result concerns discrimination within a fixed tissue design. Predicting across these two designs also requires information about where the front can pass.
