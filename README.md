# afm_to_structure: molecular structures from CO-tip AFM with an agent loop

Microscopy Hackathon 3, Challenge 1.4, "Molecular Structure Determination by High-resolution SPM" (Eric Altman, Yale;
Percy Zahl, BNL). Team: Nishant Kumar, Ankit Bansal, Mikhail Petrov.

The model reads atoms and bonds from a stack of CO-tip frequency-shift (Δf) maps at many heights, turns them into a
first guess, and lets three Claude agents evolve candidate molecules. Code builds, relaxes and simulates every candidate and
scores it against the measurement at four tip heights, so the agents only ever write SMILES. The simulation leaves out
point-charge electrostatics, and with that choice the score ranks the true structure first on all three reference
molecules we tested.

This repository holds the final model and what is needed to check it: the code, the frozen settings, the result
summaries and figures, the checks, and the 2-page report and 6-slide deck in [submission/](submission/). Raw data,
model weights and paper figures are not included.

## What works

| Result | Evidence |
|---|---|
| The first guess finds the atoms and bonds of TOAT from the images alone | 25 of 25 heavy atoms and 29 of 30 bonds within 0.5 Å |
| The score ranks the true structure first on every reference molecule | TOAT 0.853, TOAT-Cl-2Br 0.824, H2Pc 0.842, each first in its pool of loop candidates |
| Told only "C, H, N, O", the loop proposes TOAT in its first generation and ranks it first | [TOAT best vs truth](experiments/12_ridge_agent_loop/runs/TOAT/xhigh1_noq/best_vs_truth.png) |
| On TOAT-Cl-2Br the loop finds the right core with halogens on the right three sites | best seed is TOAT with three Br, where the truth has two Br and one Cl |
| Bold "jump" proposals get the search out of small edits | on meteorite molecule M4 the first jump generation raised the best score from 0.599 to 0.644; after twelve generations the best is 0.657 |
| On meteorite molecule M1 the loop improves over generations and proposes linked ring units, like the published potential structure | best score 0.59 to 0.70 over four runs |

No meteorite candidate here is claimed as an identification.

## Example results on the meteorite molecules

![Best candidate of the final runs on M1, M4 and M3, drawn on the measured Δf at its fitted pose, next to its structure](experiments/12_ridge_agent_loop/figures/meteorite_best.png)

*Best candidate of the final run on each meteorite molecule, at its fitted pose on the closest Δf height (left), and its
structure (right). Atoms are cyan (C), blue (N) and red (O).*

| Molecule | Generations | Best structure | V0 | Outline overlap | Cost | Every candidate by generation |
|---|---|---|---|---|---|---|
| M1 (run 3) | 10 | carbazole linked to a methyl naphthobenzofuran, C29H19NO, from a crossover | 0.672 | 0.73 | $4.48 | [evolution_structures.png](experiments/12_ridge_agent_loop/runs/M1/run3/evolution_structures.png) |
| M4 | 13 | eight-ring fused fan with NH2, two OH and a methyl, C31H19NO2, from a crossover | 0.657 | 0.82 | $7.75 | [evolution_structures.png](experiments/12_ridge_agent_loop/runs/M4/run1_noq/evolution_structures.png) |
| M3 | 10 | truxene core with naphthyl and pyrenyl arms, C63H38, from a jump | 0.396 | 0.53 | $7.55 | [evolution_structures.png](experiments/12_ridge_agent_loop/runs/M3/run1_noq/evolution_structures.png) |

M1 and M4 cover most of the molecule; M1 has rings joined by a single bond, like the published potential structure.
M3 leaves the upper right lobe uncovered and its formula is not on the FT-ICR list, so it is far from a match. Each
run folder also has `evolution.png`, candidate strips per generation and `run.json` with every candidate, its scores
and the agents' reasons. The figure is made by `scripts/make_12_examples.py`.

## Architecture

![Architecture: inputs, ingest, bond-ridge map and ASD-AFM network, first guess, then the agent loop of design agent, forward pass, comparison agent and review agent](experiments/12_ridge_agent_loop/figures/diag1_workflow.png)

*Blue boxes are Claude agent calls; black boxes are code. Everything that touches images or physics is code.*

```
input folder (Δf and current maps at many heights, FT-ICR formula list)
  │
  ├─ P1 ingest: pick the scans of the molecule, register heights, crop          src/exp12/ingest.py
  ├─ P2 image combination and P2b ASD-AFM atoms                                 src/exp12/fuse.py, asd.py
  ├─ P3 bond-ridge map and ridge graph                                          src/exp12/ridge.py
  ├─ P4 first guess: ASD-AFM atoms, bonds checked on the ridge map              src/exp12/combine.py
  │
  └─ agent loop, up to 10 generations                                           src/exp12/loop.py
        design agent (generation 0): 5 SMILES from the images and the first guess
        forward pass (code): 3D structure, relaxation, Δf simulation            src/exp12/forward.py
        score V0 (code): masked, high-passed correlation over pose and height   src/afm2struct/score.py
        comparison agent: mismatches of each new candidate, region by region     src/exp12/compare.py
        review agent: next generation = best kept + 1 edit + 1 crossover + 1 grow + 1 jump
```

### 1. Ingest

`scripts/exp12_build_input.py` builds `experiments/12_ridge_agent_loop/input/` from the raw downloads, and
`input/manifest.json` lists every file with its sha256. Reference molecules get `ground_truth/truth.smi`, which the
agents never see. Unknown molecules get the FT-ICR formula list. The published structures of the meteorite molecules
are never put into `input/`.

`src/exp12/ingest.py` finds the molecule in each scan, registers every height to the closest one, and keeps four
scored Δf planes plus one held-out plane. It also keeps every height with its current map in `stack.npz` for the first
guess.

### 2. First guess: atoms from ASD-AFM, bonds from the bond-ridge map

- **Atoms.** ASD-AFM (Alldritt et al., Sci. Adv. 6, eaay6913, 2020), a 3D network trained on simulated CO-tip stacks,
  reads ten heights 0.1 Å apart and returns an atom map and a height map. Atoms are the peaks of the height map.
- **Bond-ridge map.** Bonds show as bright lines in close-height Δf images. For each height we compute the
  scale-normalised Hessian ridge strength, scale it inside the molecule mask and average over heights.
- **Bonds.** Two atoms 1.1 to 1.8 Å apart are bonded when the line between them is bright on the ridge map.

**Current maps as a density image.** The tunnelling current follows the electronic density of states near the Fermi
level, so the first design fused the Δf heights with the current maps into one density image before tracing bonds
(`src/exp12/fuse.py`, image F2). Compared with the Δf heights alone (F1), adding the current raised bond recall at
fixed thresholds from 0.57 to 0.70 on TOAT and from 0.44 to 0.46 on H2Pc, and lowered it from 0.61 to 0.58 on
TOAT-Cl-2Br, with precision about the same (`processing/T2.json`). The final first guess, ASD-AFM atoms with bonds checked on the Δf
ridge map, found more atoms and bonds on all three molecules than the ridge graph of the fused image (TOAT bonds 29 of
30 against 8), so it uses Δf only. The current
maps stay registered with every height in `stack.npz`.

The first guess goes to the design agent as a drawing on the measured image, never as SMILES.

![How the bond-ridge map is built from the Δf heights of M1](experiments/12_ridge_agent_loop/figures/diag2_bond_ridges.png)

*Building the bond-ridge map of M1: each registered height is cleaned, its Hessian ridge strength computed and scaled,
and the heights averaged.*

![First guess on TOAT, TOAT-Cl-2Br, H2Pc and the M1 bond-ridge map](submission/figs/fig_first_guess.png)

*First guess (cyan atoms and bonds) on the closest Δf height of the three reference molecules, and on the bond-ridge
map of M1 (white). Scale bar 5 Å.*

| Molecule | Heavy atoms found | Bonds found |
|---|---|---|
| TOAT | 25 of 25 | 29 of 30 |
| TOAT-Cl-2Br | 19 of 28 | 15 of 33 |
| H2Pc | 33 of 40 | 25 of 48 |

### 3. Forward pass

![Forward pass: SMILES, 3D conformers, relaxation, Δf simulation without point charges, match and score, shown on TOAT](experiments/12_ridge_agent_loop/figures/diag3_forward_pass.png)

*The forward pass on the true TOAT structure: its heavy atoms at the fitted pose, the simulated closest-height Δf, and
the measurement it is scored against (V0 0.85).*

For one SMILES (`src/exp12/forward.py`, which calls the frozen code in `src/afm2struct/` and `scripts/solve.py`):

1. RDKit ETKDG builds 3D conformers.
2. MACE-OFF23 (Kovács et al., JACS 147, 17598, 2025) relaxes them under a soft harmonic wall of 0.2 eV/Å² that holds
   the heavy atoms near one plane, as on a metal surface. The surface itself is not simulated.
3. ppafm (Hapala et al., PRB 90, 085421, 2014) simulates the CO-tip Δf stack at 0.1 Å steps with Lennard-Jones forces
   and no point-charge electrostatics (`Forward(..., noq=True)`, set by `EXP12_NOQ=1`).
4. The simulated stack is matched to the measurement and scored.

Results are cached by a SHA-1 of the SMILES under a file lock, so parallel runs share the cache.

### 4. Score V0

1. Every measured and simulated plane is high-passed by subtracting a Gaussian blur of σ = 2.5 Å.
2. The molecule mask comes from the closest measured plane: pixels where |Δf − median| is above 15% of the maximum,
   largest blob, dilated by 1 Å.
3. Inside the mask, each measured plane is compared with a simulated plane by zero-mean normalised cross-correlation.
4. The four planes are weighted 0.5, 1, 2 and 3 from far to close.
5. The best value over rotation, mirror, shift (up to 3 Å) and simulated height is the score.

A candidate whose simulated outline overlaps the measured one by less than IoU 0.5 is ranked one point lower. The
fifth measured plane is held out and only reported. Example: the TOAT truth gets
(0.5 × 0.50 + 0.92 + 2 × 0.90 + 3 × 0.86)/6.5 = 0.85.

### 5. Agent loop

![One generation of the agent loop: which steps are Claude calls and which are code](experiments/12_ridge_agent_loop/figures/diag4_ga_loop.png)

*One generation. Top row: Claude agent calls. Bottom row: the code tools they hand off to.*

Three Pydantic AI agents with structured output run on the Claude API (Opus 5.5 by default, Fable 5.2 as an option),
with adaptive thinking and the server-side refusal fallback.

- **Design agent, generation 0.** Sees the closest Δf plane, the bond-ridge map, the first guess drawn on the image
  and the formula list, and returns five SMILES with a reason each.
- **Comparison agent, once per new candidate.** Sees measured and simulated planes side by side and a 3×3 region table
  made by code (ridge length missing or extra, local correlation), and lists the mismatches by region.
- **Review agent, once per generation.** Sees the ranked population, the comparisons and the operator history. Code
  keeps the best candidate, and the agent writes one targeted edit, one crossover, one grow and one jump
  (`EXP12_JUMPS=1`). A grow keeps the best structure's core and adds or re-fuses one or two rings where the
  comparisons show missing contrast. A jump is a new ring skeleton, not an edit of any earlier candidate, with at
  least two more rings than the best, laid out to cover the whole outline. Before simulation, code rejects a jump
  whose Morgan fingerprint similarity (Tanimoto, radius 2) to any earlier candidate is above 0.6, and a grow above
  0.75 or one that adds no ring. The jump limit is a setting (`EXP12_JUMP_SIM`); M3, whose large candidates share
  pyrene and perylene arms, uses 0.7. The agent gets one retry call with the reasons for the rejected children. Without
  the setting, the agent writes two edits, one crossover and one mutation, as in the earlier runs.
- **Code checks** every SMILES with RDKit, removes repeats, and flags formulas that are not on the FT-ICR list. If
  fewer than four valid children come back, code fills up with neighbours from the experiment 09 edit generator,
  skipping any with an O–O or N–O bond.
- The loop stops after the set number of generations or at the cost cap. A stopped run resumes from its last finished
  generation. A run resumed with a different simulation setting is first rescored in full, and the old scores are kept.

### 6. Leakage controls

- The loop refuses to open any path containing `paper_sealed` or `paper_gt`, and draws every image itself.
- Every prompt is checked for `paper_sealed`, `paper_gt`, `paper`, `Frye` and `Fig. 10` before it is sent.
- For reference molecules the agents get only the element list (for TOAT, "C, H, N, O"), with no formula, size or
  name. A prompt that contains the truth SMILES, formula or name is refused.
- After a run, `loop_report` scans every logged prompt again. Every run here has zero hits.

## Why it works

**Physics decides which candidate wins.** The agents propose and edit, but code builds every candidate in 3D, relaxes
it, simulates it and compares it with the measurement at four heights. A wrong idea costs one simulation, and the
ranking never depends on what an agent says about its own candidate.

**The agents get the image's own hints.** The first guess and the bond-ridge map show the design agent where the rings
and bonds are, and the region table shows the review agent which part of the image a candidate gets wrong. On TOAT this
was enough to propose the exact molecule among the first five seeds, from the element list alone.

**The simulation matches what the CO tip sees at these heights.** The measured contrast follows the rings and bonds of
the molecule. Point charges from a quantum-chemistry calculation add features the measurement does not show; on TOAT
they put bright spots at the three oxygens and dark gaps between the ring lobes (middle row below). Without them the
true structure's correlation rises at every height on all three reference molecules, and most at the farthest height
(TOAT 0.26 to 0.50, TOAT-Cl-2Br 0.54 to 0.63, H2Pc 0.71 to 0.75).

![TOAT measured planes and the true structure simulated with and without charges](experiments/12_ridge_agent_loop/score_tests/noq_planes.png)

*TOAT, high-passed as the score sees it: measured Δf (top) and the true structure simulated with point charges
(middle) and without (bottom), at four heights. Numbers are the correlations per height. The same figure for
[TOAT-Cl-2Br](experiments/12_ridge_agent_loop/score_tests/noq_planes_TOAT-Cl-2Br.png) and
[H2Pc](experiments/12_ridge_agent_loop/score_tests/noq_planes_H2Pc.png).*

![V0 of every candidate with charges on and off, for TOAT, TOAT-Cl-2Br and H2Pc](experiments/12_ridge_agent_loop/score_tests/noq_slope.png)

*V0 of each candidate with point charges on and off. Orange: the true structure; grey: the generation-0 seeds of the
loop. Without charges the true structure ranks first on all three, and its lead over the best seed grows (TOAT −0.071
to +0.028, TOAT-Cl-2Br +0.016 to +0.025, H2Pc +0.184 to +0.223).*

**Jumps keep the search from settling.** With two edits and one mutation per generation, the M4 run spent four
generations adding OH, ketone or phenyl groups to cores of the same size, and its best fitted only part of the bright
region. In the first generation with jumps, an eight-ring fused fan raised the best from 0.599 to 0.644 and its
overlap with the measured outline from 0.66 to 0.78. The 0.6 similarity limit was set on that run: adding one OH to
the best gives 0.69, while the earlier mutations sit at 0.36 to 0.56. After twelve generations the best is that fan
with NH2, two OH and a methyl, C31H19NO2, at 0.657, with an outline overlap of 0.82. The grow step sits between an
edit and a jump. Its children from generations 9 and 11 scored 0.575 and 0.647, so it has not yet beaten an edit or
a crossover.

![M4: best score per generation, with jumps from generation 5](experiments/12_ridge_agent_loop/runs/M4/run1_noq/evolution.png)

*M4, best score so far per generation (blue) and every candidate (grey). Generations 0 to 4 used two edits, a
crossover and a mutation; jumps start at generation 5 and grow at generation 9.*

![M4: every candidate of generations 0 to 12 drawn by generation, best of each generation boxed](experiments/12_ridge_agent_loop/runs/M4/run1_noq/evolution_structures.png)

*M4, every candidate by generation with its score and operator; a box marks a new best. The jump in generation 5
brings the eight-ring fused fan, and later edits and crossovers add NH2, OH and a methyl to it.*

On M3, the largest molecule, every generation keeps a three-armed layout like the published potential structure.
Until generation 7 the best was a central ring with three polycyclic arms at 0.38, because the relaxed third arm
twists out of plane and leaves part of the molecule uncovered. In generation 8 a jump to a flat truxene core, with
three CH2 bridges and naphthyl and pyrenyl arms (C63H38), raised the best to 0.396. Its outline overlap is only 0.53,
so M3 is still far from a match.

**Flat, but not only fused.** The 0.2 eV/Å² wall keeps rings joined by single bonds close to one plane, so the loop can
test linked units against a flat-lying measurement as well as fused plates.

## Worked example: TOAT from its elements

![The five generation-0 seeds for TOAT ranked by score; the true structure is first](experiments/12_ridge_agent_loop/runs/TOAT/xhigh1_noq/evolution_structures.png)

*Generation 0 on TOAT with Opus 5.5 at xhigh effort, told only "C, H, N, O". The five seeds ranked by V0; the blue box
marks the best. Seed g0c3 is the true structure.*

![Best candidate at its fitted pose, its structure, and the true structure](experiments/12_ridge_agent_loop/runs/TOAT/xhigh1_noq/best_vs_truth.png)

*Left: the best candidate at its fitted pose on the closest Δf height. Middle: its structure. Right: the reference
structure, drawn after the run. They are the same molecule.*

![TOAT-Cl-2Br: best candidate at its fitted pose, its structure, and the true structure](experiments/12_ridge_agent_loop/runs/TOAT-Cl-2Br/xhigh1_noq/best_vs_truth.png)

*TOAT-Cl-2Br: the best seed has the TOAT core and halogens (magenta) on the three right sites, with Br where the truth
has one Cl (Tanimoto 0.78). The truth itself would rank first (0.824 against 0.799).*

Telling Cl from Br at one site is what our companion tool hrafm-search does (below). On H2Pc no seed was a macrocycle,
so the loop needs later generations there; these reference runs stopped after generation 0.

## Meteorite molecule M1

![Agent loop on M1: best score per generation for runs 1 to 4, and the best structure of each run on the measured Δf](submission/figs/fig_m1_combined.png)

*(a) Best V0 so far per generation. (b) Best structure of each run at its fitted pose on the closest Δf height. These
runs were scored with point charges on; the table gives the best structures rescored with the final model.*

| Run | Model | Generations | Best structure | V0, final model |
|---|---|---|---|---|
| 1 | Opus 5.5 | 5 | fused C28H20O | 0.661 |
| 2 | Opus 5.5 | 5 | linked C22H18 | 0.592 |
| 3 | Opus 5.5 | 10 (rescored with the final model; jumps and grow in the last generation) | carbazole linked to a methyl naphthobenzofuran, C29H19NO | 0.672 |
| 4 | Fable 5.2 | 10 | bent fused plate with a furan ring, C29H22O | 0.698 |

Once the agents were allowed rings joined by single bonds, runs 2 and 3 proposed phenyl or carbazole units linked to
fused cores, the kind of linking in the published potential structure for M1 (Frye-Jones et al. 2026). M1 is not a
blind test for these runs, since we had seen that drawing before allowing linked units, although no paper structure
entered any prompt. Each run folder has `evolution.png`, `evolution_structures.png`, candidate strips per generation,
`run.json` (every candidate with its scores and the agents' reasons) and `summary.json`.

## Verification

| Check | What it tests | Result |
|---|---|---|
| Code freeze | SHA-256 over `src/afm2struct/*.py` and `scripts/solve.py` matches `experiments/09_final_run_v1/config.json`; every stage stops otherwise | `1f0823b039e1fdc6`, the same as the research repository |
| T0 input | every raw file is in `input/` once, with its sha256 in the manifest | PASS |
| T1 ingest | the ingest on M7 picks the same five scans as experiment 09 and reproduces its score within 0.02 | PASS (`processing/T1.json`) |
| T9 prompts | reference prompts name only the elements, and a prompt with the truth injected is refused | PASS, 6 prompts, 0 problems |
| T10 truth score | the reference structures score V0 0.853, 0.824 and 0.842 with the final model | PASS; TOAT rerun from scratch in this repository gives 0.8533 |
| Reference ranking | the truth ranks first among the loop's generation-0 candidates | PASS on 3 of 3 |
| Resume | a stopped run resumes from its saved review | PASS |
| Leakage | no logged prompt contains a reference truth or a published meteorite structure | 0 hits in every run |

`evals/run.py` reruns T0 and T9 without calling Claude, and `scripts/check_forward_truth.py` reruns T10. The ranking
test rests on small pools (5 and 6 candidates), so it shows the score works on these three molecules, not that it will
on every molecule.

## What we tried and replaced

Each setting below was replaced by the one described above, after the test named.

- **Point-charge electrostatics in the simulation** ranked the TOAT truth 4th of 5. Leaving them out ranks it first.
- **An absolute-Hz misfit** (offset and amplitude per plane, as in hrafm-search) ranked the TOAT truth last of 5, so
  we kept the high-passed correlation.
- **The bond-ridge skeleton as the whole first guess** did not reach bond recall 0.8 and precision 0.7 on the
  reference molecules (T2, `processing/T2.json`). The atoms now come from ASD-AFM, and the ridge map only checks bonds.
- **A weak wall (0.05 eV/Å²) and the word "flat" in the prompt** gave only fused rings on M1, and linked rings
  twisted 53°. The 0.2 eV/Å² wall keeps them near 9°, and the prompt now allows linked units.
- **Current maps fused with Δf as a density image** helped bond recall on TOAT and H2Pc but not on TOAT-Cl-2Br, and
  the final first guess on Δf alone did better on all three (section 2).
- **The current-map outline and a 40-carbon cap.** The current outline (104 Å²) was smaller than the bright Δf region
  (164 Å²) on M1. The loop now uses the Δf outline and no carbon cap.

## Reproduce

```bash
python3.11 -m venv .venv && .venv/bin/pip install -e .
# ASD-AFM: clone the code and download the weights (not redistributed here)
git clone https://github.com/SINGROUP/ml-spm external/ml-spm
# weights_asdafm_light.pth and weights_asdafm_heavy.pth from Zenodo record 10514470 into external/weights/
# raw data from the challenge organisers into eval_dataset/raw/ (see below), then
.venv/bin/python -I scripts/exp12_build_input.py
.venv/bin/python -I scripts/exp12_run.py process all            # ingest, image combination, ridge map
.venv/bin/python -I scripts/exp12_run.py asd six                  # ASD-AFM on TOAT, TOAT-Cl-2Br, H2Pc, M1, M2, M3
.venv/bin/python -I scripts/exp12_run.py first_guess six
.venv/bin/python -I evals/run.py                                 # T0 and T9, no Claude call
.venv/bin/python -I scripts/check_forward_truth.py TOAT          # expect V0 0.853
# the loop with the final model (needs ANTHROPIC_API_KEY in the environment; costs money)
EXP12_RUN=run1 EXP12_MODEL=claude-opus-5-5 EXP12_CAP=10 EXP12_MAXGEN=10 EXP12_NOSTOP=1 EXP12_WALL=0.2 \
  EXP12_LINKED=1 EXP12_V3=1 EXP12_NOQ=1 EXP12_JUMPS=1 .venv/bin/python -I scripts/exp12_run.py loop M1
.venv/bin/python -I scripts/exp12_run.py loop_report M1          # figures and summary.json
```

Loop settings come from the environment: `EXP12_MODEL`, `EXP12_EFFORT`, `EXP12_CAP` (USD), `EXP12_MAXGEN`,
`EXP12_WALL` (eV/Å²), `EXP12_LINKED=1` (allow rings joined by single bonds), `EXP12_V3=1` (Δf outline, no carbon cap),
`EXP12_NOQ=1` (simulation without point charges, the final model), `EXP12_JUMPS=1` (one edit, one crossover, one grow
and one jump per generation), `EXP12_JUMP_SIM` (jump similarity limit, default 0.6), `EXP12_NOSTOP=1` and `EXP12_RUN` (run name).

The raw scans come from the challenge organisers: the BNL data share given in the challenge description (expected under
`eval_dataset/raw/bnlbox_KYHRaHm9jJLqWpr/`) and Zenodo record 18891055 (Frye-Jones et al.), expected under
`eval_dataset/raw/zenodo_18891055/`. They are not redistributed here. Never commit a `.env` file or model weights.

## Repository layout

```
src/exp12/            the model: ingest, image combination, ASD-AFM, ridge map, first guess, forward pass,
                      comparison table, agent loop
src/afm2struct/       frozen experiment 09 library: data reading, geometry, simulation, score, pose search, agents
scripts/solve.py      frozen experiment 09 stages (config check, evaluator), used by the forward pass
scripts/diag10_scorer.py   V0 and V4 rescans over height and shift
scripts/exp12_*.py    input builder, runner (process, first_guess, loop, loop_report), score tests and their figures
scripts/make_*.py     diagrams, candidate strips, report and slide figures, report .docx and slide .pptx
evals/                checks without Claude calls (T0, T9)
experiments/09_final_run_v1/config.json    frozen settings and code fingerprint
experiments/12_ridge_agent_loop/           lab notebook (README.md), input metadata, processing results, runs,
                                           score tests, diagrams
submission/           2-page report (.docx, .pdf), 6-slide deck with speaker notes (.pptx), figures
```

In `runs/`, the folders `xhigh1_noq` hold the reference runs scored with the final model; `xhigh1` holds the same
candidates scored with point charges on.

## Companion tool

hrafm-search (github.com/mpetro03/hrafm-search), built by the same team, fits side groups site by site on a given core
with a full-density-based AFM model (Ellner, Pou and Pérez, ACS Nano 13, 786, 2019). The agent loop proposes the cores
it needs.

## References

- J. W. Frye-Jones et al., Planet. Sci. J. 7, 213 (2026): the meteorite data and the hand-assigned potential structures.
- B. Alldritt et al., Sci. Adv. 6, eaay6913 (2020): ASD-AFM.
- D. P. Kovács et al., J. Am. Chem. Soc. 147, 17598 (2025): MACE-OFF.
- P. Hapala et al., Phys. Rev. B 90, 085421 (2014): the probe-particle model (ppafm).
- M. Ellner, P. Pou, R. Pérez, ACS Nano 13, 786 (2019): full-density-based AFM simulation.
