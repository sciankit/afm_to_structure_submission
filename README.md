# afm_to_structure: molecular structures from CO-tip AFM with an agent loop

Microscopy Hackathon 3, Challenge 1.4, "Molecular Structure Determination by High-resolution SPM" (Eric Altman, Yale;
Percy Zahl, BNL). Team: Nishant Kumar, Ankit Bansal, Mikhail Petrov.

This repository holds the final model and nothing else: the code, the settings it was frozen with, the result
summaries and figures of the final runs, the checks that verify it, and the 2-page report and 6-slide deck in
[submission/](submission/). Earlier experiments, raw data, model weights and paper figures are not included.

The model reads atoms and bonds from a stack of CO-tip frequency-shift (Δf) and current maps, turns them into a first
guess, and lets three Claude agents evolve candidate molecules. Code builds, relaxes and simulates every candidate and
scores it against the measurement, so the agents only ever write SMILES. The agents never see a published structure
of the meteorite molecules.

## Results in brief

| Test | Result |
|---|---|
| First guess on the reference molecule TOAT | 25 of 25 heavy atoms and 29 of 30 bonds within 0.5 Å |
| Agent loop on meteorite molecule M1, Fable 5.2 (run 4, 10 generations, $11.11) | best V0 0.698, a bent fused furan plate C29H22O |
| Agent loop on M1, Opus 5.5 (run 3, still running at the time of this push) | best V0 0.668 after 8 of 10 generations, a benz[a]anthracene unit linked to a carbazole |
| Loop on the reference molecules, generation 0 only, Opus 5.5 at xhigh effort | TOAT: the design agent proposed the true structure as one of five seeds, but the score ranked it 4th of 5. TOAT-Cl-2Br and H2Pc: the truth was not among the seeds |
| Score test, absolute Hz misfit (as in our companion tool hrafm-search) | FAIL: the TOAT truth ranks last of 5 |
| Score test, simulation without electrostatics | TOAT truth ranks 1st of 5 (V0 0.853), TOAT-Cl-2Br truth 1st of 6, H2Pc still running at push time; run 3 was switched to this score after generation 8; see [Verification](#score-tests-on-the-reference-molecules) |

No M1 candidate here is an identification. The score places the true structure of the reference molecules near the
top but not always first, so a high score on M1 is a lead, not an answer.

## How the model works

![Architecture: inputs, ingest, bond-ridge map and ASD-AFM network, first guess, then the agent loop of design agent, forward pass, comparison agent and review agent](experiments/12_ridge_agent_loop/figures/diag1_workflow.png)

*The complete architecture. Blue boxes are Claude agent calls; black boxes are code. The agents only write SMILES;
everything that touches images or physics is code.*

Where each step lives in the code:

```
input folder (Δf and current maps at many heights, FT-ICR formula list)
  │
  ├─ P1 ingest: pick the scans of the molecule, register heights, crop          src/exp12/ingest.py
  ├─ P2 image combination and P2b ASD-AFM atoms                                 src/exp12/fuse.py, asd.py
  ├─ P3 bond-ridge map and ridge graph                                          src/exp12/ridge.py
  ├─ P4 first guess: ASD-AFM atoms, bonds checked on the ridge map              src/exp12/combine.py
  │
  └─ agent loop, at most 10 generations                                         src/exp12/loop.py
        design agent (generation 0): 5 SMILES from the images and the first guess
        forward pass (code): 3D structure, relaxation, charges, Δf simulation   src/exp12/forward.py
        score V0 (code): masked, high-passed correlation over pose and height   src/afm2struct/score.py
        comparison agent: mismatches of each new candidate, region by region     src/exp12/compare.py
        review agent: next generation = best kept + 2 edits + 1 crossover + 1 mutation
```

### 1. Input and ingest (P1)

`scripts/exp12_build_input.py` builds `experiments/12_ridge_agent_loop/input/` from the raw downloads. Every data
file is a hard link to the download, and `input/manifest.json` lists each file with its sha256. Known (reference)
molecules get `ground_truth/truth.smi`. Unknown molecules get the FT-ICR formula list. The published structures of the
meteorite molecules are never put into `input/`.

`src/exp12/ingest.py` finds the molecule in each scan, keeps the scans the authors cropped, registers every height to
the closest plane, and writes the four scored Δf planes plus one held-out plane (the format of our earlier frozen
evaluator, experiment 09). It also keeps every height with its current map in `stack.npz` for the next steps.

### 2. First guess (P2 to P4)

- **ASD-AFM atoms.** The 3D network of Alldritt et al. (Sci. Adv. 6, eaay6913, 2020), run with the ml-spm code and
  the published weights, reads ten heights 0.1 Å apart (interpolated between measured heights) and returns an atom
  map and a height map. Atoms are the peaks of the height map, with a local threshold so that one bright atom does not
  hide weak ones.
- **Bond-ridge map.** Bonds show as bright lines in close-height Δf images. For each height we compute the
  scale-normalised Hessian ridge strength (0.5 to 0.7 Å), scale it inside the molecule mask and average over heights.
  Thinning and pruning give a ridge graph whose closed faces of 5 to 8 nodes are rings.
- **Bonds.** Two atoms 1.1 to 1.8 Å apart are bonded when the line between them is bright on the ridge map.

A ridge is not proof of a bond (Hapala et al., PRB 90, 085421, 2014), so this is only a first guess. It goes to the
design agent as a drawing on the measured image, with no SMILES.

![How the bond-ridge map is built from the Δf heights of M1](experiments/12_ridge_agent_loop/figures/diag2_bond_ridges.png)

*Building the bond-ridge map of M1: each registered Δf height is cleaned, its Hessian ridge strength computed and
scaled, and the heights averaged.*

![First guess on TOAT, TOAT-Cl-2Br, H2Pc and the M1 bond-ridge map](submission/figs/fig_first_guess.png)

*First guess (cyan atoms and bonds) on the closest Δf height of the three reference molecules, and on the bond-ridge
map of M1 (white). On TOAT it finds all 25 heavy atoms and 29 of 30 bonds. On M1 ASD-AFM finds only 23 sparse atoms,
while the ridge map shows the ring outlines. Scale bar 5 Å.*

### 3. Forward pass

For one SMILES (`src/exp12/forward.py`, which calls the frozen code in `src/afm2struct/` and `scripts/solve.py`):

1. RDKit ETKDG builds 3D conformers.
2. MACE-OFF23 (Kovács et al., JACS 147, 17598, 2025) relaxes them under a soft harmonic wall of 0.2 eV/Å² that holds
   the heavy atoms near one plane. This stands in for adsorption on the metal surface. The surface itself is not
   simulated, and there is no surface relaxation.
3. GFN2-xTB (Bannwarth, Ehlert and Grimme, JCTC 15, 1652, 2019) gives atomic charges.
4. ppafm (Hapala et al. 2014) simulates the CO-tip Δf stack with Lennard-Jones and point-charge electrostatics, at
   0.1 Å steps over the measured height range.

![Forward pass: SMILES, 3D conformers, relaxation, charges, Δf simulation, match and score](experiments/12_ridge_agent_loop/figures/diag3_forward_pass.png)

This takes about 45 s of CPU per candidate. Results are cached by a SHA-1 of the SMILES under a file lock, so parallel
runs can share the cache.

### 4. Score V0

V0 is the score of our frozen experiment 09 evaluator (`src/afm2struct/score.py`, rescanned in
`scripts/diag10_scorer.py`):

1. Every measured and simulated plane is high-passed by subtracting a Gaussian blur of σ = 2.5 Å.
2. The molecule mask comes from the closest measured plane: pixels where |Δf − median| is above 15% of the maximum,
   largest connected blob, dilated by 1 Å.
3. Inside the mask, each measured plane is compared with a simulated plane by zero-mean normalised cross-correlation.
4. The four planes are weighted 0.5, 1, 2 and 3 from far to close.
5. The best value over rotation (full circle, refined three times), mirror, shift (up to 3 Å) and simulated height
   is the score.

The fifth measured plane is held out and only reported. A candidate whose simulated outline overlaps the measured
outline by less than IoU 0.5 is ranked one point lower. Example: the TOAT truth gets
(0.5 × 0.261 + 0.817 + 2 × 0.831 + 3 × 0.790)/6.5 = 0.766.

### 5. Agent loop

Three Pydantic AI agents (pydantic-ai 2.82, structured output) run on the Claude API with adaptive thinking and the
server-side refusal fallback. Runs 3 and 4 used Opus 5.5 and Fable 5.2 at high effort; the reference-molecule runs
used Opus 5.5 at xhigh.

- **Design agent, generation 0.** Sees the closest Δf plane, the bond-ridge map, the first guess drawn on the image,
  and the formula list. Returns five SMILES with a short reason each.
- **Comparison agent, once per new candidate.** Sees the measured and simulated planes side by side and a 3×3
  region table made by code: ridge length missing or extra in each region and the local correlation. Returns the
  mismatches region by region.
- **Review agent, once per generation.** Sees the ranked population with scores, the comparisons and the operator
  history. Code keeps the best candidate. The agent writes two targeted edits, one crossover and one mutation. If
  fewer than four valid new children come back, code fills up with neighbours from the experiment 09 edit generator.
- **Code checks** every SMILES with RDKit, removes repeats, and flags formulas that are not on the FT-ICR list.
- **Stops** after 10 generations, at the cost cap, or (off for runs 3 and 4) when the best V0 rose by less than 0.01
  over three generations.
- `scripts/exp12_run.py loop` reads its settings from the environment: `EXP12_MODEL`, `EXP12_EFFORT`, `EXP12_CAP` (USD), `EXP12_MAXGEN`,
  `EXP12_WALL` (eV/Å²), `EXP12_LINKED=1` (ask for rings joined by single bonds as well as fused rings), `EXP12_V3=1`
  (Δf outline in place of the current outline, no 40-carbon cap), `EXP12_NOSTOP=1`, `EXP12_RUN` (run name). A run
  resumes from its last finished generation.

![One generation of the agent loop: which steps are Claude calls and which are code](experiments/12_ridge_agent_loop/figures/diag4_ga_loop.png)

*One generation of the loop. Top row: Claude agent calls. Bottom row: the code tools they hand off to.*

### 6. Leakage controls

- The loop refuses to open any path containing `paper_sealed` or `paper_gt`.
- It draws every image itself, from the ingest planes, the ridge map and the first guess.
- Before each call, every prompt text is checked for the words `paper_sealed`, `paper_gt`, `paper`, `Frye` and
  `Fig. 10`, and the call is refused if one is found.
- After a run, `loop_report` scans every logged prompt and system text again for those words and for any SMILES we
  traced from the paper. For M1 the paper gives only a drawing and we traced no SMILES, so that part checks words only.
- For reference molecules the agents get only the element list (for TOAT: "C, H, N, O"), with no formula, size or
  name. The words "meteorite" and "Cu(111)" become "a metal surface".
- A prompt containing the truth SMILES, formula or name is refused before it is sent.
- Every run summary records the leakage hits. All final runs have none.

## Verification

### Code freeze

`scripts/solve.py freeze` writes `experiments/09_final_run_v1/config.json` with a SHA-256 over `src/afm2struct/*.py`
and `scripts/solve.py`. Every later stage, including the forward pass here, stops if that code changed. The
fingerprint in this repository is `1f0823b039e1fdc6`, the same as in the research repository.

### Checks

| Check | What it tests | Result |
|---|---|---|
| T0 input | every raw file is in `input/` once, with the sha256 in the manifest | PASS (`processing/T0.json`) |
| T1 ingest | the new ingest on M7 picks the same five scans as experiment 09 and reproduces its score within 0.02 | PASS (`processing/T1.json`) |
| T2 bonds | the bond-ridge skeleton alone reaches bond recall ≥ 0.8 and precision ≥ 0.7 on at least 2 of the 3 reference molecules | FAIL, 0 of 3 (`processing/T2.json`). So the skeleton is not used as the first guess: P4 takes the atoms from ASD-AFM and uses the ridge map only to check bonds |
| T9 prompts | reference-molecule prompts name only the elements; a prompt with the truth injected is refused; the effort setting reaches the API call | PASS, 6 prompts, 0 problems (rerun in this repository) |
| T10 truth score | the published structures of TOAT, TOAT-Cl-2Br and H2Pc score V0 0.766, 0.775 and 0.815 | PASS (`processing/known_truth_v3.json`); TOAT rerun from scratch in this repository: 0.7660 |
| Resume | a run stopped after generation 0 resumes with the review of generation 0 | PASS (fake backend) |
| Leakage | no prompt of any final run contains a published meteorite structure or a reference truth | 0 hits in every `summary.json` |

`evals/run.py` reruns T0 and T9, and `scripts/check_forward_truth.py` reruns T10 for one molecule. T1 and T2 need
outputs of the research repository that are not shipped.

### First guess on the reference molecules

| Molecule | Heavy atoms found | Bonds found |
|---|---|---|
| TOAT | 25 of 25 | 29 of 30 |
| TOAT-Cl-2Br | 19 of 28 | 15 of 33 |
| H2Pc | 33 of 40 | 25 of 48 |

A predicted atom counts as found within 0.5 Å of a true atom. The settings were tuned on these three molecules, so
these are development-set numbers.

### Agent loop on the reference molecules

We ran generation 0 of the loop on TOAT, TOAT-Cl-2Br and H2Pc with Opus 5.5 at xhigh effort, told only the elements,
and scored the truth alongside. This separates a search failure (the truth is never proposed) from a score failure
(the truth is proposed but ranked below decoys).

| Molecule | Truth among the seeds | Truth V0 | Best seed | Verdict |
|---|---|---|---|---|
| TOAT | yes, g0c3 | 0.766 | C12H6N6, 0.837 | score failure: truth ranked 4th of 5 |
| TOAT-Cl-2Br | no (best seed is TOAT with three Br, Tanimoto 0.78) | 0.775 | 0.759 | search failure; the truth would rank 1st |
| H2Pc | no macrocycle among the seeds | 0.815 | 0.631 | search failure; the truth would rank 1st |

These runs stopped after generation 0 ($1.02 to $1.25 each). The folders are `runs/<molecule>/xhigh1/`.

#### Worked example: TOAT

![The five generation-0 seeds of the design agent for TOAT, with the true structure on the right](experiments/12_ridge_agent_loop/runs/TOAT/xhigh1/seeds_g0.png)

*Generation 0 on TOAT. Told only "C, H, N, O", the design agent proposed five seeds from the images and the first
guess. Seed 3 is the true structure (right, drawn from the reference SMILES after the run).*

![What the comparison agent sees: measured and simulated Δf at four heights with a 3×3 region grid, for the truth and for the best-scoring seed](experiments/12_ridge_agent_loop/runs/TOAT/xhigh1/truth_vs_best_planes.png)

*The comparison step for the truth (top, V0 0.766) and the best seed C12H6N6 (bottom, V0 0.837): measured and
simulated Δf at the four scored heights, with the 3×3 region grid that the comparison agent reports mismatches on. The
charged simulation of the truth shows dark gaps between the lobes and sharp spots at the carbonyl oxygens.*

![Best-scoring seed at its fitted pose, its structure, and the true structure](experiments/12_ridge_agent_loop/runs/TOAT/xhigh1/best_vs_truth.png)

*The score's choice against the truth. Left: the best-scoring seed at its fitted pose on the closest Δf height. This is
the score failure described above.*

### Score tests on the reference molecules

The TOAT result says the score can prefer a wrong structure. We tested three changes on the same candidate pools
(generation 0 seeds plus the truth). The pass rule, set before each test: the truth ranks first on TOAT, and no worse
than V0 on TOAT-Cl-2Br and H2Pc.

| Score | TOAT truth rank | TOAT-Cl-2Br truth rank | H2Pc truth rank | Verdict |
|---|---|---|---|---|
| V0 (used in all runs) | 4 of 5 | 1 of 6 | 1 of 6 | reference |
| Absolute Hz misfit, offset per plane (A1) | 5 of 5 | 4 of 6 | 1 of 6 | FAIL |
| A1 plus a shared amplitude (A2) | 5 of 5 | 5 of 6 | 1 of 6 | FAIL |
| Half raw, half 0.3 to 1.5 Å detail band (A3, as in hrafm-search) | 5 of 5 | 4 of 6 | 1 of 6 | FAIL |
| V0 on simulations without electrostatics | 1 of 5 (0.853 against at most 0.825) | 1 of 6 (0.824 against at most 0.799) | still running at push time | not decided until H2Pc is done |

![V0 of every candidate with charges on and off, for TOAT and TOAT-Cl-2Br](experiments/12_ridge_agent_loop/score_tests/noq_slope.png)

*V0 of each candidate with the simulation's point charges on and off. Orange: the true structure; grey: the
generation-0 seeds. Without charges the TOAT truth moves from rank 4 to rank 1; TOAT-Cl-2Br keeps rank 1.*

![TOAT measured planes and the truth simulated with and without charges](experiments/12_ridge_agent_loop/score_tests/noq_planes.png)

*TOAT: measured Δf (top) and the true structure simulated with charges (middle) and without (bottom), high-passed as
the score sees them. Numbers are the per-plane correlations.*

The TOAT truth has a far-plane correlation of 0.26 against 0.74 to 0.79 for the decoys. Our reading is that the
point charges of its three carbonyl oxygens give a far-height contrast in the simulation that the measurement does not
show, and turning electrostatics off removes it. We have not tested that reading directly. This is one molecule pool per reference molecule, so it is a lead
for the next score, not a validated change. All runs in this repository used V0 with electrostatics.
Scripts: `scripts/exp12_abs_misfit.py` and `scripts/exp12_noq_test.py`. Results: `experiments/12_ridge_agent_loop/score_tests/`.

### Bugs found and fixed during the runs

- **Cache collision.** Two parallel runs wrote the same forward-pass cache entry. Cache keys are now SHA-1 hashes of
  the SMILES, and writes take a file lock. The affected runs were restarted from scratch and are not included.
- **Worker processes.** xtb runs in a spawned process pool, so any script that calls the forward pass must run from a
  file with an `if __name__ == "__main__":` guard.

### What is not verified

- Each model and setting ran once on M1, so the Opus and Fable difference is not tested statistically.
- M1 is not a blind test for runs 2 to 4: we had seen the paper's potential structure before allowing linked ring
  units, although no paper structure entered any prompt.
- The loop on the reference molecules ran only generation 0.

## Results on M1

| Run | Model | Settings | Generations | Best (V0) | Cost |
|---|---|---|---|---|---|
| 1 | Opus 5.5 | prompt said "flat", wall 0.05 eV/Å², current outline, C ≤ 40 | 5 | fused C28H20O (0.660) | $2.12 |
| 2 | Opus 5.5 | wall 0.2 eV/Å², linked units allowed | 5 | linked C22H18 (0.601) | $1.62 |
| 3 | Opus 5.5 | as run 2, plus Δf outline, no carbon cap; after generation 8 switched to the charges-off score and rescored | 8 of 10 so far | linked C30H19N (0.668, charged score) | $3.80 so far |
| 4 | Fable 5.2 | as run 3 | 10 | bent fused furan plate C29H22O (0.698) | $11.11 |

![Agent loop on M1: best score per generation for runs 1 to 4, and the best structure of each run on the measured Δf](submission/figs/fig_m1_combined.png)

*(a) Best V0 so far per generation. (b) Best structure of each run at its fitted pose on the closest Δf height.*

Run 1 proposed only fused rings. We traced four causes and fixed them for runs 2 to 4. The prompt word "flat" was read
as "fused". The 0.05 eV/Å² wall left linked rings twisted (m-terphenyl 53° against 9° at 0.2 eV/Å²). The current-map
outline (104 Å²) was smaller than the bright Δf region (164 Å²). And the formula filter capped carbon at 40. Each run
folder has `evolution.png` (best score per generation), `evolution_structures.png`, candidate strips per generation,
`run.json` (every candidate with its scores and the agents' reasons) and `summary.json`.

## Reproduce

```bash
python3.11 -m venv .venv && .venv/bin/pip install -e .
# ASD-AFM: clone the code and download the weights (not redistributed here)
git clone https://github.com/SINGROUP/ml-spm external/ml-spm
# weights_asdafm_light.pth and weights_asdafm_heavy.pth from Zenodo record 10514470 into external/weights/
# (src/exp12/asd.py puts external/ml-spm on the path itself)
# raw data from the challenge organisers into eval_dataset/raw/ (see below), then
.venv/bin/python -I scripts/exp12_build_input.py
.venv/bin/python -I scripts/exp12_run.py process all            # ingest, fusion, ridge map
.venv/bin/python -I scripts/exp12_run.py asd six                  # ASD-AFM on TOAT, TOAT-Cl-2Br, H2Pc, M1, M2, M3
.venv/bin/python -I scripts/exp12_run.py first_guess six
.venv/bin/python -I evals/run.py                                 # T0 and T9, no Claude call
.venv/bin/python -I scripts/check_forward_truth.py TOAT          # expect V0 0.766
# the loop (needs ANTHROPIC_API_KEY in the environment; costs money)
EXP12_RUN=run4 EXP12_MODEL=claude-fable-5-2 EXP12_CAP=25 EXP12_NOSTOP=1 EXP12_WALL=0.2 EXP12_LINKED=1 EXP12_V3=1 \
  .venv/bin/python -I scripts/exp12_run.py loop M1
.venv/bin/python -I scripts/exp12_run.py loop_report M1          # figures and summary.json
```

The raw scans come from the challenge organisers: the BNL data share given in the challenge description (expected
under `eval_dataset/raw/bnlbox_KYHRaHm9jJLqWpr/`) and Zenodo record 18891055 (Frye-Jones et al.), expected under
`eval_dataset/raw/zenodo_18891055/`. They are not redistributed here. Never commit a `.env` file or model weights.

## Repository layout

```
src/exp12/            the experiment 12 model: ingest, image combination, ASD-AFM, ridge map, first guess,
                      forward pass, comparison table, agent loop
src/afm2struct/       frozen experiment 09 library: data reading, geometry, simulation, score, pose search, agents
scripts/solve.py      frozen experiment 09 stages (config check, evaluator), used by the forward pass
scripts/diag10_scorer.py   V0 and V4 rescans over height and shift
scripts/exp12_*.py    input builder, runner (process, first_guess, loop, loop_report), score tests
scripts/make_12_*.py  candidate strips, diagrams, report and slide figures, report .docx and slide .pptx
evals/                checks without Claude calls (T0, T9)
experiments/09_final_run_v1/config.json    frozen settings and code fingerprint
experiments/12_ridge_agent_loop/           lab notebook (README.md), input metadata, processing results (JSON and
                                           check images), final runs, score tests, diagrams
submission/           2-page report (.docx, .pdf), 6-slide deck with speaker notes (.pptx), figures
```

## Companion tool

hrafm-search (github.com/mpetro03/hrafm-search), built by the same team, fits candidates in absolute Hz with a
full-density-based AFM model (Ellner, Pou and Pérez, ACS Nano 13, 786, 2019) and tests side groups site by site on a
given core. On TOAT-Cl-2Br it found all three halogen sites. This loop proposes the cores and linkages that it needs.

## References

- J. W. Frye-Jones et al., Planet. Sci. J. 7, 213 (2026): the meteorite data and the hand-assigned potential structures.
- B. Alldritt et al., Sci. Adv. 6, eaay6913 (2020): ASD-AFM.
- D. P. Kovács et al., J. Am. Chem. Soc. 147, 17598 (2025): MACE-OFF.
- C. Bannwarth, S. Ehlert, S. Grimme, J. Chem. Theory Comput. 15, 1652 (2019): GFN2-xTB.
- P. Hapala et al., Phys. Rev. B 90, 085421 (2014): the probe-particle model (ppafm).
- M. Ellner, P. Pou, R. Pérez, ACS Nano 13, 786 (2019): full-density-based AFM simulation.
