# 12 Ridge-seeded agent loop

- **Date / commit:** 17 Dec 2026, plan written 14:45 EST on branch `exp-09-final-run` (last commit be10665). Input folder built 14:41. Nothing else is run.
- **Question:** Starting from five first guesses read off a bond-ridge map of one fused Δf and current image, can a loop of three Claude agents (forward design, comparison, review) find the known structures within 10 generations? And what does the same loop propose for the meteorite molecules?
- **Status:** plan (protocol steps 1 and 2). The four design decisions were made by the user at 14:47 (section 2.10). Step 1 of 2.8 starts when the user approves the plan.

## 1. What is already done

Read for this plan: the READMEs of experiments 06 to 11, the 09 plan (sections 3 and 7), the 10 summary, the 11 plan and run notes, `scripts/solve.py`, `src/afm2struct/`, and the data inventory in `input/README.md`.

**What failed before, and why**

1. The similarity score does not single out the literature structures. On M7 the paper structure places 31st to 54th of 62 under every scorer variant tested, 26 to 32σ below the top (experiment 10, R2). The raw score falls as the ring count grows (ρ −0.29), so it favours small molecules.
2. The 09 complexity penalty decides more than the fit does. On M4 the paper structure (R = H) trails our answer by about 2σ in raw score but by 12.3σ after the penalty (provisional comparison, 09 `M4/paper_compare.md`).
3. The search planes and the held-out plane disagree under the 09 settings (ρ −0.26 on M7). The 07 height scale (s_z 0.6, A 1.5) removes that disagreement (ρ +0.02 to +0.14), which repeats the 07 finding on a third molecule.
4. At the closest heights every simulation is already saturated while the measurement still shows bond stripes (07; experiment 10 `sim_df.png`). The absolute tip height is not calibrated.
5. The Claude proposer of 08 and 09 makes local edits to its seeds. It never reached the larger paper structures of M4, M5 or M7. Its seeds came from an agent that read the images, not from an explicit bond map.
6. The 09 ingest needs the authors' FreqX1 crop, which the known molecules do not have. The experiment 11 adapter finds the molecule without it and reproduces the 09 score of the M7 answer to 0.0027, but its window centre sits 2.54 Å from the 09 one, so its test T1 failed on the centre criterion (the user chose to continue).
7. Data limits found so far: PTCDA has one Δf height as a `.nc` file (its 15 aligned layers exist only as PNG); H2Pc was recorded at two biases (0.02 V, 14 scans; 0.01 V, 13 scans) and its frame cuts two lobes; M0 gives only 3 distinct heights under the 0.95 single-height rule; the TOAT-Cl-2Br folder holds one scan named COR-TOAT (scan 030).
8. Experiment 11, the known-molecule test of the score, was stopped at 10:55 before it wrote any score. We still do not know whether the score ranks a known truth first.

**Key things this experiment must not leave out**

- A sharp ridge in a CO-tip image is not proof of a bond. Hapala et al. (Phys. Rev. B 90, 085421, 2014, [1406.3562](https://arxiv.org/abs/1406.3562); checked: abstract) show that the sharp contrast comes from the relaxation of the probe particle, and that sharp apparent intermolecular bonds are ridges between the potential minima of neighbouring atoms. So the ridge map is only a first guess, and the forward simulation decides.
- The known molecules are the gate. The loop runs on meteorite molecules only after the known-molecule tests pass, or after the user decides to go on anyway.
- Every known-molecule run must tell a search failure from a score failure. The truth is scored outside the loop and compared with the best structure the loop found.
- The meteorite molecules stay blind. Their paper structures sit in sealed folders (`input/unknown/<M>/paper_sealed/`, decision D3) that the run code refuses to open. No paper structure reaches a prompt, and the paper comparison happens only after the answer cards (09 plan 3.8).
- The held-out plane is never shown to an agent and never used to select a structure.
- The 09 freeze holds: no edits to `src/afm2struct/*.py` or `scripts/solve.py` (their fingerprint would change and stop any 09 restart). Experiment 12 code goes in `src/exp12/` with its own freeze.
- Files in `input/` are hard links to the raw downloads, so writing to one would change the raw file. Code opens them read-only.

## 2. Plan and tests

### 2.1 Folder layout

```
experiments/12_ridge_agent_loop/
  README.md                  this plan, the run notes and the review
  config.json                frozen settings and code fingerprint (written by `exp12_run.py freeze`)
  input/                     built (2.2)
    known/<molecule>/        scans/<scan>/, ground_truth/, other/, info.json
    unknown/<M>/             scans/<scan>/, formulas/, other/, info.json
  processing/<molecule>/     P1 to P4 outputs: planes, fused image, ridge map, ridge graph, seeds
  runs/<molecule>/<run>/     one folder per generation: candidates, simulated stacks, agent inputs and outputs, scores
  figs/                      the six figures of 2.9, each with the numbers it plots
  logs/
```

Code: `src/exp12/` (`ingest.py`, `fuse.py`, `ridge.py`, `seeds.py`, `forward.py`, `agents.py`, `operators.py`, `flow.py`, `report.py`) and `scripts/exp12_run.py` with the subcommands `process`, `t0`, `t1`, `t2` (built) and `freeze`, `run`, `report` (to come). The input folder is built by `scripts/exp12_build_input.py` and `scripts/exp12_seal_paper.py`. It imports the 09 geometry, simulation and scoring modules and does not change them.

### 2.2 Input (built 14:41)

`scripts/exp12_build_input.py` built `input/` from `eval_dataset/raw/`: 3330 files, 1314 MB, all hard links (no second copy on disk). Each scan has its own folder with every file of that scan (Δf, Topo, current, amplitude, phase, excitation, the organisers' renders). Each `info.json` lists the scans with pixel size, bias, Δf range and the Topo set height, plus the organisers' Auto-Z verdict where they scored a render (`afm-scores.json`). Known molecules have `ground_truth/` with `truth.smi`, `truth.json`, an RDKit drawing and the organisers' structure images. The SMILES are the ones checked against the organisers' drawings in experiment 11. The meteorite molecules have `formulas/` (the acetone list 09 used, and the two Murchison CSV lists) and no ground truth. The table is in `input/README.md`. Data files and organiser images are git-ignored; the README, `info.json`, `truth.*` and `manifest.json` are tracked.

`scripts/exp12_seal_paper.py` wrote `input/unknown/<M>/paper_sealed/` for all 13 meteorite molecules (decision D3). Each holds `paper.json` (figure, structure number, how the match was made and how sure it is, and our traced SMILES where they exist) and, where a panel matched, the paper's Δf panel cropped from the figure. M0, M1, M3, M4 and M7 match by colour bar, M5 and M11 by eye, M10 only weakly. M2, M2b, M6, M8 and M9 match no panel. M4, M5 and M7 also get the 09 `paper_gt` images and traced SMILES. The files are read-only and git-ignored (paper figures), and the folders must stay closed until each molecule's answer card exists.

Not downloaded: the BNL folders `CPTsample` (60 scans, no structure given) and `Meteorite-misc` (446 MB).

### 2.3 Input processing (code, the first node of the program)

- **P1 Ingest.** The experiment 11 adapter, moved into `src/exp12/ingest.py`. It locates the molecule without the authors' crop, keeps the bias group with the most distinct heights, keeps scans that are one height inside the window (Topo mode ≥ 0.95), and registers the planes. Unlike 09 it keeps every distinct height, not only five. The farthest of the five closest heights stays the held-out plane, as in 09. PTCDA has one Δf height, so it enters P2 and P3 through its 15 aligned PNG layers, which fusion and ridge finding can use because they need no absolute Δf values. It does not enter the loop.
- **P2 Fusion.** Make one image that keeps the sharpest detail from every height and from the current map. All planes are registered, put on the finest pixel grid, high-passed (σ 2.5 Å, as in the scorer) and normalised inside the molecule mask. A molecule that is not flat is sharp at different heights in different places, so the fusion works like focus stacking: in a Laplacian pyramid, each pixel at each level takes the source with the largest local energy. Three versions are built and compared in T2, and the best one on the known molecules is frozen for the meteorites:
  - F0, the closest single Δf plane (the baseline);
  - F1, the pyramid fusion of the Δf planes;
  - F2, F1 with the current maps added as sources.

  The current maps are part of the design (decision D1: "density" is the current map). F1 is kept only to show what the current adds.

  Outputs: `fused.npz` with the fused image, the source-height map (which plane won at each pixel, a rough height map of the molecule), and `fused.png`.
- **P3 Bond-ridge map.** Bonds appear as bright lines in close-height Δf images. Ridge strength is the size of the most negative Hessian eigenvalue of the fused image at 0.3 to 0.5 Å. After non-maximum suppression, a hysteresis threshold and thinning, the skeleton becomes a graph: junctions and ends are nodes, and paths between them are edges. A path longer than about two bond lengths is split. Closed faces of 5 to 7 nodes are rings. Outputs: `ridge.png` (overlay on the fused image) and `ridge_graph.json` (node positions in Å, edges, rings with their sizes).
- **P4 Five seeds.** Code reads the ridge graph at several thresholds and scales (3 × 2) and turns each graph into a carbon skeleton (node = heavy atom, edge = bond). The forward design agent then gets the fused image, the ridge overlay, these skeletons and the formula list, and returns five different valid molecules. These are the five phenotypes of generation 0, and each must say which ridge features it follows.

### 2.4 Agent loop (Pydantic AI agents in a pydantic-graph, as in 09)

```
input processing (P1 to P4, code)
  -> seeds: forward design agent, 5 phenotypes
  -> [ forward pass (code) -> comparison agent (per candidate) -> review agent (per generation)
       -> forward design agent (next 5) ]  repeated, at most 10 generations
  -> report (code): every molecule with its score, the top 5, the answer card
```

- **Forward pass (code).** RDKit 3D structure, MACE-OFF23 relaxation, GFN2-xTB charges and the ppafm CO-tip simulation at the measured heights, as in 09. Then the pose search and the score (2.5). The same fusion and ridge steps (P2, P3) run on the simulated stack, so measured and simulated ridge graphs can be matched. Unmatched measured ridges mark what the candidate is missing, and unmatched simulated ridges mark what it has extra. A SMILES already simulated is read from a cache.
- **Comparison agent (one call per candidate).** It gets the measured and simulated planes at the scored heights, their signed difference, the two ridge overlays with a labelled 3 × 3 region grid, and the code's list of unmatched ridges. It returns a list of mismatches, each with a region, a kind (ring shape such as straight against zigzag, missing ring, extra ring, side group, heteroatom, size, other), the evidence, a suggested change and a confidence.
- **Review agent (one call per generation).** It gets the population (SMILES, score, ring sizes), every mismatch list, the best structure of each earlier generation and the formula list. It plans the five children of the next generation: one elite (the best so far, unchanged), two targeted edits from the mismatch lists, one crossover and one mutation. Each child names its parents and gives an instruction.
- **Forward design agent.** It turns the plan into molecules using tools: `apply_edit` (the 09 edit library: add or remove a ring, move a group, replace an atom), `crossover` (both parents sit at their best pose on the same image, so atoms on one side of a cut line come from parent A and the rest from B, with atoms closer than 0.7 Å merged and valences repaired; RDKit BRICS recombination is the fallback), `mutate` (a random neighbour from the 09 neighbour generator) and `validate` (RDKit sanitising, the 09 flat filter, the formula-list check, duplicates). It must return five valid, new molecules.
- **What the loop is told about the formula.** For a meteorite molecule, the FT-ICR acetone list filtered by the 09 flat filter. For a known molecule, only its elements (for example C, H, N, O, Br and Cl for TOAT-Cl-2Br) and the 09 size range of 14 to 40 carbons, with no counts (decision D4).
- **Stop.** After 10 generations, or earlier if the best score has not risen by 1σ in 3 generations. At most 5 new molecules per generation means at most 50 simulated per run.
- **Model.** claude-opus-5-5, adaptive thinking, effort "high" set explicitly, server-side refusal fallback, the same settings as 09 (`src/afm2struct/agents.py`). Images are sent as `BinaryContent` PNGs. Every prompt and reply is saved in `runs/.../claude/`.

### 2.5 Score

Each molecule gets the masked high-pass NCC between measured and simulated planes (the 09 score), best over rotation, mirror, shift and height. With it the report gives σ (the spread over the six tip settings, as in 09), the held-out-plane score, the footprint IoU, whether the formula is on the list, and the complexity. Which number ranks the molecules is chosen on the known molecules (decision D2). Step 1 of 2.8 finishes the experiment 11 scoring. Whichever of the 09 raw score (V0) and the 07 height scale (V4) ranks the known truths higher is frozen for the loop and the report, with no complexity penalty. If neither ranks a truth first, I report that and ask before going on. Experiment 10 is the reason for the choice: the 09 raw score favours small molecules, and the 07 height scale makes the held-out plane agree.

### 2.6 Tests and pass criteria

The thresholds below are drafts. They are fixed before the first run and not changed after it.

| ID | What it tests | How | Pass |
|---|---|---|---|
| T0 | Input complete | every raw file of these molecules appears once in `manifest.json`, with the same sha256 | all files, no duplicates |
| T1 | Ingest | M7 through P1 against the 09 ingest | same five scans, and the 09 answer scores within 0.02 of 0.672 |
| T2 | Fusion gives the most bond detail | truth placed at its best pose on TOAT, TOAT-Cl-2Br, H2Pc and PTCDA; a truth bond counts as found if 70% of its length is within 0.4 Å of a ridge pixel | the frozen fusion has recall ≥ 0.8 and precision ≥ 0.7 on at least 3 of 4, and is not worse than F0 on any |
| T3 | Seeds | ring count and graph edit distance of the closest of the five seeds to the truth | ring count within ±1 and edit distance ≤ 4 on at least 2 of 3 (TOAT, TOAT-Cl-2Br, H2Pc) |
| T4 | Forward pass reproducible | the same SMILES twice; the 09 M7 answer | difference ≤ 1e-4; within 0.003 of its 09 score |
| T5 | Agent outputs and leakage | schema checks on every reply; scan every prompt the code builds | every reply valid; at least 4 of 5 children valid in every generation; no truth SMILES, paper SMILES, `paper_sealed` path or held-out score in any prompt; the run code raises an error if asked to open a `paper_sealed` path |
| T6 | Known-molecule gate | the loop on TOAT, TOAT-Cl-2Br and H2Pc, two independent runs each; the truth also scored outside the loop | truth in the final top 5 in at least 2 of 3 molecules. Otherwise each miss is labelled: search failure (truth scores above everything found) or score failure (something found scores above the truth) |
| T7 | Positive control | the truth given as one of the five seeds (TOAT) | truth stays first, and the comparison agent reports no mismatch with confidence above 0.5 |
| T8 | Negative control | the comparison agent on pyrene against the TOAT data | at least one high-confidence mismatch |
| T9 | Meteorites | the loop on the chosen molecules, no truth | no pass rule: top 5, scores, σ and held-out score reported; paper comparison only after the cards |

### 2.7 New checks for `evals/`

Added and run once before step 3:
- `exp12.input_manifest` (T0);
- `exp12.fusion_bond_recall` (T2, no API cost);
- `exp12.forward_reproducible` (T4);
- `exp12.prompt_leakage` (T5), which greps the saved prompts for the truth SMILES and InChIKeys, the traced paper SMILES in `paper_sealed/paper.json`, the string `paper_sealed` and the word "held".

### 2.8 Order, time and cost

1. Finish the experiment 11 scoring of TOAT, TOAT-Cl-2Br and H2Pc. It already exists, costs no API money and takes about 1 to 2 hours of CPU. It shows whether the score ranks a known truth first, which D2 depends on.
2. Build P1 to P3 and run T0 to T2 (no API cost).
3. Pilot: one generation on TOAT. This measures the real cost and time per generation, which I report before asking for the budget of steps 4 and 5.
4. The known-molecule gate (T3, T6 to T8).
5. The meteorite molecules M1, M2 and M3 (T9; D5).

My rough estimate before the pilot: about $0.5 to $1 per generation, so $5 to $10 for a 10-generation run, and about one hour of CPU per run (50 forward passes). The known-molecule gate alone (6 runs and the controls) would cost about $35 to $60, against $20.22 spent of the current $30 cap. The hackathon ends today, so step 5 probably cannot run for all 13 molecules before the deadline.

### 2.9 Figures

Each figure makes one point. The image carries only column and row labels, and the caption explains the rest (sci-figures and dataviz rules). Each script also writes the numbers it plots.

| # | File | One message | Layout | Status |
|---|---|---|---|---|
| 1 | `fig1_known_data.png` | Three reference molecules have measured stacks and known structures. | rows TOAT, TOAT-Cl-2Br, H2Pc (D5); columns: structure, Δf far, Δf close, current close | data ready |
| 2 | `fig2_meteorite_data.png` | The 13 meteorite molecules have the same kind of data but no structure, only a formula list. | (a) M1 Δf at four heights and its current map; (b) the closest Δf of M1, M2 and M3 (D5) | data ready |
| 3 | `fig3_architecture.png` | Input processing feeds five seeds into a loop of forward pass, comparison and review that runs at most 10 generations. | flow diagram; code steps grey, agent steps one accent colour, one loop arrow | can be drawn now |
| 4 | `fig4_input_processing.png` | Fusing all heights and the current gives a sharper ridge map than any single plane. | for TOAT and M1: registered planes, current, fused image, ridge overlay, the five seeds | placeholder until P1 to P4 run |
| 5 | `fig5_evolution.png` | The score rises over the generations and the structure settles. | x generation, y score; grey dots for every candidate, a line for the best so far, structure drawings where the best changes; dashed line at the truth's score for known molecules | after step 4 |
| 6 | `fig6_df_comparison.png` | Where the final structure matches the measured Δf and where it does not. | rows: heights (held-out marked); columns: measured, best candidate simulated, difference (diverging colour map centred on zero); plus the simulated truth for known molecules | after step 4 |
| 7 | `fig7_answer_overlay.png` | The answer drawn on the measured image. | the measured Δf (fused image) in grey with the answer's bond skeleton at its scorer pose, heteroatoms and groups as small labels (N, OH, COOH, CH3), in the style the user showed at 15:05 | after step 5; the T2 code already draws bonds at the scorer pose |

### 2.10 Decisions (user, 17 Dec 14:47)

- **D1** "Density" in the fusion step is the tunnelling-current (I) map. The fused image uses the Δf planes at every height and the current maps.
- **D2** The ranking score is picked on the known molecules: the experiment 11 scoring decides between V0 and V4, with no complexity penalty.
- **D3** The paper structures of the meteorite molecules go in a sealed folder in `input/` (built; see 2.2). The run code refuses the path, and an eval checks the prompts.
- **D4** A known molecule's run is told only its elements and the 09 size range, with no counts.
- **D5** (user, 17 Dec about 15:15: "Lets just work with first three known and first three unknown in our work", then "first three each which are feasible ingest") The work covers the first three known molecules and the first three meteorite molecules that pass P1: TOAT, TOAT-Cl-2Br and H2Pc; M1, M2 and M3. PTCDA (one Δf height) and M0 (fails P1) are out. The user confirmed the six at about 15:20 ("M1, M2, M3, TOAT, TOAT-Cl-2Br and H2Pc are good candidate"). In M2 the molecule drifts between scans: more than one of its five scans had a centre more than 3 Å from the median and got the median centre (check `centres_consistent` false), and registration then moved the planes by up to 5.6 Å. The residual after registration is below 0.3 px, so the planes line up. The paper mapping in the sealed folders is strong for M1 (Fig. 10 #13) and M3 (Fig. 10 #1). M2 matches no paper panel, so it can only be judged by its scores.

## 3. Run

### Step 1: experiment 11 scoring (started about 14:55, running)

At the user's request ("for the scoring reduce the time to 1 hour and then run it") the experiment 11 scoring of TOAT, TOAT-Cl-2Br and H2Pc runs in parallel with a 55-minute cap per molecule, V5 dropped and a fixed scoring order (details in `experiments/11_known_molecules/README.md`, section 3). Its result decides D2 (V0 or V4).

### Step 2: input processing P1 to P3 and tests T0 to T2 (14:58 to 15:10)

Code: `src/exp12/` (`ingest.py`, `fuse.py`, `ridge.py`, `bondcheck.py`), `scripts/exp12_run.py`, and `evals/checks_exp12.py` (run with `evals/run.py --only exp12_input,exp12_ingest,exp12_fusion --tag 12_ridge_agent_loop`). Eval report: `evals/results/2026-12-17_150847_12_ridge_agent_loop/report.md`. Outputs per molecule in `processing/<molecule>/` (`ingest/` in the 09 format, `stack.npz` with every height and its current map, `fused.npz`, `skeleton_F*.npy`, `ridge_graph_F*.json`, `process.png`).

| Test | Result | Numbers |
|---|---|---|
| T0 input complete | PASS | 3330 files, 0 checksum mismatches, 0 raw files missing, 0 duplicates |
| T1 ingest on M7 | PASS | same scans as 09 (828, 827, 826, 825, 824); 09 answer scores 0.66933 against 0.67201 (difference 0.0027) |
| T2 bonds on ridges | FAIL by the rule | no molecule reaches recall 0.8 with precision 0.7; fusion beats the closest plane on all three (table below) |

T2, recall / precision at the fixed thresholds (truth at its experiment 11 scorer pose):

| Molecule | Heavy-atom bonds | F0 closest plane | F1 Δf heights fused | F2 Δf + current fused |
|---|---|---|---|---|
| TOAT | 30 | 0.30 / 0.77 | 0.57 / 0.89 | 0.70 / 0.91 |
| TOAT-Cl-2Br | 33 | 0.48 / 0.80 | 0.61 / 0.85 | 0.58 / 0.85 |
| H2Pc | 48 | 0.23 / 0.72 | 0.44 / 0.66 | 0.46 / 0.67 |

The T2 metric was checked with a negative control: moving the truth 1.5 Å off its pose drops the TOAT and TOAT-Cl-2Br recall from about 0.7 to 0.00 to 0.17 and the precision to 0.33 to 0.50, so it measures alignment with the true bonds. The P1 planes of the three known molecules equal the experiment 11 planes exactly, so the experiment 11 pose applies.

What the overlays show: the outer ring edges are found; the missed bonds sit in dark ring centres (the bonds to the central N of TOAT) and on C=O bonds. These scans do not resolve about a third of the bonds at any height.

**Changes made while building, all before T2 was computed, and recorded here because they were made after looking at the known molecules.** The known molecules are the development set for P1 to P3 (plan 2.3: "the best one on the known molecules is frozen for the meteorites"), so T2 is not an independent test. No meteorite result was used to set anything.
1. P1: the authors'-crop rule is limited to the meteorite folders. On TOAT-Cl-2Br the one cropped scan (030, a COR-TOAT scan) made it drop every real scan.
2. P2: the pyramid bands start at 0.15 Å (finer is noise), and each source's weight uses its band energy above its own off-molecule noise. Without this, far planes won on noise (TOAT check image).
3. P3: ridge scales 0.5 to 0.7 Å instead of 0.3 to 0.5 Å (the small scales locked onto the edges of the bright carbonyl lobes); thresholds 0.15 and 0.075 of the 99th percentile; the ridge mask is the bright side of the closest plane dilated 0.5 Å, so the dark halo is out.
4. P3: no non-maximum suppression. It left a gap at every junction, so the graph had no junctions and no rings. The thresholded band is thinned instead, and a pruning step removes staircase pixels. Ring size is taken from the perimeter (perimeter / 1.42 Å), with the node count kept.
5. T2 covers TOAT, TOAT-Cl-2Br and H2Pc and needs 2 of 3 (the plan said 3 of 4). PTCDA has one Δf height and no scorer pose, so it is not processed yet; its 15 aligned PNG layers stay an exploratory option.

**Findings for the next steps**
- Six of the 13 meteorite molecules fail P1 because too few scans are at one height inside the wider window: M0 (0 distinct heights), M2b (3), M6 (1), M8 (0), M9 (2), M10 (4). The loop can run on M1, M2, M3, M4, M5, M7 and M11.
- Ring sizes from the ridge graph come out at 6 to 8 even for hexagons, because apparent rings in CO-tip images are larger than the real ones. The seed step should trust the ring count and the connections, not the sizes.
- The current maps help on TOAT and H2Pc and hurt slightly on TOAT-Cl-2Br. On M4 and M7 the F2 graph has fewer rings than F0.
- The source-height map (which height wins at each pixel) is mostly noise. It is kept as an output but not used.

### Step 2b: stop, and a new image combination (17 Dec 15:17 onwards)

At the user's request ("what is running, Stopp them") the experiment 11 scoring and its log monitor were stopped at 15:17. By then TOAT had 29 of 35 structures scored, TOAT-Cl-2Br 19 of 38 and H2Pc 5 of 18. Each `rows.json` holds what was scored. The summary did not run, so D2 (V0 or V4) is still open. The agent-loop code started at 15:10 (`src/exp12/forward.py`, `src/exp12/compare.py`) is paused and untested.

The user then asked to correct the processing: "THe image combinign code is not good. Improve upon the code and give me a better code, which can combine those image and then run bond analysis. Look at Figure 1 in this folder, they also have code." The figure is Fig. 1 of Alldritt et al. 2020 (`research/landscape/report_src/figs/alldritt_fig1.png`). Panels E to G show a stack of Δf images at several heights going into a 3D CNN that returns image descriptors.

What is wrong with P2, seen in `processing/H2Pc/process.png`: registration moves the planes, and the edge rows the shift exposes are filled by repetition, which leaves vertical stripes along the top and right of F1 and F2. The fusion also lets pixel noise through, so the fused images look grainy and the source-height map is noise.

**P2b (built, not yet run).** `src/exp12/asd.py` runs the ASD-AFM network of that paper. The code is the PyTorch port in SINGROUP/ml-spm (MIT licence), cloned unchanged to `external/ml-spm`. The weights come from Zenodo record 10514470 (CC-BY-4.0): 'light' for H, C, N, O and F, used for TOAT, H2Pc, M1, M2 and M3, and 'heavy' (adds Si, P, S, Cl and Br), used for TOAT-Cl-2Br. Their SHA-256 values are `d242b19b…42be6` (light) and `5433714f…1cf083` (heavy). `external/` is git-ignored, and the weights are never committed. The input follows the ml-spm scripts: ten heights 0.1 Å apart, farthest first, each resampled to 0.125 Å per pixel and normalised per height. Where our heights are farther apart, each target height is interpolated linearly between the two measured heights around it, and the held-out plane is left out. The outputs are atomic disks, vdW spheres and a height map. For the bond analysis, peaks of the atomic-disk map at least 0.9 Å apart are taken as atoms, and two atoms 1.1 to 1.8 Å apart count as bonded. On a known molecule the truth sits at its experiment 11 pose. Each truth heavy atom is matched one-to-one to a predicted atom within 0.5 Å, which gives atom recall and precision and bond recall and precision. The P3 ridge graph (F2) is scored the same way for comparison.

Test plan: a sweep on TOAT, TOAT-Cl-2Br and H2Pc over the weights ('light' or 'heavy'), the start height (0, 0.2 or 0.4 Å above the closest plane) and the peak threshold (0.2, 0.35 or 0.5 of the map maximum). The known molecules are the development set here, so whatever setting wins is tuned on them and reported as such. That setting then runs on M1, M2 and M3.

**P2b result (run about 15:22 to 15:28, after the user allowed it).** `scripts/exp12_run.py asd_sweep` and `asd six`; check images `processing/<molecule>/asd.png`; numbers in `processing/ASD_sweep.json`, `processing/ASD_peaks_sweep.json` and `processing/<molecule>/asd.json`. The first sweep picked atoms on the atomic-disk map and found too few: at our resolution that map merges neighbouring carbons. The third output (named 'height map' in ml-spm) shows sharp dots at the atoms, joined along the bonds, so atoms are now picked there (at least 0.7 Å apart, above 0.35 of the map maximum, 'heavy' weights, ten heights from the closest plane up). These choices were made on the three known molecules, so the numbers below are development-set numbers.

| Molecule | Method | Atoms found / precision | Bonds found / precision | Atoms predicted / true |
|---|---|---|---|---|
| TOAT | ridge graph F2 (P3) | 0.68 / 0.53 | 0.27 / 0.22 | 32 / 25 |
| TOAT | ASD-AFM (P2b) | 0.80 / 0.91 | 0.63 / 0.91 | 22 / 25 |
| TOAT-Cl-2Br | ridge graph F2 (P3) | 0.57 / 0.46 | 0.27 / 0.23 | 35 / 28 |
| TOAT-Cl-2Br | ASD-AFM (P2b) | 0.43 / 0.55 | 0.21 / 0.47 | 22 / 28 |
| H2Pc | ridge graph F2 (P3) | 0.30 / 0.20 | 0.12 / 0.09 | 61 / 40 |
| H2Pc | ASD-AFM (P2b) | 0.55 / 0.65 | 0.23 / 0.46 | 34 / 40 |

A truth bond counts as found only if both of its atoms are matched within 0.5 Å and the two predicted atoms are bonded. That is stricter than T2, which counts ridge pixels near the bond.

What the images show:
- ASD-AFM traces the TOAT skeleton almost completely and the four outer rings of H2Pc.
- It misses the inner ring of H2Pc and the outer edge atoms of TOAT-Cl-2Br.
- On M3, the third map shows many more atoms than the threshold keeps, because one bright spot sets the maximum.
- M2's input is broken: its closest plane has a vertical seam where scans of a drifting molecule were cut and registered (see D5). M2 needs its ingest fixed before any result on it means anything.
- M1 has vertical streaks in the input; the third map still shows a connected network.

**M1 and M3 unsealed (user, 17 Dec about 15:35).** Asked whether to add the sealed paper structures to the M1 and M3 images and so give up the blind test on them, the user answered "yes". `src/exp12/__init__.py` now lists `UNSEALED = {"M1", "M3"}`, and only those two can be read through `unsealed()`; every other molecule stays sealed. Their `asd.png` images show the paper's Δf panel and the paper's structure drawing (Fig. 10 #13 for M1, #1 for M3), cropped from Fig. 10 into `processing/<M>/paper_gt/` (git-ignored, paper figure). Any later result on M1 or M3 is not blind and must be reported as such. M2 has no paper match, so it remains without a reference. The paper calls its structures potential assignments, and R groups are left open there.

**M4 added (user, 17 Dec about 15:38: "do for m4").** M4 is outside D5 but was asked for by name. It is now in `UNSEALED` too (it was already compared with the paper in experiment 09). Its image shows the paper's Fig. 10 #4 panel and structure. The network fails on M4: it outlines the molecule's edge and finds 15 atoms. The cause is the input, not the network: M4 has only four heights we can use (0, 0.1, 0.2 and 0.3 Å; the 2.0 Å scan is the held-out plane), so seven of the ten network inputs are copies of the 0.3 Å image. M4 needs more heights, or a network input built from fewer slices, before this step says anything about it.

**Cleaner images and averaging (user, 17 Dec about 15:45: "still full of noise ... height map is still not clear").** Two changes, checked on the known molecules (`processing/ASD_clean_tta.json`):
- The network now runs on the 8 rotations and mirror images of the input, and the outputs are averaged (it was trained on randomly rotated molecules). TOAT: every atom and bond found (1.00 / 1.00). TOAT-Cl-2Br bonds 0.21 → 0.55 (precision 0.72). H2Pc bonds 0.23 → 0.48 (precision 0.82).
- `asd.clean_stack` removes scan-line streaks (median of the background pixels per column, then per row), fills the edge strips left by registration, and smooths by 0.2 Å. It lowered the network scores a little, so it is used only for the displayed Δf image. The height map is drawn with a square-root colour scale so dim atoms show.

**Registration check (user: "are you properly handling translation and rotation?").** The raw files record the scan rotation `alpha`; it is 0 for every scan checked, and range and offsets are the same within a series, so the frame was never rotated. Registration (`afm2struct.register`) corrects translation only, chaining neighbouring heights with sub-pixel phase correlation. Checked on all seven stacks (`processing/registration_check_adjacent.json`): neighbouring heights agree with NCC 0.91 to 1.00 on TOAT, TOAT-Cl-2Br, M3 and M4 and below 2 Å on M1. The leftover shift is at most 0.06 Å, and the best rotation (about ±0.5°) adds at most 0.01. On H2Pc and the far M1 heights (above 3 Å), a rotation near 1° adds 0.02 to 0.11; the network does not use those M1 heights. M2 is the exception: its three closest scans do not match the others under any shift or rotation (NCC 0.30 to 0.55), so the molecule or the tip changed between those scans. That, not registration, is the seam in its images.

### Step 5: the loop on the known molecules, Opus 5.5 at xhigh effort (plan, 17 Dec about 18:35)

**Request (user):** "run this methodology with Opus 5.5 xtrahigh / On all the known molecules". Answers to my questions: molecules "All 4 incl. PTCDA"; timing "lets wait for run3 and run4 to reach gen5"; cap "$8 each, $24 total"; formula hint "Elements only, no size".

**What was already known (study step).**
- Experiment 11 scored the truths with V0: TOAT rank 6 of 29 (a triphenylene decoy scored 0.834 against 0.766), TOAT-Cl-2Br rank 2 of 19, H2Pc rank 1 of 5. So on TOAT the score itself prefers a wrong molecule, and a loop that never finds TOAT is not proof of a search failure.
- The first guesses are good on TOAT (all 25 heavy atoms) and partial on TOAT-Cl-2Br and H2Pc (19 of 28 and 33 of 40 atoms).
- PTCDA has one Δf height as `.nc`; its other 14 heights are PNG exports without Δf values. The scorer needs several heights with values, so PTCDA cannot enter the loop as it stands (section 2.3, D5). I flag this to the user rather than working around it.
- The loop code fed every molecule the meteorite FT-ICR list and a meteorite/Cu(111) system text. Both are wrong for a known molecule.

**Changes (code, `src/exp12/loop.py`, `scripts/exp12_run.py`).**
- Known mode (`known_truth`): the prompts name only the elements, read from the truth formula (for example "C, H, Br, Cl, N, O"), with no counts, no size range and no formula list; the system text says "deposited on a metal surface". The outline size from the Δf image stays (it is a measurement).
- The truth SMILES (as written and canonical), formula and name words are forbidden in the system text and the seed prompt (`check_prompt` raises). Later prompts may contain the truth SMILES only if an agent proposed it.
- `EXP12_EFFORT` sets the effort for every agent call (`xhigh` here; default `high`, so meteorite runs are unchanged). Runs 3 and 4 had already loaded the old module and are not affected.
- `loop_report` scores the truth outside the loop with the run's forward settings and reports the truth rank, whether the loop found it, the best candidate's Morgan Tanimoto similarity to it, and a verdict: found, score failure (best outscores the truth) or search failure (truth outscores the best).
- Settings as run 3 (v3: wall 0.2, Δf outline, ring-reading guidance), no linked-units hint, 10 generations, early stop off, cap $8 per molecule.

**Tests.**
- T9 `exp12.known_prompts` (new, `evals/checks_exp12.py`, no API, no simulation): for each known molecule the seed and review prompts name the elements, carry no FT-ICR list and no meteorite or Cu(111) wording, contain no truth SMILES, formula or name, and the effort reaches `run_agent`; an injected truth SMILES must be refused. Result 18:37: PASS, 6 prompts on 3 molecules, 0 problems (`evals/results/2026-12-17_183723_12_known_prompts`).
- T10: the forward pass scores each truth with the loop settings (wall 0.2, Δf outline); recorded in `processing/known_truth_v3.json` and compared with the experiment 11 V0. Result 18:44: PASS. TOAT 0.766, TOAT-Cl-2Br 0.775, H2Pc 0.815, the same as experiment 11 to three decimals (footprint overlap 0.75, 0.65, 0.79). The first two attempts failed in my test script (no `__main__` guard, so the spawned xTB worker re-ran the script); the failed entries were cleared from the cache.
- Resume from generation 0 (user, about 18:50: "keep them going / Also for known cases start the API calls to get prilimanary info and complete evalaution of gen0"): `EXP12_MAXGEN=1` runs generation 0 and stops before the review; a later run with the same `EXP12_RUN` starts with that review. Tested offline at about 18:46 with the fake backend on cached M1 molecules: part 1 stopped after generation 0, part 2 reviewed it and scored a generation-1 child. Generation 0 of `xhigh1` started for TOAT, TOAT-Cl-2Br and H2Pc at about 18:47 (OMP 2 threads each); runs 3 and 4 continue to generation 10.
- After each run: the known leakage scan (`known_leakage_hits` empty) and the verdict above.

### Step 6: score tests on the known molecules (17 Dec about 19:00 to 19:45)

The TOAT truth was a generation-0 seed of the xhigh1 run but ranked 4th of 5 by V0 (C12H6N6 0.837, triphenylene 0.834, truth 0.766). User: "maybe v0 score is poor / is there a better scoring". Nothing in the running loops changes until a score passes a test the user accepts.

- **Saved variants (experiment 11 pools, no new simulation).** Truth rank on TOAT under V0 to V6, with or without the held-out plane, or the worst plane: 4 to 28 of 29. No reweighting of V0 fixes TOAT.
- **Atom-match F1 against the ASD atom map** (`src/exp12/atomscore.py`). Truth rank TOAT 1 of 29 (tied with element-swapped neighbours), TOAT-Cl-2Br 2 of 19, H2Pc 1 of 5. The user rejected this as a test ("ITs not a good test"): the ASD settings were tuned on these molecules, the pools are easy and the score ignores elements. On M1 the ASD map has 23 atoms and F1 is at most 0.52 for every candidate.
- **Absolute-Hz misfit** (`scripts/exp12_abs_misfit.py`, idea from hrafm-search; user: "yes run the absolute Hz misfit test for known cases"). Pool: the xhigh1 generation-0 candidates plus the truth, cached ppafm Δf in Hz at the 09 pose, mask widened by 1.5 Å, offset per plane. Pass rule fixed before running: truth first on TOAT and no worse than V0 on any. Result about 19:40: **FAIL**. Truth rank (V0 / A1 Hz offset only / A2 Hz with amplitude / A3 hrafm-style raw + 0.3-1.5 Å band / A3c with one amplitude per molecule): TOAT 4 / 5 / 5 / 5 / 5 of 5; TOAT-Cl-2Br 1 / 4 / 5 / 4 / 4 of 6; H2Pc 1 / 1 / 1 / 1 / 1 of 6. On TOAT the truth has the largest residual (1.9 Hz against 1.2-1.6 Hz). Results in `score_tests/abs_misfit.json`.
- Reading: with our ppafm simulation (Lennard-Jones and xTB point charges), the truth's simulated Δf differs from the measurement more than compact decoys do, in pattern and in Hz. The weak link looks like the simulation of the molecule (likely the strongly charged C=O groups, or the adsorption geometry on Au(111)), not the comparison. hrafm-search uses a density model without electrostatics and got TOAT "consistent".

## 4. Review and report

Not started.

#### Step 2c: first guess from ASD atoms plus the bond-ridge map (17 Dec, about 15:47 to 15:58)

User: "the bond ridge map they have and the map we have can help us get those better / Combined asd images to get a initial guess predicted atoms and bonds".

- Ridge map (src/exp12/combine.py `ridge_map`): the collaborator-style map of processing/ridge_panel.png, which is a multi-scale Hessian ridge strength per height, normalised and averaged over heights, on a 2x grid.
- First guess (`first_guess`): atoms are ASD height-map peaks, with an optional local threshold and a ridge check. Bonds join atom pairs 1.1–1.8 Å apart whose connecting line is bright on the ridge map, with at most 4 bonds per atom. An optional gap fill adds weak peaks that ridges join to the graph.
- Test: a grid of 432 settings on the three known molecules (processing/combine_sweep.json). Baseline (ASD only) mean F1 is 0.845 for atoms and 0.742 for bonds. The best setting reaches 0.861 and 0.751. No setting gains more than 0.02 F1, which is one or two atoms.
- Offset check: predicted atoms sit 0.15–0.27 Å from the truth along rows on all three molecules. At a 0.7 Å match radius, TOAT-Cl-2Br reaches 25/28 atoms (20 at 0.5 Å) and H2Pc 35/40 (33). Part of the measured error is therefore in the exp 11 truth pose.
- Chosen setting FG in scripts/exp12_run.py: local threshold 5 Å, ridge check 0.1 at atoms and 0.1 on bonds. Command: `exp12_run.py first_guess six` (six plus M4). Outputs: processing/<M>/first_guess.json, ridge_map.npy and processing/first_guess.png.
- Result on meteorites: the ridge map shows bond networks (M1 rings match paper #13 in the upper part; M3 has long chains), but ASD finds only sparse atoms, about 2 Å apart. That gives M1 23 atoms and 7 bonds, M3 47 and 13, M4 15 and 2. M2 drops to 6 atoms, because the ridge check removes atoms on its seam. The ASD network is the bottleneck on the meteorites, so the ridge map cannot add bonds between atoms that ASD never finds.
- Next (proposed, not done): build atoms from the ridge map itself, as skeleton junctions and points spaced about 1.4 Å along ridges, and use ASD peaks only to confirm.

#### Step 3 (test): agent loop on M1 (17 Dec, from 16:07)

- Code: src/exp12/loop.py (design, comparison and review agents), `exp12_run.py loop M1` and `loop_report M1`. Diagrams: figures/diag1–4.
- Deviations from plan 2.4:
  - The review agent writes the children's SMILES itself; there is no separate design agent with tools.
  - The ranking uses V0 with the 09 footprint rule (overlap ≥ 0.5), because D2 is still open. On the partial exp 11 rows V0 ranked the truth better than V4.
  - The cap is $10 per run.
- Leakage controls: open_safe refuses paper_sealed and paper_gt paths. Every prompt is scanned (loop_report: no hits). The paper structure is shown only in loop_report figures.
- Run 1: 09 geometry (wall 0.05). A bug in fill_mutations reused an ID after generation 0; it was fixed and the run resumed from the saved state. Every candidate is one fused ring block along the central spine. The best by generation 3 is g3c1, C27H18O, V0 0.653.
- Geometry check (user asked whether MACE is a problem): MACE keeps fused candidates flat. The 09 wall (0.05 eV/Å²) changes nothing; m-terphenyl keeps a 53° twist. A wall sweep flips between 0.05 (53°) and 0.2 (9°), and it is flat from 0.5. The user decided against surface relaxation (17 Dec about 16:45).
- Run 2 (user, about 16:52: "set the wall and start a second M1 run"):
  - Wall 0.2 in the exp 12 forward pass only (Forward(wall_k), cache forward_wall0.2/; the 09 files are not changed). It is checked: m-terphenyl stores a 0.61 Å height spread at 0.2, against 2.05 Å at 0.05.
  - The prompts add one generic line: aromatic units joined by single bonds or CH2 links, with side groups, are allowed.
  - Caveat: this hint follows the user's reading of the data, and the user has seen paper #13. Run 2 is therefore less blind than run 1.
- Run 1 was stopped by the user after generation 4 (17 Dec 17:00): best g4c3 V0 0.660, 21 candidates, $2.12. None of the 21 has a single bond or CH2 link between rings. The causes:
  - the prompts said "flat", which the agents read as "fused";
  - the 09 wall left linked rings twisted;
  - the current-map outline (16.2 × 9.2 Å, 104 Å²) undercounts the molecule, whose Δf bright region is 21.2 × 11.8 Å, 164 Å²;
  - the 40-carbon cap.
- Run 2 runs to generation 3 and is then stopped (user). Its first generation-0 scores favour a phenyl–phenanthrene joined by a single bond (V0 0.572) over the fused seeds (0.47–0.48).
- Run 3 (user, about 17:00: "40 carbon atom limit should go / ridge mapping to fused should be taken care / Resolve other also"):
  - wall 0.2;
  - the linked-units line;
  - the outline from the closest Δf plane, for both the size text and the footprint rule (Forward df_outline, cache forward_wall0.2_dfoutline);
  - formula filter C14 and up (no cap), N ≤ 2, O ≤ 3, DBE ≥ 0.40 C, giving 3054 formulas;
  - "mostly flat" in the system text, plus guidance on reading fused against linked rings.
- Rejected: an automatic ring-centre classifier (combine.ring_centres / ring_pairs). On the known molecules it either missed rings or called fused rings in TOAT-Cl-2Br and H2Pc single-bond links, so it is not given to the agents. The code is kept for the record.
- Run 3 (Opus) was stopped at about 17:08 after its design call ($0.14). The user chose a Fable run with the same settings instead.
- Run 4 (user, about 17:08: "start run4 with fable ensure you have 10 generation / Have a cap of $25 for fable"):
  - the run 3 settings;
  - model claude-fable-5-2, switched in exp12 (Loop model=…, afm2struct.agents.MODEL and PRICE patched in that process; the file is not changed), priced at $8 / $40 per MTok;
  - early stop off, so the run covers generations 0–9;
  - cap $25;
  - a one-request access test beforehand cost $0.002.
- Run 2 continues to generation 4 (user), then a watcher stops it.
- Run 3 was restarted on Opus 5.5 at about 17:15 (user: "I want run3 and run4 to act as comparison of opus and fable"). It has the same settings as run 4 (wall 0.2, linked line, Δf outline, no carbon cap, early stop off, 10 generations), a $10 cap, and the shared score cache. The first attempt is kept as runs/M1/run3_stopped.
- Comparison rule for runs 3 and 4: the same images, prompts, formula list, score and operators; only the model differs. Compare the best V0 per generation, the diversity (linked against fused, carbon count), the formula-list hits and the cost. With one run per model the difference is not statistically tested.
- **Cache collision in runs 3 and 4 (found 17:38, my bug).** Runs 3 and 4 shared the score cache `forward_wall0.2_dfoutline`. `Forward` named each simulation file by its own in-memory count (`0005.npz` …) and rewrote the whole `index.json` from memory, so the two processes wrote the same file names for different molecules. Check: keys 0005 and 0006 held run 4's molecules under run 3's SMILES (C22 N1 for a C24 entry; C22 for a C25 entry), and 0007 was overwritten the same way. The scores V0/V4 were computed before saving and are valid, but the comparison agent loads the simulated images from the cache, so the generation-0 comparisons (and the reviews built on them) may have used the other run's molecule.
  - Stopped both runs at 17:39. Cost: run 3 $0.67 (Opus), run 4 $2.07 (Fable). Kept as `runs/M1/run3_collided`, `runs/M1/run4_collided`, logs `M1_run3_collided.log`, `M1_run4_collided.log`; the cache moved to `processing/M1/forward_wall0.2_dfoutline_collided`. Not used for any result.
  - Fix in `src/exp12/forward.py`: file key = SHA-1 of the canonical SMILES (`cache_key`), and `index_update` re-reads the index under an exclusive file lock, merges and replaces it atomically; a cache miss re-reads the index first. Test: 4 processes × 200 writes to one index keep all 800 entries with unique keys.
  - Runs 1 and 2 are not affected (single process per cache: `forward`, `forward_wall0.2`).
  - Restarted both runs from scratch at about 17:42 (user: "Restart, 10 generations"), same settings and caps (Opus $10, Fable $25), fresh shared cache.
