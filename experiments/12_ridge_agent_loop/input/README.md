# Experiment 12 input

Built by `scripts/exp12_build_input.py` from `eval_dataset/raw/` (hard links, no copies). Data files are git-ignored; this README, the `info.json` files, `truth.smi`, `truth.json` and `manifest.json` are kept.

| Molecule | Kind | Scans | With Δf + Topo + current | With authors' crop | Bias (V): scans | Ground truth |
|---|---|---|---|---|---|---|
| TOAT | known | 10 | 10 | 0 | 0.001: 10 | C21H9NO3 |
| TOAT-Cl-2Br | known | 21 | 20 | 1 | 0.01: 1, 0.002: 20 | C21H6Br2ClNO3 |
| H2Pc | known | 27 | 27 | 0 | 0.02: 14, 0.01: 13 | C32H18N8 |
| PTCDA | known | 1 | 1 | 0 | 0.04: 1 | C24H8O6 |
| M0 | unknown | 12 | 10 | 6 | 0.02: 10 | none (blind) |
| M1 | unknown | 31 | 31 | 26 | 0.02: 31 | none (blind) |
| M2 | unknown | 26 | 24 | 18 | 0.02: 23, 0.2: 1 | none (blind) |
| M2b | unknown | 15 | 11 | 9 | 0.02: 11 | none (blind) |
| M3 | unknown | 31 | 29 | 19 | 0.02: 28, 0.2: 1 | none (blind) |
| M4 | unknown | 19 | 17 | 14 | 0.02: 17 | none (blind) |
| M5 | unknown | 40 | 38 | 12 | 0.02: 38 | none (blind) |
| M6 | unknown | 18 | 12 | 10 | 0.02: 12 | none (blind) |
| M7 | unknown | 22 | 16 | 6 | 0.02: 16 | none (blind) |
| M8 | unknown | 12 | 12 | 2 | 0.02: 10, 0.2: 2 | none (blind) |
| M9 | unknown | 24 | 19 | 10 | 0.02: 19 | none (blind) |
| M10 | unknown | 40 | 37 | 8 | 0.02: 37 | none (blind) |
| M11 | unknown | 48 | 40 | 20 | 0.02: 38, 0.2: 2 | none (blind) |

3330 files, 1314 MB (linked, not copied).
