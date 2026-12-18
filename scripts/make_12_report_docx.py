"""Two-page hackathon report (experiment 12) as .docx. Needs python-docx (not in the project venv):

    <venv with python-docx>/bin/python -I scripts/make_12_report_docx.py
    soffice --headless --convert-to pdf --outdir submission submission/afm_to_structure_report.docx

Figures come from scripts/make_12_report_figs.py (submission/figs/). Text is written here; the M1 rescored values are read from
score_tests/noq_m1_best.json and runs/M1/run3/run.json.
"""
from __future__ import annotations

import sys
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
SUB = ROOT / "submission"
FIG = SUB / "figs"
FONT = "Cambria"
BODY = 10.5
STATUS = sys.argv[1] if len(sys.argv) > 1 else ""

doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Inches(8.5), Inches(11)
for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
    setattr(sec, side, Inches(0.75))

st = doc.styles["Normal"]
st.font.name = FONT; st.font.size = Pt(BODY)
st.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
pf = st.paragraph_format
pf.space_before = Pt(0); pf.space_after = Pt(4); pf.line_spacing = 1.0
for name, size in (("Heading 1", 13),):
    h = doc.styles[name]
    h.font.name = FONT; h.font.size = Pt(size); h.font.bold = True; h.font.color.rgb = RGBColor(0, 0, 0)
    h.element.rPr.rFonts.set(qn("w:asciiTheme"), "") if False else None
    rf = h.element.rPr.rFonts
    for k in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        rf.set(qn(k), FONT)
    for k in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
        if rf.get(qn(k)) is not None:
            del rf.attrib[qn(k)]
    h.paragraph_format.space_before = Pt(7); h.paragraph_format.space_after = Pt(2)
    h.paragraph_format.keep_with_next = True


def para(parts, align=None, size=None, after=None, italic=False, indent=None, keep=False):
    """parts: str or list of (text, style) with style in {'', 'b', 'i', 'bi'}."""
    p = doc.add_paragraph()
    if isinstance(parts, str):
        parts = [(parts, "")]
    for text, sty in parts:
        r = p.add_run(text)
        r.bold = "b" in sty; r.italic = ("i" in sty) or italic
        if size:
            r.font.size = Pt(size)
    if align:
        p.alignment = align
    else:
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    if after is not None:
        p.paragraph_format.space_after = Pt(after)
    if indent is not None:
        p.paragraph_format.left_indent = Inches(indent[0]); p.paragraph_format.first_line_indent = Inches(indent[1])
    if keep:
        p.paragraph_format.keep_with_next = True
    return p


def heading(text):
    doc.add_heading(text, level=1)


def numbered(items):
    for i, (lead, rest) in enumerate(items, 1):
        p = para([(f"{i}.\t", ""), (lead, "b"), (" " + rest, "")], indent=(0.25, -0.2), after=2)
        p.paragraph_format.tab_stops.add_tab_stop(Inches(0.25))


def figure(path, width, caption_lead, caption, max_h=1.65):
    from PIL import Image
    iw, ih = Image.open(path).size
    width = min(width, max_h * iw / ih)              # same height whatever the number of panels
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(4); p.paragraph_format.space_after = Pt(2); p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(path), width=Inches(width))
    para([(caption_lead + " ", "b"), (caption, "")], size=9.5, after=6)


def set_border(cell, **edges):
    tcPr = cell._tc.get_or_add_tcPr()
    b = tcPr.find(qn("w:tcBorders"))
    if b is None:
        b = OxmlElement("w:tcBorders"); tcPr.append(b)
    for edge, sz in edges.items():
        e = OxmlElement(f"w:{edge}")
        e.set(qn("w:val"), "single"); e.set(qn("w:sz"), str(sz)); e.set(qn("w:space"), "0"); e.set(qn("w:color"), "000000")
        b.append(e)


def table(rows, widths, size=9.5, note=None):
    t = doc.add_table(rows=len(rows), cols=len(rows[0]))
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    for i, row in enumerate(rows):
        for j, text in enumerate(row):
            c = t.cell(i, j); c.width = Inches(widths[j])
            p = c.paragraphs[0]; p.paragraph_format.space_after = Pt(1); p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            r = p.add_run(text); r.font.size = Pt(size); r.bold = i == 0
            p.paragraph_format.keep_with_next = i < len(rows) - 1
            if i == 0:
                set_border(c, top=8, bottom=4)
            if i == len(rows) - 1:
                set_border(c, bottom=8)
    for j, w in enumerate(widths):
        t.columns[j].width = Inches(w)
    if note:
        para(note, size=9, after=6)
    else:
        doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return t


import json as _json
EXP = ROOT / "experiments/12_ridge_agent_loop"


def _noq_m1():
    """Best M1 structure of each run, rescored with the final model (no point charges). None where not yet done."""
    out = {}
    try:
        d = _json.load(open(EXP / "score_tests/noq_m1_best.json"))
    except FileNotFoundError:
        d = {}
    for k, v in d.items():
        run = k.split("/")[0]
        out.setdefault(run, v["V0"])
    try:
        R = _json.load(open(EXP / "runs/M1/run3/run.json"))
        c = R["population"]
        if "g2c2" in c and R.get("noq"):
            out["run3"] = c["g2c2"]["V0"]
    except Exception:
        pass
    if "run3" not in out:                     # run 3 is rescored inside its resume; its log has the value first
        import re
        try:
            m = re.findall(r"g2c2 V0 [0-9.]+ -> ([0-9.]+)", open(EXP / "runs/M1_run3.log").read())
            if m:
                out["run3"] = float(m[-1])
        except FileNotFoundError:
            pass
    return out


NQ = _noq_m1()
fmt = lambda r: f"{NQ[r]:.3f}" if r in NQ else "in progress"

# ---------------------------------------------------------------- title block
para([("afm_to_structure: an agent loop that proposes molecular structures from CO-tip AFM", "b")],
     align=WD_ALIGN_PARAGRAPH.CENTER, size=16, after=4)
para("Nishant Kumar, Ankit Bansal, Mikhail Petrov", align=WD_ALIGN_PARAGRAPH.CENTER, size=11.5, after=1)
para("Hackathon challenge 1.4, December 17, 2026" + (f" ({STATUS})" if STATUS else "")
     + ", github.com/sciankit/afm_to_structure_submission", align=WD_ALIGN_PARAGRAPH.CENTER, size=10.5, after=8)

para("Our workflow reads atoms and bonds off multi-height CO-tip frequency-shift (Δf) and current maps, turns them "
     "into a first guess, and lets three Claude agents evolve candidate structures that code simulates and scores "
     "against the measurement. On the reference molecule TOAT the first guess finds all 25 heavy atoms and 29 of its "
     "30 bonds. With the simulation run without point-charge electrostatics, the score ranks the true structure first "
     "on all three reference molecules, and the loop, told only the elements, proposes TOAT in its first generation "
     "and ranks it first. On the meteorite molecule M1 four runs reach scores up to 0.70; no M1 candidate is an "
     "identification yet.")

heading("Challenge")
para("Challenge 1.4 (Eric Altman, Yale; Percy Zahl, BNL) asks for the atoms and bonds of unknown molecules from "
     "HR-AFM Δf and current maps. The targets are Murchison meteorite molecules imaged at BNL with a CO tip. Each is "
     "scanned at many tip heights and comes with a list of FT-ICR formulas. Frye-Jones et al. (PSJ 2026) assigned "
     "“potential structures” by hand and write that translating AFM images into structures “is still largely "
     "manual”.")

heading("Approach")
para("Code does the image analysis and the physics. Claude agents (Opus 5.5 or Fable 5.2, run with Pydantic AI) "
     "only write and edit SMILES.", after=3)
numbered([
    ("First guess.", "After the heights are registered, ASD-AFM (Alldritt et al. 2020), a 3D network trained on "
                     "simulated CO-tip stacks, runs on ten heights and gives the atom positions. A bond-ridge map "
                     "(Hessian ridge strength averaged over heights) decides which atom pairs are bonded."),
    ("Seeds.", "A design agent reads the images, the first guess and the formula list and returns five SMILES."),
    ("Forward pass and score.", "RDKit builds 3D structures, MACE-OFF23 relaxes them under a soft wall that holds the "
                                "heavy atoms near a plane, and ppafm simulates the CO-tip Δf at the measured heights "
                                "with Lennard-Jones forces and no point charges. The score V0 is the normalised "
                                "cross-correlation of high-passed measured and simulated Δf at four heights, at the "
                                "best pose."),
    ("Evolve.", "A comparison agent lists each candidate's mismatches region by region. A review agent keeps the best "
                "structure and writes one targeted edit, one crossover, one grow that adds one or two rings to the best "
                "core, and one jump to a new skeleton with at least two more rings. Code rejects a grow or jump that "
                "is a close copy of an earlier candidate. No prompt contains the sealed paper structures."),
])

heading("Results")
para([("First guess and score on reference molecules. ", "b"),
      ("A predicted atom counts as found within 0.5 Å of a true atom, and precision is 0.79 to 1.00 for atoms and "
       "bonds (Table 1, Fig. 1).", "")], keep=True)
table([
    ["Molecule", "Heavy atoms found", "Bonds found", "Truth score (rank)"],
    ["TOAT", "25 of 25", "29 of 30", "0.853 (1 of 5)"],
    ["TOAT-Cl-2Br", "19 of 28", "15 of 33", "0.824 (1 of 6)"],
    ["H2Pc", "33 of 40", "25 of 48", "0.842 (1 of 6)"],
], [1.3, 1.35, 1.2, 2.55], note=[("Table 1: ", "b"), ("First guess and score on the reference molecules. The rank "
                                  "places the truth among the five generation-0 seeds of the loop.", "")])
figure(FIG / "fig_first_guess.png", 5.0, "Figure 1:",
       "First guess (cyan atoms and bonds) on the closest Δf height of the three reference molecules, and on the "
       "bond-ridge map of the meteorite molecule M1 (white). Scale bar 5 Å.", max_h=1.2)

para([("Why the score works without point charges. ", "b"),
      ("At these tip heights the measured contrast follows the rings and bonds. Point charges add "
       "sharp features at the oxygens and halogens that the measurement does not show. Without them the true "
       "structure's correlation rises at every height on all three molecules, most at the farthest (TOAT 0.26 to "
       "0.50), and its lead over the best seed grows (TOAT −0.071 to +0.028). With charges on, the TOAT truth ranked "
       "fourth of five; without them it ranks first (Table 1).", "")])
para([("Loop on the reference molecules. ", "b"),
      ("Told only the elements, Opus 5.5 at xhigh effort proposed the exact TOAT structure among its five seeds, and "
       "the score ranks it first (0.853 against 0.825 for the next seed; Fig. 2). On TOAT-Cl-2Br the best seed has the TOAT "
       "core with halogens on the three right sites, with Br where the truth has one Cl (0.799; Tanimoto 0.78).", "")])

figure(FIG / "fig_toat_found.png", 5.6, "Figure 2:",
       "TOAT from its elements. Left: the best seed at its fitted pose on the closest Δf height. Middle: its "
       "structure. Right: the reference structure, drawn after the run.", max_h=1.5)

para([("Jumps on M4. ", "b"),
      ("With two edits and one mutation per generation, four generations on the meteorite molecule M4 added small "
       "groups to cores of the same size and reached 0.599. The first generation with jumps raised the best to 0.644 "
       "with an eight-ring fused fan that covers more of the molecule. After ten "
       "generations the best was this fan with a phenyl, C32H18O, at 0.648.", "")])

para([("Agent loop on M1. ", "b"),
      ("Once the prompt allowed rings joined by single bonds and a wall of 0.2 eV/Å² kept them flat, runs 2 and "
       "3 proposed phenyl or carbazole units joined to fused cores, the linking of the paper's potential "
       "structure for M1 (their #13). Fable's run 4 scores highest with a bent fused plate that contains a furan "
       "ring. M1 is not a blind test for runs 2 to 4: we had seen the paper's structure before allowing linked "
       "units, although no paper structure entered any prompt.", "")])
table([
    ["Run", "Model", "Gen.", "Best structure", "V0, charges on", "V0, final model", "Cost"],
    ["1", "Opus 5.5", "5", "fused C28H20O", "0.660", fmt("run1"), "$2.12"],
    ["2", "Opus 5.5", "5", "linked C22H18", "0.601", fmt("run2"), "$1.62"],
    ["3", "Opus 5.5", "10*", "linked C30H19N", "0.668", fmt("run3"), "$3.80*"],
    ["4", "Fable 5.2", "10", "fused C29H22O", "0.698", fmt("run4"), "$11.11"],
], [0.4, 0.75, 0.45, 1.6, 1.05, 1.1, 0.7],
    note=[("Table 2: ", "b"), ("Agent-loop runs on M1, searched with point charges on; the best structure of each run "
                               "rescored with the final model. * Run 3 continues with the final model, jumps and grow.", "")])
heading("Limits and next steps")
para([("Limits. ", "b"),
      ("The ranking test uses pools of five and six candidates on the molecules the settings were chosen on. Each "
       "setting and each model ran once, and the reference runs stopped after generation 0.", "")])
para([("Next steps. ", "b"),
      ("(1) Finish the runs with jumps and grow on M1, M3 and M4, and run the reference molecules the same way. "
       "(2) Test the score on larger candidate pools. (3) Pass the best cores to our team's hrafm-search "
       "(github.com/mpetro03/hrafm-search), which fits side groups site by site.", "")])
para([("Code and data. ", "b"),
      ("github.com/sciankit/afm_to_structure_submission, with a README on how the model works and is verified. The "
       "raw scans belong to the challenge organisers and are not redistributed. ", ""),
      ("References. ", "b"),
      ("J. W. Frye-Jones et al., Planet. Sci. J. 7, 213 (2026); B. Alldritt et al., Sci. Adv. 6, eaay6913 (2020); "
       "D. P. Kovács et al., J. Am. Chem. Soc. 147, 17598 (2025); P. Hapala et al., Phys. Rev. B 90, 085421 (2014) (ppafm); M. Ellner, P. Pou, "
       "R. Pérez, ACS Nano 13, 786 (2019).", "")], size=9.5)

for z in doc.settings.element.findall(qn("w:zoom")):      # the default template omits the required percent
    z.set(qn("w:percent"), "100")
SUB.mkdir(exist_ok=True)
out = SUB / "afm_to_structure_report.docx"
doc.core_properties.author = "Nishant Kumar, Ankit Bansal, Mikhail Petrov"
doc.core_properties.title = "afm_to_structure: an agent loop that proposes molecular structures from CO-tip AFM"
doc.save(out)
print(out)
