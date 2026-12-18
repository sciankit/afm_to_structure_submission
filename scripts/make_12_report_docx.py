"""Two-page hackathon report (experiment 12) as .docx. Needs python-docx (not in the project venv):

    <venv with python-docx>/bin/python -I scripts/make_12_report_docx.py
    soffice --headless --convert-to pdf --outdir submission submission/afm_to_structure_report.docx

Figures come from scripts/make_12_report_figs.py (submission/figs/). Text is written here; numbers marked
marked * describe M1 run 3, which was still running at submission.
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


# ---------------------------------------------------------------- title block
para([("afm_to_structure: an agent loop that proposes molecular structures from CO-tip AFM", "b")],
     align=WD_ALIGN_PARAGRAPH.CENTER, size=16, after=4)
para("Nishant Kumar, Ankit Bansal, Mikhail Petrov", align=WD_ALIGN_PARAGRAPH.CENTER, size=11.5, after=1)
para("Hackathon challenge 1.4, December 17, 2026" + (f" ({STATUS})" if STATUS else "")
     + ", github.com/sciankit/afm_to_structure_submission", align=WD_ALIGN_PARAGRAPH.CENTER, size=10.5, after=8)

para("Our workflow reads atoms and bonds off multi-height CO-tip frequency-shift (Δf) and current maps, turns them "
     "into a first guess, and lets three Claude agents evolve candidate structures that are simulated and scored "
     "against the measurement. On the reference molecule TOAT the first guess finds all 25 heavy atoms and 29 "
     "of its 30 bonds. On the meteorite molecule M1, four runs raised the best score from 0.564 to 0.698 (Fable 5.2, "
     "10 generations), and no candidate is an identification. On TOAT the agents proposed the true structure among "
     "their first five seeds, but the score ranked it fourth. The same score on simulations without electrostatics "
     "ranks it first.")

heading("Challenge")
para("Challenge 1.4 (Eric Altman, Yale; Percy Zahl, BNL) asks for the atoms and bonds of unknown molecules from "
     "HR-AFM Δf and current maps. The targets are Murchison meteorite molecules imaged at BNL with a CO tip. Each is scanned at many tip heights and comes with a list of FT-ICR "
     "formulas. Frye-Jones et al. (PSJ 2026) assigned “potential structures” by hand and write that translating AFM "
     "images into structures “is still largely manual”.")

heading("Approach")
para("Code does the image analysis and the physics. Claude agents (Opus 5.5 or Fable 5.2, run with Pydantic AI) "
     "only write and edit SMILES.", after=3)
numbered([
    ("First guess.", "After the heights are registered, ASD-AFM (Alldritt et al. 2020), a 3D network trained on "
                     "simulated CO-tip stacks, runs on ten heights and gives the atom positions. A bond-ridge map "
                     "(Hessian ridge strength averaged over heights) decides which atom pairs are bonded."),
    ("Seeds.", "A design agent reads the images, the first guess and the formula list and returns five SMILES."),
    ("Forward pass and score.", "RDKit builds 3D structures, MACE-OFF23 relaxes them under a soft wall that holds the "
                                "heavy atoms near a plane, GFN2-xTB gives charges, and ppafm simulates the CO-tip Δf "
                                "at the measured heights (about 45 s of CPU per candidate). The score V0 is the "
                                "normalised cross-correlation of high-passed measured and simulated Δf at the best "
                                "pose."),
    ("Evolve.", "A comparison agent lists each candidate's mismatches region by region. A review agent keeps the best "
                "structure and writes two targeted edits, one crossover and one mutation. The loop stops after 10 generations. No "
                "prompt contains the sealed paper structures."),
])

heading("Results")
para([("First guess and score on reference molecules. ", "b"),
      ("A predicted atom counts as found within 0.5 Å of a true atom, and precision is 0.79 to 1.00 for atoms and "
       "bonds (Table 1, Fig. 1). The settings were chosen on these three molecules, so these are development-set "
       "numbers.", "")], keep=True)
table([
    ["Molecule", "Heavy atoms found", "Bonds found", "Rank of the true structure by score"],
    ["TOAT", "25 of 25", "29 of 30", "6 of 29"],
    ["TOAT-Cl-2Br", "19 of 28", "15 of 33", "2 of 19"],
    ["H2Pc", "33 of 40", "25 of 48", "1 of 5"],
], [1.3, 1.35, 1.2, 2.55], note=[("Table 1: ", "b"), ("First guess and score on the reference molecules. The rank comes from scoring the truth with decoys, "
                     "isomers and edited neighbours (stopped early, so H2Pc has five candidates).", "")])

para([("Agent loop on M1. ", "b"),
      ("Run 1 proposed only fused rings, for four causes that runs 2 to 4 fix (Table 2). The prompt said “flat”, which the agents read as "
       "fused. The soft wall (0.05\u00a0eV/Å²) left linked rings twisted (m-terphenyl 53°, against 9° at 0.2\u00a0eV/Å²), so "
       "they could not match a flat-lying molecule. The current-map outline (104 Å²) undercounts the bright Δf "
       "region (164 Å²), and the formula filter capped carbon at 40. Runs 2 and 3 return phenyl or carbazole units "
       "joined to fused cores by single bonds or CH2 (Fig. 2b), the linking of the paper's potential structure for M1 "
       "(their #13). Fable's run 4 scores highest (0.698) with a bent fused plate that contains a furan ring. M1 is not a blind test "
       "for runs 2 to 4: we had seen the paper's structure before allowing linked units, although no paper "
       "structure entered any prompt.", "")])
figure(FIG / "fig_first_guess.png", 5.0, "Figure 1:",
       "First guess (cyan atoms and bonds) on the closest Δf height of the three reference molecules, and on the "
       "bond-ridge map of the meteorite molecule M1 (white). On M1 ASD-AFM finds only 23 sparse atoms, while the "
       "ridge map shows ring outlines. Scale bar 5 Å.")

table([
    ["Run", "Model", "Settings", "Gen.", "Best so far (score)", "Cost"],
    ["1", "Opus 5.5", "“flat”, wall 0.05, current outline, C ≤ 40", "5", "fused C28H20O (0.660)", "$2.12"],
    ["2", "Opus 5.5", "wall 0.2, linked units allowed", "5", "linked C22H18 (0.601)", "$1.62"],
    ["3", "Opus 5.5", "as run 2, plus Δf outline, no carbon cap", "8*", "linked C30H19N (0.668)", "$3.80*"],
    ["4", "Fable 5.2", "as run 3", "10", "fused C29H22O (0.698)", "$11.11"],
], [0.4, 0.75, 2.55, 0.5, 1.75, 0.6],
    note=[("Table 2: ", "b"), ("Agent-loop runs on M1. Wall in eV/Å². * Run 3 was still running at submission.", "")])

figure(FIG / "fig_m1_combined.png", 6.1, "Figure 2:",
       "Agent loop on M1 (run 3 still running). (a) Best score so far per generation. (b) Best structure of each "
       "run at its fitted pose on the closest Δf height.")

para([("Loop and score on the reference molecules. ", "b"),
      ("Generation 0 of the loop (Opus 5.5 at xhigh effort, told only the elements) tells a search failure from a "
       "score failure. On TOAT the design agent proposed the true structure among five seeds, but V0 ranked it fourth "
       "(0.766 against 0.837 for C12H6N6). On TOAT-Cl-2Br and H2Pc no seed was the truth, which would have ranked "
       "first. On these candidate pools, an absolute-Hz misfit like that of hrafm-search ranks the TOAT truth last. V0 "
       "on simulations without electrostatics ranks the truth first on TOAT (0.853 against at most 0.825) and on "
       "TOAT-Cl-2Br (H2Pc was still running). All M1 runs used V0 with electrostatics.", "")])
para([("Companion tool. ", "b"),
      ("Our team's hrafm-search (github.com/mpetro03/hrafm-search) fits side groups site by site on a given core "
       "with a full-density-based AFM model (Ellner, Pou and Pérez 2019) and found all three halogen sites of "
       "TOAT-Cl-2Br. This loop proposes the cores it needs.", "")])

heading("Limits and next steps")
para([("Limits. ", "b"),
      ("The score ranks known structures near the top but not always first, so no M1 candidate here is an "
       "identification. Each setting and each model ran once, so the difference between Opus and Fable is not tested "
       "statistically. The loop on the reference molecules ran one generation only.", "")])
para([("Next steps. ", "b"),
      ("(1) Test the score without electrostatics on larger pools, then rerun the reference molecules and M1 for ten "
       "generations. (2) Add a score term for the inner contrast, for example by comparing bond-ridge maps. (3) Pass "
       "the best cores to hrafm-search for side groups.", "")])
para([("Code and data. ", "b"),
      ("github.com/sciankit/afm_to_structure_submission, with a README on how the model works and is verified. The raw scans belong to the challenge organisers and are not "
       "redistributed. The ASD-AFM and MACE-OFF23 weights are downloaded separately under their "
       "own licences. ", ""),
      ("References. ", "b"),
      ("J. W. Frye-Jones et al., Planet. Sci. J. 7, 213 (2026); B. Alldritt et al., Sci. Adv. 6, eaay6913 (2020); "
       "D. P. Kovács et al., J. Am. Chem. Soc. 147, 17598 (2025); C. Bannwarth, S. Ehlert, S. Grimme, J. Chem. "
       "Theory Comput. 15, 1652 (2019); P. Hapala et al., Phys. Rev. B 90, 085421 (2014) (ppafm); M. Ellner, P. Pou, R. Pérez, ACS Nano 13, "
       "786 (2019).", "")], size=9.5)

for z in doc.settings.element.findall(qn("w:zoom")):      # the default template omits the required percent
    z.set(qn("w:percent"), "100")
SUB.mkdir(exist_ok=True)
out = SUB / "afm_to_structure_report.docx"
doc.core_properties.author = "Nishant Kumar, Ankit Bansal, Mikhail Petrov"
doc.core_properties.title = "afm_to_structure: an agent loop that proposes molecular structures from CO-tip AFM"
doc.save(out)
print(out)
