"""Six-slide deck for the 2-minute hackathon video (experiment 12), with a ~20 s script per slide in the notes.
Needs python-pptx (not in the project venv):

    <venv with python-pptx>/bin/python -I scripts/make_12_slides.py

Figures: submission/figs/ (scripts/make_12_report_figs.py) and experiments/12_ridge_agent_loop/figures/diag1_workflow.png.
No paper figures are used.
"""
from __future__ import annotations

from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "submission" / "figs"
DIAG = ROOT / "experiments" / "12_ridge_agent_loop" / "figures"
OUT = ROOT / "submission" / "afm_to_structure_slides.pptx"

INK = RGBColor(0x1D, 0x1A, 0x2F)       # dark plum, the dark end of the ridge-map colour scale
ACCENT = RGBColor(0xE8, 0x74, 0x3B)    # orange, the bright end
TEXT = RGBColor(0x22, 0x22, 0x22)
MUTED = RGBColor(0x5E, 0x5A, 0x70)
TINT = RGBColor(0xF3, 0xF1, 0xF7)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
SOFT = RGBColor(0xC9, 0xC4, 0xDA)
HEAD, BODY = "Cambria", "Calibri"
W, H = 13.333, 7.5

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(W), Inches(H)
TITLE_ONLY = prs.slide_layouts[5]


def bg(slide, color):
    f = slide.background.fill
    f.solid(); f.fore_color.rgb = color


def text(slide, x, y, w, h, runs, size=16, color=TEXT, font=BODY, bold=False, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, name=None, space_after=0):
    """runs: str, or list of paragraphs; each paragraph a str or a list of (text, dict) runs."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        tb.name = name
    tf = tb.text_frame; tf.word_wrap = True; tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(0); tf.margin_top = tf.margin_bottom = Inches(0)
    paras = [runs] if isinstance(runs, str) else runs
    for i, pr in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_after = Pt(space_after)
        for t, o in ([(pr, {})] if isinstance(pr, str) else pr):
            r = p.add_run(); r.text = t
            r.font.size = Pt(o.get("size", size)); r.font.bold = o.get("bold", bold)
            r.font.italic = o.get("italic", False)
            r.font.color.rgb = o.get("color", color); r.font.name = o.get("font", font)
    return tb


def title(slide, t, color=INK, x=0.6):
    ph = slide.shapes.title
    ph.left, ph.top, ph.width, ph.height = Inches(x), Inches(0.4), Inches(W - 0.6 - x), Inches(0.9)
    tf = ph.text_frame; tf.word_wrap = True; tf.vertical_anchor = MSO_ANCHOR.TOP
    tf.margin_left = tf.margin_right = Inches(0)
    tf.text = t
    p = tf.paragraphs[0]; p.alignment = PP_ALIGN.LEFT
    for r in p.runs:
        r.font.size = Pt(34); r.font.bold = True; r.font.name = HEAD; r.font.color.rgb = color


def picture(slide, path, x, y, w=None, h=None, name=None):
    """Place an image inside the box (x, y, w, h) in inches, keeping its aspect, centred in the box."""
    iw, ih = Image.open(path).size
    a = iw / ih
    if w and h:
        pw, ph = (w, w / a) if w / a <= h else (h * a, h)
        x, y = x + (w - pw) / 2, y + (h - ph) / 2
    elif w:
        pw, ph = w, w / a
    else:
        pw, ph = h * a, h
    pic = slide.shapes.add_picture(str(path), Inches(x), Inches(y), Inches(pw), Inches(ph))
    if name:
        pic.name = name
    return pic, (x, y, pw, ph)


def card(slide, x, y, w, h, fill=TINT, name=None):
    s = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    s.adjustments[0] = 0.12
    s.fill.solid(); s.fill.fore_color.rgb = fill; s.line.fill.background(); s.shadow.inherit = False
    if name:
        s.name = name
    return s


def step_badge(slide, n, x, y, d=0.62):
    c = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x), Inches(y), Inches(d), Inches(d))
    c.fill.solid(); c.fill.fore_color.rgb = ACCENT; c.line.fill.background(); c.shadow.inherit = False
    c.name = f"step {n}"
    tf = c.text_frame; tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = Inches(0)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
    r = p.add_run(); r.text = str(n); r.font.size = Pt(24); r.font.bold = True; r.font.name = HEAD
    r.font.color.rgb = WHITE


def callouts(slide, items, y, h=1.25, x0=0.6, gap=0.3):
    n = len(items); w = (W - 2 * x0 - gap * (n - 1)) / n
    for k, (big, small) in enumerate(items):
        x = x0 + k * (w + gap)
        card(slide, x, y, w, h, name=f"callout {k + 1}")
        text(slide, x + 0.3, y + 0.17, w - 0.6, 0.55, big, size=24, bold=True, color=ACCENT, font=HEAD)
        text(slide, x + 0.3, y + 0.72, w - 0.6, 0.5, small, size=14, color=MUTED)


def notes(slide, t):
    slide.notes_slide.notes_text_frame.text = t


# ---------------------------------------------------------------- 1 title (dark)
s = prs.slides.add_slide(TITLE_ONLY); bg(s, INK)
pic, (px, py, pw, ph) = picture(s, FIG / "fig_ridge_m1.png", 7.9, 0.75, h=6.0, name="M1 bond-ridge map")
pic.auto_shape_type = MSO_SHAPE.ROUNDED_RECTANGLE
text(s, 0.8, 1.35, 7.2, 0.4, "Microscopy Hackathon 3, Challenge 1.4", size=16, color=ACCENT, bold=True)
ph_ = s.shapes.title
ph_.left, ph_.top, ph_.width, ph_.height = Inches(0.8), Inches(1.85), Inches(7.3), Inches(1.9)
tf = ph_.text_frame; tf.word_wrap = True; tf.vertical_anchor = MSO_ANCHOR.TOP; tf.margin_left = Inches(0)
tf.text = "From AFM images to molecular structures"
for r in tf.paragraphs[0].runs:
    r.font.size = Pt(42); r.font.bold = True; r.font.name = HEAD; r.font.color.rgb = WHITE
tf.paragraphs[0].alignment = PP_ALIGN.LEFT
text(s, 0.8, 3.85, 7.2, 1.0, "An agent loop that reads the image, proposes molecules and tests each one by simulation",
     size=20, color=SOFT)
text(s, 0.8, 5.35, 7.2, 0.9, ["Nishant Kumar, Ankit Bansal, Mikhail Petrov", "December 17, 2026"], size=16, color=WHITE,
     space_after=4)
text(s, px, py + ph + 0.08, pw, 0.3, "Bond-ridge map of meteorite molecule M1", size=11, color=SOFT, align=PP_ALIGN.CENTER)
notes(s, "We are Nishant, Ankit and Mikhail. Challenge 1.4 asks for the structures of unknown molecules from the "
         "Murchison meteorite, imaged with a CO-tip atomic force microscope. Our tool reads atoms and bonds from the "
         "images, then lets AI agents propose molecules, and every proposal is simulated and scored against the "
         "measurement.")

# ---------------------------------------------------------------- 2 the data
s = prs.slides.add_slide(TITLE_ONLY); bg(s, WHITE)
title(s, "Many tip heights, no answer key")
picture(s, FIG / "fig_data.png", 0.6, 1.45, w=W - 1.2, h=3.85, name="M1 input images")
callouts(s, [("19 heights", "Δf and current maps for M1, over 3.8 Å"),
             ("3,054 formulas", "FT-ICR candidates after our size filter"),
             ("drawn by hand", "published structures are called “potential”")], y=5.6)
notes(s, "Each meteorite molecule was scanned at many tip heights. This is M1: the frequency shift at three heights "
         "and the tunnelling current. Mass spectrometry adds a list of possible formulas. The published structures "
         "were drawn by hand, and the authors call them potential structures, so there is no answer key.")

# ---------------------------------------------------------------- 3 step 1
s = prs.slides.add_slide(TITLE_ONLY); bg(s, WHITE)
title(s, "Read atoms and bonds from the images", x=1.45)
step_badge(s, 1, 0.6, 0.45)
picture(s, FIG / "fig_first_guess.png", 0.6, 1.5, w=W - 1.2, h=3.75, name="first guess")
callouts(s, [("25 of 25 atoms", "and 29 of 30 bonds on the reference molecule TOAT"),
             ("network + ridges", "ASD-AFM atoms, bonds checked on a bond-ridge map"),
             ("rings on M1", "few atoms found, but the ridge map shows the rings")], y=5.6)
notes(s, "Step one turns the image stack into a first guess. A published network, ASD-AFM, finds the atoms, and a "
         "bond-ridge map that we compute from all heights decides which atoms are bonded. On the reference molecule "
         "TOAT this finds every atom and 29 of 30 bonds. On M1 it finds few atoms, but the ridges show the rings.")

# ---------------------------------------------------------------- 4 step 2
s = prs.slides.add_slide(TITLE_ONLY); bg(s, WHITE)
title(s, "Agents propose, simulation decides", x=1.45)
step_badge(s, 2, 0.6, 0.45)
picture(s, DIAG / "diag1_workflow.png", 0.9, 1.45, w=W - 1.8, h=5.0, name="workflow")
text(s, 0.6, 6.6, W - 1.2, 0.5,
     [[("Agents only write SMILES. ", {"bold": True, "color": INK}),
       ("Code simulates and scores every candidate. Each generation keeps the best and adds an edit, a crossover, a grow and a bold jump.", {})]], size=16, color=TEXT)
notes(s, "Step two is the agent loop. A design agent reads the images and proposes five molecules. For each one, code "
         "builds a 3D structure, relaxes it, simulates the AFM image and scores it against the measurement. A "
         "comparison agent lists the mismatches, and a review agent breeds the next generation: one edit, one "
         "crossover, one grow that adds one or two rings to the best core, and one jump to a new, larger ring "
         "skeleton. Code rejects a grow or a jump that is a near copy of an earlier candidate, and the agent gets "
         "one retry. The loop runs for ten generations or more.")

# ---------------------------------------------------------------- 5 the score picks the truth
s = prs.slides.add_slide(TITLE_ONLY); bg(s, WHITE)
title(s, "The score picks the true structure")
picture(s, FIG / "fig_toat_found.png", 0.4, 1.6, w=7.8, h=5.2, name="TOAT found")
for k, (big, small) in enumerate([
        ("1st on 3 of 3", "the true structure scores highest on every reference molecule once point charges "
                          "are left out of the simulation"),
        ("TOAT found", "told only “C, H, N, O”, the agents proposed TOAT in their first five seeds, and the "
                       "score ranks it first")]):
    y = 1.6 + k * 2.75
    card(s, 8.5, y, 4.23, 2.45, name=f"callout {k + 1}")
    text(s, 8.8, y + 0.25, 3.7, 0.6, big, size=26, bold=True, color=ACCENT, font=HEAD)
    text(s, 8.8, y + 0.95, 3.7, 1.4, small, size=16, color=MUTED)
notes(s, "The key result is the score. We simulate each candidate without point-charge electrostatics, because at "
         "these heights the measured contrast follows the rings and bonds. With that choice the true structure "
         "scores highest on all three reference molecules. And told only the elements of TOAT, the agents proposed "
         "the exact molecule in their first five seeds, and the score picked it.")

# ---------------------------------------------------------------- 6 what works, what next (dark)
s = prs.slides.add_slide(TITLE_ONLY); bg(s, INK)
title(s, "What works, what comes next", color=WHITE)
cols = [("Works", ["Code simulates and scores every candidate the agents write",
                   "Without point charges, the truth scores first on all three reference molecules",
                   "On meteorite M4, bold jumps lifted the best from 0.60 to 0.64 in one generation"]),
        ("Next", ["Finish the runs with jumps and grow on M1 and M3; M1 reaches 0.70 so far",
                  "Test the score on larger candidate pools",
                  "Hand the best cores to hrafm-search for side groups"])]
for k, (head, items) in enumerate(cols):
    x = 0.6 + k * 6.25
    text(s, x, 1.6, 5.8, 0.5, head, size=22, bold=True, color=ACCENT, font=HEAD)
    for i, it in enumerate(items):
        y = 2.35 + i * 1.2
        dot = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x), Inches(y + 0.1), Inches(0.16), Inches(0.16))
        dot.fill.solid(); dot.fill.fore_color.rgb = ACCENT; dot.line.fill.background(); dot.shadow.inherit = False
        text(s, x + 0.4, y, 5.4, 1.0, it, size=18, color=WHITE)
text(s, 0.6, 6.35, W - 1.2, 0.8, ["github.com/sciankit/afm_to_structure_submission",
                                  "companion tool: github.com/mpetro03/hrafm-search"], size=14, color=SOFT, space_after=2)
notes(s, "What works: the agents only write molecules, and physics decides which one wins. Leaving point charges "
         "out of the simulation makes the score pick the true structure on every reference molecule. And bold jumps "
         "move the search where small edits stall: on meteorite M4 one generation of jumps lifted the best score "
         "from 0.60 to 0.64. On M1 the best reaches 0.70, though no meteorite candidate is an identification yet. "
         "Next we finish the runs with jumps and grow on M1 and M3, test the score on more candidates, and hand the best "
         "cores to our team's hrafm-search. Thank you.")

prs.core_properties.author = "Nishant Kumar, Ankit Bansal, Mikhail Petrov"
prs.core_properties.title = "From AFM images to molecular structures"
prs.save(OUT)
print(OUT)
