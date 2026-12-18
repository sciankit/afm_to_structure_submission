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
       ("Code relaxes, simulates and scores every candidate, about 45 s each.", {})]], size=16, color=TEXT)
notes(s, "Step two is the agent loop. A design agent reads the images and proposes five molecules. For each one, code "
         "builds a 3D structure, relaxes it, simulates the AFM image and scores it against the measurement. A "
         "comparison agent lists the mismatches, and a review agent breeds the next generation, for up to ten "
         "generations.")

# ---------------------------------------------------------------- 5 M1 result
s = prs.slides.add_slide(TITLE_ONLY); bg(s, WHITE)
title(s, "M1: better scores, no identification yet")
picture(s, FIG / "fig_m1_runs_slide.png", 0.6, 1.45, w=5.6, h=4.45, name="score per generation")
picture(s, FIG / "fig_m1_best_slide.png", 6.5, 1.45, w=6.25, h=4.45, name="best structures")
card(s, 0.6, 6.1, W - 1.2, 0.85, name="takeaway")
text(s, 0.9, 6.1, W - 1.8, 0.85,
     [[("Fable, 10 generations: 0.698. ", {"bold": True, "color": ACCENT}),
       ("Linked rings appear once allowed, but a fused plate still scores highest.", {})]],
     size=16, color=TEXT, anchor=MSO_ANCHOR.MIDDLE)
notes(s, "On meteorite M1 the best score rose from 0.56 to 0.70 over four runs. The first run built only fused "
         "rings. Once we fixed the geometry and allowed rings joined by single bonds, the agents proposed linked "
         "structures like the published one. Fable's ten-generation run scored highest with a bent fused plate, so "
         "none of these is an identification yet.")

# ---------------------------------------------------------------- 6 lessons (dark)
s = prs.slides.add_slide(TITLE_ONLY); bg(s, INK)
title(s, "What we learned, what comes next", color=WHITE)
cols = [("Learned", ["Geometry matters as much as the agents: a weak wall kept linked rings twisted",
                     "On TOAT the agents proposed the true structure, but the score ranked it 4th",
                     "Without electrostatics, the TOAT truth scores highest"]),
        ("Next", ["Test that score on larger pools, then rerun all molecules",
                  "Score the inner contrast by comparing ridge maps",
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
notes(s, "Three lessons. The geometry step matters as much as the agents. On the reference molecule TOAT the agents "
         "proposed the true structure in their first five seeds, but our score ranked it fourth. Simulating without "
         "electrostatics ranks it first. Next we test that score on more candidates, rerun all molecules, and hand "
         "the best cores to our team's hrafm-search. Thank you.")

prs.core_properties.author = "Nishant Kumar, Ankit Bansal, Mikhail Petrov"
prs.core_properties.title = "From AFM images to molecular structures"
prs.save(OUT)
print(OUT)
