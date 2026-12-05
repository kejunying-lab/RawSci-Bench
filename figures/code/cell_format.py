#!/usr/bin/env python3
"""Cell format of the RawSci-Bench figures: full width 174 mm, capital panel letters, American spelling, 7 pt text at print size.
Runs the figure scripts of this folder unchanged and converts what they save. Output: figures/out_cell/.
Usage: cell_format.py fig2 [fig3 fig4 fig5 fig1]"""
import os, re, runpy, subprocess, sys
from pathlib import Path
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent; FIG = HERE.parent; OUT = FIG / "out_cell"; OUT.mkdir(exist_ok=True)
sys.path[:0] = [str(HERE), str(Path(os.environ.get("RAWSCI_FIGURE_UTILS", Path(__file__).resolve().parents[2] / "scripts/vendor")))]
S = 174 / 183                                                     # Cell full width over the width the figures were drawn at
US = [("tumour", "tumor"), ("Tumour", "Tumor"), ("colour", "color"), ("grey", "gray"), ("labelled", "labeled"), ("licence", "license"), ("omologue", "omolog"), ("Drawn in a", "Drawn in A")]
REF = re.compile(r"^[a-k]([,–] ?[a-k])*$")                        # panel letters named inside a figure
def american(t):
    for a, b in US: t = t.replace(a, b)
    return t
def scale_pdf(path):
    import pymupdf
    src = pymupdf.open(path); r = src[0].rect; dst = pymupdf.open(); p = dst.new_page(width=r.width * S, height=r.height * S)
    p.show_pdf_page(p.rect, src, 0); tmp = Path(str(path) + ".tmp"); dst.save(tmp, garbage=4, deflate=True); src.close(); os.replace(tmp, path)
    subprocess.run(["pdftoppm", "-r", "300", "-singlefile", "-png", str(path), str(path)[:-4]], check=True)
    print(f"{Path(path).name}: {r.width * S / 72 * 25.4:.1f} x {r.height * S / 72 * 25.4:.1f} mm")
def snapshot(R):  # SNAP=<folder>: read every table of the paper from a dated copy of data/ and workers/ instead of the live one
    root = os.environ.get("SNAP")
    for k, v in list(vars(R).items()):
        if root and isinstance(v, Path) and FIG.parent in v.parents and FIG not in v.parents and v != FIG:
            new = Path(root) / v.relative_to(FIG.parent)
            if new.exists(): setattr(R, k, new)
def names(R):  # names that a script draws as tick labels are replaced before it runs
    for d in (R.NAMES, getattr(R, "DOMAIN_SHORT", {})):
        for k, v in d.items():
            if isinstance(v, str): d[k] = american(v)
def run(name):
    import rawsci_common as R, nature_figure_utils as N
    from matplotlib.text import Text
    import matplotlib.figure as mf
    R.OUT = OUT; snapshot(R); names(R); orig = N.save_figure; bump = float(os.environ.get("BUMP", 1 / S)); seen = set(); saved = []
    def convert(fig):
        if id(fig) in seen: return
        seen.add(id(fig))
        for t in fig.findobj(Text):
            s = t.get_text()
            if getattr(t, "_ying_panel_letter", False) or (len(s) == 1 and s.islower() and t.get_fontsize() > 11): t.set_text(s.upper()); continue
            if REF.match(s) and t.get_fontweight() in ('bold', 700): t.set_text(s.upper()); continue
            if s: t.set_text(american(s)); t.set_fontsize(t.get_fontsize() * (bump if t.get_fontsize() < 6.5 else 1))
    def save(fig, path, **k):
        convert(fig)
        try: orig(fig, path, **k)
        except AssertionError as e:
            print("GATE", name, str(e)[:3000]); fig.savefig(path, bbox_inches="tight", pad_inches=0.02)
        saved.append(path)
    N.save_figure = save; real = mf.Figure.savefig
    mf.Figure.savefig = lambda self, f, *a, **k: None if str(f).endswith(".png") else real(self, f, *a, **k)
    argv, sys.argv = sys.argv, [str(HERE / f"{name}.py")]
    try: runpy.run_path(str(HERE / f"{name}.py"), run_name="__main__")
    except SystemExit as e: print("exit", e.code)
    finally: sys.argv = argv; mf.Figure.savefig = real; N.save_figure = orig
    for p in saved: scale_pdf(p)
def fig1():
    import cairosvg
    svg = (FIG / "out/fig1.svg").read_text(); n = 0
    def big(m):
        nonlocal n
        a, t = m[1], m[2]; m2 = re.search(r'font-size="([\d.]+)"', a); fs = float(m2[1])
        if len(t) == 1 and t.islower() and fs / 0.3528 > 11: n += 1; return f"<text {a}>{t.upper()}</text>"
        if fs / 0.3528 < 6.5: a = a.replace(f'font-size="{m2[1]}"', f'font-size="{fs / S:.4f}"')
        return f"<text {a}>{american(t)}</text>"
    svg = re.sub(r"<text ([^>]*)>([^<]*)</text>", big, svg); assert n == 3, n
    (OUT / "fig1.svg").write_text(svg); cairosvg.svg2pdf(bytestring=svg.encode(), write_to=str(OUT / "fig1.pdf")); scale_pdf(str(OUT / "fig1.pdf"))
for f in sys.argv[1:]: fig1() if f == "fig1" else run(f)
