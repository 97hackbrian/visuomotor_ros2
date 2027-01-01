#!/usr/bin/env python3
"""The catalogues of demonstrations on paper, before recording them: what percentage of each thing they have, with its picture, and every combination. Reads what demo_catalog.sh leaves in <folder>/data and
writes demonstration_catalogs.pdf (letter paper, in Spanish with the names of the recipe) and planned_demonstrations.csv. The percentages are of one catalogue: 100 % is its demonstrations, and all the
catalogues have the same ones. Runs on the host: Pillow and Chrome.

    python3 tools/sim/celda_xarm5/demo_catalog.py <folder>
"""
import csv
import json
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

from PIL import Image

OUT = Path(sys.argv[1]).resolve()
DATA, WEB = OUT / "data", OUT / "data/web"
WEB.mkdir(parents=True, exist_ok=True)
PLAN = json.loads((DATA / "plan.json").read_text())
C, R, N = PLAN["catalogs"], PLAN["recipe"], PLAN["per_tool"]
TOOLS = tuple(t for t in ("pruning_shears", "fruit_shears", "sickle", "fruit_picker", "sprayer") if t in C)
D = [d for t in TOOLS for d in C[t]]
LIGHTS = ("normal", "dim", "bright", "full_sun", "leaf_shadow", "sun_and_clouds", "low_sun", "overcast")
j = lambda d: d["last_joint_deg"]  # noqa: E731
way = lambda d: "facing" if d["tool"] == "sprayer" else "ahead" if -45 <= j(d) < 45 else "left" if -100 <= j(d) < -45 else "back_left" if j(d) < -100 else "right"  # noqa: E731
side = lambda d: f"{d['tool']}_{(d['rest_pose'] or 0) + 1}"  # noqa: E731
SPANISH = {"pruning_shears": "tijera de podar (roja)", "fruit_shears": "tijera de fruta (naranja)", "sickle": "hoz", "fruit_picker": "recolector de fruta", "sprayer": "rociador"}
# group: title, name in the recipe, note, {option: (which demonstrations, what it is)}
half = lambda k, v: lambda d: d[k] == v  # noqa: E731
GROUPS = {
    "tools_on_table": ("Herramientas en la mesa", "Mismo porcentaje en la mesa real y al aire libre. Con las cinco, dos quedan al alcance y la misma escena se graba para las dos: solo cambia cuál se pide.",
                       {"one": (half("tools_on_table", "one"), "solo la del catálogo"), "all": (half("tools_on_table", "all"), "las cinco; va a la del catálogo")}),
    "scene": ("Escena", "", {"real_table": (half("scene", "real_table"), "la mesa del laboratorio"), "outdoor": (half("scene", "outdoor"), "al aire libre")}),
    "lighting": ("Luz", "La primera, en la mesa real; las otras, al aire libre.",
                 {"normal": (half("lighting", "normal"), "tubos del laboratorio"), "dim": (half("lighting", "dim"), "20 a 40 % más débil"), "bright": (half("lighting", "bright"), "20 a 40 % más fuerte"),
                  "full_sun": (half("lighting", "full_sun"), "sol directo"), "leaf_shadow": (half("lighting", "leaf_shadow"), "sol y sombra de un árbol"), "sun_and_clouds": (half("lighting", "sun_and_clouds"), "sol, y pasa una nube"),
                  "low_sun": (half("lighting", "low_sun"), "sol bajo, sombras largas"), "overcast": (half("lighting", "overcast"), "nublado, sin sol")}),
    "table": ("Altura de la mesa", "", {"low": (half("table", "low"), "44,5 cm, como ahora"), "raised": (half("table", "raised"), "10,4 cm más alta")}),
    "aruco": ("ArUco a la vista o tapado", "En la mesa real, siempre a la vista. Son dos, y cada uno cumple estos porcentajes por su cuenta (juntos: tabla B).",
              {"uncovered": (half("aruco_1", "uncovered"), "a la vista"), "partial": (half("aruco_1", "partial"), "tapado del 30 al 70 %"), "covered": (half("aruco_1", "covered"), "tapado del todo")}),
    "aruco_cover": ("Con qué está tapado", "También en cada ArUco.",
                    {"cloth": (half("aruco_1_cover", "cloth"), "un trapo"), "paper": (half("aruco_1_cover", "paper"), "una hoja de papel"), "leaves": (half("aruco_1_cover", "leaves"), "un montón de hojas")}),
    "leaves_on_tool": ("Hojas sobre la herramienta", "Solo al aire libre. Con las cinco en la mesa, caen sobre cualquiera.", {"none": (lambda d: d["leaves_on_tool"] in (None, "none"), "ninguna"), "one": (half("leaves_on_tool", "one"), "una"), "several": (half("leaves_on_tool", "several"), "de 2 a 5")}),
    "wind": ("Viento", "Solo al aire libre.", {"none": (lambda d: d["wind"] in (None, "none"), "sin viento"), "light": (half("wind", "light"), "brisa: se mueve la rama"),
                                                "strong": (half("wind", "strong"), "fuerte: vuelan hojas")}),
    "dust": ("Polvo en el aire", "Solo al aire libre.", {"absent": (lambda d: d["dust"] in (None, "absent"), "sin polvo"), "present": (half("dust", "present"), "bruma y motas")}),
    "branch": ("Rama", "Solo al aire libre.", {"absent": (lambda d: d["branch"] in (None, "absent"), "sin rama"), "present": (half("branch", "present"), "entre la cámara y la mesa")}),
    "passerby": ("Alguien pasa caminando", "Solo con el sol alto: full_sun, leaf_shadow y sun_and_clouds.", {"absent": (lambda d: d["passerby"] in (None, "absent"), "nadie"), "present": (half("passerby", "present"), "su sombra cruza la mesa")}),
}
pct = lambda n: f"{100 * n / N:.1f}".rstrip("0").rstrip(".").replace(".", ",") + " %"  # noqa: E731
GROUPS = {g: (t, n, {o: v for o, v in options.items() if o not in R["lighting"]["real_table"] or g != "lighting" or R["lighting"]["real_table"][o] > 0}) for g, (t, n, options) in GROUPS.items()}
of_each = {t: {g: {o: sum(bool(f(d)) for d in C[t]) for o, (f, _) in options.items()} for g, (_, _, options) in GROUPS.items()} for t in TOOLS}
total = of_each[TOOLS[0]]
assert all(x == total for x in of_each.values()), "the catalogues do not have the same percentages"
for g, c in total.items():                                                     # a percentage that does not add up is worse than none
    assert sum(c.values()) == N or g == "aruco_cover" and sum(c.values()) + total["aruco"]["uncovered"] == N, (g, c)
assert all(total["aruco"][s] == sum(d["aruco_2"] == s for d in C[t]) for s in total["aruco"] for t in TOOLS), "the two ArUco do not get the same"


def small(src, name, width, box=None):
    im = Image.open(src).convert("RGB")
    im = im.crop(box) if box else im
    im.resize((width, round(im.height * width / im.width)), Image.LANCZOS).save(WEB / name, quality=88)
    return name


def row(g, o):
    n, words = total[g][o], GROUPS[g][2][o][1]
    return f'<tr{" class=zero" if not n else ""}><td><code>{o}</code></td><td>{words}</td><td class="n"><b>{pct(n)}</b></td><td class="n q">{n}</td></tr>'


def block(g):
    title, note, options = GROUPS[g]
    extra = f'<tr><td><i>nada</i></td><td>está a la vista</td><td class="n"><b>{pct(total["aruco"]["uncovered"])}</b></td><td class="n q">{total["aruco"]["uncovered"]}</td></tr>' if g == "aruco_cover" else ""
    return (f'<div class="block"><h3>{title} <code>{g}</code></h3><table>{"".join(row(g, o) for o in options)}{extra}</table>'
            + (f'<p class="note">{note}</p>' if note else "") + "</div>")


def card(g, o):
    n, views = total[g][o], []
    if g == "dust":                                                            # only the wrist camera sees it
        f = DATA / f"catalog/{g}__{o}__wrist.jpg"
        return f'<div class="card"><img class="wide" src="{small(f, f.name, 900, (0, 60, 640, 300))}"><div class="cap"><code>{o}</code><b>{pct(n)}</b></div><p>{GROUPS[g][2][o][1]} · {n} de {N}</p></div>'
    for v, box in (("outside", None), ("wrist", None)):
        f = DATA / f"catalog/{g}__{o}__{v}.jpg"
        views.append(f'<img src="{small(f, f.name, 620 if v == "outside" else 560, box)}">')
    return f'<div class="card"><div class="two">{"".join(views)}</div><div class="cap"><code>{o}</code><b>{pct(n)}</b></div><p>{GROUPS[g][2][o][1]} · {n} de {N}</p></div>'


def cards(g, options=None):
    title, note, every = GROUPS[g]
    return f'<div class="sec"><h3>{title} <code>{g}</code></h3><div class="cards{" three" if len(options or every) == 3 or g in ("dust", "branch", "passerby") else ""}">{"".join(card(g, o) for o in options or every)}</div></div>'


def sides():
    """The faces of each tool, evenly within its catalogue."""
    B = []
    for t in TOOLS:
        c = Counter(side(d) for d in C[t])
        for o in sorted(c):
            f = DATA / f"catalog/side__{o}__outside.jpg"
            B.append(f'<div class="card"><img class="one" src="{small(f, f.name, 420, (160, 0, 1120, 960))}"><div class="cap"><code>{o}</code></div><p><b>{pct(c[o])}</b> de su catálogo</p></div>')
    return f'<div class="sec"><h3>Cara o postura en que está apoyada</h3><div class="six">{"".join(B)}</div></div>'


def directions():
    """Which way each tool points. It is not in the recipe: it comes out of the place and the yaw."""
    K = {"ahead": "hacia adelante", "left": "a la izquierda", "right": "a la derecha", "back_left": "atrás y a la izquierda", "facing": "de frente al robot"}
    B = "".join(f'<tr><td><code>{t}</code></td>{"".join(f'<td class="n"><b>{pct(x)}</b><span>{x}</span></td>' if (x := sum(way(d) == k for d in C[t])) else '<td class="n q">no</td>' for k in K)}</tr>' for t in TOOLS)
    return f'<table class="grid"><tr><th>catálogo</th>{"".join(f"<th class=n>{v}</th>" for v in K.values())}</tr>{B}</table>'


used = [k for k in LIGHTS if R["lighting"]["real_table" if k in R["lighting"]["real_table"] else "outdoor"][k] > 0]
main = Counter((d["lighting"], d["table"], d["tool"], d["tools_on_table"]) for d in D)


def cell(n, few=2):
    return f'<td class="n{" none" if not n else " few" if n <= few else ""}"><b>{pct(n)}</b><span>{n}</span></td>'


def main_table():
    """Light x height of the table in each catalogue: with its tool alone + with the five."""
    H = "".join(f"<th class='n'><code>{t}</code></th>" for t in TOOLS)
    B = []
    for k in used:
        for h in ("low", "raised"):
            s = "real_table" if k in R["lighting"]["real_table"] else "outdoor"
            two = [(main[k, h, t, "one"], main[k, h, t, "all"]) for t in TOOLS]
            B.append(f'<tr{" class=first" if h == "low" else ""}><td><code>{s} · {k}</code></td><td><code>{h}</code></td>'
                     + "".join(f'<td class="n{" none" if not a or not b else ""}"><b>{a + b}</b><span class="w">{a} + {b}</span></td>' for a, b in two) + f'<td class="n"><b>{pct(round(sum(map(sum, two)) / len(TOOLS), 1))}</b></td></tr>')
    return f'<table class="grid"><tr><th>escena y luz</th><th>mesa</th>{H}<th class="n">de cada catálogo</th></tr>{"".join(B)}</table>'


every = lambda n: f'<td class="n"><b>{100 * n / len(D):.1f}'.replace(".", ",") + f' %</b><span>{n}</span></td>'  # noqa: E731


def aruco_table():
    S = ("uncovered", "partial", "covered")
    c = Counter((d["aruco_1"], d["aruco_2"]) for d in D)
    B = "".join(f'<tr><td><code>{a}</code></td>{"".join(every(c[a, b]) for b in S)}</tr>' for a in S)
    return f'<table class="grid"><tr><th>ArUco 1 ↓ · ArUco 2 →</th>{"".join(f"<th class=n><code>{b}</code></th>" for b in S)}</tr>{B}</table>'


def outdoor_table():
    O = [d for d in D if d["scene"] == "outdoor"]
    c = Counter((d["leaves_on_tool"], d["wind"], d["dust"], d["branch"]) for d in O)
    K = [(x, y) for x in ("absent", "present") for y in ("absent", "present")]
    words = {("absent", "absent"): "sin polvo ni rama", ("absent", "present"): "con rama", ("present", "absent"): "con polvo", ("present", "present"): "con polvo y rama"}
    B = "".join(f'<tr{" class=first" if w == "none" else ""}><td><code>{a}</code></td><td><code>{w}</code></td>{"".join(every(c[a, w, *k]) for k in K)}{every(sum(c[a, w, *k] for k in K))}</tr>' for a in ("none", "one", "several") for w in ("none", "light", "strong"))
    return f'<table class="grid"><tr><th>leaves_on_tool</th><th>wind</th>{"".join(f"<th class=n>{words[k]}</th>" for k in K)}<th class="n">total</th></tr>{B}</table>'


def passerby_table():
    c = Counter((d["lighting"], d["passerby"]) for d in D)
    B = "".join(f'<tr><td><code>{k}</code></td>{every(c[k, "absent"])}{every(c[k, "present"])}</tr>' for k in R["passerby_lighting"])
    return f'<table class="grid"><tr><th>luz</th><th class="n">no pasa nadie</th><th class="n">pasa alguien</th></tr>{B}</table>'


def possible():
    """How many different demonstrations a catalogue allows, place and turn aside: on the real table, outdoors. For a tool with one face."""
    on = lambda g: sum(v > 0 for v in g.values())  # noqa: E731
    covers = lambda s: 1 + (on(R["aruco"][s]) - 1) * on(R["aruco_cover"][s]) if on(R["aruco"][s]) > 1 else 1  # noqa: E731
    H = on(R["table"]) * on(R["tools_on_table"])
    L = sum(on(R["passerby"]) if k in R["passerby_lighting"] else 1 for k, v in R["lighting"]["outdoor"].items() if v > 0)
    return H * on(R["lighting"]["real_table"]) * covers("real_table") ** 2, H * L * covers("outdoor") ** 2 * on(R["leaves_on_tool"]) * on(R["wind"]) * on(R["dust"]) * on(R["branch"])


def examples(t):
    """One planned demonstration of each light and height of the table, with the tool of the catalogue alone and with the five."""
    K = [(h, m) for h in ("low", "raised") for m in ("one", "all")]
    words = {"low": "mesa baja", "raised": "mesa elevada", "one": "ella sola", "all": "las cinco"}
    B = ["<div></div>" + "".join(f'<div class="head">{words[h]}<br><b>{words[m]}</b></div>' for h, m in K)]
    for k in used:
        X = []
        for h, m in K:
            n, f = main[k, h, t, m], DATA / f"examples/{t}__{k}__{h}__{m}.jpg"
            pic = f'<img class="one" src="{small(f, "ex_" + f.name, 420)}">' if n and f.exists() else '<div class="empty">ninguna</div>'
            X.append(f'<div class="card">{pic}<p><b>{pct(n)}</b> · {n} de {N}</p></div>')
        B.append(f'<div class="light"><code>{k.replace("_", "_<wbr>")}</code></div>' + "".join(X))
    return f'<div class="matrix four">{"".join(B)}</div>'


keys = ("tool", "tools_on_table", "rest_pose", "scene", "lighting", "table", "aruco_1", "aruco_1_cover", "aruco_2", "aruco_2_cover", "leaves_on_tool", "wind", "dust", "branch", "passerby")
different = len({tuple(d[k] for k in keys) for d in D})
inside, outside = possible()
dots = lambda n: f"{n:,}".replace(",", ".") if n > 9999 else str(n)  # noqa: E731
scenes = len({d["shared"] for d in D if d["shared"] is not None})


def summary():
    """What each catalogue has: real table or not, its tool alone or the five."""
    c = Counter((d["scene"], d["tools_on_table"]) for d in C[TOOLS[0]])
    line = lambda w, s: f'<tr><td>{w}</td>{cell(c[s, "one"], -1)}{cell(c[s, "all"], -1)}{cell(c[s, "one"] + c[s, "all"], -1)}</tr>'  # noqa: E731
    return ('<table class="grid"><tr><th></th><th class="n">solo su herramienta</th><th class="n">las cinco en la mesa</th><th class="n">total</th></tr>' + line("Como la mesa real", "real_table") + line("Al aire libre", "outdoor")
            + f'<tr class="sum"><td>total</td>{cell(total["tools_on_table"]["one"], -1)}{cell(total["tools_on_table"]["all"], -1)}{cell(N, -1)}</tr></table>')


css = """@page{size:letter;margin:11mm 11mm 10mm}*{box-sizing:border-box}body{font:9pt/1.32 'DejaVu Sans',Arial,sans-serif;color:#1f2328;margin:0}h1{font-size:17pt;margin:0 0 3px}h2{font-size:13pt;margin:0 0 7px}
h3{font-size:10pt;margin:0 0 3px}h3 code{color:#5b6470;font-weight:400}code{font:600 8.1pt 'DejaVu Sans Mono',monospace}.s{color:#3f4650;margin:0 0 9px}.page{break-before:page}table{border-collapse:collapse;width:100%}
td,th{padding:1.3px 4px;border-bottom:1px solid #e3e6ea;text-align:left;vertical-align:top}th{color:#5b6470;font-weight:400;font-size:7.8pt}.n{text-align:right;white-space:nowrap}.q{color:#5b6470}.zero td{color:#9aa1a9}
.cols{column-count:2;column-gap:9mm;column-fill:balance}.block{break-inside:avoid;margin-bottom:7px}.block table{font-size:8.4pt;table-layout:fixed}.block td:nth-child(1){width:34%}.block td:nth-child(3){width:14%}.block td:nth-child(4){width:9%}.note{font-size:7.6pt;color:#5b6470;margin:2px 0 0}.cards{display:grid;grid-template-columns:1fr 1fr;gap:6px 9px}.sec{margin-bottom:9px}
.sec h3{break-after:avoid}.card{break-inside:avoid;border:1px solid #d9dde2;border-radius:4px;overflow:hidden;padding-bottom:3px}.two{display:grid;grid-template-columns:1fr 1fr;gap:2px}.wide{width:100%;display:block;aspect-ratio:8/3;object-fit:cover}.two img,.one{width:100%;display:block;aspect-ratio:4/3;object-fit:cover}
.cap{display:flex;justify-content:space-between;padding:3px 6px 0}.card p{margin:1px 6px;font-size:7.9pt;color:#3f4650}.six{display:grid;grid-template-columns:repeat(6,1fr);gap:6px}.six code{font-size:6.6pt}.six .one{aspect-ratio:1}
.matrix{display:grid;grid-template-columns:17mm repeat(5,1fr);gap:5px 6px}.matrix.four{grid-template-columns:17mm repeat(4,1fr)}.w{min-width:44px!important}.matrix .card p{margin:2px 5px 0}.head{text-align:center}.head code,.light code{font-size:7.2pt}.light{align-self:center}.empty{aspect-ratio:4/3;display:flex;align-items:center;justify-content:center;background:#f3f4f6;color:#8a919a}
.grid td,.grid th{padding:3px 5px}.grid td span{color:#5b6470;margin-left:6px;display:inline-block;min-width:21px}.grid .first td{border-top:1.6px solid #b9c0c8}.grid .sum td{border-top:1.6px solid #5b6470}.few{background:#fdf1d8}.none{background:#f9dcd8}
.cards.three{grid-template-columns:1fr 1fr 1fr}.grid td:first-child{white-space:nowrap}.pair{display:grid;grid-template-columns:1.25fr 1fr;gap:10mm}.pair>div{min-width:0}.top{margin-top:11px}"""
html = f"""<!doctype html><html lang="es"><meta charset="utf-8"><title>Los catálogos de demostraciones</title><style>{css}</style><body>
<h1>Los {len(TOOLS)} catálogos de demostraciones</h1>
<p class="s"><b>Uno por herramienta, de {N} demostraciones cada uno: {dots(len(D))} en total.</b> Los porcentajes son de un catálogo (100 % = {N}), y los {len(TOOLS)} tienen los mismos: solo cambia la herramienta a la que va el robot:
{", ".join(f"<code>{t}</code> ({SPANISH[t]})" for t in TOOLS)}. Todavía no se grabó ninguna.</p>
<h2>1. Qué lleva cada catálogo</h2><div class="sec">{summary()}<p class="note">Número chico: cuántas de {N}. Con las cinco en la mesa son {scenes} escenas, y cada una se graba dos veces, para dos catálogos: lo único que cambia es qué herramienta se pide.</p></div>
<div class="cols">{"".join(block(g) for g in GROUPS)}</div>
<div class="page"><h2>2. Cada caso con su imagen</h2><p class="s">En cada par, a la izquierda desde afuera y a la derecha lo que ve el modelo al empezar. Dentro de un grupo solo cambia ese caso. En <code>sun_and_clouds</code>, las dos desde afuera: antes de la nube y mientras pasa.</p>
{cards("tools_on_table")}{sides()}{"".join(cards(g) for g in ("scene", "lighting", "table", "aruco", "aruco_cover", "leaves_on_tool", "wind", "dust", "branch", "passerby"))}</div>
<div class="page"><h2>3. Combinaciones</h2>
<p class="s">Cada demostración toma un caso de cada grupo. Sin contar el lugar, el giro ni la cara, cada catálogo permite <b>{dots(inside + outside)} combinaciones distintas</b>: {dots(inside)} en la mesa real y {dots(outside)} al aire libre. En las
{dots(len(D))} demostraciones entran <b>{different}</b>; están una por una en <code>planned_demonstrations.csv</code>. Las tablas dicen cuánto toca de cada cruce.</p>
<h3>A. Luz × altura de la mesa, en cada catálogo</h3>{main_table()}
<p class="note">Cuántas de {N}; en chico, con su herramienta sola + con las cinco.</p>
<div class="top"><h3>Hacia dónde apunta la herramienta</h3>{directions()}<p class="note">No está en la receta: sale de sortear el lugar y el giro. Hacia el robot nunca, porque la muñeca no llega; el rociador, siempre de frente.</p></div>
<p class="s top">En las tablas que siguen, los porcentajes son de las {dots(len(D))}.</p>
<div class="pair"><div><h3>B. Los dos ArUco a la vez</h3>{aruco_table()}</div><div><h3>C. Alguien pasa, según la luz</h3>{passerby_table()}</div></div>
<div class="top"><h3>D. Al aire libre: hojas × viento × polvo × rama</h3>{outdoor_table()}</div>
<p class="note top">A, B, C y D se reparten por separado, para que nada quede atado: por ejemplo, el polvo no aparece más con una herramienta que con otra.</p></div>
{"".join(f'<div class="page"><h2>4.{i + 1} Catálogo <code>{t}</code>: {SPANISH[t]}</h2><p class="s">Lo que ve el modelo al empezar. Cada imagen es una de las demostraciones previstas, con sus hojas, trapos y demás. Con las cinco en la mesa, el robot va a la de este catálogo.</p>{examples(t)}</div>' for i, t in enumerate(TOOLS))}
</body></html>"""
(WEB / "catalog.html").write_text(html)
chrome = next(x for x in map(shutil.which, ("google-chrome", "chromium", "chromium-browser")) if x)
subprocess.run([chrome, "--headless", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={OUT / 'demonstration_catalogs.pdf'}", f"file://{WEB / 'catalog.html'}"], check=True, stderr=subprocess.DEVNULL)
with open(OUT / "planned_demonstrations.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["catalog", "demonstration", "tools_on_table", "shared_scene", "also_recorded_for", "side", "direction", "scene", "lighting", "table", "aruco_1", "aruco_1_cover", "aruco_2", "aruco_2_cover", "leaves_on_tool", "wind", "dust", "branch", "passerby", "x_m", "y_m", "turn_deg"])
    for d in D:
        q = d["request"]
        w.writerow([d["tool"], d["demo"], d["tools_on_table"], "" if d["shared"] is None else d["shared"], d["twin"] or "", side(d), way(d), *(d[k] or "" for k in ("scene", "lighting", "table", "aruco_1", "aruco_1_cover", "aruco_2", "aruco_2_cover", "leaves_on_tool", "wind", "dust", "branch", "passerby")), *q["xy"], q["yaw"]])
print(OUT / "demonstration_catalogs.pdf", "|", dots(inside + outside), "possible combinations in each catalogue,", different, "in all")
