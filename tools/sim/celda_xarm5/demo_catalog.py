#!/usr/bin/env python3
"""The catalogue of a batch: every option with its name, picture and percentage of the whole, and every combination. Reads what demo_catalog.sh leaves in <folder>/data and writes demonstration_catalog.pdf
(letter paper, in Spanish with the names of the recipe) and planned_demonstrations.csv. All the percentages are of the whole batch: 100 % is every demonstration. Runs on the host: Pillow and Chrome.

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
D, R = PLAN["demonstrations"], PLAN["recipe"]
N = len(D)
TOOLS = ("pruning_shears", "fruit_shears", "sickle", "fruit_picker", "sprayer")
LIGHTS = ("normal", "dim", "bright", "full_sun", "leaf_shadow", "sun_and_clouds", "low_sun", "overcast")
j = lambda d: d["last_joint_deg"]  # noqa: E731
way = lambda d: "facing" if d["tool"] == "sprayer" else "ahead" if -45 <= j(d) < 45 else "left" if -100 <= j(d) < -45 else "back_left" if j(d) < -100 else "right"  # noqa: E731
side = lambda d: f"{d['tool']}_{(d['rest_pose'] or 0) + 1}"  # noqa: E731
SPANISH = {"pruning_shears": "tijera de podar (roja)", "fruit_shears": "tijera de fruta (naranja)", "sickle": "hoz", "fruit_picker": "recolector de fruta", "sprayer": "rociador"}
# group: title, name in the recipe, note, {option: (which demonstrations, what it is)}
half = lambda k, v: lambda d: d[k] == v  # noqa: E731
GROUPS = {
    "tool": ("Herramienta", "", {t: (half("tool", t), SPANISH[t]) for t in TOOLS}),
    "side": ("Cara o postura en que está apoyada", "",
             {f"{t}_{k + 1}": ((lambda s: lambda d: side(d) == s)(f"{t}_{k + 1}"), "de pie, una sola" if t == "sprayer" else f"postura {k + 1} de 4" if t == "fruit_picker" else f"cara {k + 1}") for t in TOOLS for k in range(PLAN["sides"][t])}),
    "direction": ("Hacia dónde apunta", "No está en la receta: sale de sortear el lugar y el giro. Hacia el robot, nunca: la muñeca no llega.",
                  {"ahead": (lambda d: way(d) == "ahead", "hacia adelante"), "left": (lambda d: way(d) == "left", "hacia la izquierda"), "back_left": (lambda d: way(d) == "back_left", "atrás y a la izquierda"),
                   "right": (lambda d: way(d) == "right", "hacia la derecha"), "facing": (lambda d: way(d) == "facing", "rociador, siempre de frente")}),
    "scene": ("Escena", "", {"real_table": (half("scene", "real_table"), "la mesa del laboratorio"), "outdoor": (half("scene", "outdoor"), "al aire libre")}),
    "lighting": ("Luz", "Las tres primeras, en la mesa real; las otras, al aire libre. dim y bright casi no cambian la imagen: la cámara se ajusta sola.",
                 {"normal": (half("lighting", "normal"), "tubos del laboratorio"), "dim": (half("lighting", "dim"), "20 a 40 % más débil"), "bright": (half("lighting", "bright"), "20 a 40 % más fuerte"),
                  "full_sun": (half("lighting", "full_sun"), "sol directo"), "leaf_shadow": (half("lighting", "leaf_shadow"), "sol y sombra de un árbol"), "sun_and_clouds": (half("lighting", "sun_and_clouds"), "sol, y pasa una nube"),
                  "low_sun": (half("lighting", "low_sun"), "sol bajo, sombras largas"), "overcast": (half("lighting", "overcast"), "nublado, sin sol")}),
    "table": ("Altura de la mesa", "", {"low": (half("table", "low"), "44,5 cm, como ahora"), "raised": (half("table", "raised"), "10,4 cm más alta")}),
    "aruco": ("ArUco a la vista o tapado", "Son dos, y cada uno cumple estos porcentajes por su cuenta (juntos: tabla B).",
              {"uncovered": (half("aruco_1", "uncovered"), "a la vista"), "partial": (half("aruco_1", "partial"), "tapado del 30 al 70 %"), "covered": (half("aruco_1", "covered"), "tapado del todo")}),
    "aruco_cover": ("Con qué está tapado", "También en cada ArUco.",
                    {"cloth": (half("aruco_1_cover", "cloth"), "un trapo"), "paper": (half("aruco_1_cover", "paper"), "una hoja de papel"), "leaves": (half("aruco_1_cover", "leaves"), "un montón de hojas")}),
    "leaves_on_tool": ("Hojas sobre la herramienta", "Solo al aire libre.", {"none": (lambda d: d["leaves_on_tool"] in (None, "none"), "ninguna"), "one": (half("leaves_on_tool", "one"), "una"), "several": (half("leaves_on_tool", "several"), "de 2 a 5")}),
    "wind": ("Viento", "Solo al aire libre.", {"none": (lambda d: d["wind"] in (None, "none"), "sin viento"), "light": (half("wind", "light"), "brisa: se mueve la rama"),
                                                "strong": (half("wind", "strong"), "fuerte: vuelan hojas")}),
    "dust": ("Polvo en el aire", "Solo al aire libre.", {"absent": (lambda d: d["dust"] in (None, "absent"), "sin polvo"), "present": (half("dust", "present"), "bruma y motas")}),
    "branch": ("Rama", "Solo al aire libre.", {"absent": (lambda d: d["branch"] in (None, "absent"), "sin rama"), "present": (half("branch", "present"), "entre la cámara y la mesa")}),
    "passerby": ("Alguien pasa caminando", "Solo con el sol alto: full_sun, leaf_shadow y sun_and_clouds.", {"absent": (lambda d: d["passerby"] in (None, "absent"), "nadie"), "present": (half("passerby", "present"), "su sombra cruza la mesa")}),
}
pct = lambda n: f"{100 * n / N:.1f}".rstrip("0").rstrip(".").replace(".", ",") + " %"  # noqa: E731
count = lambda f: sum(bool(f(d)) for d in D)  # noqa: E731
total = {g: {o: count(f) for o, (f, _) in options.items()} for g, (_, _, options) in GROUPS.items()}
for g, c in total.items():                                                     # a percentage that does not add up is worse than none
    assert sum(c.values()) == N or g == "aruco_cover" and sum(c.values()) + total["aruco"]["uncovered"] == N, (g, c)
assert all(total["aruco"][s] == sum(d["aruco_2"] == s for d in D) for s in total["aruco"]), "the two ArUco do not get the same"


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
    return f'<div class="sec"><h3>{title} <code>{g}</code></h3><div class="cards">{"".join(card(g, o) for o in options or every)}</div></div>'


def sides():
    C = []
    for o in GROUPS["side"][2]:
        f = DATA / f"catalog/side__{o}__outside.jpg"
        C.append(f'<div class="card"><img class="one" src="{small(f, f.name, 420, (160, 0, 1120, 960))}"><div class="cap"><code>{o}</code></div><p><b>{pct(total["side"][o])}</b> · {total["side"][o]} de {N}</p></div>')
    return f'<div class="sec"><h3>{GROUPS["side"][0]} <code>side</code></h3><div class="six">{"".join(C)}</div></div>'


used = [k for k in LIGHTS if R["lighting"]["real_table" if k in R["lighting"]["real_table"] else "outdoor"][k] > 0]
main = Counter((d["lighting"], d["table"], d["tool"]) for d in D)


def cell(n, few=2):
    return f'<td class="n{" none" if not n else " few" if n <= few else ""}"><b>{pct(n)}</b><span>{n}</span></td>'


def main_table():
    H = "".join(f"<th class='n'><code>{t}</code></th>" for t in TOOLS)
    B = []
    for k in used:
        for h in ("low", "raised"):
            s = "real_table" if k in R["lighting"]["real_table"] else "outdoor"
            B.append(f'<tr{" class=first" if h == "low" else ""}><td><code>{s} · {k}</code></td><td><code>{h}</code></td>{"".join(cell(main[k, h, t]) for t in TOOLS)}{cell(sum(main[k, h, t] for t in TOOLS), -1)}</tr>')
    return f'<table class="grid"><tr><th>escena y luz</th><th>mesa</th>{H}<th class="n">total</th></tr>{"".join(B)}<tr class="sum"><td colspan="2">total</td>{"".join(cell(total["tool"][t], -1) for t in TOOLS)}{cell(N, -1)}</tr></table>'


def aruco_table():
    S = ("uncovered", "partial", "covered")
    c = Counter((d["aruco_1"], d["aruco_2"]) for d in D)
    B = "".join(f'<tr><td><code>{a}</code></td>{"".join(cell(c[a, b], -1) for b in S)}{cell(total["aruco"][a], -1)}</tr>' for a in S)
    return f'<table class="grid"><tr><th>ArUco 1 ↓ · ArUco 2 →</th>{"".join(f"<th class=n><code>{b}</code></th>" for b in S)}<th class="n">total</th></tr>{B}</table>'


def outdoor_table():
    O = [d for d in D if d["scene"] == "outdoor"]
    c = Counter((d["leaves_on_tool"], d["wind"], d["dust"], d["branch"]) for d in O)
    K = [(x, y) for x in ("absent", "present") for y in ("absent", "present")]
    words = {("absent", "absent"): "sin polvo ni rama", ("absent", "present"): "con rama", ("present", "absent"): "con polvo", ("present", "present"): "con polvo y rama"}
    B = "".join(f'<tr{" class=first" if w == "none" else ""}><td><code>{a}</code></td><td><code>{w}</code></td>{"".join(cell(c[a, w, *k], 0) for k in K)}{cell(sum(c[a, w, *k] for k in K), -1)}</tr>' for a in ("none", "one", "several") for w in ("none", "light", "strong"))
    return f'<table class="grid"><tr><th>leaves_on_tool</th><th>wind</th>{"".join(f"<th class=n>{words[k]}</th>" for k in K)}<th class="n">total</th></tr>{B}</table>'


def passerby_table():
    c = Counter((d["lighting"], d["passerby"]) for d in D)
    B = "".join(f'<tr><td><code>{k}</code></td>{cell(c[k, "absent"], -1)}{cell(c[k, "present"], -1)}</tr>' for k in R["passerby_lighting"])
    return f'<table class="grid"><tr><th>luz</th><th class="n">no pasa nadie</th><th class="n">pasa alguien</th></tr>{B}</table>'


def possible():
    """How many different demonstrations the recipe allows, place and turn aside: on the real table, outdoors."""
    on = lambda g: sum(v > 0 for v in g.values())  # noqa: E731
    S, H = sum(PLAN["sides"][t] for t, v in R["tool"].items() if v > 0), on(R["table"])
    covers = lambda s: 1 + (on(R["aruco"]) - 1) * on(R["aruco_cover"][s])  # noqa: E731
    L = sum(on(R["passerby"]) if k in R["passerby_lighting"] else 1 for k, v in R["lighting"]["outdoor"].items() if v > 0)
    return S * H * on(R["lighting"]["real_table"]) * covers("real_table") ** 2, S * H * L * covers("outdoor") ** 2 * on(R["leaves_on_tool"]) * on(R["wind"]) * on(R["dust"]) * on(R["branch"])


def examples(h):
    B = ["<div></div>" + "".join(f'<div class="head"><code>{t}</code></div>' for t in TOOLS)]
    for k in used:
        C = []
        for t in TOOLS:
            n, f = main[k, h, t], DATA / f"examples/{k}__{h}__{t}.jpg"
            pic = f'<img class="one" src="{small(f, "ex_" + f.name, 420)}">' if n and f.exists() else '<div class="empty">ninguna</div>'
            C.append(f'<div class="card{" none" if not n else " few" if n <= 2 else ""}">{pic}<p><b>{pct(n)}</b> · {n} de {N}</p></div>')
        B.append(f'<div class="light"><code>{k.replace("_", " ").replace(" ", "_<wbr>")}</code></div>' + "".join(C))
    return f'<div class="matrix">{"".join(B)}</div>'


keys = ("tool", "rest_pose", "scene", "lighting", "table", "aruco_1", "aruco_1_cover", "aruco_2", "aruco_2_cover", "leaves_on_tool", "wind", "dust", "branch", "passerby")
different = len({tuple(d[k] for k in keys) for d in D})
inside, outside = possible()
dots = lambda n: f"{n:,}".replace(",", ".")  # noqa: E731
missing = [f"{k} + {h} + {t}" for k in used for h in ("low", "raised") for t in TOOLS if not main[k, h, t]]
css = """@page{size:letter;margin:11mm 11mm 10mm}*{box-sizing:border-box}body{font:9pt/1.32 'DejaVu Sans',Arial,sans-serif;color:#1f2328;margin:0}h1{font-size:17pt;margin:0 0 3px}h2{font-size:13pt;margin:0 0 7px}
h3{font-size:10pt;margin:0 0 3px}h3 code{color:#5b6470;font-weight:400}code{font:600 8.1pt 'DejaVu Sans Mono',monospace}.s{color:#3f4650;margin:0 0 9px}.page{break-before:page}table{border-collapse:collapse;width:100%}
td,th{padding:1.3px 4px;border-bottom:1px solid #e3e6ea;text-align:left;vertical-align:top}th{color:#5b6470;font-weight:400;font-size:7.8pt}.n{text-align:right;white-space:nowrap}.q{color:#5b6470}.zero td{color:#9aa1a9}
.cols{column-count:2;column-gap:9mm;column-fill:balance}.block{break-inside:avoid;margin-bottom:7px}.block table{font-size:8.4pt;table-layout:fixed}.block td:nth-child(1){width:34%}.block td:nth-child(3){width:14%}.block td:nth-child(4){width:9%}.note{font-size:7.6pt;color:#5b6470;margin:2px 0 0}.cards{display:grid;grid-template-columns:1fr 1fr;gap:6px 9px}.sec{margin-bottom:9px}
.sec h3{break-after:avoid}.card{break-inside:avoid;border:1px solid #d9dde2;border-radius:4px;overflow:hidden;padding-bottom:3px}.two{display:grid;grid-template-columns:1fr 1fr;gap:2px}.wide{width:100%;display:block;aspect-ratio:8/3;object-fit:cover}.two img,.one{width:100%;display:block;aspect-ratio:4/3;object-fit:cover}
.cap{display:flex;justify-content:space-between;padding:3px 6px 0}.card p{margin:1px 6px;font-size:7.9pt;color:#3f4650}.six{display:grid;grid-template-columns:repeat(6,1fr);gap:6px}.six code{font-size:6.6pt}.six .one{aspect-ratio:1}
.matrix{display:grid;grid-template-columns:17mm repeat(5,1fr);gap:5px 6px}.matrix .card p{margin:2px 5px 0}.head{text-align:center}.head code,.light code{font-size:7.2pt}.light{align-self:center}.empty{aspect-ratio:4/3;display:flex;align-items:center;justify-content:center;background:#f3f4f6;color:#8a919a}
.grid td,.grid th{padding:3px 5px}.grid td span{color:#5b6470;margin-left:6px;display:inline-block;min-width:21px}.grid .first td{border-top:1.6px solid #b9c0c8}.grid .sum td{border-top:1.6px solid #5b6470}.few{background:#fdf1d8}.none{background:#f9dcd8}
.pair{display:grid;grid-template-columns:1.25fr 1fr;gap:10mm}.pair>div{min-width:0}.top{margin-top:11px}"""
html = f"""<!doctype html><html lang="es"><meta charset="utf-8"><title>Catálogo de casos de las demostraciones</title><style>{css}</style><body>
<h1>Casos de las demostraciones y su porcentaje</h1>
<p class="s"><b>100 % = las {N} demostraciones.</b> Todos los porcentajes son sobre ese total y cada grupo suma 100 %. Junto a cada uno, cuántas son. El nombre de cada caso es el que lleva en la receta (<code>demo_recipe.yaml</code>).
Todavía no se grabó ninguna.</p>
<h2>1. Lista de casos</h2><div class="cols">{"".join(block(g) for g in GROUPS)}</div>
<div class="page"><h2>2. Cada caso con su imagen</h2><p class="s">En cada par, a la izquierda desde afuera y a la derecha lo que ve el modelo al empezar. Dentro de un grupo solo cambia ese caso. En <code>sun_and_clouds</code>, las dos desde afuera: antes de la nube y mientras pasa.</p>
{cards("tool")}{sides()}{cards("direction", ("ahead", "left", "back_left", "right"))}{"".join(cards(g) for g in ("scene", "lighting", "table", "aruco", "aruco_cover", "leaves_on_tool", "wind", "dust", "branch", "passerby"))}</div>
<div class="page"><h2>3. Combinaciones</h2>
<p class="s">Cada demostración toma un caso de cada grupo. Sin contar el lugar ni el giro, la receta permite <b>{dots(inside + outside)} combinaciones distintas</b>: {dots(inside)} en la mesa real y {dots(outside)} al aire libre. En {N}
demostraciones entran <b>{different}</b>; están una por una en <code>planned_demonstrations.csv</code>. Las tablas dicen cuánto toca de cada cruce.</p>
<h3>A. Herramienta × luz × altura de la mesa: {len(used) * 2 * len(TOOLS)} combinaciones principales</h3>{main_table()}
<p class="note">Número chico: cuántas de {N}. En amarillo, las que tienen 1 o 2; en rojo, las que no tienen ninguna{": <code>" + "; ".join(missing) + "</code>" if missing else ""}.</p>
<div class="pair top"><div><h3>B. Los dos ArUco a la vez</h3>{aruco_table()}</div><div><h3>C. Alguien pasa, según la luz</h3>{passerby_table()}</div></div>
<div class="top"><h3>D. Al aire libre: hojas × viento × polvo × rama ({pct(total["scene"]["outdoor"])} del total)</h3>{outdoor_table()}</div>
<p class="note top">A, B, C y D se reparten por separado, para que nada quede atado: por ejemplo, el polvo no aparece más con una herramienta que con otra.</p></div>
{"".join(f'<div class="page"><h2>4. Combinaciones principales con su imagen: mesa {w} ({pct(total["table"][h]).replace(" ", "&nbsp;")})</h2><p class="s">Lo que ve el modelo al empezar. Cada imagen es una de las demostraciones previstas, con sus hojas, trapos y demás.</p>{examples(h)}</div>' for h, w in (("low", "baja"), ("raised", "elevada")))}
</body></html>"""
(WEB / "catalog.html").write_text(html)
chrome = next(x for x in map(shutil.which, ("google-chrome", "chromium", "chromium-browser")) if x)
subprocess.run([chrome, "--headless", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={OUT / 'demonstration_catalog.pdf'}", f"file://{WEB / 'catalog.html'}"], check=True, stderr=subprocess.DEVNULL)
with open(OUT / "planned_demonstrations.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["demonstration", "tool", "side", "direction", "scene", "lighting", "table", "aruco_1", "aruco_1_cover", "aruco_2", "aruco_2_cover", "leaves_on_tool", "wind", "dust", "branch", "passerby", "x_m", "y_m", "turn_deg"])
    for d in D:
        q = d["request"]
        w.writerow([d["demo"], d["tool"], side(d), way(d), d["scene"], d["lighting"], d["table"], d["aruco_1"], d["aruco_1_cover"] or "", d["aruco_2"], d["aruco_2_cover"] or "", *(d[k] or "" for k in ("leaves_on_tool", "wind", "dust", "branch", "passerby")), *q["xy"], q["yaw"]])
print(OUT / "demonstration_catalog.pdf", "|", dots(inside + outside), "possible combinations,", different, "in this batch | without any:", missing or "none")
