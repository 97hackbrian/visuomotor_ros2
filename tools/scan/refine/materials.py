"""De qué está hecha cada parte de una herramienta: color, brillo y si es metal, para que los reflejos salgan del simulador y no de la foto (2026-12-31).

Hasta hoy el modelo entero tenía un solo material casi mate (rugosidad 0,6 e índice 1,2), puesto así porque la foto ya trae sus brillos. Al sol se notaba: el trazado de rayos funciona, pero la
herramienta no brillaba. Aquí cada parte lleva su material, y de la foto queda solo el dibujo (rayas, óxido, letras), sin su luz.

``ORM``: una imagen con la rugosidad en el verde y el metal en el azul, como la pide UsdPreviewSurface. El color de un metal es el de su reflejo.
"""
import numpy as np

# color en sRGB, algo más oscuro que en la foto porque el brillo lo suma el simulador; metal 0 o 1; rug: rugosidad (0 espejo, 1 mate); dibujo: cuánto del contraste de la foto se conserva; mm: lo más ancho que se considera dibujo (lo demás es luz)
MATERIALES = {
    "aluminio":    dict(color=(222, 223, 225), metal=1, rug=0.34, dibujo=0.35, mm=2.0),        # fundido y pulido a mano
    "acero":       dict(color=(158, 150, 140), metal=1, rug=0.40, dibujo=0.90, mm=9.0),        # la contrahoja, con óxido
    "acero_hoja":  dict(color=(118, 111, 103), metal=1, rug=0.36, dibujo=0.95, mm=6.0),        # rectificado: rayas a lo largo
    "acero_negro": dict(color=(46, 46, 47), metal=0, rug=0.36, dibujo=0.45, mm=5.0),           # recubierto de negro
    "acero_claro": dict(color=(205, 201, 194), metal=1, rug=0.30, dibujo=1.00, mm=5.0),        # tornillos y remaches cincados
    "resorte":     dict(color=(204, 200, 194), metal=1, rug=0.20, dibujo=0.25, mm=1.2),
    "pavonado":    dict(color=(62, 64, 67), metal=0, rug=0.40, dibujo=0.85, mm=6.0),           # gris fosfatado
    "negro":       dict(color=(26, 26, 28), metal=0, rug=0.28, dibujo=0.95, mm=5.0),
    "gastado":     dict(color=(128, 125, 120), metal=1, rug=0.36, dibujo=0.60, mm=4.0),          # el negro que se fue con el uso
    "rojo":        dict(color=(168, 7, 10), metal=0, rug=0.22, dibujo=0.10, mm=1.5),          # plástico por inmersión, brillante
}


def a_luz(c):
    c = np.asarray(c, np.float32)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def a_srgb(c):
    c = np.clip(np.asarray(c, np.float32), 0, 1)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * c ** (1 / 2.4) - 0.055)


def normales_esquina(V, F, angulo=35.0):
    """Normal de cada esquina de cada cara: promedio, por área, de las caras de ese vértice que doblan menos de ``angulo``. Lo plano queda plano y las aristas, vivas."""
    a = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    n = a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-20)
    v, cara = F.ravel(), np.repeat(np.arange(len(F)), 3)
    o = np.argsort(v, kind="stable")
    v, cara = v[o], cara[o]
    ini = np.flatnonzero(np.r_[True, v[1:] != v[:-1]])
    cuantas = np.diff(np.r_[ini, len(v)])
    out, lim = np.zeros((len(v), 3)), np.cos(np.radians(angulo))
    for k in np.unique(cuantas):
        i = ini[cuantas == k][:, None] + np.arange(k)
        for j in np.array_split(i, max(1, len(i) * k * k // 4_000_000)):
            f = cara[j]
            w = np.einsum("aik,ajk->aij", n[f], n[f]) > lim
            out[j] = np.einsum("aij,ajk->aik", w, a[f])
    out /= np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-20)
    r = np.empty_like(out)
    r[o] = out
    return r.reshape(-1, 3, 3)


def material_usd(st, camino, orm, ior=1.4):
    """Material UsdPreviewSurface en ``camino`` con ``./textura.png`` y, si ``orm``, ``./orm.png``. Sin ella, el mate de antes: la foto ya trae el reflejo.
    ``ior`` 1,4 (refleja 2,8 % de frente) y no 1,5: en la mesa simulada la luz llega pareja de todos lados y lo negro salía gris."""
    from pxr import Sdf, UsdShade
    F, T = Sdf.ValueTypeNames.Float, Sdf.ValueTypeNames.Token
    mat, sh = UsdShade.Material.Define(st, camino), UsdShade.Shader.Define(st, f"{camino}/superficie")
    sh.CreateIdAttr("UsdPreviewSurface")
    rd = UsdShade.Shader.Define(st, f"{camino}/uv")
    rd.CreateIdAttr("UsdPrimvarReader_float2")
    rd.CreateInput("varname", T).Set("st")

    def imagen(nombre, archivo, espacio):
        tx = UsdShade.Shader.Define(st, f"{camino}/{nombre}")
        tx.CreateIdAttr("UsdUVTexture")
        tx.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(archivo)
        tx.CreateInput("sourceColorSpace", T).Set(espacio)
        tx.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(rd.ConnectableAPI(), "result")
        return tx
    tx = imagen("textura", "./textura.png", "sRGB")
    tx.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
    sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(tx.ConnectableAPI(), "rgb")
    if orm:
        ox = imagen("brillo", "./orm.png", "raw")
        for canal, entrada in (("g", "roughness"), ("b", "metallic")):
            ox.CreateOutput(canal, F)
            sh.CreateInput(entrada, F).ConnectToSource(ox.ConnectableAPI(), canal)
        sh.CreateInput("ior", F).Set(ior)
    else:
        sh.CreateInput("roughness", F).Set(0.6)
        sh.CreateInput("metallic", F).Set(0.0)
        sh.CreateInput("ior", F).Set(1.2)                                      # F0 0,8 % (1,5 daría 4 %)
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    return mat


# ---------------------------------------------------------------------------------- herramientas de una sola piel, pintadas con las fotos (refine.py)

MATERIALES |= {
    "naranja":     dict(color=(188, 80, 4), metal=0, rug=0.22, dibujo=0.25, mm=4.0),                    # plástico por inmersión
    "niquelado":   dict(color=(206, 201, 194), metal=1, rug=0.20, dibujo=0.12, mm=2.0),         # chapa estampada y brillante
    "inoxidable":  dict(color=(196, 192, 186), metal=1, rug=0.30, dibujo=0.60, mm=4.0),         # hojas cepilladas, con la marca grabada
    "alambre":     dict(color=(120, 116, 110), metal=1, rug=0.22, dibujo=0.15, mm=1.5),
    "cuero":       dict(color=(24, 23, 24), metal=0, rug=0.52, dibujo=0.60, mm=6.0),
    "acero_hoz":   dict(color=(150, 144, 136), metal=1, rug=0.50, dibujo=1.20, mm=60.0),        # con el pavón marrón del temple y los dientes negros
    "virola":      dict(color=(186, 184, 180), metal=1, rug=0.24, dibujo=0.30, mm=3.0),
    "madera":      dict(color=(180, 126, 90), metal=0, rug=0.55, dibujo=1.00, mm=30.0),
    "madera_lisa": dict(color=(172, 118, 82), metal=0, rug=0.55, dibujo=0.00, mm=5.0),
    "testa":       dict(color=(150, 102, 68), metal=0, rug=0.75, dibujo=0.00, mm=5.0),          # la madera cortada a través
    "lente":       dict(color=(10, 10, 12), metal=0, rug=0.06, dibujo=0.00, mm=5.0),
    "plastico_liso": dict(color=(21, 21, 23), metal=0, rug=0.50, dibujo=0.00, mm=5.0),
    "verde_liso":  dict(color=(9, 122, 36), metal=0, rug=0.36, dibujo=0.00, mm=5.0),
    "etiqueta":    dict(color=(255, 255, 255), metal=0, rug=0.34, dibujo=1.00, mm=5.0, foto=True),   # impresa: el color es el de la foto, entre el blanco del mantel
    "nivel":       dict(color=(52, 142, 96), metal=0, rug=0.30, dibujo=0.00, mm=5.0),          # la franja clara del tanque
    "pantalla":    dict(color=(142, 146, 126), metal=0, rug=0.18, dibujo=0.00, mm=5.0),
    "cromado":     dict(color=(214, 210, 204), metal=1, rug=0.10, dibujo=0.00, mm=5.0),
    "verde":       dict(color=(9, 122, 36), metal=0, rug=0.36, dibujo=0.30, mm=10.0),
    "plastico_negro": dict(color=(21, 21, 23), metal=0, rug=0.50, dibujo=1.10, mm=18.0),        # con su etiqueta
    "amarillo":    dict(color=(236, 146, 8), metal=0, rug=0.30, dibujo=0.18, mm=12.0),
}


def rociador(d, X, c, rep):
    """De qué es cada punto de ``refinado_v3``, por su color: para sacarle el dibujo sin mezclar verde y negro (``dibujo_de`` en assemble_parts.py)."""
    verde = (c[:, 1] > 1.35 * c[:, 0]) & (c[:, 1] > 1.35 * c[:, 2]) & (c[:, 1] > 0.02)
    return np.where(verde, "verde", "plastico_negro").astype(object)


def promedio_cerca(X, C, clase, sigma):
    """Promedio de ``C`` (N, 3) alrededor de cada punto, en el espacio y sin mezclar clases: así no importa en qué parche de la textura cayó cada uno."""
    import torch
    from torch.nn.functional import conv3d, grid_sample
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    g = torch.exp(-0.5 * (torch.arange(-6, 7, device=dev) / 2.0) ** 2)
    g = (g / g.sum()).float()

    def suave(a):                                                               # a: (canales, 1, x, y, z)
        for f, q in (((13, 1, 1), (6, 0, 0)), ((1, 13, 1), (0, 6, 0)), ((1, 1, 13), (0, 0, 6))):
            a = conv3d(a, g.reshape(1, 1, *f), padding=q)
        return a
    out, v = np.zeros_like(C), sigma / 2.0                                      # vóxel de medio sigma: el filtro es de dos
    for k in np.unique(clase):
        q = np.flatnonzero(clase == k)
        P = torch.tensor(X[q], dtype=torch.float32, device=dev)
        lo = P.min(0).values - 3 * sigma
        n = (torch.ceil((P.max(0).values + 3 * sigma - lo) / v).long() + 1).tolist()
        i = torch.round((P - lo) / v).long()
        j = (i[:, 0] * n[1] + i[:, 1]) * n[2] + i[:, 2]
        A = torch.zeros(4, n[0] * n[1] * n[2], device=dev)
        A[0].index_add_(0, j, torch.ones(len(q), device=dev))
        for a in range(3):
            A[a + 1].index_add_(0, j, torch.tensor(C[q, a], dtype=torch.float32, device=dev))
        A = suave(A.reshape(4, 1, *n))
        u = (P - lo) / v / (torch.tensor(n, device=dev, dtype=torch.float32) - 1) * 2 - 1
        r = grid_sample(A.permute(1, 0, 2, 3, 4), u.flip(1)[None, None, None], align_corners=True)[0, :, 0, 0]
        out[q] = (r[1:] / r[0].clamp(min=1e-6)).T.cpu().numpy()
    return out
