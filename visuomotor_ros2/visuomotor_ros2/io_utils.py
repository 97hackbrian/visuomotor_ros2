"""Utilidades de E/S robustas ante cortes de energía (sin ROS, para poder probarlas).

En ext4 un archivo recién escrito y renombrado sin fsync puede quedar vacío tras un reinicio duro:
estas funciones fuerzan los datos a disco antes y después de los renombrados.
"""
import csv
import io
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterable, List, Optional, Tuple


def fsync_path(path) -> None:
    """fsync de un archivo o de un directorio (abre solo lectura; en directorios persiste las entradas)."""
    fd = os.open(str(path), os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def fsync_tree(path) -> None:
    """fsync de cada archivo bajo ``path``, de cada subdirectorio y del propio ``path`` (hojas primero)."""
    path = Path(path)
    for root, dirs, files in os.walk(path, topdown=False):
        for name in files:
            fsync_path(Path(root) / name)
        fsync_path(root)


def fsync_file_handle(fh) -> None:
    """flush + fsync de un archivo abierto."""
    fh.flush()
    os.fsync(fh.fileno())


def resume_candidates(output_dir) -> List[Tuple[Path, str]]:
    """Carpetas de reanudación en orden de preferencia: ``last``, ``last.old`` y ``checkpoints/iter_N`` (N descendente).
    Solo las que tienen ``rl_state.pt``."""
    out = Path(output_dir)
    cands: List[Tuple[Path, str]] = [(out / "last", "last"), (out / "last.old", "last.old")]
    iters = []
    ck = out / "checkpoints"
    if ck.is_dir():
        for d in ck.iterdir():
            if d.name.startswith("iter_") and d.name[5:].isdigit():
                iters.append((int(d.name[5:]), d))
    for n, d in sorted(iters, reverse=True):
        cands.append((d, f"checkpoints/iter_{n}"))
    return [(d, s) for d, s in cands if (d / "rl_state.pt").exists()]


def pick_resume_dir(output_dir, load: Optional[Callable] = None,
                    warn: Callable[[str], None] = lambda m: None):
    """Elige de dónde reanudar. Devuelve ``(carpeta, fuente, estado_cargado)``.

    ``load(ruta_rl_state)`` carga el estado (p. ej. ``torch.load``); si lanza, se pasa al siguiente candidato con un
    aviso. Sin ``load`` solo se exige que el archivo exista. Lanza ``RuntimeError`` si ninguno sirve."""
    cands = resume_candidates(output_dir)
    errors = []
    for i, (d, src) in enumerate(cands):
        try:
            st = load(d / "rl_state.pt") if load is not None else None
        except Exception as e:  # archivo truncado o corrupto
            errors.append(f"{src}: {type(e).__name__}: {e}")
            warn(f"resume: {src}/rl_state.pt no carga ({type(e).__name__}: {e}); se prueba el siguiente.")
            continue
        if src != "last":
            warn(f"resume: se reanuda desde {src} ({d}), no desde last/. Se pierden las iteraciones posteriores.")
        return d, src, st
    detalle = "; ".join(errors) if errors else "ninguno tiene rl_state.pt"
    raise RuntimeError(f"resume:=true pero no hay estado utilizable en {output_dir} (last, last.old, checkpoints/iter_N): {detalle}")


def repair_csv_tail(path, warn: Callable[[str], None] = lambda m: None) -> int:
    """Descarta una última línea truncada (sin salto de línea final o con distinto número de campos que el encabezado).

    Reescribe el archivo sin ella (con fsync), tras copiar el original a ``<nombre>.pre_repair_<fecha>.csv``.
    Devuelve las filas descartadas (0 o 1). No toca el encabezado."""
    path = Path(path)
    if not path.exists() or path.stat().st_size == 0:
        return 0
    data = path.read_bytes()
    text = data.decode("utf-8", errors="replace")
    ends_nl = text.endswith("\n")
    lines = text.split("\n")
    if ends_nl:
        lines = lines[:-1]
    if len(lines) <= 1:
        return 0  # solo encabezado (completo o no): no hay fila que reparar
    header_n = len(next(csv.reader(io.StringIO(lines[0] + "\n"))))
    last_ok = ends_nl
    if last_ok:
        try:
            recs = list(csv.reader(io.StringIO(text)))
            last_ok = len(recs[-1]) == header_n
        except csv.Error:
            last_ok = False
    if last_ok:
        return 0
    kept = "\n".join(lines[:-1]) + "\n"
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    shutil.copy(path, path.with_name(f"{path.stem}.pre_repair_{stamp}.csv"))
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", newline="") as fh:
        fh.write(kept)
        fsync_file_handle(fh)
    os.replace(tmp, path)
    fsync_path(path.parent)
    warn(f"{path.name}: última línea truncada descartada ({len(lines[-1])} caracteres); copia en .pre_repair_{stamp}.csv")
    return 1
