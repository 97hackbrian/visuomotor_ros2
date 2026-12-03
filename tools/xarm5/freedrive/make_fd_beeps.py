#!/usr/bin/env python3
"""Genera los pitidos de la recolección en Free-Drive (un .wav por tipo de [BEEP]). Uso: make_fd_beeps.py <carpeta>

Tipos (los mismos que emite xarm5_freedrive_recorder.py): start, stop, saved, warn, error, motion. Se distinguen por
tono y ritmo para reconocerlos sin mirar la pantalla:
  start  = un pitido agudo (880 Hz)          Libre: ya se puede mover el brazo
  stop   = dos pitidos medios (660 Hz)       Brazo bloqueado: se puede soltar
  saved  = tres notas ascendentes            Episodio guardado
  warn   = un pitido grave corto (440 Hz)    Aviso (más lento, junta cerca del límite...)
  error  = tres pitidos muy graves y largos  Episodio rechazado o falla
  motion = ráfaga rápida de pitidos agudos   El brazo se va a MOVER solo (volver a HOME3): apartarse
"""
import math
import struct
import sys
import wave
from pathlib import Path


def tone(path, notes, rate=44100, vol=0.5):
    """notes: lista de (frecuencia_hz, duración_s, pausa_posterior_s)."""
    frames = []
    for freq, dur, gap in notes:
        n = int(rate * dur)
        for i in range(n):
            env = min(1.0, i / 400, (n - i) / 400)
            frames.append(int(32767 * vol * env * math.sin(2 * math.pi * freq * i / rate)))
        frames += [0] * int(rate * gap)
    with wave.open(str(path), "w") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(struct.pack("<%dh" % len(frames), *frames))


SOUNDS = {
    "start": [(880, 0.25, 0.0)],
    "stop": [(660, 0.18, 0.12), (660, 0.18, 0.0)],
    "saved": [(660, 0.12, 0.04), (880, 0.12, 0.04), (1100, 0.22, 0.0)],
    "warn": [(440, 0.12, 0.0)],
    "error": [(220, 0.4, 0.15), (220, 0.4, 0.15), (220, 0.4, 0.0)],
    "motion": [(1200, 0.08, 0.08)] * 8,
}

if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    for name, notes in SOUNDS.items():
        tone(out / ("%s.wav" % name), notes)
    print("pitidos escritos en %s: %s" % (out, ", ".join(sorted(SOUNDS))))
