#!/usr/bin/env bash
# Identificación automática de la CARGA del TCP del xArm5 (masa y centro de masa) con el servicio del driver
# /xarm/iden_tcp_load, desde el PC. ¡MUEVE EL BRAZO SOLO! (el controlador ejecuta movimientos de identificación):
# zona despejada, parada de emergencia a mano, puente desarmado. El script NO edita ningún YAML: imprime las líneas
# para visuomotor_bringup/config/xarm5/xarm5_real_params.yaml y guarda la respuesta cruda.
#
# Servicio del driver (xarm_ros2, contenedor de la Jetson; las fuentes .cpp NO están en la imagen, solo install/):
#   Tipo   xarm_msgs/srv/IdenLoad  -> /opt/xarm_ws/install/xarm_msgs/share/xarm_msgs/srv/IdenLoad.srv (comparte
#          tipo con iden_ft_sensor_load_offset; comentario en las líneas 1-2: "iden_tcp_load").
#   Petición   float32 estimated_mass (IdenLoad.srv:6; defecto 0.0; "only required for Lite6 models via iden_tcp_load",
#              por eso aquí se manda 0.0 para el xArm5).
#   Respuesta  int16 ret (IdenLoad.srv:10, 0 = éxito), string message (:11), float32[] datas (:17).
#              datas de iden_tcp_load = [masa (kg), x_centroide (mm), y_centroide (mm), z_centroide (mm)] (IdenLoad.srv:13-15):
#              la masa en KILOGRAMOS y el centro de masa en MILÍMETROS (mismo marco del TCP).
#   Implementación: xarm_driver.h:477 (service_iden_tcp_load_) y :481 (bool _iden_tcp_load(req, res)), en
#              /opt/xarm_ws/install/xarm_api/include/xarm_api/. Llama al SDK C++ iden_tcp_load(float result[4],
#              float estimated_mass) (xarm_sdk/cxx/include/xarm/wrapper/xarm_api.h:2300): "Identification the tcp load
#              with current" (por corriente de los motores), "only available if firmware_version >= 1.8.0"
#              (xarm_api.h:2293-2295). El .cpp del driver no está en la imagen, así que el detalle de cómo se arma
#              datas no se pudo leer; las unidades salen del comentario del .srv.
#   Habilitación: xarm_params.yaml:140 de xarm_api lo trae en false; visuomotor_bringup/config/xarm5/xarm5_real_params.yaml:45
#              (iden_tcp_load: true) lo activa. Si el servicio no existe, el script lo avisa y no hace nada.
# Los parámetros del puente que recibirían el resultado: free_drive_tcp_load_kg (kg) y free_drive_tcp_load_cog_mm
# (mm), xarm5_real_params.yaml:203-204 (mismas unidades que datas).
#
#   tools/xarm5/freedrive/fd_iden_payload.sh [--timeout 300]
#
#   --timeout S   espera máxima de la llamada al servicio (defecto 300 s)
#   --yes         NO salta la confirmación (se mantiene por compatibilidad: siempre pregunta; la respuesta la escribe
#                 quien opera, tras pedírselo el usuario)
# Salida: experiments/freedrive_sessions/<fecha>/payload_iden_<HHMMSS>.json (no se sobrescribe).
# Variables: JETSON, CONTAINER, FD_DRYRUN=1 (imprime los comandos y no llama nada; la confirmación se omite).
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd); REPO=$(cd "$HERE/../../.." && pwd)
JETSON=${JETSON:-jetson@172.16.35.107}; CONTAINER=${CONTAINER:-visuomotor_orin_inference}
DRY=${FD_DRYRUN:-0}
SSHO="-o BatchMode=yes -o ConnectTimeout=5"
BRIDGE_NS=/xarm5_bridge
TIMEOUT=300
ANNOUNCER=$HERE/fd_announcer.sh
OUT_DIR=$REPO/experiments/freedrive_sessions/$(date +%F)
OUT_JSON=$OUT_DIR/payload_iden_$(date +%H%M%S).json

usage() { sed -n '2,/^set -euo/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'; }
err() { echo "ERROR: $*" >&2; }
note_dry() { echo "[DRYRUN] $*" >&2; }

while [ $# -gt 0 ]; do
  case $1 in
    --timeout) TIMEOUT=${2:?falta valor de --timeout}; shift 2 ;;
    --yes) shift ;;   # no salta la confirmación (ver encabezado)
    -h|--help) usage; exit 0 ;;
    *) err "argumento desconocido: $1"; usage; exit 2 ;;
  esac
done
[[ $TIMEOUT =~ ^[0-9]+$ && $TIMEOUT -gt 0 ]] || { err "--timeout debe ser un entero > 0"; exit 2; }

voz() {
  echo "[VOZ] $1"
  if [ "$DRY" = 1 ]; then return 0; fi
  if command -v spd-say >/dev/null; then spd-say -l es -r 0 -w "$1" 2>/dev/null || true; fi
}
# Pitidos de advertencia: los mismos .wav "motion" del Free-Drive (ráfaga aguda: el brazo se va a mover solo)
pitidos() {
  if [ "$DRY" = 1 ]; then note_dry "$ANNOUNCER --beep motion  (x$1)"; return 0; fi
  for _ in $(seq "$1"); do "$ANNOUNCER" --beep motion >/dev/null 2>&1 || printf '\a'; done
}
jh() {
  if [ "$DRY" = 1 ]; then note_dry "ssh $JETSON: $*"; return 0; fi
  command ssh -n $SSHO "$JETSON" "$@"
}
jc() {
  if [ "$DRY" = 1 ]; then note_dry "ssh $JETSON docker exec -i $CONTAINER /ros_ws/entrypoint.sh bash -s <<'EOS'"; sed 's/^/[DRYRUN]   /' <<<"$1" >&2; return 0; fi
  printf '%s\n' "$1" | command ssh $SSHO "$JETSON" "docker exec -i $CONTAINER /ros_ws/entrypoint.sh bash -s"
}
kv() { local k=$1 t=${2//[\'\"]/}; tr ' ' '\n' <<<"$t" | grep -m1 "^$k=" | cut -d= -f2- || true; }

echo "== Chequeos (solo lectura)"
SVC_LIST=""
if [ "$DRY" = 1 ]; then
  note_dry "se comprueba: ssh; estado del puente: armed=False err=0 free_drive=False mode=0, mt_brake/mt_able = 31; servicio /xarm/iden_tcp_load"
  jh true
  jc "timeout 6 ros2 topic echo --once $BRIDGE_NS/status --field data 2>/dev/null | grep -v '^WARNING' | head -1"
  jc "timeout 10 ros2 service list 2>/dev/null | grep -x /xarm/iden_tcp_load"
else
  jh true >/dev/null 2>&1 || { err "la Jetson no responde por ssh ($JETSON)"; exit 1; }
  ST=$(jc "timeout 6 ros2 topic echo --once $BRIDGE_NS/status --field data 2>/dev/null | grep -v '^WARNING' | head -1" || true)
  [ -n "$ST" ] || { err "el puente no publica $BRIDGE_NS/status (¿corre? fd_session.sh up)"; exit 1; }
  echo "  estado: $ST"
  bad=0
  chk() {  # clave esperado(s, separados por |)
    local v; v=$(kv "$1" "$ST")
    if [[ "|$2|" == *"|$v|"* ]]; then echo "  OK     $1=$v"; else echo "  FALLA  $1=${v:-<ausente>} (se esperaba $2)"; bad=1; fi
  }
  chk armed "False|false"
  chk err "0"
  chk free_drive "False|false"
  chk mode "0"
  for k in mt_brake mt_able; do
    v=$(kv $k "$ST"); v=${v//[^0-9bx]/}
    n=""; if [[ $v == 0b* ]]; then n=$((2#${v#0b})); elif [[ $v =~ ^(0x)?[0-9a-fA-F]+$ ]]; then n=$((v)); fi
    if [ "$n" = 31 ]; then echo "  OK     $k=$v (0b11111)"
    else echo "  FALLA  $k=${v:-<ausente>} (se esperaba 0b11111 = 31)"; bad=1; fi
  done
  SVC_LIST=$(jc "timeout 10 ros2 service list 2>/dev/null | grep -x /xarm/iden_tcp_load" || true)
  if [ -n "$SVC_LIST" ]; then echo "  OK     servicio /xarm/iden_tcp_load presente"
  else echo "  FALLA  falta /xarm/iden_tcp_load (¿iden_tcp_load: true en xarm5_real_params.yaml y driver reiniciado?)"; bad=1; fi
  if [ "$bad" = 1 ]; then err "chequeos fallidos: no se cambia nada"; exit 1; fi
fi

echo
echo "ATENCIÓN: la identificación MUEVE EL BRAZO SOLO (puede tardar minutos; timeout ${TIMEOUT} s)."
if [ "$DRY" = 1 ]; then note_dry "confirmación omitida: [s/N]"
else
  read -r -p "El brazo se moverá solo. Zona despejada, parada de emergencia a mano. ¿Continuar? [s/N] " r
  case $r in s|S) ;; *) echo "  cancelado"; exit 0 ;; esac
fi

pitidos 3
voz "Atención, el brazo se moverá solo."
mkdir -p "$OUT_DIR" 2>/dev/null || true
echo "== Llamando /xarm/iden_tcp_load (espera hasta ${TIMEOUT} s)"
RAW=$(jc "timeout $TIMEOUT ros2 service call /xarm/iden_tcp_load xarm_msgs/srv/IdenLoad '{estimated_mass: 0.0}' 2>&1 | tail -20" || true)
echo "$RAW"
if [ "$DRY" = 1 ]; then
  note_dry "se parsea la respuesta y se escribe $OUT_JSON"
  voz "Identificación terminada."
  exit 0
fi

# Parseo de la respuesta (ret, message, datas) y salida YAML; guarda el crudo
RC=0
RAW="$RAW" OUT_JSON="$OUT_JSON" python3 -I - <<'PY' || RC=$?
import json, os, re, sys, time
raw = os.environ["RAW"]
ret = re.search(r"ret=(-?\d+)", raw)
msg = re.search(r"message=(?:'([^']*)'|\"([^\"]*)\")", raw)
dat = re.search(r"datas=\[([^\]]*)\]", raw)
datas = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?", dat.group(1))] if dat else []
res = {"stamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "service": "/xarm/iden_tcp_load", "estimated_mass_request": 0.0,
       "ret": int(ret.group(1)) if ret else None, "message": (msg.group(1) or msg.group(2)) if msg else None,
       "datas": datas, "units": "datas = [mass kg, x mm, y mm, z mm] (IdenLoad.srv)", "raw": raw}
with open(os.environ["OUT_JSON"], "x") as f:
    json.dump(res, f, indent=2, ensure_ascii=False)
print("Respuesta cruda guardada: %s" % os.environ["OUT_JSON"])
if res["ret"] != 0 or len(datas) < 4:
    print("FALLA: ret=%s message=%s datas=%s (no hay carga que proponer)" % (res["ret"], res["message"], datas))
    sys.exit(3)
m, x, y, z = datas[:4]
print("Masa identificada: %.3f kg; centro de masa (mm, marco del TCP): x=%.1f y=%.1f z=%.1f" % (m, x, y, z))
print("Líneas para visuomotor_bringup/config/xarm5/xarm5_real_params.yaml (NO se editó nada; revisar y copiar a mano):")
print("    free_drive_tcp_load_kg: %.3f                      # kg (el driver devuelve kg)" % m)
print("    free_drive_tcp_load_cog_mm: [%.1f, %.1f, %.1f]   # mm (el driver devuelve mm, NO metros)" % (x, y, z))
PY
pitidos 1
voz "Identificación terminada."
exit "$RC"
