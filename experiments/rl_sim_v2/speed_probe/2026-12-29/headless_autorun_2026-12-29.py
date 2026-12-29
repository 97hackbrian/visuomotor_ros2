import os
import resource
import asyncio
import omni.kit.app
import omni.usd
import omni.timeline
import carb.settings

try:
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    resource.setrlimit(resource.RLIMIT_NOFILE, (hard, hard))
    print(f"[Headless Autorun] Límite de descriptores (RLIMIT_NOFILE) elevado a: {hard}", flush=True)
except Exception as e_ul:
    print(f"[Headless Autorun] Aviso al elevar descriptores: {e_ul}", flush=True)

print("=" * 60)
print("[Headless Autorun] Módulo cargado vía --exec.")
print("=" * 60)


# ---------------------------------------------------------------------------------------------------------------------
# Sonda de velocidad (apagada por defecto). SPEED_PROBE=1 imprime cada SPEED_PROBE_PERIOD_S (10) una línea JSON "[SPEED]"
# con RTF, updates/s y pasos de física por update. SPEED_PHASES="base,viewport_off,dlssg_off,eco_off,fixed_off" aplica
# cambios ACUMULATIVOS en vivo, uno por fase de SPEED_PHASE_S (60) segundos. Solo para medir; no cambia el defecto.
# ---------------------------------------------------------------------------------------------------------------------
def _start_speed_probe():
    import json
    import time
    import omni.physx
    settings = carb.settings.get_settings()
    timeline = omni.timeline.get_timeline_interface()
    period = float(os.getenv("SPEED_PROBE_PERIOD_S", "10"))
    phase_s = float(os.getenv("SPEED_PHASE_S", "60"))
    phases = [x.strip() for x in os.getenv("SPEED_PHASES", "").split(",") if x.strip()]
    state = {"upd": 0, "phys": 0, "t0": time.time(), "sim0": timeline.get_current_time(),
             "phase_idx": -1, "phase_t0": None, "phase": "-", "notes": {}}

    def _on_phys(dt):
        state["phys"] += 1

    def _phase_step():
        return settings.get("/persistent/physics/timeStepsPerSecond")

    def _vp_fps():
        try:
            from omni.kit.viewport.utility import get_active_viewport
            vp = get_active_viewport()
            return round(float(vp.fps), 2) if vp is not None else None
        except Exception:
            return None

    def _scene_hz():
        try:
            from pxr import UsdPhysics
            stage = omni.usd.get_context().get_stage()
            for prim in stage.Traverse():
                if prim.IsA(UsdPhysics.Scene):
                    a = prim.GetAttribute("physxScene:timeStepsPerSecond")
                    return a.Get() if a and a.IsValid() and a.HasValue() else "default(60)"
        except Exception as e:
            return f"err:{e}"
        return None

    def _apply(name):
        ok = True
        try:
            if name.startswith("hz"):
                _set_render_hz(float(name[2:]))
            elif name.startswith("cam"):
                _set_camera_tick(float(name[3:]))
            elif name == "viewport_off":
                from omni.kit.viewport.utility import get_active_viewport
                vp = get_active_viewport()
                if vp is None:
                    raise RuntimeError("sin viewport activo")
                vp.updates_enabled = False
            elif name == "dlssg_off":
                settings.set_bool("/rtx/dlss/frameGeneration", False)
                settings.set_bool("/rtx-transient/dlssg/enabled", False)
            elif name == "dlssg_on":
                # DLSS Performance + frame generation x2 (los cuadros interpolados no avanzan la simulación)
                settings.set_int("/rtx/post/aa/op", 3)
                settings.set_int("/rtx/post/dlss/execMode", 0)
                settings.set_bool("/rtx/dlss/frameGeneration", True)
                settings.set_bool("/rtx-transient/dlssg/enabled", True)
                settings.set_int("/rtx-transient/internal/dlssg/rtpt/interpolatedFrameCount", 1)
            elif name == "eco_off":
                settings.set_bool("/rtx/ecoMode/enabled", False)
                settings.set_bool("/rtx/rt/ecoMode/enabled", False)
            elif name == "fixed_off":
                settings.set_bool("/app/player/useFixedTimeStepping", False)
            elif name not in ("base", "warm"):
                raise RuntimeError("fase desconocida")
        except Exception as e:
            ok = False
            state["notes"][name] = f"no aplicó en vivo: {e}"
            print(f"[SPEED] fase {name} no aplicó en vivo: {e}", flush=True)
        return ok

    def _on_update(e):
        state["upd"] += 1
        now = time.time()
        if phases and state["phase_idx"] < 0:
            state["phase_idx"], state["phase_t0"] = 0, now
            state["phase"] = phases[0]
            _apply(phases[0])
        elif phases and now - state["phase_t0"] >= phase_s and state["phase_idx"] < len(phases) - 1:
            state["phase_idx"] += 1
            state["phase_t0"] = now
            state["phase"] = phases[state["phase_idx"]]
            _apply(state["phase"])
        dw = now - state["t0"]
        if dw >= period:
            sim = timeline.get_current_time()
            ds = sim - state["sim0"]
            print("[SPEED] " + json.dumps({
                "wall_s": round(now, 3), "timeline_s": round(sim, 3), "window_wall_s": round(dw, 3),
                "updates": state["upd"], "phys_steps": state["phys"],
                "rtf": round(ds / dw, 4), "updates_per_s": round(state["upd"] / dw, 2),
                "phys_per_update": round(state["phys"] / state["upd"], 3) if state["upd"] else None,
                "timeCodesPerSecond": timeline.get_time_codes_per_seconds(),
                "scene_timeStepsPerSecond": _scene_hz(), "viewport_fps": _vp_fps(), "phase": state["phase"],
                "fixed_stepping": settings.get("/app/player/useFixedTimeStepping"),
                "notes": state["notes"]}), flush=True)
            state.update(upd=0, phys=0, t0=now, sim0=sim)

    state["sub_upd"] = omni.kit.app.get_app().get_update_event_stream().create_subscription_to_pop(
        _on_update, name="speed_probe_update")
    try:
        state["sub_phys"] = omni.physx.get_physx_interface().subscribe_physics_step_events(_on_phys)
    except Exception as e:
        print(f"[SPEED] sin suscripción a pasos de física: {e}", flush=True)
    globals()["_SPEED_STATE"] = state  # evita que el recolector de basura cierre las suscripciones
    print(f"[SPEED] sonda activa: periodo={period}s fases={phases} duracion_fase={phase_s}s", flush=True)


# ---------------------------------------------------------------------------------------------------------------------
# Menos imágenes por segundo simulado (SIM_RENDER_HZ, 2026-12-29). Todo en RAM; no se guarda el stage.
# Con el paso fijo, el timeline avanza 1/timeCodesPerSecond por actualización de Kit; el stage declara 60 (una imagen por
# paso de física de 1/60 s). Con 20, cada actualización avanza 50 ms = 3 pasos de física. minFrameRate acota el dt de
# PhysX a 1/minFrameRate por actualización: con 0 rige un mínimo de 30 (medido: 2 pasos como máximo).
# ---------------------------------------------------------------------------------------------------------------------
def _set_render_hz(hz):
    timeline = omni.timeline.get_timeline_interface()
    settings = carb.settings.get_settings()
    before = timeline.get_time_codes_per_seconds()
    settings.set_int("/persistent/simulation/minFrameRate", max(1, int(hz // 2)))
    timeline.set_time_codes_per_second(hz)
    timeline.set_target_framerate(hz)
    timeline.commit()
    print(f"[Headless Autorun] SIM_RENDER_HZ={hz}: timeCodesPerSecond {before} -> {timeline.get_time_codes_per_seconds()}, "
          f"minFrameRate={settings.get('/persistent/simulation/minFrameRate')}", flush=True)


def _set_camera_tick(hz):
    """omni:sensor:tickRate de las cámaras (la RSD455 del stage trae 90): cada cuánto tiempo simulado dibuja el sensor."""
    from pxr import Usd
    stage = omni.usd.get_context().get_stage()
    for prim in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies()):
        attr = prim.GetAttribute("omni:sensor:tickRate")
        if attr and attr.IsValid() and not prim.IsInstanceProxy():
            old = attr.Get()
            attr.Set(type(old)(hz) if old is not None else float(hz))
            print(f"[Headless Autorun] tickRate {prim.GetPath().name}: {old} -> {attr.Get()}", flush=True)


def _joint_stamp_sim_time():
    """El publicador de /isaac/joint_states usa el reloj del sistema (isaac_read_system_time): pasa al simulado."""
    import omni.graph.core as og
    stage = omni.usd.get_context().get_stage()
    for prim in stage.Traverse():
        t = prim.GetAttribute("node:type")
        if t and t.IsValid() and str(t.Get()).endswith("ROS2PublishJointState"):
            g = prim.GetParent().GetPath().pathString
            pub = prim.GetPath().pathString
            for c in prim.GetAttribute("inputs:timeStamp").GetConnections():
                og.Controller.disconnect(og.Controller.attribute(c.pathString),
                                         og.Controller.attribute(pub + ".inputs:timeStamp"))
            og.Controller.edit(g, {og.Controller.Keys.CREATE_NODES: [("read_sim_time_stamp", "isaacsim.core.nodes.IsaacReadSimulationTime")]})
            og.Controller.connect(og.Controller.attribute(g + "/read_sim_time_stamp.outputs:simulationTime"),
                                  og.Controller.attribute(pub + ".inputs:timeStamp"))
            print(f"[Headless Autorun] {pub}: timeStamp -> reloj simulado", flush=True)


async def startup():
    # 0. Autorización previa de scripts para evitar el bloqueo por popup de seguridad
    settings = carb.settings.get_settings()
    settings.set_bool("/app/omni.graph.scriptnode/enable_opt_in", False)
    settings.set_bool("/app/omni.graph.scriptnode/opt_in", True)
    settings.set_bool("/app/runLoops/main/rateLimitEnabled", False)
    settings.set_int("/app/runLoops/main/rateLimitFrequency", 0)
    settings.set_bool("/app/runLoops/rendering/rateLimitEnabled", False)
    settings.set_int("/app/runLoops/rendering/rateLimitFrequency", 0)
    settings.set_bool("/app/player/playEveryFrame", True)
    settings.set_bool("/app/player/useFixedTimeStepping", True)
    settings.set_bool("/app/player/useFastMode", True)
    settings.set_int("/persistent/simulation/minFrameRate", 0)
    # RENDER_PROFILE: "fast" (defecto, histórico) apaga oclusión ambiental, reflejos, etc. para acelerar; "gui" deja los
    # valores del stage/GUI con que se grabó v7 (2026-12-17: con "fast" la imagen sale ~15 % más clara que v7).
    render_profile = os.getenv("RENDER_PROFILE", "fast").strip().lower()
    print(f"[Headless Autorun] RENDER_PROFILE={render_profile}", flush=True)
    if render_profile == "fast":
        settings.set_bool("/rtx/ambientOcclusion/enabled", False)
        settings.set_bool("/rtx/reflections/enabled", False)
        settings.set_int("/rtx/directLighting/sampledLighting/samplesPerPixel", 1)
        settings.set_bool("/rtx/translucency/enabled", False)
        settings.set_bool("/rtx/post/dof/enabled", False)
        settings.set_bool("/rtx/post/motionblur/enabled", False)
        settings.set_bool("/rtx/post/bloom/enabled", False)
    elif render_profile != "gui":
        print(f"[Headless Autorun] RENDER_PROFILE desconocido ({render_profile!r}); se usa el del stage (gui).", flush=True)

    # Inyección de configuraciones de renderizado de la UI (Real-Time 2.0 / RTPT + Eco Mode + DLSS x2 Perf)
    def _set_carb(path, val):
        try:
            if isinstance(val, bool):
                settings.set_bool(path, val)
            elif isinstance(val, int):
                settings.set_int(path, val)
            elif isinstance(val, float):
                settings.set_float(path, val)
            elif isinstance(val, str):
                settings.set_string(path, val)
            else:
                settings.set(path, val)
        except Exception:
            try:
                settings.set(path, val)
            except Exception:
                pass

    _set_carb("/rtx/ecoMode/enabled", True)
    _set_carb("/rtx/rt/ecoMode/enabled", True)
    _set_carb("/rtx/post/aa/op", 3)
    _set_carb("/rtx/post/dlss/execMode", 0)
    _set_carb("/rtx/dlss/frameGeneration", True)
    _set_carb("/rtx-transient/dlssg/enabled", True)
    _set_carb("/rtx-transient/internal/dlssg/rtpt/interpolatedFrameCount", 1)
    print("[Headless Autorun] Permisos de ScriptNode, unthrottling (playEveryFrame=True), fixed time stepping y optimizaciones RTX configurados.", flush=True)
    print("[Headless Autorun] Configuración RTX UI inyectada: Real-Time 2.0 (RTPT), Eco Mode=True, DLSS Super Resolution (Performance), Frame Generation (x2).", flush=True)

    usd_context = omni.usd.get_context()
    stage_env = os.getenv("STAGE_NAME", os.getenv("STAGE", "new_world_3.usda"))
    if stage_env.startswith("/"):
        stage_path = stage_env
    else:
        stage_path = f"/workspace/robo_imitate/xarm_bringup/isaac/{stage_env}"
    print(f"[Headless Autorun] Abriendo stage USD: {stage_path}...", flush=True)
    usd_context.open_stage(stage_path)
    print("[Headless Autorun] Esperando a que el stage termine de cargar...", flush=True)
    while usd_context.get_stage() is None or usd_context.get_stage_loading_status()[2] > 0:
        await omni.kit.app.get_app().next_update_async()

    stage = usd_context.get_stage()
    print(f"[Headless Autorun] Stage cargado exitosamente: {stage.GetRootLayer().identifier}", flush=True)

    # 0.5 Reajuste seguro en memoria de RenderProducts a 256x256 y actualización RTX (Cero disco)
    try:
        from pxr import Gf, UsdRender
        # CAMERA_RESOLUTION: "256x256" (defecto), "native" (no toca la resolución) o "WxH". Inválido -> 256x256.
        import re as _re
        cam_res_env = os.getenv("CAMERA_RESOLUTION", "256x256").strip().lower()
        cam_native, cam_w, cam_h = False, 256, 256
        if cam_res_env == "native":
            cam_native = True
        else:
            _m = _re.fullmatch(r"(\d+)x(\d+)", cam_res_env)
            if _m and int(_m.group(1)) > 0 and int(_m.group(2)) > 0:
                cam_w, cam_h = int(_m.group(1)), int(_m.group(2))
            else:
                print(f"[Headless Autorun] CAMERA_RESOLUTION inválida ({cam_res_env!r}); se usa 256x256.", flush=True)
        cam_label = "native" if cam_native else f"{cam_w}x{cam_h}"
        print(f"[Headless Autorun] CAMERA_RESOLUTION={cam_label}", flush=True)
        target_vec = Gf.Vec2i(cam_w, cam_h)
        resized_prims = 0
        rt_patched = 0

        for prim in stage.Traverse():
            # A. Reajuste de resolución a 256x256
            if prim.GetTypeName() == "RenderProduct" or prim.IsA(UsdRender.Product) or "renderproduct" in prim.GetName().lower():
                res_attr = prim.GetAttribute("resolution")
                if res_attr and res_attr.IsValid():
                    _old = res_attr.Get()
                    if not cam_native:
                        res_attr.Set(target_vec)
                        resized_prims += 1
                    print(f"[Headless Autorun] CAM {prim.GetPath()} tipo={prim.GetTypeName()} resolution original={_old} "
                          f"nueva={'sin cambio' if cam_native else target_vec}", flush=True)
            if prim.HasAttribute("inputs:width") and prim.HasAttribute("inputs:height"):
                w_attr = prim.GetAttribute("inputs:width")
                h_attr = prim.GetAttribute("inputs:height")
                _ow = w_attr.Get() if w_attr.IsValid() else None
                _oh = h_attr.Get() if h_attr.IsValid() else None
                if not cam_native:
                    if w_attr.IsValid(): w_attr.Set(cam_w)
                    if h_attr.IsValid(): h_attr.Set(cam_h)
                    resized_prims += 1
                print(f"[Headless Autorun] CAM {prim.GetPath()} tipo={prim.GetTypeName()} width/height original="
                      f"{_ow}x{_oh} nuevo={'sin cambio' if cam_native else f'{cam_w}x{cam_h}'}", flush=True)

            # B. Actualización segura de atributos RTX existentes (sin CreateAttribute para proteger Hydra)
            if prim.HasAttribute("omni:rtx:post:aa:op"):
                attr = prim.GetAttribute("omni:rtx:post:aa:op")
                if attr and attr.IsValid():
                    attr.Set("DLSS")
                    rt_patched += 1
            if prim.HasAttribute("omni:rtx:post:dlss:execMode"):
                attr = prim.GetAttribute("omni:rtx:post:dlss:execMode")
                if attr and attr.IsValid():
                    attr.Set("performance")
                    rt_patched += 1
            if prim.HasAttribute("omni:rtx:rt:ecoMode:enabled"):
                attr = prim.GetAttribute("omni:rtx:rt:ecoMode:enabled")
                if attr and attr.IsValid():
                    attr.Set(True)
                    rt_patched += 1
            if prim.HasAttribute("omni:rtx:dlss:frameGeneration"):
                attr = prim.GetAttribute("omni:rtx:dlss:frameGeneration")
                if attr and attr.IsValid():
                    attr.Set(True)
                    rt_patched += 1

        print(f"[Headless Autorun] {resized_prims} RenderProducts/Nodos de cámara reajustados a {cam_label} en RAM.", flush=True)
        print(f"[Headless Autorun] {rt_patched} atributos RTX existentes optimizados en RAM (DLSS Perf x2, Eco Mode).", flush=True)
    except Exception as e_res:
        print(f"[Headless Autorun] Aviso al reajustar RenderProducts/RTX en RAM: {e_res}", flush=True)

    # 1. Habilitar explícitamente todos los OmniGraphs del stage
    try:
        import omni.graph.core as og
        graphs = og.get_all_graphs()
        if graphs:
            if not isinstance(graphs, list):
                graphs = [graphs]
            for g in graphs:
                g.set_disabled(False)
                print(f"[Headless Autorun] OmniGraph habilitado: {g.get_path_to_graph()}", flush=True)
    except Exception as e_og:
        print(f"[Headless Autorun] Aviso al habilitar OmniGraphs: {e_og}", flush=True)

    target_domain = int(os.getenv("ROS_DOMAIN_ID", "42"))

    # 2. Inyectar grafo dedicado /ClockGraph en memoria RAM
    try:
        import omni.graph.core as og
        clock_graph_path = "/ClockGraph"
        og.Controller.edit(
            {"graph_path": clock_graph_path, "evaluator_name": "execution"},
            {
                og.Controller.Keys.CREATE_NODES: [
                    ("OnPlaybackTick", "omni.graph.action.OnPlaybackTick"),
                    ("ReadSimTime", "isaacsim.core.nodes.IsaacReadSimulationTime"),
                    ("ROS2Context", "isaacsim.ros2.bridge.ROS2Context"),
                    ("PublishClock", "isaacsim.ros2.bridge.ROS2PublishClock"),
                ],
                og.Controller.Keys.CONNECT: [
                    (f"{clock_graph_path}/OnPlaybackTick.outputs:tick", f"{clock_graph_path}/PublishClock.inputs:execIn"),
                    (f"{clock_graph_path}/ReadSimTime.outputs:simulationTime", f"{clock_graph_path}/PublishClock.inputs:timeStamp"),
                    (f"{clock_graph_path}/ROS2Context.outputs:context", f"{clock_graph_path}/PublishClock.inputs:context"),
                ],
                og.Controller.Keys.SET_VALUES: [
                    (f"{clock_graph_path}/PublishClock.inputs:topicName", "/clock"),
                    (f"{clock_graph_path}/ROS2Context.inputs:domain_id", target_domain),
                    (f"{clock_graph_path}/ROS2Context.inputs:useDomainIDEnvVar", True),
                ],
            },
        )
        print(f"[Headless Autorun] Grafo /ClockGraph inyectado y conectado exitosamente en RAM (Domain {target_domain}).", flush=True)
    except Exception as e_clk:
        print(f"[Headless Autorun] Aviso al inyectar /ClockGraph: {e_clk}", flush=True)

    # 3. Configurar ROS 2 Context en RAM para ROS_DOMAIN_ID
    domain_patched = 0
    for prim in stage.Traverse():
        if prim.HasAttribute("inputs:useDomainIDEnvVar"):
            attr = prim.GetAttribute("inputs:useDomainIDEnvVar")
            if attr and attr.IsValid():
                attr.Set(True)
                domain_patched += 1
                print(f"[Headless Autorun] Prim {prim.GetPath()} useDomainIDEnvVar = True configurado en RAM.", flush=True)
        if prim.HasAttribute("inputs:domain_id"):
            attr = prim.GetAttribute("inputs:domain_id")
            if attr and attr.IsValid():
                attr.Set(target_domain)
                domain_patched += 1
                print(f"[Headless Autorun] Prim {prim.GetPath()} domain_id = {target_domain} configurado en RAM.", flush=True)
    print(f"[Headless Autorun] {domain_patched} atributos ROS 2 Domain configurados a Domain {target_domain}.", flush=True)

    # 3. Parche en memoria RAM para evitar nullptr en script_node
    target_str = 'lin = og.Controller.get(og.Controller.attribute("outputs:linearVelocity", twist_node))'
    safe_str = (
        'if twist_node is None:\n'
        '        try:\n'
        '            twist_node = og.Controller.node("/World/husky_A200_robot/ActionGraph/ros2_subscribe_twist")\n'
        '        except Exception:\n'
        '            twist_node = None\n'
        '    if twist_node is None:\n'
        '        return\n'
        '    lin = og.Controller.get(og.Controller.attribute("outputs:linearVelocity", twist_node))'
    )
    patched = 0
    for prim in stage.Traverse():
        if prim.HasAttribute("inputs:script"):
            attr = prim.GetAttribute("inputs:script")
            if attr and attr.IsValid():
                code = attr.Get()
                if isinstance(code, str) and target_str in code:
                    attr.Set(code.replace(target_str, safe_str))
                    patched += 1
                    print(f"[Headless Autorun] Script node {prim.GetPath()} protegido en memoria RAM.")
    print(f"[Headless Autorun] {patched} nodos script protegidos contra nullptr.")

    # 4. Reactivar prims de ROS 2 que hayan sido desactivados en el stage
    reactivated = 0
    for prim in stage.TraverseAll():
        name = prim.GetName().lower()
        if "ros2" in name or "camera_helper" in name:
            if not prim.IsActive():
                prim.SetActive(True)
                reactivated += 1
                print(f"[Headless Autorun] Prim {prim.GetPath()} REACTIVADO en memoria RAM.", flush=True)
    print(f"[Headless Autorun] Total prims ROS 2 reactivados en RAM: {reactivated}", flush=True)

    # 4.1 Configurar Frame Skipping en CameraHelpers (Vía B: Desacoplamiento de Cámara vs Física)
    frame_skip = int(os.getenv("CAMERA_FRAME_SKIP", "1"))
    skip_count = 0
    for prim in stage.Traverse():
        if prim.HasAttribute("inputs:frameSkipCount"):
            attr = prim.GetAttribute("inputs:frameSkipCount")
            if attr and attr.IsValid():
                attr.Set(frame_skip)
                skip_count += 1
                print(f"[Headless Autorun] CameraHelper {prim.GetPath()} frameSkipCount = {frame_skip} configurado en RAM.", flush=True)
    print(f"[Headless Autorun] Total nodos CameraHelper con frameSkipCount={frame_skip}: {skip_count}", flush=True)

    # 4.2 Vista externa opcional (apagada por defecto): VIEW_CAMERA=1 crea una cámara NUEVA (no toca prims de render
    # existentes) y la publica por ROS 2 en `rgb_view`. VIEW_CAM_POS / VIEW_CAM_TARGET = "x,y,z" en el marco del mundo
    # (mirar-a); VIEW_CAM_RES = "WxH" (defecto 640x480). Solo para grabar videos; el entorno de RL no la usa.
    if os.getenv("VIEW_CAMERA", "0").strip() == "1":
        try:
            import omni.graph.core as og
            from pxr import Gf, UsdGeom, Sdf

            def _vec3(name, default):
                raw = os.getenv(name) or default
                v = [float(x) for x in raw.replace(" ", "").split(",")]
                if len(v) != 3:
                    raise ValueError(f"{name} debe ser x,y,z (recibido {raw!r})")
                return Gf.Vec3d(*v)

            view_pos = _vec3("VIEW_CAM_POS", "-0.10,-0.80,0.90")
            view_tgt = _vec3("VIEW_CAM_TARGET", "-0.42,-0.80,0.45")
            import re as _re_view
            _m = _re_view.fullmatch(r"(\d+)x(\d+)", (os.getenv("VIEW_CAM_RES") or "640x480").strip().lower())
            if not _m:
                raise ValueError("VIEW_CAM_RES debe ser WxH")
            view_w, view_h = int(_m.group(1)), int(_m.group(2))
            view_path = os.getenv("VIEW_CAM_PRIM") or "/World/ViewCam_Recorder"
            view_topic = os.getenv("VIEW_CAM_TOPIC") or "rgb_view"

            cam = UsdGeom.Camera.Define(stage, view_path)
            cam.CreateFocalLengthAttr(float(os.getenv("VIEW_CAM_FOCAL_MM") or "18.0"))
            cam.CreateHorizontalApertureAttr(20.955)
            cam.CreateClippingRangeAttr(Gf.Vec2f(0.02, 50.0))
            # SetLookAt da la matriz mundo->cámara; la pose de la cámara es su inversa (mira a -Z, arriba +Y).
            cam_to_world = Gf.Matrix4d().SetLookAt(view_pos, view_tgt, Gf.Vec3d(0, 0, 1)).GetInverse()
            UsdGeom.Xformable(cam.GetPrim()).AddTransformOp().Set(cam_to_world)

            g = "/ViewCamGraph"
            og.Controller.edit(
                {"graph_path": g, "evaluator_name": "execution"},
                {
                    og.Controller.Keys.CREATE_NODES: [
                        ("OnPlaybackTick", "omni.graph.action.OnPlaybackTick"),
                        ("CreateRP", "isaacsim.core.nodes.IsaacCreateRenderProduct"),
                        ("ROS2Context", "isaacsim.ros2.bridge.ROS2Context"),
                        ("CamHelper", "isaacsim.ros2.bridge.ROS2CameraHelper"),
                    ],
                    og.Controller.Keys.CONNECT: [
                        (f"{g}/OnPlaybackTick.outputs:tick", f"{g}/CreateRP.inputs:execIn"),
                        (f"{g}/CreateRP.outputs:execOut", f"{g}/CamHelper.inputs:execIn"),
                        (f"{g}/CreateRP.outputs:renderProductPath", f"{g}/CamHelper.inputs:renderProductPath"),
                        (f"{g}/ROS2Context.outputs:context", f"{g}/CamHelper.inputs:context"),
                    ],
                    og.Controller.Keys.SET_VALUES: [
                        (f"{g}/CreateRP.inputs:width", view_w),
                        (f"{g}/CreateRP.inputs:height", view_h),
                        (f"{g}/ROS2Context.inputs:domain_id", target_domain),
                        (f"{g}/ROS2Context.inputs:useDomainIDEnvVar", True),
                        (f"{g}/CamHelper.inputs:topicName", view_topic),
                        (f"{g}/CamHelper.inputs:type", "rgb"),
                        (f"{g}/CamHelper.inputs:frameId", "view_cam"),
                    ],
                },
            )
            # El target del render product es una relación: se fija tras crear el nodo.
            stage.GetPrimAtPath(f"{g}/CreateRP").GetRelationship("inputs:cameraPrim").SetTargets([Sdf.Path(view_path)])
            print(f"[Headless Autorun] VIEW_CAMERA {view_path} pos={view_pos} target={view_tgt} {view_w}x{view_h} "
                  f"-> topic {view_topic} (Domain {target_domain}).", flush=True)
        except Exception as e_view:
            print(f"[Headless Autorun] Aviso al crear VIEW_CAMERA: {e_view}", flush=True)

    # 4.5 Garantizar que todos los OmniGraphs estén habilitados (incluyendo /ClockGraph)
    try:
        for g in og.get_all_graphs():
            g.set_disabled(False)
    except Exception:
        pass

    # 5. Iniciar reproducción automática
    timeline = omni.timeline.get_timeline_interface()
    try:
        timeline.set_play_every_frame(True)
        timeline.set_fast_mode(True)
    except Exception as e_pr:
        print(f"[Headless Autorun] timeline set error: {e_pr}", flush=True)

    # SIM_RENDER_HZ (apagado por defecto): actualizaciones de Kit por segundo SIMULADO (ver _set_render_hz).
    render_hz = float(os.getenv("SIM_RENDER_HZ", "0") or 0)
    if render_hz > 0:
        _set_render_hz(render_hz)
        _set_camera_tick(float(os.getenv("SIM_CAMERA_HZ", "0") or 0) or render_hz)
        _joint_stamp_sim_time()
        if os.getenv("SIM_VIEWPORT", "0").strip() != "1":   # la vista principal no la usa nadie en headless
            try:
                from omni.kit.viewport.utility import get_active_viewport
                get_active_viewport().updates_enabled = False
                print("[Headless Autorun] vista principal apagada (SIM_VIEWPORT=1 la deja).", flush=True)
            except Exception as e_vp:
                print(f"[Headless Autorun] no se pudo apagar la vista principal: {e_vp}", flush=True)

    timeline.play()
    print("[Headless Autorun] >>> Timeline.play() INICIADO. Simulación ejecutándose activamente! <<<")
    print("=" * 60)
    if os.getenv("SPEED_PROBE", "0").strip() == "1":
        try:
            _start_speed_probe()
        except Exception as e_sp:
            print(f"[SPEED] sonda no iniciada: {e_sp}", flush=True)

asyncio.ensure_future(startup())
