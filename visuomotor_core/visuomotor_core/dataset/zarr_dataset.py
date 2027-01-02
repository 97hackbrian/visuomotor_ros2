import math

import torchvision.transforms as transforms
import zarr
import torch
from torch.utils.data import Dataset
import numpy as np

import zlib

from visuomotor_core.geometry.pointcloud import (PointCloudAugment, PointCloudParams, build_cloud_frame, empty_cloud, frame_rng,
                                                 sample_without_cloud)
from visuomotor_core.geometry.view_shift import (Recovery, across_the_arm, decoy, off_the_way, shift_view,
                                                 shift_view_careful, tilt_of, travels_with_camera, way_back)
from visuomotor_core.utils.rotations import quat_rotate, relative_pose


def episode_sort_key(name: str):
    parts = name.split('_')
    if len(parts) >= 2 and parts[-1].isdigit():
        return int(parts[-1])
    return name


def _episode_seed_id(name: str) -> int:
    """Identificador numérico estable de un episodio (su número; para nombres atípicos, un CRC32): semilla de su nube."""
    key = episode_sort_key(name)
    return key if isinstance(key, int) else zlib.crc32(name.encode("utf-8"))


def list_episodes(root) -> list:
    """Nombres de episodio de un dataset Zarr ordenados numéricamente (``episode_0``, ``episode_1``, ...)."""
    group = zarr.open_group(root, mode='r') if isinstance(root, str) else root
    return sorted(group.group_keys(), key=episode_sort_key)


def split_episodes(names: list, val_ratio: float, seed: int = 0):
    """Partición train/val ESTRICTA por episodio completo (nunca por frames: fuga temporal).

    Selección estratificada: se reparten los episodios de validación a lo largo del orden de grabación (sesiones
    distintas) con un desfase aleatorio reproducible.
    """
    names = sorted(names, key=episode_sort_key)
    n_val = int(round(len(names) * float(val_ratio)))
    if n_val <= 0:
        return names, []
    if n_val >= len(names):
        raise ValueError(f"val_ratio={val_ratio} deja 0 episodios de entrenamiento ({len(names)} episodios en total)")
    rng = np.random.default_rng(seed)
    stride = len(names) / n_val
    offset = rng.uniform(0, stride)
    val_idx = sorted({min(len(names) - 1, int(offset + i * stride)) for i in range(n_val)})
    val = [names[i] for i in val_idx]
    train = [n for n in names if n not in set(val)]
    return train, val


def _check_sidecar_fingerprint(sidecar, source, names: list, sidecar_path: str, source_path: str) -> None:
    """Valida que el sidecar de objetivos geométricos corresponda a la fuente (T y sellos de tiempo de cada episodio)."""
    fp = sidecar.attrs.get("fingerprint")
    if not fp:
        raise ValueError(f"El sidecar {sidecar_path} no trae la huella de la fuente ('fingerprint').")
    by_ep = {f["episode"]: f for f in fp}
    for n in names:
        if n not in by_ep or n not in sidecar:
            raise ValueError(f"El sidecar {sidecar_path} no tiene el episodio {n} de la fuente {source_path}.")
        stamps = source[n]["image_stamp"]
        t_src = int(stamps.shape[0])
        first_last = [float(stamps[0]), float(stamps[-1])]
        f = by_ep[n]
        if int(f["T"]) != t_src or not np.allclose(f["first_last_image_stamp"], first_last, rtol=0, atol=1e-6):
            raise ValueError(
                f"El sidecar {sidecar_path} NO corresponde a la fuente {source_path} en {n}: "
                f"T sidecar {f['T']} vs fuente {t_src}; sellos {f['first_last_image_stamp']} vs {first_last}.")
        if int(sidecar[n]["points"].shape[0]) != t_src:
            raise ValueError(f"El sidecar {sidecar_path}: {n}/points tiene {sidecar[n]['points'].shape[0]} cuadros, la fuente {t_src}.")


def aux_normalization_stats(aux_root, episodes=None) -> dict:
    """Media y desviación EXACTAS por eje (m) de los puntos válidos del sidecar, desde sus atributos de suma.

    Usa ``{full,fg}_sum``, ``{full,fg}_sumsq`` y ``{full,fg}_count`` de cada episodio de ``episodes`` (None = todos), así
    que la partición de entrenamiento no mezcla estadísticas de validación. Las sumas cubren todos los puntos válidos del
    cuadro (no solo los primeros K del orden FPS). Devuelve ``{"full": {"mean", "std", "count"}, "fg": {...}}``.
    """
    root = zarr.open_group(aux_root, mode="r") if isinstance(aux_root, str) else aux_root
    names = list_episodes(root) if episodes is None else list(episodes)
    out = {}
    for tag in ("full", "fg"):
        s1, s2, cnt = np.zeros(3), np.zeros(3), 0
        for n in names:
            a = root[n].attrs
            s1 += np.asarray(a[f"{tag}_sum"], dtype=np.float64)
            s2 += np.asarray(a[f"{tag}_sumsq"], dtype=np.float64)
            cnt += int(a[f"{tag}_count"])
        if cnt == 0:
            raise ValueError(f"El sidecar no tiene puntos válidos '{tag}' en los episodios pedidos.")
        mean = s1 / cnt
        var = np.maximum(s2 / cnt - mean ** 2, 0.0)
        out[tag] = {"mean": mean.tolist(), "std": np.sqrt(var).tolist(), "count": cnt}
    return out


class ZarrDataset(Dataset):
    """Dataset de ventanas (historial de observación + horizonte de acción) sobre episodios Zarr.

    Parámetros nuevos (valores por defecto = comportamiento histórico):
        episodes: subconjunto explícito de episodios (para particiones train/val por episodio).
        action_representation: "absolute" o "relative_ee" (acción relativa a la pose actual, estilo UMI).
        stats: estadísticas precalculadas (p. ej. las de train para el conjunto de validación).
        image_size, proprio_dropout_prob: antes fijos en el código.
        color_jitter: dict de ``torchvision.transforms.ColorJitter`` (solo entrenamiento) o None.
        std_floor: rango (max - min) bajo el cual una dimensión del estado se considera CONSTANTE (p. ej. gripper
            pasivo en 0.0) y se normaliza con std = 1, para que una lectura de -1e-4 en el robot no dé z = -99. Las
            dimensiones con variación pequeña pero real conservan su std (comportamiento histórico).
        aux_root: sidecar de objetivos geométricos (solo lectura), alineado 1:1 con los cuadros de la fuente. Si se da,
            cada muestra agrega ``aux.points`` (n, P, 3) f32, ``aux.points_uv`` (n, P, 2) int64, ``aux.points_valid``
            (n, P) bool y lo mismo ``aux.fg_*`` para los cuadros de observación. La huella (T y sellos de tiempo de cada
            episodio) debe coincidir con la fuente; exige ``image_size == 256`` (la grilla de los (u, v)).
        aux_points, aux_fg_points: cuántos puntos leer (primeros K del orden FPS); None = todos.
        point_cloud: nube de puntos de ENTRADA (5b) o None (apagada: la muestra no cambia). ``PointCloudParams`` o dict
            con sus campos; requiere por episodio el array ``depth`` (T, 256, 256) uint16 mm y el atributo
            ``camera_K_256`` (error claro si faltan: p. ej. la copia de v8 sola no trae profundidad). Cada muestra agrega
            ``observation.points`` (n_obs, N, 3) f32 en m (marco óptico de la cámara) y ``observation.points_valid``
            (n_obs, N) bool, calculadas al vuelo con ``geometry.pointcloud.build_cloud_frame``.
        point_cloud_augment: aumentos de la nube (``PointCloudAugment`` o dict) SOLO para entrenamiento; con ellos el
            muestreo es aleatorio en cada acceso (incluye el abandono por muestra y por cuadro). Sin ellos (evaluación), la nube de cada cuadro es determinista
            según ``point_cloud_seed`` y el cuadro.
        point_cloud_seed: semilla de la nube determinista de evaluación.
        selector_tools: names of the tools in the order of the selector, or None (off: the sample does not change). Each sample then
            carries ``observation.selector`` (S,) f32: a 1 in the place of the tool that its episode asks for (attribute ``tool``).
        low_dim: states and actions already read by another ZarrDataset of the same root (its ``low_dim``), not to read them twice.
            They are always kept in memory (a few tens of MB): a sample then reads only its images from disk, not 18 files more.
        recovery: ``geometry.view_shift.Recovery`` (or a dict with its fields), ONLY for training, or None (off: the sample does not
            change). Part of the samples from before the gripper closes start a little off the way of the demonstration: the picture is the
            one that the camera would see from there, and the orders are the way back. It needs ``depth``, ``cam_pose_base`` and
            ``camera_K_256`` in each episode, and a camera fixed to the gripper.
        goal: True adds ``aux.goal`` [9], ONLY for training: the pose where the demonstration closes the gripper (or ends, if it never
            does), seen from the gripper now: place (m) and the first two columns of the rotation. The demonstration itself gives it.
        recovery_seed: None (each access draws another offset) or a number: the same offset for each window every time, to evaluate.
    """

    def __init__(self, root, n_obs_steps=2, h_act=16, max_episodes=0, episodes=None,
                 action_representation="absolute", stats=None, image_size=256, proprio_dropout_prob=0.15,
                 color_jitter=None, std_floor=1e-6, aux_root=None, aux_points=None, aux_fg_points=None,
                 point_cloud=None, point_cloud_augment=None, point_cloud_seed=0, selector_tools=None, low_dim=None, recovery=None, recovery_seed=None,
                 goal=False):
        self.root_path = root
        self.root = zarr.open_group(root, mode='r')

        names = list_episodes(self.root)
        if episodes is not None:
            missing = set(episodes) - set(names)
            if missing:
                raise ValueError(f"Episodios inexistentes en {root}: {sorted(missing)[:5]}")
            names = sorted(episodes, key=episode_sort_key)
        if max_episodes > 0:
            names = names[:max_episodes]
        self.episodes = [(n, self.root[n]) for n in names]

        if action_representation not in ("absolute", "relative_ee"):
            raise ValueError(f"action_representation desconocida: {action_representation!r}")
        self.action_representation = action_representation
        self.n_obs_steps = n_obs_steps
        self.h_act = h_act
        self.image_size = int(image_size)
        self.proprio_dropout_prob = float(proprio_dropout_prob)
        self.std_floor = float(std_floor)
        self.color_jitter = transforms.ColorJitter(**color_jitter) if color_jitter else None
        self._resize = transforms.Resize((self.image_size, self.image_size), antialias=True)

        self.aux = None
        self.aux_points = None if aux_points is None else int(aux_points)
        self.aux_fg_points = None if aux_fg_points is None else int(aux_fg_points)
        if aux_root:
            if self.image_size != 256:
                raise ValueError(f"aux_root exige image_size == 256 (grilla de los (u, v)); got {self.image_size}")
            self.aux = zarr.open_group(aux_root, mode='r')
            _check_sidecar_fingerprint(self.aux, self.root, [n for n, _ in self.episodes], str(aux_root), str(root))

        self.point_cloud = None
        self.point_cloud_augment = None
        self.point_cloud_seed = int(point_cloud_seed)
        self._cloud_k = {}
        if point_cloud is not None:
            self._init_point_cloud(point_cloud, point_cloud_augment)

        self.selector = None
        if selector_tools:
            self.selector = {}
            for ep_name, ep_group in self.episodes:
                tool = ep_group.attrs.get("tool")
                if tool not in selector_tools:
                    raise ValueError(f"{self.root_path}/{ep_name} asks for {tool!r}, and the selector has {list(selector_tools)}")
                self.selector[ep_name] = torch.tensor([float(t == tool) for t in selector_tools], dtype=torch.float32)

        self.low_dim = {n: (low_dim[n] if low_dim is not None and n in low_dim else (g['state'][:], g['action'][:]))
                        for n, g in self.episodes}

        self.recovery = Recovery(**recovery) if isinstance(recovery, dict) else recovery
        self.recovery_seed = recovery_seed
        self._goal = {}
        if goal:
            for name, _ in self.episodes:
                state, action = self.low_dim[name]
                shut = action[:, 7] < -0.005
                self._goal[name] = state[int(np.argmax(shut)) if shut.any() else len(state) - 1, :7].astype(np.float64)
        if self.recovery is not None:
            self._init_recovery()

        self.frames = []
        for ep_name, ep_group in self.episodes:
            num_frames = ep_group['image'].shape[0]
            # Permitir indexar hasta el final del episodio mediante copy-padding
            for i in range(n_obs_steps - 1, num_frames):
                self.frames.append((ep_name, i))

        self.stats = stats if stats is not None else self._compute_stats()

    # ------------------------------------------------------------------------------------------
    def _init_point_cloud(self, point_cloud, augment) -> None:
        """Valida que cada episodio traiga ``depth`` 256 x 256 uint16 y ``camera_K_256``; guarda sus K."""
        if self.image_size != 256:
            raise ValueError(f"point_cloud exige image_size == 256 (profundidad de 256 x 256); got {self.image_size}")
        self.point_cloud = point_cloud if isinstance(point_cloud, PointCloudParams) else PointCloudParams(**point_cloud)
        if augment is not None and not isinstance(augment, PointCloudAugment):
            augment = PointCloudAugment(**{k: (tuple(v) if k == "hole_size_px" else v) for k, v in augment.items()})
        self.point_cloud_augment = augment
        for ep_name, ep_group in self.episodes:
            if "depth" not in ep_group or "camera_K_256" not in ep_group.attrs:
                raise ValueError(f"point_cloud exige 'depth' y el atributo 'camera_K_256' en cada episodio; "
                                 f"{self.root_path}/{ep_name} no los trae (usar el dataset único con profundidad).")
            depth = ep_group["depth"]
            if tuple(depth.shape[1:]) != (256, 256) or depth.dtype != np.uint16 or depth.shape[0] != ep_group["image"].shape[0]:
                raise ValueError(f"{ep_name}/depth debe ser (T, 256, 256) uint16 con T = cuadros de imagen; "
                                 f"got {depth.shape} {depth.dtype}")
            self._cloud_k[ep_name] = [float(v) for v in ep_group.attrs["camera_K_256"]]

    def _init_recovery(self) -> None:
        """Checks that the episodes carry what is needed and keeps, once: when each one closes the gripper, its K, where the camera is in the
        frame of the flange, and which pixels show the gripper (the same ones in all of them while it is open)."""
        if self.image_size != 256:
            raise ValueError(f"recovery needs image_size == 256, that of the depth; got {self.image_size}")
        conv = dict(self.root.attrs).get("xarm5_conversion", {})
        self._quat = (conv.get("quaternion_hemisphere") or "qw_positive", conv.get("quaternion_reference_xyzw"))
        self._home = home = self._home_xyz()
        self._close, self._K, self._flange_cam, look, tilts = {}, {}, None, [], {}
        for n, (name, g) in enumerate(self.episodes):
            missing = [k for k in ("depth", "cam_pose_base") if k not in g] + [k for k in ("camera_K_256",) if k not in g.attrs]
            if missing:
                raise ValueError(f"recovery: {self.root_path}/{name} has no {missing}")
            state, action = self.low_dim[name]
            shut = action[:, 7] < -0.005
            self._close[name] = int(np.argmax(shut)) if shut.any() else 0                           # 0: it never closes, and is left as it is
            tilts.setdefault(str(g.attrs.get("tool")), []).append(self._tilt_at_closing(name))
            k = g.attrs["camera_K_256"]
            self._K[name] = (k[0], k[4], k[2], k[5])
            if self._flange_cam is None:
                x, y, z, w = state[0, 3:7] / np.linalg.norm(state[0, 3:7])
                t = np.eye(4)
                t[:3, :3] = np.stack([quat_rotate(np.array([x, y, z, w]), e) for e in np.eye(3)], 1)
                t[:3, 3] = state[0, :3] + home
                self._flange_cam = np.linalg.inv(t) @ np.asarray(g["cam_pose_base"][0], dtype=np.float64)
            if len(look) < 30 and self._close[name] > 40 and n % max(len(self.episodes) // 5, 1) == 0:
                look += [g["depth"][int(f)] for f in np.linspace(0, self._close[name] - 20, 6)]
        if not look:
            raise ValueError("recovery: no episode closes the gripper")
        self._gripper_pixels = travels_with_camera(np.stack(look))
        self.seen_tools = {t for t, v in tilts.items() if np.std(v) >= self.recovery.seen_spread_deg}
        self._seen = {name for name, g in self.episodes if str(g.attrs.get("tool")) in self.seen_tools}

    def _home_xyz(self) -> np.ndarray:
        """What has to be added to the place of the state to have it in link_base."""
        conv = dict(self.root.attrs).get("xarm5_conversion", {})
        return np.asarray(conv.get("home_xyz_m", [0, 0, 0]), dtype=np.float64) if conv.get("relative_coordinates", True) else np.zeros(3)

    def _tilt_at_closing(self, name: str) -> float:
        """Degrees that the gripper is tilted when the demonstration orders to close it (or at its end, if it never does)."""
        state, action = self.low_dim[name]
        shut = action[:, 7] < -0.005
        end = state[int(np.argmax(shut)) if shut.any() else len(state) - 1].astype(np.float64)
        return math.degrees(tilt_of(end[:3] + self._home_xyz(), end[3:7]))

    def arrival_weights(self, bin_deg: float = 12.0) -> tuple[np.ndarray, dict]:
        """How often each window has to be drawn so that, within each tool, every kind of arrival counts the same: the demonstrations are
        grouped by the tilt of the gripper when it closes, ``bin_deg`` wide. Each tool keeps its share. Without this, the policy bets on the
        most common one. Returns (weights [len(self)], {tool: {degrees: demonstrations}})."""
        kind = {name: (str(g.attrs.get("tool")), int(round(self._tilt_at_closing(name) / bin_deg))) for name, g in self.episodes}
        windows = np.array([len(self.low_dim[name][1]) for name, _ in self.episodes], dtype=np.float64)
        total = {}
        for (name, _), n in zip(self.episodes, windows):
            total[kind[name]] = total.get(kind[name], 0.0) + n
        weight = {k: sum(v for q, v in total.items() if q[0] == k[0]) / sum(q[0] == k[0] for q in total) / total[k] for k in total}
        table = {}
        for tool, b in kind.values():
            table.setdefault(tool, {}).setdefault(round(b * bin_deg), 0)
            table[tool][round(b * bin_deg)] += 1
        return np.array([weight[kind[name]] for name, _ in self.frames]), table

    def _off_the_way(self, name: str, group, t: int, images: np.ndarray, states: np.ndarray):
        """A sample that starts a little off the way of the demonstration, or the same one. Returns (images, states, orders or None, poses
        (n_obs, 4, 4) of the real camera in the frame of the moved one or None)."""
        r, close = self.recovery, self._close[name]
        rng = np.random.default_rng(None if self.recovery_seed is None else [self.recovery_seed, _episode_seed_id(name), t])
        if t >= close:
            return images, states, None, None
        seen = name in self._seen                                                                    # the right tilt of this tool has to be seen
        off, fake = rng.random() < r.share(seen), rng.random() < r.decoy_p
        if not (off or fake):
            return images, states, None, None
        state, action = self.low_dim[name]
        shift, turn, tilt = r.draw(rng, float(np.linalg.norm(state[t, :3] - state[close, :3])), seen)
        offset, across, n = self._flange_cam[:3, :3] @ shift, across_the_arm(state[t, :3] + self._home), self.n_obs_steps
        hold, free = self._flange_cam, np.linalg.inv(self._flange_cam)
        cam_of = lambda o, a, b: free @ off_the_way(state[t, 3:7], o, a, b, across, r.fingers_m) @ hold  # noqa: E731  (the moved camera in the real one)
        cam = cam_of(offset, turn, tilt)
        depth = group["depth"][t - self.n_obs_steps + 1:t + 1].astype(np.float32) / 1000.0
        move = shift_view_careful if tilt else shift_view
        if not off:
            images = np.stack([decoy(i, d, self._K[name], cam, self._gripper_pixels, move) for i, d in zip(images, depth)])
            return images, states, None, None
        before, cams = None, [cam] * n
        if r.before_m > 0 or r.before_deg > 0:
            extra, turns, tilts = r.before(rng, n - 1, bool(tilt))
            before = (extra @ hold[:3, :3].T, turns, tilts)
            cams = [*(cam_of(offset + o, turn + a, tilt + b) for o, a, b in zip(*before)), cam]
        images = np.stack([move(i, d, self._K[name], c, self._gripper_pixels)[0] for i, d, c in zip(images, depth, cams)])
        states, orders = way_back(state, action, t, self.n_obs_steps, self.h_act, close, offset, turn, r, *self._quat,
                                  tilt=tilt, across=across, before=before)
        return images, states, orders, np.linalg.inv(np.stack(cams))

    def _point_cloud_window(self, ep_name: str, group, start: int, stop: int):
        """Nubes de los cuadros ``[start, stop)``: (``points`` (n, N, 3) f32, ``valid`` (n, N) bool)."""
        depths = np.asarray(group["depth"][start:stop])
        train_mode = self.point_cloud_augment is not None
        if train_mode and sample_without_cloud(np.random.default_rng(), self.point_cloud_augment):
            clouds = [empty_cloud(self.point_cloud.n_points) for _ in depths]
            return (torch.from_numpy(np.stack([c[0] for c in clouds])), torch.from_numpy(np.stack([c[1] for c in clouds])))
        clouds = []
        for offset, depth in enumerate(depths):
            rng = np.random.default_rng() if train_mode else frame_rng(
                self.point_cloud_seed, _episode_seed_id(ep_name), start + offset)
            clouds.append(build_cloud_frame(depth, self._cloud_k[ep_name], self.point_cloud, rng,
                                            self.point_cloud_augment))
        return (torch.from_numpy(np.stack([c[0] for c in clouds])), torch.from_numpy(np.stack([c[1] for c in clouds])))

    def window_indices(self, num_frames: int, frame_idx):
        """Índices del horizonte de acción con copy-padding (repite el último frame del episodio)."""
        frame_idx = np.asarray(frame_idx)
        k = np.arange(self.h_act)
        return np.minimum(frame_idx[..., None] + k, num_frames - 1)

    def to_representation(self, current_pose: np.ndarray, actions: np.ndarray) -> np.ndarray:
        """Acciones absolutas ``[..., H, A]`` -> representación configurada (ancla: ``current_pose [..., >=7]``)."""
        if self.action_representation == "absolute" or actions.shape[-1] < 7:
            return actions
        out = np.array(actions, dtype=np.float64, copy=True)
        cur = np.asarray(current_pose, dtype=np.float64)[..., None, :]
        dp, dq = relative_pose(cur[..., :3], cur[..., 3:7], out[..., :3], out[..., 3:7])
        out[..., :3] = dp
        out[..., 3:7] = dq
        return out.astype(np.float32)

    def _compute_stats(self):
        all_states = []
        all_actions = []
        for ep_name, ep_group in self.episodes:
            states, actions = self.low_dim[ep_name]
            all_states.append(states)
            if self.action_representation == "absolute":
                all_actions.append(actions)
            else:
                idx = np.arange(self.n_obs_steps - 1, len(actions))
                win = actions[self.window_indices(len(actions), idx)]            # [N, H, A]
                all_actions.append(self.to_representation(states[idx], win).reshape(-1, actions.shape[-1]))

        all_states = np.concatenate(all_states, axis=0)
        all_actions = np.concatenate(all_actions, axis=0)

        constant = (all_states.max(axis=0) - all_states.min(axis=0)) <= self.std_floor
        state_std = np.where(constant, 1.0, all_states.std(axis=0) + 1e-6)
        self.constant_state_dims = [int(i) for i in np.flatnonzero(constant)]

        stats = {
            "observation.image": {
                "mean": torch.tensor([0.5, 0.5, 0.5]).view(3, 1, 1),
                "std": torch.tensor([0.5, 0.5, 0.5]).view(3, 1, 1),
            },
            "observation.state": {
                "min": torch.tensor(all_states.min(axis=0), dtype=torch.float32),
                "max": torch.tensor(all_states.max(axis=0), dtype=torch.float32),
                "mean": torch.tensor(all_states.mean(axis=0), dtype=torch.float32),
                "std": torch.tensor(state_std, dtype=torch.float32),
            },
            "action": {
                "min": torch.tensor(all_actions.min(axis=0), dtype=torch.float32),
                "max": torch.tensor(all_actions.max(axis=0), dtype=torch.float32),
                "mean": torch.tensor(all_actions.mean(axis=0), dtype=torch.float32),
                "std": torch.tensor(all_actions.std(axis=0) + 1e-6, dtype=torch.float32),
            }
        }
        return stats

    def decision_windows(self, done: float = 0.02) -> np.ndarray:
        """Which windows are from a moment in which only the selector says where to go: several tools on the table and the arm still, or with
        less than ``done`` of its way done. Afterwards its own movement gives the destination away."""
        mask, first = np.zeros(len(self.frames), dtype=bool), {}
        for name, group in self.episodes:
            if group.attrs.get("tools_on_table") == "all":
                xyz = self.low_dim[name][0][:, :3]
                gone = np.linalg.norm(xyz - xyz[0], axis=1)
                first[name] = int(np.argmax(gone > done * max(gone[-1], 1e-9)))
        for i, (name, k) in enumerate(self.frames):
            mask[i] = k < first.get(name, 0)
        return mask

    def __len__(self):
        return len(self.frames)

    def __getitem__(self, idx):
        ep_name, frame_idx = self.frames[idx]
        group = self.root[ep_name]
        state, action = self.low_dim[ep_name]

        imgs = group['image'][frame_idx - self.n_obs_steps + 1 : frame_idx + 1]
        states_np = state[frame_idx - self.n_obs_steps + 1 : frame_idx + 1]
        orders = moved = None
        if self.recovery is not None:
            imgs, states_np, orders, moved = self._off_the_way(ep_name, group, frame_idx, imgs, states_np)
        imgs = torch.tensor(imgs, dtype=torch.float32) / 255.0
        imgs = imgs.permute(0, 3, 1, 2)
        if imgs.shape[-2:] != (self.image_size, self.image_size):
            imgs = self._resize(imgs)
        if self.color_jitter is not None:
            # mismos parámetros para todo el historial (una llamada = un muestreo de parámetros)
            imgs = self.color_jitter(imgs).clamp(0.0, 1.0)

        states = torch.tensor(states_np, dtype=torch.float32)

        # Proprioception Dropout
        if self.proprio_dropout_prob > 0 and torch.rand(1).item() < self.proprio_dropout_prob:
            states = torch.zeros_like(states)

        total_ep_frames = action.shape[0]
        actual_actions = action[frame_idx : min(total_ep_frames, frame_idx + self.h_act)]
        actual_len = len(actual_actions)

        if actual_len < self.h_act:
            pad_len = self.h_act - actual_len
            pad_actions = np.repeat(actual_actions[-1:], pad_len, axis=0)
            actions = np.concatenate([actual_actions, pad_actions], axis=0)
            action_is_pad = torch.zeros(self.h_act, dtype=torch.bool)
            action_is_pad[actual_len:] = True
        else:
            actions = actual_actions
            action_is_pad = torch.zeros(self.h_act, dtype=torch.bool)

        if orders is not None:
            actions = orders
        # el ancla es la pose REAL actual (antes del dropout propioceptivo)
        actions = self.to_representation(states_np[-1], actions)
        actions = torch.tensor(actions, dtype=torch.float32)

        item = {
            "observation.image": imgs,
            "observation.state": states,
            "action": actions,
            "action_is_pad": action_is_pad
        }
        if self.selector is not None:
            item["observation.selector"] = self.selector[ep_name]
        if self._goal:
            end, now = self._goal[ep_name], states_np[-1].astype(np.float64)
            place, turn = relative_pose(now[:3], now[3:7], end[:3], end[3:7])
            item["aux.goal"] = torch.from_numpy(np.concatenate([place, quat_rotate(turn, [1, 0, 0]), quat_rotate(turn, [0, 1, 0])]).astype(np.float32))
        if self.point_cloud is not None:
            pts, pts_valid = self._point_cloud_window(ep_name, group, frame_idx - self.n_obs_steps + 1, frame_idx + 1)
            item["observation.points"], item["observation.points_valid"] = pts, pts_valid
        if self.aux is not None:
            ag = self.aux[ep_name]
            a, b = frame_idx - self.n_obs_steps + 1, frame_idx + 1
            for pts_key, uv_key, valid_key, k in (
                    ("points", "points_uv", "points_valid", self.aux_points),
                    ("fg_points", "fg_uv", "fg_valid", self.aux_fg_points)):
                pts, uv, valid = ag[pts_key][a:b, :k], ag[uv_key][a:b, :k], ag[valid_key][a:b, :k]
                if moved is not None:                         # the same points, seen from the moved camera
                    fx, fy, cx, cy = self._K[ep_name]
                    pts = np.einsum("nij,nkj->nki", moved[:, :3, :3], pts) + moved[:, None, :3, 3]
                    z = np.maximum(pts[..., 2], 1e-3)
                    uv = np.round(np.stack([cx + fx * pts[..., 0] / z, cy + fy * pts[..., 1] / z], -1))
                    valid = valid & (uv >= 0).all(-1) & (uv <= 255).all(-1)
                    uv = np.clip(uv, 0, 255)
                item[f"aux.{pts_key}"] = torch.from_numpy(np.ascontiguousarray(pts, dtype=np.float32))
                item[f"aux.{uv_key}"] = torch.from_numpy(np.ascontiguousarray(uv).astype(np.int64))
                item[f"aux.{valid_key}"] = torch.from_numpy(np.ascontiguousarray(valid, dtype=bool))
        return item
