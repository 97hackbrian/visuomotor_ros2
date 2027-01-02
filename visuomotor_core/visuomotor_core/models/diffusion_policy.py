from __future__ import annotations  # compatibilidad Python 3.8 (Jetson JetPack 5)

from collections import deque
import threading
import torch
import torch.utils.checkpoint
import torchvision
from torch import Tensor, nn
import numpy as np
import math

import einops
from typing import Callable, Sequence
import torch.nn.functional as F 
from huggingface_hub import PyTorchModelHubMixin
from diffusers.schedulers.scheduling_ddim import DDIMScheduler, DDIMSchedulerOutput
from diffusers.utils.torch_utils import randn_tensor
from diffusers.schedulers.scheduling_ddpm import DDPMScheduler


from visuomotor_core.models.config import DiffusionConfig
from visuomotor_core.dataset.normalize import Normalize, Unnormalize
from visuomotor_core.models.utils import populate_queues, get_device_from_parameters, get_dtype_from_parameters
from visuomotor_core.models.point_cloud_encoder import PointCloudEncoder, points_indicator

# Claves de la nube de puntos de entrada (5b) en el lote: puntos (.., N, 3) en m y su máscara de validez (.., N)
POINTS_KEY, POINTS_VALID_KEY = "observation.points", "observation.points_valid"
# Which tool is asked for (``selector_tools``): [B, S], one per sample and not per frame; all zeros = nothing asked for
SELECTOR_KEY = "observation.selector"



# ----------------------------------------------------------------------------------------------
# Operaciones de cuaterniones en torch ([..., 4] = [qx, qy, qz, qw]); espejo de visuomotor_core/utils/rotations.py
# ----------------------------------------------------------------------------------------------
def _quat_normalize(q: Tensor) -> Tensor:
    return q / q.norm(dim=-1, keepdim=True).clamp_min(1e-8)


def _quat_multiply(a: Tensor, b: Tensor) -> Tensor:
    ax, ay, az, aw = a.unbind(-1)
    bx, by, bz, bw = b.unbind(-1)
    return torch.stack([
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    ], dim=-1)


def _quat_rotate(q: Tensor, v: Tensor) -> Tensor:
    u, w = q[..., :3], q[..., 3:4]
    t = 2.0 * torch.cross(u, v, dim=-1)
    return v + w * t + torch.cross(u, t, dim=-1)


def _quat_canonicalize(q: Tensor, mode: str, ref: Tensor | None) -> Tensor:
    # signo = -1 donde corresponde invertir (aritmética portable a torch 2.0 de la Jetson, sin torch.where escalar)
    if mode == "home" and ref is not None:
        flip = ((q * ref).sum(-1, keepdim=True) < 0).to(q.dtype)
    else:
        flip = (q[..., 3:4] < 0).to(q.dtype)
    return q * (1.0 - 2.0 * flip)


class DiffusionPolicy(nn.Module, PyTorchModelHubMixin):
    """
    Diffusion Policy as per "Diffusion Policy: Visuomotor Policy Learning via Action Diffusion"
    (paper: https://arxiv.org/abs/2303.04137, code: https://github.com/real-stanford/diffusion_policy).
    """

    name = "diffusion"

    def __init__(
        self,
        config: DiffusionConfig | None = None,
        dataset_stats: dict[str, dict[str, Tensor]] | None = None,
    ):
        """
        Args:
            config: Policy configuration class instance or None, in which case the default instantiation of
                the configuration class is used.
            dataset_stats: Dataset statistics to be used for normalization. If not passed here, it is expected
                that they will be passed with a call to `load_state_dict` before the policy is used.
        """
        super().__init__()
        if config is None:
            config = DiffusionConfig()
        elif isinstance(config, dict):
            # `from_pretrained` entrega el config.json como dict cuando las anotaciones son cadenas
            # (`from __future__ import annotations`, necesario en Python 3.8); se reconstruye el dataclass.
            config = DiffusionConfig(**config)
        self.config = config
        self.normalize_inputs = Normalize(
            config.input_shapes, config.input_normalization_modes, dataset_stats
        )
        self.normalize_targets = Normalize(
            config.output_shapes, config.output_normalization_modes, dataset_stats
        )
        self.unnormalize_outputs = Unnormalize(
            config.output_shapes, config.output_normalization_modes, dataset_stats
        )
        # queues are populated during rollout of the policy, they contain the n latest observations and actions
        self._queues = None

        self.diffusion = DiffusionModel(config)

        image_keys = [k for k in config.input_shapes if k.startswith("observation.image")]
       
        # Note: This check is covered in the post-init of the config but have a sanity check just in case.
        if len(image_keys) != 1:
            raise NotImplementedError(
                f"{self.__class__.__name__} only handles one image for now. Got image keys {image_keys}."
            )
        self.input_image_key = image_keys[0]

        self.reset()

    def reset(self):
        """Clear observation and action queues. Should be called on `env.reset()`"""
        self._queues = {
            "observation.image": deque(maxlen=self.config.n_obs_steps),
            "observation.state": deque(maxlen=self.config.n_obs_steps),
            "action": deque(maxlen=self.config.n_action_steps),
        }
        if self.config.point_cloud_input:
            self._queues[POINTS_KEY] = deque(maxlen=self.config.n_obs_steps)
            self._queues[POINTS_VALID_KEY] = deque(maxlen=self.config.n_obs_steps)
        # Ensemble temporal: descartar chunks del episodio anterior (si no, se promedian con el nuevo episodio)
        if hasattr(self, "active_chunks"):
            self.active_chunks = []

    @torch.no_grad()
    def select_action(self, batch: dict[str, Tensor]) -> Tensor:

        """n_obs_steps se odnosi na broj koraka koji se uzimaju u obzir prilikom generisanja akcija. Ako
        kes nije popunjenj observacija se kopira dok se sva mjesta ne popune. Kes sluzi kao memorija, kako bi na 
        trenutnu akciju imala uticaj i naredna akcija. 
        Ti koraci se kesiraju i samo n koraka se koristi prilikom generisanja akcija. Generise se onoliko akcija koliko je 
        definisano sa horizonom, ali se ne izvrsavaju sve te akcije vec onoliko akcija koliko je definisano sa n_actions_step
        """


        """Select a single action given environment observations.

        This method handles caching a history of observations and an action trajectory generated by the
        underlying diffusion model. Here's how it works:
          - `n_obs_steps` steps worth of observations are cached (for the first steps, the observation is
            copied `n_obs_steps` times to fill the cache).
          - The diffusion model generates `horizon` steps worth of actions.
          - `n_action_steps` worth of actions are actually kept for execution, starting from the current step.
        Schematically this looks like:
            ----------------------------------------------------------------------------------------------
            (legend: o = n_obs_steps, h = horizon, a = n_action_steps)
            |timestep            | n-o+1 | n-o+2 | ..... | n     | ..... | n+a-1 | n+a   | ..... |n-o+1+h|
            |observation is used | YES   | YES   | YES   | NO    | NO    | NO    | NO    | NO    | NO    |
            |action is generated | YES   | YES   | YES   | YES   | YES   | YES   | YES   | YES   | YES   |
            |action is used      | NO    | NO    | NO    | YES   | YES   | YES   | NO    | NO    | NO    |
            ----------------------------------------------------------------------------------------------
        Note that this means we require: `n_action_steps < horizon - n_obs_steps + 1`. Also, note that
        "horizon" may not the best name to describe what the variable actually means, because this period is
        actually measured from the first observation which (if `n_obs_steps` > 1) happened in the past.
        """
        # Estado crudo (sin normalizar) del instante actual: ancla de las acciones "relative_ee".
        raw_state = batch["observation.state"]
        self._require_point_cloud(batch)
        selector = self._selector(batch)                     # the one of now: it is not queued, so a new order counts from the next chunk on
        batch = self.normalize_inputs(batch)
        batch["observation.image"] = batch[self.input_image_key]

        self._queues = populate_queues(self._queues, batch)

        if getattr(self.config, 'use_temporal_ensemble', False):
            if not hasattr(self, 'active_chunks'):
                self.active_chunks = []
                self.te_k = getattr(self.config, 'temporal_ensemble_k', 0.01)

            # 1. Update ages and remove chunks that no longer cover the current timestep
            for chunk_dict in self.active_chunks:
                chunk_dict['age'] += 1
            self.active_chunks = [c for c in self.active_chunks if c['age'] < c['chunk'].shape[0]]
            
            # 2. Query model if it's time (simulated by checking the queue)
            if len(self._queues["action"]) == 0:
                batch_for_model = {k: torch.stack(list(self._queues[k]), dim=1) for k in batch if k in self._queues}
                batch_for_model.update(selector)
                actions = self.diffusion.generate_actions(batch_for_model, return_full_horizon=True)
                actions = self.unnormalize_outputs({"action": actions})["action"]
                actions = self.actions_to_absolute(actions, raw_state)
                
                # Transpose to [H_valid, B, action_dim]
                actions_transposed = actions.transpose(0, 1)
                
                self.active_chunks.append({'chunk': actions_transposed, 'age': 0})
                
                # Fill the queue with dummy values to keep the counting mechanism
                dummy_actions = torch.zeros_like(actions_transposed[:self._queues["action"].maxlen])
                self._queues["action"].extend(dummy_actions)

            # 3. Ensemble overlapping predictions
            actions_for_curr_step = []
            weights = []
            for chunk_dict in self.active_chunks:
                age = chunk_dict['age']
                actions_for_curr_step.append(chunk_dict['chunk'][age])
                weights.append(math.exp(-self.te_k * age))
                
            self._queues["action"].popleft()
            
            if not actions_for_curr_step:
                return torch.zeros((1, self.config.output_shapes["action"][0]), device=batch["observation.state"].device)
                
            actions_tensor = torch.stack(actions_for_curr_step, dim=0) # [num_chunks, B, action_dim]
            if actions_tensor.shape[-1] >= 7:
                # q y -q son la misma rotación: alinear signos antes de promediar (si no, se anulan) y renormalizar.
                ref = self._quaternion_reference(actions_tensor)
                if ref is None:
                    ref = actions_tensor[0, :, 3:7]
                actions_tensor = actions_tensor.clone()
                actions_tensor[..., 3:7] = _quat_canonicalize(actions_tensor[..., 3:7], "home", ref)
            weights_tensor = torch.tensor(weights, dtype=actions_tensor.dtype, device=actions_tensor.device)
            weights_tensor = weights_tensor / weights_tensor.sum()
            
            ensembled_action = (actions_tensor * weights_tensor.view(-1, 1, 1)).sum(dim=0) # [B, action_dim]
            if ensembled_action.shape[-1] >= 7:
                ensembled_action[..., 3:7] = _quat_normalize(ensembled_action[..., 3:7])
            return ensembled_action
            
        else:
            if len(self._queues["action"]) == 0:
                # stack n latest observations from the queue
                batch = {k: torch.stack(list(self._queues[k]), dim=1) for k in batch if k in self._queues}
                batch.update(selector)
                actions = self.diffusion.generate_actions(batch)
    
                # TODO(rcadene): make above methods return output dictionary?
                actions = self.unnormalize_outputs({"action": actions})["action"]
                actions = self.actions_to_absolute(actions, raw_state)
    
                # Add only up to maxlen to prevent .extend() from dropping the earliest actions!
                actions_to_queue = actions.transpose(0, 1)[:self._queues["action"].maxlen]
                self._queues["action"].extend(actions_to_queue)
    
            action = self._queues["action"].popleft()
            return action

    # ------------------------------------------------------------------------------------------
    # Representación de la acción y convención de cuaterniones
    # ------------------------------------------------------------------------------------------
    def _quaternion_reference(self, like: Tensor) -> Tensor | None:
        ref = getattr(self.config, "quaternion_reference", None)
        if getattr(self.config, "quaternion_hemisphere", "qw_positive") != "home" or ref is None:
            return None
        return _quat_normalize(torch.as_tensor(ref, dtype=like.dtype, device=like.device))

    def actions_to_absolute(self, actions: Tensor, raw_state: Tensor) -> Tensor:
        """Lleva acciones desnormalizadas ``[B, H, A]`` a la representación absoluta del estado.

        ``raw_state [B, D]`` es el estado SIN normalizar del instante en que se generó el chunk (para
        ``relative_ee``: pose actual del efector, ancla de la composición ``T_actual · T_rel``). Los cuaterniones se
        normalizan y se canonizan con la convención del checkpoint (``quaternion_hemisphere``).
        """
        if actions.shape[-1] < 7:
            return actions
        out = actions.clone()
        q = _quat_normalize(out[..., 3:7])
        if getattr(self.config, "action_representation", "absolute") == "relative_ee":
            p_c = raw_state[:, None, :3].to(out.dtype)
            q_c = _quat_normalize(raw_state[:, None, 3:7].to(out.dtype)).expand_as(q)
            out[..., :3] = p_c + _quat_rotate(q_c, out[..., :3])
            q = _quat_normalize(_quat_multiply(q_c, q))
        ref = self._quaternion_reference(out)
        out[..., 3:7] = _quat_canonicalize(q, getattr(self.config, "quaternion_hemisphere", "qw_positive"), ref)
        return out

    @torch.no_grad()
    def enable_cuda_graph(self, batch_size: int = 1) -> bool:
        """Inferencia con CUDA Graphs (ver ``DiffusionModel.enable_cuda_graph``). Llamar después de ``.to(cuda)``."""
        return self.diffusion.enable_cuda_graph(batch_size)

    def predict_chunk(self, batch: dict[str, Tensor]) -> Tensor:
        """Predicción offline (evaluación): ``batch`` con historial ``[B, n_obs, ...]`` SIN normalizar.

        Devuelve el horizonte completo ejecutable ``[B, horizon - n_obs + 1, A]`` en representación absoluta, igual
        que lo recibiría ``policy_node`` (sin colas ni ensemble temporal).
        """
        raw_state = batch["observation.state"][:, -1]
        self._require_point_cloud(batch)
        nb = self.normalize_inputs(dict(batch))
        nb["observation.image"] = nb[self.input_image_key]
        model_in = {"observation.image": nb["observation.image"], "observation.state": nb["observation.state"]}
        if self.config.point_cloud_input:
            model_in.update({k: nb[k] for k in (POINTS_KEY, POINTS_VALID_KEY)})
        model_in.update(self._selector(batch))
        actions = self.diffusion.generate_actions(model_in, return_full_horizon=True)
        actions = self.unnormalize_outputs({"action": actions})["action"]
        return self.actions_to_absolute(actions, raw_state)

    def _require_point_cloud(self, batch: dict[str, Tensor]) -> None:
        """Con ``point_cloud_input`` el lote DEBE traer la nube (``observation.points`` y ``observation.points_valid``).

        Para un cuadro sin profundidad se pasa una nube vacía (ceros y máscara False), nunca se omite la clave.
        """
        if self.config.point_cloud_input:
            missing = [k for k in (POINTS_KEY, POINTS_VALID_KEY) if k not in batch]
            if missing:
                raise KeyError(f"El checkpoint usa nube de puntos (point_cloud_input) y al lote le faltan {missing}.")

    def _selector(self, batch: dict[str, Tensor]) -> dict[str, Tensor]:
        """``{"observation.selector": [B, S]}`` if the model has a selector, and ``{}`` if not. It is never left out in silence."""
        tools = self.config.selector_tools
        if not tools:
            return {}
        if SELECTOR_KEY not in batch:
            raise KeyError(f"This model is told which tool to go to: the batch needs '{SELECTOR_KEY}', with a 1 in the place of the "
                           f"tool in {tools} (all zeros = nothing asked for).")
        sel = batch[SELECTOR_KEY]
        if sel.dim() != 2 or sel.shape[1] != len(tools):
            raise ValueError(f"'{SELECTOR_KEY}' must be [B, {len(tools)}]. Got {tuple(sel.shape)}.")
        return {SELECTOR_KEY: sel}

    def selector_for(self, tool: str | None, batch_size: int = 1, device=None) -> Tensor:
        """The selector that asks for ``tool`` (None or "" = nothing asked for)."""
        sel = torch.zeros(batch_size, len(self.config.selector_tools), device=device)
        if tool:
            sel[:, self.config.selector_tools.index(tool)] = 1.0
        return sel

    def forward(self, batch: dict[str, Tensor]) -> dict[str, Tensor]:
        """Run the batch through the model and compute the loss for training or validation."""
        
        batch = self.normalize_inputs(batch)
        batch["observation.image"] = batch[self.input_image_key]
            
        batch = self.normalize_targets(batch)
        # print('action: ', batch['action'])
        loss = self.diffusion.compute_loss(batch)
        # print(loss)
        out = {"loss": loss}
        if self.config.aux_geometry:
            # términos por separado (tensores sin sincronizar con la CPU) para el registro de train.py
            out["loss_terms"] = dict(self.diffusion.last_loss_terms)
        return out


class DDIMSchedulerPerDimClip(DDIMScheduler):
    """DDIM con recorte de x0 POR DIMENSIÓN (último eje): ``[-r_d, r_d]`` en vez del escalar ``clip_sample_range``.

    Con ``set_clip_range_per_dim(None)`` el ``step`` es exactamente el de ``DDIMScheduler``. Con rangos, copia el
    ``step`` de diffusers (0.40) cambiando solo el recorte de ``pred_original_sample``. Sin sincronización
    host-device en ``step``: los rangos se cachean como tensor por (device, dtype), así que es capturable en un
    CUDA Graph siempre que una llamada previa (calentamiento) haya llenado la caché.
    """

    _per_dim_ranges: list[float] | None = None

    def set_clip_range_per_dim(self, ranges: Sequence[float] | None) -> None:
        if ranges is None:
            self._per_dim_ranges = None
        else:
            r = [float(x) for x in ranges]
            if not r or any(x <= 0.0 for x in r):
                raise ValueError(f"clip_sample_range_per_dim debe ser no vacío y > 0. Got {r}.")
            self._per_dim_ranges = r
        self._per_dim_cache: dict = {}

    @property
    def clip_range_per_dim(self) -> list[float] | None:
        return None if self._per_dim_ranges is None else list(self._per_dim_ranges)

    def _range_tensor(self, like: Tensor) -> Tensor:
        key = (like.device, like.dtype)
        cache = self.__dict__.setdefault("_per_dim_cache", {})
        t = cache.get(key)
        if t is None:
            t = torch.tensor(self._per_dim_ranges, device=like.device, dtype=like.dtype)
            cache[key] = t
        return t

    def step(self, model_output, timestep, sample, eta=0.0, use_clipped_model_output=False,
             generator=None, variance_noise=None, return_dict=True):
        if self._per_dim_ranges is None:
            return super().step(model_output, timestep, sample, eta=eta,
                                use_clipped_model_output=use_clipped_model_output, generator=generator,
                                variance_noise=variance_noise, return_dict=return_dict)
        if self.num_inference_steps is None:
            raise ValueError("Number of inference steps is 'None', you need to run 'set_timesteps' after creating the scheduler")
        prev_timestep = timestep - self.config.num_train_timesteps // self.num_inference_steps
        alpha_prod_t = self.alphas_cumprod[timestep]
        alpha_prod_t_prev = self.alphas_cumprod[prev_timestep] if prev_timestep >= 0 else self.final_alpha_cumprod
        beta_prod_t = 1 - alpha_prod_t

        if self.config.prediction_type == "epsilon":
            pred_original_sample = (sample - beta_prod_t ** (0.5) * model_output) / alpha_prod_t ** (0.5)
            pred_epsilon = model_output
        elif self.config.prediction_type == "sample":
            pred_original_sample = model_output
            pred_epsilon = (sample - alpha_prod_t ** (0.5) * pred_original_sample) / beta_prod_t ** (0.5)
        elif self.config.prediction_type == "v_prediction":
            pred_original_sample = (alpha_prod_t**0.5) * sample - (beta_prod_t**0.5) * model_output
            pred_epsilon = (alpha_prod_t**0.5) * model_output + (beta_prod_t**0.5) * sample
        else:
            raise ValueError(f"prediction_type given as {self.config.prediction_type} must be one of "
                             "`epsilon`, `sample`, or `v_prediction`")

        # Recorte de x0 por dimensión (único cambio respecto a diffusers)
        if self.config.thresholding:
            pred_original_sample = self._threshold_sample(pred_original_sample)
        elif self.config.clip_sample:
            r = self._range_tensor(pred_original_sample)
            pred_original_sample = torch.minimum(torch.maximum(pred_original_sample, -r), r)

        variance = self._get_variance(timestep, prev_timestep)
        std_dev_t = eta * variance ** (0.5)
        if use_clipped_model_output:
            pred_epsilon = (sample - alpha_prod_t ** (0.5) * pred_original_sample) / beta_prod_t ** (0.5)
        pred_sample_direction = (1 - alpha_prod_t_prev - std_dev_t**2) ** (0.5) * pred_epsilon
        prev_sample = alpha_prod_t_prev ** (0.5) * pred_original_sample + pred_sample_direction

        if eta > 0:
            if variance_noise is not None and generator is not None:
                raise ValueError("Cannot pass both generator and variance_noise. Please make sure that either "
                                 "`generator` or `variance_noise` stays `None`.")
            if variance_noise is None:
                variance_noise = randn_tensor(model_output.shape, generator=generator,
                                              device=model_output.device, dtype=model_output.dtype)
            prev_sample = prev_sample + std_dev_t * variance_noise

        if not return_dict:
            return (prev_sample, pred_original_sample)
        return DDIMSchedulerOutput(prev_sample=prev_sample, pred_original_sample=pred_original_sample)


def _make_noise_scheduler(name: str, **kwargs: dict) -> DDPMScheduler | DDIMScheduler:
    """
    Factory for noise scheduler instances of the requested type. All kwargs are passed
    to the scheduler.
    """
    if name == "DDPM":
        return DDPMScheduler(**kwargs)
    elif name == "DDIM":
        return DDIMScheduler(**kwargs)
    else:
        raise ValueError(f"Unsupported noise scheduler type {name}")



class DiffusionModel(nn.Module):
    def __init__(self, config: DiffusionConfig):
        super().__init__()
        self.config = config

        self.rgb_encoder = DiffusionRgbEncoder(config)
        state_dim = config.input_shapes["observation.state"][0]
        # Dimensión del estado dentro de la condición global (por cuadro): estado completo, nada, o estado + indicador
        state_cond_dim = {"full": state_dim, "none": 0, "dropout": state_dim + 1}[config.state_conditioning]
        # Nube de puntos de entrada (5b): por cuadro, Zp (point_cloud_feature_dim) + 1 indicador de nube; al FINAL de la condición
        self.point_encoder = PointCloudEncoder(config.point_cloud_hidden_dims, config.point_cloud_feature_dim,
                                               config.point_cloud_min_points) if config.point_cloud_input else None
        points_cond_dim = (config.point_cloud_feature_dim + 1) if config.point_cloud_input else 0
        # The selector goes once at the very end of the condition, not once per frame
        self.selector_dim = len(config.selector_tools)
        self.global_cond_dim = (self.rgb_encoder.feature_dim + state_cond_dim + points_cond_dim) * config.n_obs_steps + self.selector_dim
        self.unet = DiffusionConditionalUnet1d(config, global_cond_dim=self.global_cond_dim)

        # Dropout/enmascarado del estado: 1 donde la dimensión se conserva, 0 donde se enmascara (no persistente: no
        # altera el state_dict de los checkpoints existentes)
        self.state_mask_at_inference = bool(config.state_mask_at_inference)
        if config.state_conditioning == "dropout":
            keep = torch.ones(state_dim)
            keep[list(config.state_dropout_dims)] = 0.0
            self.register_buffer("state_keep_mask", keep, persistent=False)

        # Pérdida auxiliar de geometría (solo entrenamiento). El peso w lo fija train.py (tensor: cambiarlo no
        # recompila torch.compile) y los términos del último compute_loss quedan en ``last_loss_terms``.
        self.aux_decoder = AuxGeometryDecoder(config, self.rgb_encoder.feature_dim) if config.aux_geometry else None
        self.register_buffer("aux_loss_weight", torch.tensor(1.0), persistent=False)
        mean = config.aux_points_mean if config.aux_points_mean is not None else [0.0, 0.0, 0.0]
        std = config.aux_points_std if config.aux_points_std is not None else [1.0, 1.0, 1.0]
        self.register_buffer("aux_mean", torch.tensor(mean, dtype=torch.float32), persistent=False)
        self.register_buffer("aux_std", torch.tensor(std, dtype=torch.float32), persistent=False)
        self.goal_head = None
        if config.goal_lambda > 0:
            self.goal_head = nn.Sequential(nn.Linear(self.rgb_encoder.feature_dim + state_dim, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(),
                                           nn.Linear(256, 9))
        self.compute_aux_metrics = False
        # Si es True (solo en ejecución eager), ``last_loss_graph`` guarda los términos CON grafo (L_difusión y la pérdida
        # auxiliar ponderada) para medir la razón de gradientes con torch.autograd.grad.
        self.keep_loss_graph = False
        self.last_loss_graph: dict[str, Tensor] = {}
        self.last_loss_terms: dict[str, Tensor] = {}

        self.noise_scheduler = _make_noise_scheduler(
            config.noise_scheduler_type,
            num_train_timesteps=config.num_train_timesteps,
            beta_start=config.beta_start,
            beta_end=config.beta_end,
            beta_schedule=config.beta_schedule,
            clip_sample=config.clip_sample,
            clip_sample_range=config.clip_sample_range,
            prediction_type=config.prediction_type,
        )
        if config.clip_sample_range_per_dim is not None and config.noise_scheduler_type == "DDIM":
            # Recorte de x0 por dimensión: subclase con la misma config que el DDIMScheduler normal
            self.noise_scheduler = DDIMSchedulerPerDimClip.from_config(self.noise_scheduler.config)
            self.noise_scheduler.set_clip_range_per_dim(config.clip_sample_range_per_dim)

        if config.num_inference_steps is None:
            self.num_inference_steps = self.noise_scheduler.config.num_train_timesteps
        else:
            self.num_inference_steps = config.num_inference_steps
        self._cuda_graph = None
        self._cuda_graph_enabled = False
        # El candado se crea al activar el grafo: un threading.Lock como atributo impediría copy.deepcopy (EMA)
        self._cuda_graph_lock = None

    # ========= CUDA Graphs (inferencia en el robot) ============
    def enable_cuda_graph(self, batch_size: int = 1) -> bool:
        """Captura en un grafo CUDA el encoder de imagen y el bucle DDIM completo (batch fijo, sin gradiente).

        En la Jetson Orin Nano la inferencia está limitada por el costo de lanzar cientos de kernels pequeños desde la
        CPU: una llamada a la U-Net tarda 18 ms normal y 9 ms en grafo. Reproducir el grafo da el MISMO resultado que
        la ejecución normal (diferencia 0 medida en la Orin) en la mitad de tiempo. El ruido inicial se genera fuera
        del grafo en cada llamada, con el mismo generador que el modo normal, así que el muestreo sigue siendo
        estocástico e idéntico para una misma semilla.

        Solo para inferencia en CUDA, con el modelo ya en el dispositivo y en ``eval()``. Si cambian
        ``num_inference_steps`` o el tamaño de batch, ``generate_actions`` vuelve a capturar. Devuelve False sin
        cambiar nada si el modelo no está en CUDA.
        """
        if get_device_from_parameters(self).type != "cuda":
            self.disable_cuda_graph()
            return False
        if self._cuda_graph_lock is None:
            self._cuda_graph_lock = threading.Lock()
        self._cuda_graph_enabled = True
        with self._cuda_graph_lock:
            self._capture_cuda_graph(int(batch_size))
        return True

    def disable_cuda_graph(self) -> None:
        self._cuda_graph_enabled = False
        self._cuda_graph = None

    def __getstate__(self):
        # Ni el grafo CUDA ni su candado se copian (copy.deepcopy del EMA, pickle): la copia queda en modo normal.
        state = self.__dict__.copy()
        state["_cuda_graph"] = None
        state["_cuda_graph_enabled"] = False
        state["_cuda_graph_lock"] = None
        return state

    def _capture_cuda_graph(self, batch_size: int, n_points: int | None = None) -> None:
        cfg = self.config
        device = get_device_from_parameters(self)
        dtype = get_dtype_from_parameters(self)
        image_key = [k for k in cfg.input_shapes if k.startswith("observation.image")][0]
        b, n = batch_size, cfg.n_obs_steps
        static = {
            "image": torch.zeros((b * n, *cfg.input_shapes[image_key]), dtype=dtype, device=device),
            "state": torch.zeros((b, n, cfg.input_shapes["observation.state"][0]), dtype=dtype, device=device),
            "noise": torch.zeros((b, cfg.horizon, cfg.output_shapes["action"][0]), dtype=dtype, device=device),
        }
        if self.point_encoder is not None:   # búferes estáticos de la nube (5b); solo existen con point_cloud_input
            n_pts = int(n_points) if n_points else cfg.point_cloud_n_points
            static["points"] = torch.zeros((b, n, n_pts, 3), dtype=dtype, device=device)
            static["points_valid"] = torch.zeros((b, n, n_pts), dtype=torch.bool, device=device)
        if self.selector_dim:
            static["selector"] = torch.zeros((b, self.selector_dim), dtype=dtype, device=device)
        self.noise_scheduler.set_timesteps(self.num_inference_steps)
        timesteps = [int(t) for t in self.noise_scheduler.timesteps]

        def run() -> Tensor:
            # Mismo cálculo que generate_actions + conditional_sample (sin la generación del ruido)
            selector = static.get("selector")
            feats = self.rgb_encoder(static["image"], selector=self._per_frame(selector, n)).reshape(b, n, -1)
            pts_feats, pts_ind = self.encode_points(static["points"], static["points_valid"]) \
                if self.point_encoder is not None else (None, None)
            global_cond = self.build_global_cond(feats, static["state"], pts_feats, pts_ind, selector)
            x = static["noise"]
            for t in timesteps:
                out = self.unet(x, torch.full((b,), t, dtype=torch.long, device=device), global_cond=global_cond)
                x = self.noise_scheduler.step(out, t, x).prev_sample
            return x

        with torch.no_grad():
            stream = torch.cuda.Stream(device=device)
            stream.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(stream):          # calentamiento fuera del stream por defecto (requisito de captura)
                for _ in range(3):
                    run()
            torch.cuda.current_stream(device).wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                out = run()
        self._cuda_graph = {"graph": graph, "static": static, "out": out, "steps": self.num_inference_steps,
                            "batch": b, "device": device, "mask": self.state_mask_at_inference,
                            "n_points": static["points"].shape[2] if "points" in static else None}

    def _sample_with_cuda_graph(self, batch: dict[str, Tensor]) -> Tensor | None:
        """Muestra con el grafo; None si no aplica (desactivado, en entrenamiento, otro dispositivo)."""
        if not self._cuda_graph_enabled or self.training:
            return None
        state = batch["observation.state"]
        if state.device.type != "cuda":
            return None
        n_points = batch[POINTS_KEY].shape[2] if self.point_encoder is not None else None
        with self._cuda_graph_lock:
            g = self._cuda_graph
            if g is None or g["steps"] != self.num_inference_steps or g["batch"] != state.shape[0] \
                    or g["device"] != state.device or g["mask"] != self.state_mask_at_inference \
                    or g["n_points"] != n_points:
                self._capture_cuda_graph(state.shape[0], n_points)
                g = self._cuda_graph
            st = g["static"]
            st["image"].copy_(einops.rearrange(batch["observation.image"], "b n ... -> (b n) ..."))
            st["state"].copy_(state)
            if n_points is not None:
                st["points"].copy_(batch[POINTS_KEY])
                st["points_valid"].copy_(batch[POINTS_VALID_KEY])
            if self.selector_dim:
                st["selector"].copy_(batch[SELECTOR_KEY])
            st["noise"].copy_(torch.randn(st["noise"].shape, dtype=st["noise"].dtype, device=st["noise"].device))
            g["graph"].replay()
            return g["out"].clone()

    # ========= inference  ============
    def conditional_sample(
        self, batch_size: int, global_cond: Tensor | None = None, generator: torch.Generator | None = None
    ) -> Tensor:
        device = get_device_from_parameters(self)
        dtype = get_dtype_from_parameters(self)

        # Sample prior.
        sample = torch.randn(
            size=(batch_size, self.config.horizon, self.config.output_shapes["action"][0]),
            dtype=dtype,
            device=device,
            generator=generator,
        )

        self.noise_scheduler.set_timesteps(self.num_inference_steps)

        for t in self.noise_scheduler.timesteps:
            # Predict model output.
            model_output = self.unet(
                sample,
                torch.full(sample.shape[:1], t, dtype=torch.long, device=sample.device),
                global_cond=global_cond,
            )
            # Compute previous image: x_t -> x_t-1
            sample = self.noise_scheduler.step(model_output, t, sample, generator=generator).prev_sample

        return sample

    def generate_actions(self, batch: dict[str, Tensor], return_full_horizon=False) -> Tensor:
        """
        This function expects `batch` to have:
        {
            "observation.state": (B, n_obs_steps, state_dim)
            "observation.image": (B, n_obs_steps, C, H, W)
        }
        y, con point_cloud_input, además "observation.points" (B, n_obs_steps, N, 3) en m y
        "observation.points_valid" (B, n_obs_steps, N) bool. With a selector, also "observation.selector" (B, S).
        """
        batch_size, n_obs_steps = batch["observation.state"].shape[:2]
        assert n_obs_steps == self.config.n_obs_steps

        # Con enable_cuda_graph(): encoder + bucle DDIM en un grafo CUDA (mismo resultado, ~2x más rápido en la Orin)
        sample = self._sample_with_cuda_graph(batch)
        if sample is None:
            # Extract image feature (first combine batch and sequence dims).
            selector = batch[SELECTOR_KEY] if self.selector_dim else None
            img_features = self.rgb_encoder(einops.rearrange(batch["observation.image"], "b n ... -> (b n) ..."),
                                            selector=self._per_frame(selector, n_obs_steps))

            # Separate batch and sequence dims.
            img_features = einops.rearrange(img_features, "(b n) ... -> b n ...", b=batch_size)

            # Condición global (imagen + estado según config.state_conditioning), la misma que en entrenamiento
            pts_feats, pts_ind = self.encode_points(batch[POINTS_KEY], batch[POINTS_VALID_KEY]) \
                if self.point_encoder is not None else (None, None)
            global_cond = self.build_global_cond(img_features, batch["observation.state"], pts_feats, pts_ind, selector)

            # run sampling
            sample = self.conditional_sample(batch_size, global_cond=global_cond)

        # `horizon` steps worth of actions (from the first observation).
        actions = sample[..., : self.config.output_shapes["action"][0]]
        # Extract `n_action_steps` steps worth of actions (from the current observation).
        start = n_obs_steps - 1
        
        if return_full_horizon:
            actions = actions[:, start:]
        else:
            end = start + self.config.n_action_steps
            actions = actions[:, start:end]

        return actions

    def compute_loss(self, batch: dict[str, Tensor]) -> Tensor:
        """
        This function expects `batch` to have (at least):
        {
            "observation.state": (B, n_obs_steps, state_dim)
            "observation.image": (B, n_obs_steps, C, H, W)
            "action": (B, horizon, action_dim)
            "action_is_pad": (B, horizon)
        }
        y, con point_cloud_input, "observation.points" (B, n, N, 3) y "observation.points_valid" (B, n, N).
        With a selector, "observation.selector" (B, S): in training it arrives empty in ``selector_dropout_p`` of the samples, so that
        the model also works when nothing is asked for. Those samples do not count for the 3D help: nobody said which tool to rebuild.
        """
        # Input validation.
        required = {"observation.state", "observation.image", "action", "action_is_pad"}
        if self.point_encoder is not None:
            required |= {POINTS_KEY, POINTS_VALID_KEY}
        if self.selector_dim:
            required |= {SELECTOR_KEY}
        assert set(batch).issuperset(required), f"the batch lacks {sorted(required - set(batch))}"

        batch_size, n_obs_steps = batch["observation.state"].shape[:2]
        horizon = batch["action"].shape[1]
        assert horizon == self.config.horizon
        assert n_obs_steps == self.config.n_obs_steps 

        selector = asked = None
        if self.selector_dim:
            selector = batch[SELECTOR_KEY]
            if self.training and self.config.selector_dropout_p > 0:
                asked = torch.rand(batch_size, device=selector.device) >= self.config.selector_dropout_p
                selector = selector * asked[:, None]

        img_features, crop_offset = self.rgb_encoder(
            einops.rearrange(batch["observation.image"], "b n ... -> (b n) ..."), return_crop_offset=True,
            selector=self._per_frame(selector, n_obs_steps))
        # print('____________ After RGB encoder:  ____________', img_features)
        # breakpoint()
        # Separate batch and sequence dims.
        img_features = einops.rearrange(img_features, "(b n) ... -> b n ...", b=batch_size)

        # Condición global (imagen + estado según config.state_conditioning)
        pts_feats, pts_ind = self.encode_points(batch[POINTS_KEY], batch[POINTS_VALID_KEY]) \
            if self.point_encoder is not None else (None, None)
        global_cond = self.build_global_cond(img_features, batch["observation.state"], pts_feats, pts_ind, selector)

        trajectory = batch["action"]

        # Forward diffusion.
        # Sample noise to add to the trajectory.
        eps = torch.randn(trajectory.shape, device=trajectory.device)
        # Sample a random noising timestep for each item in the batch.
        timesteps = torch.randint(
            low=0,
            high=self.noise_scheduler.config.num_train_timesteps,
            size=(trajectory.shape[0],),
            device=trajectory.device,
        ).long()
        # Add noise to the clean trajectories according to the noise magnitude at each timestep.
        noisy_trajectory = self.noise_scheduler.add_noise(trajectory, eps, timesteps)
        # print(noisy_trajectory)

        # Run the denoising network (that might denoise the trajectory, or attempt to predict the noise).
        pred = self.unet(noisy_trajectory, timesteps, global_cond=global_cond)

        # Compute the loss.
        # The target is either the original trajectory, or the noise.
        if self.config.prediction_type == "epsilon":
            target = eps
        elif self.config.prediction_type == "sample":
            target = batch["action"]
        else:
            raise ValueError(f"Unsupported prediction type {self.config.prediction_type}")

        loss = F.mse_loss(pred, target, reduction="none")
        # loss = F.l1_loss(pred, target, reduction="none")
        # print('LOSS: ', pred, target)
        # Mask loss wherever the action is padded with copies (edges of the dataset trajectory).
        if self.config.do_mask_loss_for_padding:
            if "action_is_pad" not in batch:
                raise ValueError(
                    f"You need to provide 'action_is_pad' in the batch when {self.config.do_mask_loss_for_padding=}."
                )
            in_episode_bound = ~batch["action_is_pad"]
            loss = loss * in_episode_bound.unsqueeze(-1)

        loss = loss.mean()
        terms = {"loss_diffusion": loss.detach()}
        if self.aux_decoder is not None and "aux.points" in batch:
            aux_total, aux_terms = self._aux_loss(img_features, batch, crop_offset, asked)
            terms.update(aux_terms)
            if self.keep_loss_graph:
                self.last_loss_graph = {"diffusion": loss, "aux": aux_total}
            loss = loss + aux_total
        if self.goal_head is not None and "aux.goal" in batch:
            goal_total, goal_terms = self._goal_loss(img_features[:, -1], batch["observation.state"][:, -1], batch["aux.goal"], asked)
            terms.update(goal_terms)
            if self.keep_loss_graph and self.last_loss_graph:
                self.last_loss_graph["aux"] = self.last_loss_graph["aux"] + goal_total
            loss = loss + goal_total
        self.last_loss_terms = terms
        return loss

    # ========= condición global =========
    def encode_points(self, points: Tensor, valid: Tensor) -> tuple[Tensor, Tensor]:
        """Codifica la nube de entrada: ``points [B, n, N, 3]`` (m), ``valid [B, n, N]`` -> (``Zp [B, n, F]``, indicador ``[B, n]``).

        El indicador (1.0 si el cuadro tiene al menos ``point_cloud_min_points`` puntos válidos) tiene el dtype de ``Zp``;
        sin nube, ``Zp`` es 0. Solo existe con ``point_cloud_input``.
        """
        b, n = points.shape[:2]
        feats = self.point_encoder(points.reshape(b * n, *points.shape[2:]), valid.reshape(b * n, -1)).reshape(b, n, -1)
        indicator = points_indicator(valid, self.config.point_cloud_min_points).to(feats.dtype)
        return feats, indicator

    @staticmethod
    def _per_frame(selector: Tensor | None, n: int) -> Tensor | None:
        """``[B, S]`` -> ``[B * n, S]``: the same selector for the n images of each sample, in the order of ``(b n)``."""
        return None if selector is None else selector.repeat_interleave(n, dim=0)

    def build_global_cond(self, img_features: Tensor, state: Tensor, points_features: Tensor | None = None,
                          points_present: Tensor | None = None, selector: Tensor | None = None) -> Tensor:
        """Condición global de la U-Net. ``img_features [B, n, F]``, ``state [B, n, S]`` (estado NORMALIZADO) -> ``[B, D]``.

        Única definición de la condición: la usan ``generate_actions``, ``compute_loss``, el CUDA Graph y
        ``DPPOPolicyAdapter``.
          full    : [rasgos de imagen aplanados, estado aplanado] (orden histórico).
          none    : solo los rasgos de imagen.
          dropout : [imagen, estado modificado, indicador]. En entrenamiento, por muestra y con prob.
                    ``state_dropout_p``, las dimensiones ``state_dropout_dims`` de los n cuadros pasan a 0 (la media del
                    estado normalizado) y el indicador (B, n) a 0; si no, el indicador vale 1. En evaluación no se
                    modifica nada (indicador 1), salvo con ``state_mask_at_inference``: entonces TODAS las muestras
                    quedan enmascaradas (indicador 0).
        Con ``point_cloud_input`` (5b), AL FINAL de cualquiera de los modos se agregan ``points_features [B, n, Pf]``
        aplanados (Zp de :meth:`encode_points`) y el indicador de nube ``[B, n]``: ``n * (Pf + 1)`` dimensiones más. Con
        la nube apagada la condición es exactamente la de siempre. With a selector, its S numbers go last, once.
        """
        cond = self._image_state_cond(img_features, state)
        if self.point_encoder is not None:
            if points_features is None or points_present is None:
                raise ValueError("point_cloud_input exige points_features y el indicador de nube en build_global_cond.")
            cond = torch.cat([cond, points_features.flatten(start_dim=1), points_present.to(cond.dtype)], dim=-1)
        if self.selector_dim:
            if selector is None:
                raise ValueError("this model has a selector: build_global_cond needs it")
            cond = torch.cat([cond, selector.to(cond.dtype)], dim=-1)
        return cond

    def _image_state_cond(self, img_features: Tensor, state: Tensor) -> Tensor:
        """Parte imagen + estado de la condición (modos ``full`` / ``none`` / ``dropout``; ver :meth:`build_global_cond`)."""
        img = img_features.flatten(start_dim=1)
        mode = self.config.state_conditioning
        if mode == "none":
            return img
        if mode == "full":
            return torch.cat([img, state.flatten(start_dim=1)], dim=-1)
        b = state.shape[0]
        if self.training:
            drop = (torch.rand(b, device=state.device) < self.config.state_dropout_p).to(state.dtype)
        elif self.state_mask_at_inference:
            drop = torch.ones(b, device=state.device, dtype=state.dtype)
        else:
            drop = torch.zeros(b, device=state.device, dtype=state.dtype)
        keep = self.state_keep_mask.to(state.dtype)                       # (S,)
        mult = 1.0 - drop.view(b, 1, 1) * (1.0 - keep)                     # (B, 1, S)
        indicator = (1.0 - drop).view(b, 1).expand(b, state.shape[1])      # (B, n)
        return torch.cat([img, (state * mult).flatten(start_dim=1), indicator], dim=-1)

    # ========= pérdida auxiliar de geometría =========
    @staticmethod
    def _directed_min_d2(pred: Tensor, tgt: Tensor, valid: Tensor) -> tuple[Tensor, Tensor]:
        """Mínimos de distancia al cuadrado entre ``pred [N, P, 3]`` y ``tgt [N, Q, 3]`` con objetivos válidos ``valid [N, Q]``.

        Devuelve (pred->objetivo ``[N, P]``: mínimo solo sobre los objetivos válidos; objetivo->pred ``[N, Q]``).
        Diferencias directas (sin la forma matricial, que con TF32 y la cancelación daría error ~1e-3); medido 9x más
        rápido que ``torch.cdist`` en modo directo y sin sqrt (gradiente estable en 0).
        """
        d2 = ((pred[:, :, None, :] - tgt[:, None, :, :]) ** 2).sum(dim=-1)
        p2t = d2.masked_fill(~valid[:, None, :], 1e4).amin(dim=2)
        t2p = d2.amin(dim=1)
        return p2t, t2p

    def _chamfer_terms(self, pred: Tensor, tgt: Tensor, ok_point: Tensor, mean: Tensor, std: Tensor,
                       with_mm: bool) -> tuple[Tensor, Tensor, Tensor]:
        """Chamfer bidireccional al cuadrado en coordenadas normalizadas, por cuadro.

        ``pred [N, P, 3]`` (ya normalizado), ``tgt [N, Q, 3]`` en metros, ``ok_point [N, Q]`` objetivos válidos.
        Devuelve (pérdida media sobre los cuadros que cuentan, fracción de cuadros que cuentan, distancia NN en mm o 0).
        Cuadro = pred->objetivo (media sobre las predicciones) + objetivo->pred (media sobre los objetivos válidos).
        """
        tgt_n = (tgt - mean) / std
        n_valid = ok_point.sum(dim=1)
        frame_ok = n_valid >= self.config.aux_min_valid_points
        w = ok_point.to(pred.dtype)
        nv = n_valid.clamp_min(1).to(pred.dtype)

        def per_frame_fn(p_, t_, ok_, w_, nv_):
            p2t, t2p = self._directed_min_d2(p_, t_, ok_)
            return p2t.mean(dim=1) + (t2p * w_).sum(dim=1) / nv_

        # Por trozos de cuadros (y con checkpoint al entrenar): la matriz de distancias [N, P, Q] completa ocuparía varios GB
        chunk = max(1, int(self.config.aux_chunk_frames))
        parts = []
        for s0 in range(0, pred.shape[0], chunk):
            sl = slice(s0, s0 + chunk)
            args = (pred[sl], tgt_n[sl], ok_point[sl], w[sl], nv[sl])
            if torch.is_grad_enabled() and pred.requires_grad:
                parts.append(torch.utils.checkpoint.checkpoint(per_frame_fn, *args, use_reentrant=False))
            else:
                parts.append(per_frame_fn(*args))
        per_frame = torch.cat(parts)
        ok_f = frame_ok.to(pred.dtype)
        n_ok = ok_f.sum()
        loss = (per_frame * ok_f).sum() / n_ok.clamp_min(1.0)
        mm = torch.zeros((), device=pred.device, dtype=pred.dtype)
        if with_mm:
            with torch.no_grad():
                p_real = (pred * std + mean).detach()
                nn_parts = []
                for s0 in range(0, pred.shape[0], chunk):
                    sl = slice(s0, s0 + chunk)
                    a_, b_ = self._directed_min_d2(p_real[sl], tgt[sl], ok_point[sl])
                    nn_parts.append(0.5 * (a_.sqrt().mean(dim=1) + (b_.sqrt() * w[sl]).sum(dim=1) / nv[sl]))
                mm = (torch.cat(nn_parts) * ok_f).sum() / n_ok.clamp_min(1.0) * 1000.0
        return loss, n_ok / max(1, pred.shape[0]), mm

    def _aux_loss(self, img_features: Tensor, batch: dict[str, Tensor], crop_offset: tuple[int, int],
                  asked: Tensor | None = None) -> tuple[Tensor, dict[str, Tensor]]:
        """Pérdida auxiliar: Chamfer de los puntos 3D predichos desde los rasgos Z (nunca desde el estado).

        Validez del objetivo = ``valid`` Y (u, v) dentro del recorte usado por el codificador (j <= u < j + w,
        i <= v < i + h). Se calcula en fp32 con el autocast desactivado. ``asked`` [B] bool: samples that count (None = all).
        """
        cfg = self.config
        i0, j0 = crop_offset
        h, w = cfg.crop_shape if cfg.crop_shape is not None else cfg.input_shapes["observation.image"][1:]
        sl = slice(-1, None) if cfg.aux_frames == "current" else slice(None)
        z = img_features[:, sl]                                        # (B, m, F)
        b, m = z.shape[:2]
        with torch.autocast(device_type=z.device.type, enabled=False):
            pred_full, pred_fg = self.aux_decoder(z.reshape(b * m, -1).float())
            mean, std = self.aux_mean.float(), self.aux_std.float()
            terms: dict[str, Tensor] = {}
            total = img_features.new_zeros(()).float()
            for name, pred, lam, keys, n_pts in (
                    ("full", pred_full, cfg.aux_lambda_full,
                     ("aux.points", "aux.points_uv", "aux.points_valid"), cfg.aux_points),
                    ("fg", pred_fg, cfg.aux_lambda_fg,
                     ("aux.fg_points", "aux.fg_uv", "aux.fg_valid"), cfg.aux_fg_points)):
                if pred is None:
                    continue
                k_pts, k_uv, k_valid = keys
                pts = batch[k_pts][:, sl][:, :, :n_pts].float().reshape(b * m, -1, 3)
                uv = batch[k_uv][:, sl][:, :, :n_pts].reshape(b * m, -1, 2)
                valid = batch[k_valid][:, sl][:, :, :n_pts]
                u, v = uv[..., 0], uv[..., 1]
                inside = (u >= j0) & (u < j0 + w) & (v >= i0) & (v < i0 + h)
                ok_point = valid.reshape(b * m, -1) & inside
                if asked is not None:
                    ok_point = ok_point & asked.repeat_interleave(m)[:, None]
                loss, frac, mm = self._chamfer_terms(pred, pts, ok_point, mean, std, self.compute_aux_metrics)
                total = total + lam * loss
                terms["aux_" + name] = loss.detach()
                terms["aux_frac_" + name] = frac.detach()
                if self.compute_aux_metrics:
                    terms["aux_nn_mm_" + name] = mm
            weighted = self.aux_loss_weight.float() * total
        terms["aux_weighted"] = weighted.detach()
        return weighted, terms


    def _goal_loss(self, z: Tensor, state: Tensor, goal: Tensor, asked: Tensor | None) -> tuple[Tensor, dict[str, Tensor]]:
        """How far the head is from the pose where the gripper closes. ``goal`` [B, 9]: place (m) and the first two columns of the rotation, seen from the gripper now.

        The place counts relative to what is left (1 cm more a tenth of the distance), so that the millimetres matter when it is near and not when it is far.
        """
        with torch.autocast(device_type=z.device.type, enabled=False):
            goal = goal.float()
            says = self.goal_head(torch.cat([z.float(), state.float()], dim=-1))
            place, turn = says[:, :3] * 0.1 - goal[:, :3], says[:, 3:] - goal[:, 3:]
            room = 0.01 + 0.1 * goal[:, :3].norm(dim=1, keepdim=True)
            each = F.smooth_l1_loss(place / room, torch.zeros_like(place), reduction="none").mean(1) \
                + F.smooth_l1_loss(turn / 0.1, torch.zeros_like(turn), reduction="none").mean(1)
            counts = torch.ones_like(each) if asked is None else asked.float()          # nothing asked for: nobody said where to go
            mean = lambda x: (x * counts).sum() / counts.sum().clamp_min(1.0)  # noqa: E731
            total = self.config.goal_lambda * mean(each)
        return total, {"goal": total.detach(), "goal_mm": 1000 * mean(place.detach().norm(dim=1)), "goal_deg": 57.3 * mean(turn.detach().norm(dim=1))}


class AuxGeometryDecoder(nn.Module):
    """Decodificador auxiliar (solo entrenamiento): rasgos Z de un cuadro -> nube de puntos 3D de la escena.

    Tronco Linear(F -> H), ReLU, Linear(H -> H), ReLU; cabeza completa Linear(H -> aux_points * 3) y, si
    ``aux_fg_points > 0``, cabeza de primer plano Linear(H -> aux_fg_points * 3). Las salidas están en coordenadas
    NORMALIZADAS (ver ``aux_points_mean/std``). Nunca se ejecuta en inferencia.
    """

    def __init__(self, config: DiffusionConfig, feature_dim: int):
        super().__init__()
        h = config.aux_hidden_dim
        self.trunk = nn.Sequential(nn.Linear(feature_dim, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU())
        self.head_full = nn.Linear(h, config.aux_points * 3)
        self.head_fg = nn.Linear(h, config.aux_fg_points * 3) if config.aux_fg_points > 0 else None
        self.n_full, self.n_fg = config.aux_points, config.aux_fg_points

    def forward(self, z: Tensor) -> tuple[Tensor, Tensor | None]:
        """``z [N, F]`` -> (puntos completos ``[N, aux_points, 3]``, primer plano ``[N, aux_fg_points, 3]`` o None)."""
        feat = self.trunk(z)
        full = self.head_full(feat).view(-1, self.n_full, 3)
        fg = self.head_fg(feat).view(-1, self.n_fg, 3) if self.head_fg is not None else None
        return full, fg


class SpatialSoftmax(nn.Module):
    """
    Spatial Soft Argmax operation described in "Deep Spatial Autoencoders for Visuomotor Learning" by Finn et al.
    (https://arxiv.org/pdf/1509.06113). A minimal port of the robomimic implementation.

    At a high level, this takes 2D feature maps (from a convnet/ViT) and returns the "center of mass"
    of activations of each channel, i.e., keypoints in the image space for the policy to focus on.

    Example: take feature maps of size (512x10x12). We generate a grid of normalized coordinates (10x12x2):
    -----------------------------------------------------
    | (-1., -1.)   | (-0.82, -1.)   | ... | (1., -1.)   |
    | (-1., -0.78) | (-0.82, -0.78) | ... | (1., -0.78) |
    | ...          | ...            | ... | ...         |
    | (-1., 1.)    | (-0.82, 1.)    | ... | (1., 1.)    |
    -----------------------------------------------------
    This is achieved by applying channel-wise softmax over the activations (512x120) and computing the dot
    product with the coordinates (120x2) to get expected points of maximal activation (512x2).

    The example above results in 512 keypoints (corresponding to the 512 input channels). We can optionally
    provide num_kp != None to control the number of keypoints. This is achieved by a first applying a learnable
    linear mapping (in_channels, H, W) -> (num_kp, H, W).
    """

    def __init__(self, input_shape, num_kp=None):
        """
        Args:
            input_shape (list): (C, H, W) input feature map shape.
            num_kp (int): number of keypoints in output. If None, output will have the same number of channels as input.
        """
        super().__init__()

        assert len(input_shape) == 3
        self._in_c, self._in_h, self._in_w = input_shape

        if num_kp is not None:
            self.nets = torch.nn.Conv2d(self._in_c, num_kp, kernel_size=1)
            self._out_c = num_kp
        else:
            self.nets = None
            self._out_c = self._in_c

        # we could use torch.linspace directly but that seems to behave slightly differently than numpy
        # and causes a small degradation in pc_success of pre-trained models.
        pos_x, pos_y = np.meshgrid(np.linspace(-1.0, 1.0, self._in_w), np.linspace(-1.0, 1.0, self._in_h))
        pos_x = torch.from_numpy(pos_x.reshape(self._in_h * self._in_w, 1)).float()
        pos_y = torch.from_numpy(pos_y.reshape(self._in_h * self._in_w, 1)).float()
        # register as buffer so it's moved to the correct device.
        self.register_buffer("pos_grid", torch.cat([pos_x, pos_y], dim=1))

    def forward(self, features: Tensor) -> Tensor:
        """
        Args:
            features: (B, C, H, W) input feature maps.
        Returns:
            (B, K, 2) image-space coordinates of keypoints.
        """
        if self.nets is not None:
            features = self.nets(features)

        # [B, K, H, W] -> [B * K, H * W] where K is number of keypoints
        features = features.reshape(-1, self._in_h * self._in_w)
        # 2d softmax normalization
        attention = F.softmax(features, dim=-1)
        # [B * K, H * W] x [H * W, 2] -> [B * K, 2] for spatial coordinate mean in x and y dimensions
        expected_xy = attention @ self.pos_grid
        # reshape to [B, K, 2]
        feature_keypoints = expected_xy.view(-1, self._out_c, 2)

        return feature_keypoints


class DiffusionRgbEncoder(nn.Module):
    """Encoder an RGB image into a 1D feature vector.

    Includes the ability to normalize and crop the image first.
    """

    def __init__(self, config: DiffusionConfig):
        super().__init__()
        # Set up optional preprocessing.
        if config.crop_shape is not None:
            self.do_crop = True
            self.crop_shape = tuple(config.crop_shape)
            self.crop_is_random = bool(config.crop_is_random)
            # Always use center crop for eval
            self.center_crop = torchvision.transforms.CenterCrop(config.crop_shape)
            if config.crop_is_random:
                self.maybe_random_crop = torchvision.transforms.RandomCrop(config.crop_shape)
            else:
                self.maybe_random_crop = self.center_crop
        else:
            self.do_crop = False

        # Set up backbone.
        backbone_model = getattr(torchvision.models, config.vision_backbone)(
            weights=config.pretrained_backbone_weights
        )
        
        # Note: This assumes that the layer4 feature map is children()[-3]
        # TODO(alexander-soare): Use a safer alternative.
        self.backbone = nn.Sequential(*(list(backbone_model.children())[:-2]))
        if config.use_group_norm:
            if config.pretrained_backbone_weights:
                raise ValueError(
                    "You can't replace BatchNorm in a pretrained model without ruining the weights!"
                )
            self.backbone = _replace_submodules(
                root_module=self.backbone,
                predicate=lambda x: isinstance(x, nn.BatchNorm2d),
                func=lambda x: nn.GroupNorm(num_groups=x.num_features // 16, num_channels=x.num_features),
            )

       
        image_keys = [k for k in config.input_shapes if k.startswith("observation.image")]
        assert len(image_keys) == 1
        image_key = image_keys[0]
        dummy_input_h_w = (
            config.crop_shape if config.crop_shape is not None else config.input_shapes[image_key][1:]
        )
        dummy_input = torch.zeros(size=(1, config.input_shapes[image_key][0], *dummy_input_h_w))
        with torch.inference_mode():
            dummy_feature_map = self.backbone(dummy_input)

        # Selector inside the vision: each block of the ResNet is scaled and shifted, channel by channel, by what is asked for (FiLM, after
        # the second normalization). Without bias and starting at zero: an empty selector leaves the vision as it is, and before training
        # it changes nothing.
        self.selector_film = None
        if config.selector_tools and config.selector_in_vision:
            blocks = [b for stage in self.backbone if isinstance(stage, nn.Sequential) for b in stage]
            if not blocks or not all(isinstance(b, torchvision.models.resnet.BasicBlock) for b in blocks):
                raise ValueError(f"selector_in_vision needs a ResNet of basic blocks (18 or 34). Got {config.vision_backbone}.")
            self.selector_film = nn.ModuleList(
                [nn.Linear(len(config.selector_tools), 2 * b.conv2.out_channels, bias=False) for b in blocks])
            for film in self.selector_film:
                nn.init.zeros_(film.weight)

        feature_map_shape = tuple(dummy_feature_map.shape[1:])
        self.pool = SpatialSoftmax(feature_map_shape, num_kp=config.spatial_softmax_num_keypoints)
        self.feature_dim = config.spatial_softmax_num_keypoints * 2
        self.out = nn.Linear(config.spatial_softmax_num_keypoints * 2, self.feature_dim)
        self.relu = nn.ReLU()

    def _features(self, x: Tensor, selector: Tensor | None) -> Tensor:
        """The feature map of the backbone, with the selector in each block if the model has it there."""
        if self.selector_film is None:
            return self.backbone(x)
        if selector is None:
            raise ValueError("this model has the selector in its vision: the encoder needs it")
        k = 0
        for stage in self.backbone:
            if not isinstance(stage, nn.Sequential):
                x = stage(x)
                continue
            for block in stage:
                scale, shift = self.selector_film[k](selector)[:, :, None, None].chunk(2, dim=1)
                k += 1
                out = block.bn2(block.conv2(block.relu(block.bn1(block.conv1(x)))))
                out = out * (1.0 + scale) + shift
                x = block.relu(out + (x if block.downsample is None else block.downsample(x)))
        return x

    def forward(self, x: Tensor, return_crop_offset: bool = False, selector: Tensor | None = None):
        """
        Args:
            x: (B, C, H, W) image tensor with pixel values in [0, 1].
            selector: (B, S), one per image; only for the models that have it in the vision.
            return_crop_offset: si es True devuelve además el desplazamiento (i, j) del recorte (fila, columna de la
                esquina superior izquierda en la imagen de entrada), único para todo el lote.
        Returns:
            (B, D) image feature, o ((B, D), (i, j)).
        """
        i = j = 0
        # Preprocess: maybe crop (if it was set up in the __init__).
        if self.do_crop:
            h, w = self.crop_shape
            if self.training and self.crop_is_random:
                # Mismo consumo del RNG que torchvision.transforms.RandomCrop (un solo recorte para todo el lote)
                i, j, h, w = torchvision.transforms.RandomCrop.get_params(x, (h, w))
            else:
                # Centro, igual que CenterCrop (también en eval)
                i = int(round((x.shape[-2] - h) / 2.0))
                j = int(round((x.shape[-1] - w) / 2.0))
            x = torchvision.transforms.functional.crop(x, i, j, h, w)
        # Extract backbone feature.
        x = torch.flatten(self.pool(self._features(x, selector)), start_dim=1)
        # Final linear layer with non-linearity.
        x = self.relu(self.out(x))
        if return_crop_offset:
            return x, (i, j)
        return x


def _replace_submodules(
    root_module: nn.Module, predicate: Callable[[nn.Module], bool], func: Callable[[nn.Module], nn.Module]
) -> nn.Module:
    """
    Args:
        root_module: The module for which the submodules need to be replaced
        predicate: Takes a module as an argument and must return True if the that module is to be replaced.
        func: Takes a module as an argument and returns a new module to replace it with.
    Returns:
        The root module with its submodules replaced.
    """
    if predicate(root_module):
        return func(root_module)

    replace_list = [k.split(".") for k, m in root_module.named_modules(remove_duplicate=True) if predicate(m)]
    for *parents, k in replace_list:
        parent_module = root_module
        if len(parents) > 0:
            parent_module = root_module.get_submodule(".".join(parents))
        if isinstance(parent_module, nn.Sequential):
            src_module = parent_module[int(k)]
        else:
            src_module = getattr(parent_module, k)
        tgt_module = func(src_module)
        if isinstance(parent_module, nn.Sequential):
            parent_module[int(k)] = tgt_module
        else:
            setattr(parent_module, k, tgt_module)
    # verify that all BN are replaced
    assert not any(predicate(m) for _, m in root_module.named_modules(remove_duplicate=True))
    return root_module


class DiffusionSinusoidalPosEmb(nn.Module):
    """1D sinusoidal positional embeddings as in Attention is All You Need."""

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: Tensor) -> Tensor:
        device = x.device
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = x.unsqueeze(-1) * emb.unsqueeze(0)
        emb = torch.cat((emb.sin(), emb.cos()), dim=-1)
        return emb


class DiffusionConv1dBlock(nn.Module):
    """Conv1d --> GroupNorm --> Mish"""

    def __init__(self, inp_channels, out_channels, kernel_size, n_groups=8):
        super().__init__()

        self.block = nn.Sequential(
            nn.Conv1d(inp_channels, out_channels, kernel_size, padding=kernel_size // 2),
            nn.GroupNorm(n_groups, out_channels),
            nn.Mish(),
        )

    def forward(self, x):
        return self.block(x)


class DiffusionConditionalUnet1d(nn.Module):
    """A 1D convolutional UNet with FiLM modulation for conditioning.

    Note: this removes local conditioning as compared to the original diffusion policy code.
    """

    def __init__(self, config: DiffusionConfig, global_cond_dim: int):
        super().__init__()

        self.config = config

        # Encoder for the diffusion timestep.
        self.diffusion_step_encoder = nn.Sequential(
            DiffusionSinusoidalPosEmb(config.diffusion_step_embed_dim),
            nn.Linear(config.diffusion_step_embed_dim, config.diffusion_step_embed_dim * 4),
            nn.Mish(),
            nn.Linear(config.diffusion_step_embed_dim * 4, config.diffusion_step_embed_dim),
        )

        # The FiLM conditioning dimension.
        cond_dim = config.diffusion_step_embed_dim + global_cond_dim

        # In channels / out channels for each downsampling block in the Unet's encoder. For the decoder, we
        # just reverse these.
        in_out = [(config.output_shapes["action"][0], config.down_dims[0])] + list(
            zip(config.down_dims[:-1], config.down_dims[1:])  # strict=True requiere Python>=3.10; ambas listas tienen igual longitud
        )

        # Unet encoder.
        common_res_block_kwargs = {
            "cond_dim": cond_dim,
            "kernel_size": config.kernel_size,
            "n_groups": config.n_groups,
            "use_film_scale_modulation": config.use_film_scale_modulation,
        }
        self.down_modules = nn.ModuleList([])
        for ind, (dim_in, dim_out) in enumerate(in_out):
            is_last = ind >= (len(in_out) - 1)
            self.down_modules.append(
                nn.ModuleList(
                    [
                        DiffusionConditionalResidualBlock1d(dim_in, dim_out, **common_res_block_kwargs),
                        DiffusionConditionalResidualBlock1d(dim_out, dim_out, **common_res_block_kwargs),
                        # Downsample as long as it is not the last block.
                        nn.Conv1d(dim_out, dim_out, 3, 2, 1) if not is_last else nn.Identity(),
                    ]
                )
            )

        # Processing in the middle of the auto-encoder.
        self.mid_modules = nn.ModuleList(
            [
                DiffusionConditionalResidualBlock1d(
                    config.down_dims[-1], config.down_dims[-1], **common_res_block_kwargs
                ),
                DiffusionConditionalResidualBlock1d(
                    config.down_dims[-1], config.down_dims[-1], **common_res_block_kwargs
                ),
            ]
        )

        # Unet decoder.
        self.up_modules = nn.ModuleList([])
        for ind, (dim_out, dim_in) in enumerate(reversed(in_out[1:])):
            is_last = ind >= (len(in_out) - 1)
            self.up_modules.append(
                nn.ModuleList(
                    [
                        # dim_in * 2, because it takes the encoder's skip connection as well
                        DiffusionConditionalResidualBlock1d(dim_in * 2, dim_out, **common_res_block_kwargs),
                        DiffusionConditionalResidualBlock1d(dim_out, dim_out, **common_res_block_kwargs),
                        # Upsample as long as it is not the last block.
                        nn.ConvTranspose1d(dim_out, dim_out, 4, 2, 1) if not is_last else nn.Identity(),
                    ]
                )
            )

        self.final_conv = nn.Sequential(
            DiffusionConv1dBlock(config.down_dims[0], config.down_dims[0], kernel_size=config.kernel_size),
            nn.Conv1d(config.down_dims[0], config.output_shapes["action"][0], 1),
        )

    def forward(self, x: Tensor, timestep: Tensor | int, global_cond=None) -> Tensor:
        """
        Args:
            x: (B, T, input_dim) tensor for input to the Unet.
            timestep: (B,) tensor of (timestep_we_are_denoising_from - 1).
            global_cond: (B, global_cond_dim)
            output: (B, T, input_dim)
        Returns:
            (B, T, input_dim) diffusion model prediction.
        """
        # For 1D convolutions we'll need feature dimension first.
        x = einops.rearrange(x, "b t d -> b d t")

        timesteps_embed = self.diffusion_step_encoder(timestep)

        # If there is a global conditioning feature, concatenate it to the timestep embedding.
        if global_cond is not None:
            global_feature = torch.cat([timesteps_embed, global_cond], axis=-1)
        else:
            global_feature = timesteps_embed

        # Run encoder, keeping track of skip features to pass to the decoder.
        encoder_skip_features: list[Tensor] = []
        for resnet, resnet2, downsample in self.down_modules:
            x = resnet(x, global_feature)
            x = resnet2(x, global_feature)
            encoder_skip_features.append(x)
            x = downsample(x)

        for mid_module in self.mid_modules:
            x = mid_module(x, global_feature)

        # Run decoder, using the skip features from the encoder.
        for resnet, resnet2, upsample in self.up_modules:
            x = torch.cat((x, encoder_skip_features.pop()), dim=1)
            x = resnet(x, global_feature)
            x = resnet2(x, global_feature)
            x = upsample(x)

        x = self.final_conv(x)

        x = einops.rearrange(x, "b d t -> b t d")
        return x


class DiffusionConditionalResidualBlock1d(nn.Module):
    """ResNet style 1D convolutional block with FiLM modulation for conditioning."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        cond_dim: int,
        kernel_size: int = 3,
        n_groups: int = 8,
        # Set to True to do scale modulation with FiLM as well as bias modulation (defaults to False meaning
        # FiLM just modulates bias).
        use_film_scale_modulation: bool = False,
    ):
        super().__init__()

        self.use_film_scale_modulation = use_film_scale_modulation
        self.out_channels = out_channels

        self.conv1 = DiffusionConv1dBlock(in_channels, out_channels, kernel_size, n_groups=n_groups)

        # FiLM modulation (https://arxiv.org/abs/1709.07871) outputs per-channel bias and (maybe) scale.
        cond_channels = out_channels * 2 if use_film_scale_modulation else out_channels
        self.cond_encoder = nn.Sequential(nn.Mish(), nn.Linear(cond_dim, cond_channels))

        self.conv2 = DiffusionConv1dBlock(out_channels, out_channels, kernel_size, n_groups=n_groups)

        # A final convolution for dimension matching the residual (if needed).
        self.residual_conv = (
            nn.Conv1d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()
        )

    def forward(self, x: Tensor, cond: Tensor) -> Tensor:
        """
        Args:
            x: (B, in_channels, T)
            cond: (B, cond_dim)
        Returns:
            (B, out_channels, T)
        """
        out = self.conv1(x)

        # Get condition embedding. Unsqueeze for broadcasting to `out`, resulting in (B, out_channels, 1).
        cond_embed = self.cond_encoder(cond).unsqueeze(-1)
        if self.use_film_scale_modulation:
            # Treat the embedding as a list of scales and biases.
            scale = cond_embed[:, : self.out_channels]
            bias = cond_embed[:, self.out_channels :]
            out = scale * out + bias
        else:
            # Treat the embedding as biases.
            out = out + cond_embed

        out = self.conv2(out)
        out = out + self.residual_conv(x)
        return out




