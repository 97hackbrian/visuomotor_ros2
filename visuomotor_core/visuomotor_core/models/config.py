from __future__ import annotations  # compatibilidad Python 3.8 (Jetson JetPack 5)

from dataclasses import dataclass, field

@dataclass
class DiffusionConfig:
    """Configuration class for DiffusionPolicy.

    Defaults are configured for training with PushT providing proprioceptive and single camera observations.

    The parameters you will most likely need to change are the ones which depend on the environment / sensors.
    Those are: `input_shapes` and `output_shapes`.

    Notes on the inputs and outputs:
        - "observation.state" is required as an input key.
        - At least one key starting with "observation.image is required as an input.
        - If there are multiple keys beginning with "observation.image" they are treated as multiple camera
          views. Right now we only support all images having the same shape.
        - "action" is required as an output key.

    Args:
        n_obs_steps: Number of environment steps worth of observations to pass to the policy (takes the
            current step and additional steps going back).
        horizon: Diffusion model action prediction size as detailed in `DiffusionPolicy.select_action`.
        n_action_steps: The number of action steps to run in the environment for one invocation of the policy.
            See `DiffusionPolicy.select_action` for more details.
        input_shapes: A dictionary defining the shapes of the input data for the policy. The key represents
            the input data name, and the value is a list indicating the dimensions of the corresponding data.
            For example, "observation.image" refers to an input from a camera with dimensions [3, 96, 96],
            indicating it has three color channels and 96x96 resolution. Importantly, `input_shapes` doesn't
            include batch dimension or temporal dimension.
        output_shapes: A dictionary defining the shapes of the output data for the policy. The key represents
            the output data name, and the value is a list indicating the dimensions of the corresponding data.
            For example, "action" refers to an output shape of [14], indicating 14-dimensional actions.
            Importantly, `output_shapes` doesn't include batch dimension or temporal dimension.
        input_normalization_modes: A dictionary with key representing the modality (e.g. "observation.state"),
            and the value specifies the normalization mode to apply. The two available modes are "mean_std"
            which subtracts the mean and divides by the standard deviation and "min_max" which rescale in a
            [-1, 1] range.
        output_normalization_modes: Similar dictionary as `normalize_input_modes`, but to unnormalize to the
            original scale. Note that this is also used for normalizing the training targets.
        vision_backbone: Name of the torchvision resnet backbone to use for encoding images.
        crop_shape: (H, W) shape to crop images to as a preprocessing step for the vision backbone. Must fit
            within the image size. If None, no cropping is done.
        crop_is_random: Whether the crop should be random at training time (it's always a center crop in eval
            mode).
        pretrained_backbone_weights: Pretrained weights from torchvision to initalize the backbone.
            `None` means no pretrained weights.
        use_group_norm: Whether to replace batch normalization with group normalization in the backbone.
            The group sizes are set to be about 16 (to be precise, feature_dim // 16).
        spatial_softmax_num_keypoints: Number of keypoints for SpatialSoftmax.
        down_dims: Feature dimension for each stage of temporal downsampling in the diffusion modeling Unet.
            You may provide a variable number of dimensions, therefore also controlling the degree of
            downsampling.
        kernel_size: The convolutional kernel size of the diffusion modeling Unet.
        n_groups: Number of groups used in the group norm of the Unet's convolutional blocks.
        diffusion_step_embed_dim: The Unet is conditioned on the diffusion timestep via a small non-linear
            network. This is the output dimension of that network, i.e., the embedding dimension.
        use_film_scale_modulation: FiLM (https://arxiv.org/abs/1709.07871) is used for the Unet conditioning.
            Bias modulation is used be default, while this parameter indicates whether to also use scale
            modulation.
        noise_scheduler_type: Name of the noise scheduler to use. Supported options: ["DDPM", "DDIM"].
        num_train_timesteps: Number of diffusion steps for the forward diffusion schedule.
        beta_schedule: Name of the diffusion beta schedule as per DDPMScheduler from Hugging Face diffusers.
        beta_start: Beta value for the first forward-diffusion step.
        beta_end: Beta value for the last forward-diffusion step.
        prediction_type: The type of prediction that the diffusion modeling Unet makes. Choose from "epsilon"
            or "sample". These have equivalent outcomes from a latent variable modeling perspective, but
            "epsilon" has been shown to work better in many deep neural network settings.
        clip_sample: Whether to clip the sample to [-`clip_sample_range`, +`clip_sample_range`] for each
            denoising step at inference time. WARNING: you will need to make sure your action-space is
            normalized to fit within this range.
        clip_sample_range: The magnitude of the clipping range as described above.
        num_inference_steps: Number of reverse diffusion steps to use at inference time (steps are evenly
            spaced). If not provided, this defaults to be the same as `num_train_timesteps`.
        do_mask_loss_for_padding: Whether to mask the loss when there are copy-padded actions. See
            `LeRobotDataset` and `load_previous_and_future_frames` for mor information. Note, this defaults
            to False as the original Diffusion Policy implementation does the same.
    """

    # Inputs / output structure.
    # n_action_steps < horizon - n_obs_steps + 1
    n_obs_steps: int = 2
    horizon: int = 16
    n_action_steps: int = 8

    input_shapes: dict[str, list[int]] = field(
        default_factory=lambda: {
            "observation.image": [3, 256, 256],
            "observation.state": [6],
        }
    )
    output_shapes: dict[str, list[int]] = field(
        default_factory=lambda: {
            "action": [6],
        }
    )

    # Normalization / Unnormalization
    input_normalization_modes: dict[str, str] = field(
        default_factory=lambda: {
            "observation.image": "mean_std",
            "observation.state": "mean_std",
        }
    )
    output_normalization_modes: dict[str, str] = field(default_factory=lambda: {"action": "min_max"})

    # Architecture / modeling.
    # Vision backbone.
    vision_backbone: str = "resnet18" #"efficientnet_b0"
    crop_shape: tuple[int, int] | None = (224, 224)
    crop_is_random: bool = True
    pretrained_backbone_weights: str | None = None
    use_group_norm: bool = True
    spatial_softmax_num_keypoints: int = 32
    # Unet.
    down_dims: tuple[int, ...] = (128, 256, 512)
    kernel_size: int = 5
    n_groups: int = 8
    diffusion_step_embed_dim: int = 128
    use_film_scale_modulation: bool = True
    # Noise scheduler.
    noise_scheduler_type: str = "DDIM"
    num_train_timesteps: int = 100  # before 100
    beta_schedule: str = "squaredcos_cap_v2"
    beta_start: float = 0.0001
    beta_end: float = 0.02
    prediction_type: str = "epsilon"
    clip_sample: bool = True
    clip_sample_range: float = 1.0
    # Rango de recorte de x0 por dimensión de la acción (solo DDIM; None = el escalar ``clip_sample_range``)
    clip_sample_range_per_dim: list[float] | None = None

    # Inference
    # DDIM supports far fewer sampling steps than num_train_timesteps without much
    # quality loss; leaving this at None (-> 50 steps) blew the 20Hz control budget
    # by >10x in practice (measured 600-675ms/replan). Future checkpoints bake this
    # in directly; imitation/common/inference.py also overrides it post-load for
    # already-trained checkpoints.
    num_inference_steps: int | None = 10

    # Loss computation
    do_mask_loss_for_padding: bool = False

    # Gripper Integration
    use_gripper: bool = False

    # Done Flag Integration
    use_done_flag: bool = False

    # Temporal Ensemble
    use_temporal_ensemble: bool = False
    temporal_ensemble_k: float = 0.01

    # Representación de la acción (se guarda en config.json: el checkpoint lleva su convención a la inferencia).
    #   "absolute"   : action[0:7] = pose objetivo en el marco del estado (base o base - home).
    #   "relative_ee": action[0:7] = pose objetivo relativa a la pose ACTUAL del efector, expresada en su propio
    #                  marco (UMI, Chi et al. RSS 2024: 18-20/20 frente a 5/20 con acción absoluta, por errores de
    #                  calibración SLAM-robot). select_action la recompone a "absolute" con el estado observado.
    action_representation: str = "absolute"
    # Convención de signo del cuaternión de estado/acción absolutos: "qw_positive" (histórica) o "home"
    # (dot(q, quaternion_reference) >= 0; continua cerca de la garra hacia abajo, ver utils/rotations.py).
    quaternion_hemisphere: str = "qw_positive"
    quaternion_reference: list[float] | None = None  # [qx, qy, qz, qw] de HOME si quaternion_hemisphere == "home"

    # Condicionamiento por el estado propioceptivo (fase F0 de la generalización a otras alturas). Los valores por
    # defecto reproducen EXACTAMENTE el modelo desplegado.
    #   "full"    : la U-Net recibe [rasgos de imagen de los n cuadros, estado de los n cuadros] (comportamiento histórico).
    #   "none"    : solo la imagen.
    #   "dropout" : [imagen, estado, indicador]; en entrenamiento, con prob. ``state_dropout_p`` por muestra, las
    #               dimensiones ``state_dropout_dims`` del estado NORMALIZADO pasan a 0 (la media) y el indicador a 0.
    state_conditioning: str = "full"
    state_dropout_dims: list[int] = field(default_factory=lambda: [2])  # la z del TCP
    state_dropout_p: float = 0.5
    state_mask_at_inference: bool = False  # enmascara siempre esas dimensiones también al muestrear (modo "dropout")

    # Pérdida auxiliar de geometría (solo entrenamiento; el decodificador NUNCA corre en inferencia). Predice, desde los
    # rasgos Z del codificador de imagen, los puntos 3D de la escena (marco óptico de la cámara) del sidecar de
    # objetivos geométricos; ver ``DiffusionModel._aux_loss``.
    aux_geometry: bool = False
    aux_points: int = 1024          # puntos de la nube completa (primeros K del orden FPS)
    aux_fg_points: int = 512        # puntos de primer plano (0 = sin cabeza de primer plano)
    aux_hidden_dim: int = 512
    aux_lambda_full: float = 0.5
    aux_lambda_fg: float = 0.5
    aux_warmup_steps: int = 12000   # lo usa train.py: peso w = min(1, paso / aux_warmup_steps)
    aux_frames: str = "all"         # "all" = los n cuadros de observación; "current" = solo el último
    aux_chunk_frames: int = 16      # cuadros por trozo al calcular el Chamfer (acota la memoria; no cambia el resultado)
    aux_min_valid_points: int = 64  # un cuadro cuenta en la pérdida si tiene al menos tantos objetivos válidos
    aux_points_mean: list[float] | None = None  # media por eje (m) de los objetivos; train.py la fija desde el sidecar
    aux_points_std: list[float] | None = None

    # Nube de puntos como ENTRADA (5b; diseño en docs/plans/diseno_5b_nube_entrada.md). Apagada por defecto: la condición, los
    # pesos y las salidas son entonces idénticos a los de antes. La geometría de la nube vive en geometry/pointcloud.py.
    point_cloud_input: bool = False
    point_cloud_n_points: int = 1024          # puntos por cuadro
    point_cloud_min_points: int = 64          # válidos mínimos para que el cuadro cuente como «con nube» (indicador 1)
    point_cloud_z_range_m: list[float] = field(default_factory=lambda: [0.12, 1.0])  # recorte por z de cámara (m)
    point_cloud_depth_scale: float = 0.986    # corrección de la escala de la profundidad del sensor
    point_cloud_feature_dim: int = 64         # salida del codificador por cuadro (Zp)
    point_cloud_hidden_dims: list[int] = field(default_factory=lambda: [64, 128, 256])  # MLP PointNet por punto

    # Tool selector (2027-01-02): which tool is asked for, as an input of its own (``observation.selector`` [B, S]: a 1 in the place of
    # the tool in ``selector_tools``; all zeros = nothing is asked for). It is never part of the state: the state only carries what
    # the sensors measure. Without tools the network, its weights and its outputs are exactly those of always.
    selector_tools: list[str] = field(default_factory=list)   # names, in the order of the numbers; empty = no selector
    selector_in_vision: bool = True     # True ("D"): it also modulates the 8 blocks of the vision (FiLM). False ("B"): only the action network
    selector_dropout_p: float = 0.1     # in training, share of the samples that arrive with the selector empty

    # Second help, only in training (2027-01-02): from the vision of the present picture and the state, where the gripper will close, seen
    # from where it is now (place and orientation). The demonstration itself gives the answer: it needs neither the simulator nor the 3D
    # targets. 0 = none, and the network is exactly that of always. In use, the head is never run.
    goal_lambda: float = 0.0

    def __post_init__(self):
        """Input validation (not exhaustive)."""
        if self.use_gripper:
            # If use_gripper is True, we assume we append 1 dimension for the gripper state
            # Ensure we are not adding it multiple times if post_init is called again
            if self.input_shapes["observation.state"][0] in [6, 7]:  # 6(euler) or 7(quat)
                self.input_shapes["observation.state"][0] += 1
            if self.output_shapes["action"][0] in [6, 7]:
                self.output_shapes["action"][0] += 1
                
        if self.use_done_flag:
            # Append 1 dimension to the action output for the 'done' task flag
            if self.output_shapes["action"][0] in [7, 8]:  
                self.output_shapes["action"][0] += 1

        if not self.vision_backbone.startswith("resnet"):
            raise ValueError(
                f"`vision_backbone` must be one of the ResNet variants. Got {self.vision_backbone}."
            )
        image_keys = {k for k in self.input_shapes if k.startswith("observation.image")}
        if self.crop_shape is not None:
            for image_key in image_keys:
                if (
                    self.crop_shape[0] > self.input_shapes[image_key][1]
                    or self.crop_shape[1] > self.input_shapes[image_key][2]
                ):
                    raise ValueError(
                        f"`crop_shape` should fit within `input_shapes[{image_key}]`. Got {self.crop_shape} "
                        f"for `crop_shape` and {self.input_shapes[image_key]} for "
                        "`input_shapes[{image_key}]`."
                    )
        # Check that all input images have the same shape.
        first_image_key = next(iter(image_keys))
        for image_key in image_keys:
            if self.input_shapes[image_key] != self.input_shapes[first_image_key]:
                raise ValueError(
                    f"`input_shapes[{image_key}]` does not match `input_shapes[{first_image_key}]`, but we "
                    "expect all image shapes to match."
                )
        if self.action_representation not in ("absolute", "relative_ee"):
            raise ValueError(f"`action_representation` debe ser 'absolute' o 'relative_ee'. Got {self.action_representation}.")
        if self.quaternion_hemisphere not in ("qw_positive", "home"):
            raise ValueError(f"`quaternion_hemisphere` debe ser 'qw_positive' o 'home'. Got {self.quaternion_hemisphere}.")
        if self.quaternion_hemisphere == "home" and (self.quaternion_reference is None or len(self.quaternion_reference) != 4):
            raise ValueError("quaternion_hemisphere='home' requiere quaternion_reference [qx, qy, qz, qw].")
        if self.state_conditioning not in ("full", "none", "dropout"):
            raise ValueError(f"`state_conditioning` debe ser 'full', 'none' o 'dropout'. Got {self.state_conditioning}.")
        self.state_dropout_dims = [int(d) for d in self.state_dropout_dims]
        if self.state_conditioning == "dropout":
            if not self.state_dropout_dims:
                raise ValueError("state_conditioning='dropout' requiere `state_dropout_dims` no vacío.")
            sdim = self.input_shapes["observation.state"][0]
            if any(d < 0 or d >= sdim for d in self.state_dropout_dims):
                raise ValueError(f"`state_dropout_dims` {self.state_dropout_dims} fuera de rango (estado de {sdim} dim).")
        if not 0.0 <= float(self.state_dropout_p) <= 1.0:
            raise ValueError(f"`state_dropout_p` debe estar en [0, 1]. Got {self.state_dropout_p}.")
        if self.aux_chunk_frames < 1:
            raise ValueError(f"`aux_chunk_frames` debe ser >= 1. Got {self.aux_chunk_frames}.")
        if self.aux_frames not in ("all", "current"):
            raise ValueError(f"`aux_frames` debe ser 'all' o 'current'. Got {self.aux_frames}.")
        if self.aux_geometry:
            if self.aux_points <= 0 or self.aux_fg_points < 0 or self.aux_hidden_dim <= 0:
                raise ValueError("aux_geometry requiere aux_points > 0, aux_fg_points >= 0 y aux_hidden_dim > 0.")
        for name in ("aux_points_mean", "aux_points_std"):
            v = getattr(self, name)
            if v is not None:
                if len(v) != 3:
                    raise ValueError(f"`{name}` debe tener 3 valores (x, y, z) o ser None. Got {v}.")
                setattr(self, name, [float(x) for x in v])
        self.point_cloud_z_range_m = [float(v) for v in self.point_cloud_z_range_m]
        self.point_cloud_hidden_dims = [int(v) for v in self.point_cloud_hidden_dims]
        if self.point_cloud_input:
            z_range = self.point_cloud_z_range_m
            if len(z_range) != 2 or not 0.0 < z_range[0] < z_range[1]:
                raise ValueError(f"`point_cloud_z_range_m` debe ser [z_min, z_max] con 0 < z_min < z_max. Got {z_range}.")
            if self.point_cloud_n_points <= 0 or not 1 <= self.point_cloud_min_points <= self.point_cloud_n_points:
                raise ValueError("point_cloud_input requiere n_points > 0 y 1 <= min_points <= n_points. "
                                 f"Got n_points={self.point_cloud_n_points}, min_points={self.point_cloud_min_points}.")
            if self.point_cloud_depth_scale <= 0 or self.point_cloud_feature_dim <= 0:
                raise ValueError("point_cloud_input requiere depth_scale > 0 y feature_dim > 0.")
            if not self.point_cloud_hidden_dims or min(self.point_cloud_hidden_dims) <= 0:
                raise ValueError(f"`point_cloud_hidden_dims` debe tener dimensiones > 0. Got {self.point_cloud_hidden_dims}.")
        self.selector_tools = [str(t) for t in self.selector_tools]
        if len(set(self.selector_tools)) != len(self.selector_tools):
            raise ValueError(f"`selector_tools` has repeated names: {self.selector_tools}.")
        if self.goal_lambda < 0:
            raise ValueError(f"`goal_lambda` must be >= 0. Got {self.goal_lambda}.")
        if not 0.0 <= float(self.selector_dropout_p) < 1.0:
            raise ValueError(f"`selector_dropout_p` must be in [0, 1). Got {self.selector_dropout_p}.")
        supported_prediction_types = ["epsilon", "sample"]
        if self.prediction_type not in supported_prediction_types:
            raise ValueError(
                f"`prediction_type` must be one of {supported_prediction_types}. Got {self.prediction_type}."
            )
        supported_noise_schedulers = ["DDPM", "DDIM"]
        if self.noise_scheduler_type not in supported_noise_schedulers:
            raise ValueError(
                f"`noise_scheduler_type` must be one of {supported_noise_schedulers}. "
                f"Got {self.noise_scheduler_type}."
            )
        if self.clip_sample_range_per_dim is not None:
            act_dim = self.output_shapes["action"][0]
            if len(self.clip_sample_range_per_dim) != act_dim or any(r <= 0 for r in self.clip_sample_range_per_dim):
                raise ValueError(f"`clip_sample_range_per_dim` debe tener {act_dim} valores > 0. "
                                 f"Got {self.clip_sample_range_per_dim}.")


