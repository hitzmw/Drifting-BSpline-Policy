"""One-step Drifting policy over complete B-spline parameter chunks."""

from __future__ import annotations

import copy
from typing import Dict

import torch
import torch.nn as nn

from bspline_policy.common.bspline_action import (
    decode_bspline_action_torch,
    project_monotonic_knots_torch,
)
from bspline_policy.model.drifting.drifting_util import drift_loss
from diffusion_policy.common.pytorch_util import dict_apply, replace_submodules
from robomimic.config import config_factory
from robomimic.scripts.generate_paper_configs import (
    modify_config_for_default_image_exp,
    modify_bc_rnn_config_for_dataset,
)
from diffusion_policy.model.common.normalizer import LinearNormalizer
from diffusion_policy.model.diffusion.conditional_unet1d import ConditionalUnet1D
from diffusion_policy.model.vision.crop_randomizer import CropRandomizer
from diffusion_policy.policy.base_image_policy import BaseImagePolicy
from robomimic.algo import algo_factory
from robomimic.algo.algo import PolicyAlgo
import robomimic.models.base_nets as rmbn
import robomimic.utils.obs_utils as ObsUtils


class DriftingUnetBSplineImagePolicy(BaseImagePolicy):
    """Predict knots and control points with optional decoded action consistency.

    When enabled, each target row also carries an aligned demonstration
    action for the consistency loss.
    """

    unet_class = ConditionalUnet1D
    min_gen_per_label = 2  # Drifting masks each sample's self-interaction.

    def __init__(
        self,
        shape_meta: dict,
        horizon: int,
        n_action_steps: int,
        n_obs_steps: int,
        obs_as_global_cond: bool = True,
        crop_shape=(76, 76),
        diffusion_step_embed_dim: int = 256,
        down_dims=(256, 512, 1024),
        kernel_size: int = 5,
        n_groups: int = 8,
        cond_predict_scale: bool = True,
        obs_encoder_group_norm: bool = False,
        eval_fixed_crop: bool = False,
        temperatures=(0.02, 0.05, 0.2),
        per_timestep_loss: bool = True,
        gen_per_label: int = 8,
        bspline_degree: int = 3,
        raw_action_concat: bool = False,
        raw_action_training_mode: str = "decode_consistency",
        raw_action_loss_weight: float = 0.1,
        raw_action_consistency_detach_knots: bool = True,
    ):
        super().__init__()
        if not obs_as_global_cond:
            raise ValueError(
                "DriftingUnetBSplineImagePolicy requires "
                "obs_as_global_cond=True"
            )
        if int(gen_per_label) < self.min_gen_per_label:
            raise ValueError(
                f"gen_per_label must be at least {self.min_gen_per_label} "
                f"for {type(self).__name__}"
            )
        if not per_timestep_loss:
            raise ValueError(
                "The canonical Drifting-BSpline configuration requires "
                "per_timestep_loss=True"
            )

        bspline_shape_meta = copy.deepcopy(shape_meta)
        physical_action_shape = bspline_shape_meta["action"]["shape"]
        if len(physical_action_shape) != 1:
            raise ValueError("shape_meta.action.shape must be one-dimensional")
        self.regular_action_dim = int(physical_action_shape[0])
        self.bspline_action_dim = self.regular_action_dim + 1
        self.raw_action_concat = bool(raw_action_concat)
        if self.raw_action_concat and raw_action_training_mode != "decode_consistency":
            raise ValueError("This policy requires decoded action consistency")
        self.raw_action_loss_weight = float(raw_action_loss_weight)
        if self.raw_action_loss_weight < 0:
            raise ValueError("raw_action_loss_weight must be non-negative")
        self.raw_action_consistency_detach_knots = bool(
            raw_action_consistency_detach_knots
        )

        self.action_dim = self.bspline_action_dim + (
            self.regular_action_dim if self.raw_action_concat else 0
        )
        self.model_action_dim = self.bspline_action_dim

        observation_shape_meta = bspline_shape_meta["obs"]
        observation_config = {
            "low_dim": [],
            "rgb": [],
            "depth": [],
            "scan": [],
        }
        observation_key_shapes = {}
        for key, attributes in observation_shape_meta.items():
            observation_key_shapes[key] = list(attributes["shape"])
            observation_type = attributes.get("type", "low_dim")
            if observation_type == "rgb":
                observation_config["rgb"].append(key)
            elif observation_type == "low_dim":
                observation_config["low_dim"].append(key)
            else:
                raise RuntimeError(
                    f"Unsupported observation type: {observation_type}"
                )

        # Only use the visual encoder from robomimic. No task dataset is loaded.
        robomimic_config = modify_config_for_default_image_exp(config_factory("bc"))
        robomimic_config = modify_bc_rnn_config_for_dataset(
            robomimic_config, task_name="square", dataset_type="ph", hdf5_type="image"
        )
        with robomimic_config.unlocked():
            robomimic_config.observation.modalities.obs = observation_config
            if crop_shape is None:
                for modality in robomimic_config.observation.encoder.values():
                    if modality.obs_randomizer_class == "CropRandomizer":
                        modality["obs_randomizer_class"] = None
            else:
                crop_height, crop_width = crop_shape
                for modality in robomimic_config.observation.encoder.values():
                    if modality.obs_randomizer_class == "CropRandomizer":
                        modality.obs_randomizer_kwargs.crop_height = crop_height
                        modality.obs_randomizer_kwargs.crop_width = crop_width

        ObsUtils.initialize_obs_utils_with_config(robomimic_config)
        encoder_policy: PolicyAlgo = algo_factory(
            algo_name=robomimic_config.algo_name,
            config=robomimic_config,
            obs_key_shapes=observation_key_shapes,
            ac_dim=self.model_action_dim,
            device="cpu",
        )
        self.obs_encoder = (
            encoder_policy.nets["policy"].nets["encoder"].nets["obs"]
        )
        if obs_encoder_group_norm:
            replace_submodules(
                root_module=self.obs_encoder,
                predicate=lambda module: isinstance(module, nn.BatchNorm2d),
                func=lambda module: nn.GroupNorm(
                    num_groups=module.num_features // 16,
                    num_channels=module.num_features,
                ),
            )
        if eval_fixed_crop:
            replace_submodules(
                root_module=self.obs_encoder,
                predicate=lambda module: isinstance(
                    module, rmbn.CropRandomizer
                ),
                func=lambda module: CropRandomizer(
                    input_shape=module.input_shape,
                    crop_height=module.crop_height,
                    crop_width=module.crop_width,
                    num_crops=module.num_crops,
                    pos_enc=module.pos_enc,
                ),
            )

        self.obs_feature_dim = int(self.obs_encoder.output_shape()[0])
        global_condition_dim = self.obs_feature_dim * int(n_obs_steps)
        self.model = self.unet_class(
            input_dim=self.model_action_dim,
            local_cond_dim=None,
            global_cond_dim=global_condition_dim,
            diffusion_step_embed_dim=diffusion_step_embed_dim,
            down_dims=down_dims,
            kernel_size=kernel_size,
            n_groups=n_groups,
            cond_predict_scale=cond_predict_scale,
        )
        self.normalizer = LinearNormalizer()
        self.horizon = int(horizon)
        self.n_action_steps = int(n_action_steps)
        self.n_obs_steps = int(n_obs_steps)
        self.obs_as_global_cond = True
        self.temperatures = tuple(float(value) for value in temperatures)
        self.per_timestep_loss = True
        self.gen_per_label = int(gen_per_label)
        self.bspline_degree = int(bspline_degree)

        if self.n_action_steps != self.horizon:
            raise ValueError(
                "A B-spline policy must return its complete parameter chunk: "
                "n_action_steps must equal horizon"
            )

        model_size = sum(parameter.numel() for parameter in self.model.parameters())
        print(f"{type(self.model).__name__} params: {model_size:e}")
        print(
            "Vision params: %e"
            % sum(
                parameter.numel()
                for parameter in self.obs_encoder.parameters()
            )
        )

    def set_normalizer(self, normalizer: LinearNormalizer) -> None:
        self.normalizer.load_state_dict(normalizer.state_dict())

    def _action_normalizer_slice(
        self,
        start: int,
        end: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return per-row scale and offset for one joint-action channel slice."""
        action_normalizer = self.normalizer["action"]
        scale = action_normalizer.params_dict["scale"]
        offset = action_normalizer.params_dict["offset"]
        expected_size = self.horizon * self.action_dim
        if scale.numel() != expected_size or offset.numel() != expected_size:
            raise RuntimeError(
                "Expected flattened action normalizer parameters with "
                f"{expected_size} values, got scale={scale.numel()} and "
                f"offset={offset.numel()}"
            )
        scale = scale.reshape(self.horizon, self.action_dim)[..., start:end]
        offset = offset.reshape(self.horizon, self.action_dim)[..., start:end]
        return scale, offset

    def _unnormalize_action_slice(
        self,
        normalized_action: torch.Tensor,
        start: int,
        end: int,
    ) -> torch.Tensor:
        scale, offset = self._action_normalizer_slice(start, end)
        return (normalized_action - offset) / scale

    def _normalize_action_slice(
        self,
        action: torch.Tensor,
        start: int,
        end: int,
    ) -> torch.Tensor:
        scale, offset = self._action_normalizer_slice(start, end)
        return action * scale + offset

    def _decode_bspline_prediction(
        self,
        bspline_action: torch.Tensor,
        num_actions: int,
        detach_knots: bool = False,
    ) -> torch.Tensor:
        projected = project_monotonic_knots_torch(bspline_action)
        if detach_knots:
            projected = torch.cat(
                [projected[..., :1].detach(), projected[..., 1:]],
                dim=-1,
            )
        return decode_bspline_action_torch(
            projected,
            degree=self.bspline_degree,
            num_actions=num_actions,
        )

    def _decoded_consistency_loss(
        self,
        generated: torch.Tensor,
        normalized_action: torch.Tensor,
    ) -> torch.Tensor:
        """Supervise the best complete decoded candidate per observation."""
        parameters = self._unnormalize_action_slice(
            generated, 0, self.bspline_action_dim
        )
        decoded = self._decode_bspline_prediction(
            parameters,
            num_actions=self.horizon,
            detach_knots=self.raw_action_consistency_detach_knots,
        )
        normalized = self._normalize_action_slice(
            decoded, self.bspline_action_dim, self.action_dim
        )
        target = normalized_action[..., self.bspline_action_dim:].unsqueeze(1)
        errors = nn.functional.mse_loss(
            normalized, target.expand_as(normalized), reduction="none"
        ).mean(dim=(-1, -2))
        return errors.min(dim=1).values.mean()

    def _encode_observation(
        self,
        obs_dict: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        if "past_action" in obs_dict:
            raise ValueError("past_action conditioning is not implemented")
        normalized_observation = self.normalizer.normalize(obs_dict)
        value = next(iter(normalized_observation.values()))
        batch_size = value.shape[0]
        sliced_observation = dict_apply(
            normalized_observation,
            lambda tensor: tensor[:, : self.n_obs_steps].reshape(
                -1, *tensor.shape[2:]
            ),
        )
        features = self.obs_encoder(sliced_observation)
        return features.reshape(batch_size, -1)

    def _generate_normalized_action(
        self,
        global_condition: torch.Tensor,
        samples_per_observation: int = 1,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        batch_size = global_condition.shape[0]
        repeated_condition = global_condition.repeat_interleave(
            samples_per_observation,
            dim=0,
        )
        noise = torch.randn(
            (
                batch_size * samples_per_observation,
                self.horizon,
                self.model_action_dim,
            ),
            device=self.device,
            dtype=self.dtype,
            generator=generator,
        )
        timesteps = torch.zeros(
            batch_size * samples_per_observation,
            device=self.device,
            dtype=torch.long,
        )
        generated = self.model(
            noise,
            timesteps,
            global_cond=repeated_condition,
        )
        return generated.reshape(
            batch_size,
            samples_per_observation,
            self.horizon,
            self.model_action_dim,
        )

    def predict_parameters(self, obs_dict, generator=None):
        """Return one unnormalized spline without choosing execution times."""
        global_condition = self._encode_observation(obs_dict)
        normalized_model_action = self._generate_normalized_action(
            global_condition,
            samples_per_observation=1,
            generator=generator,
        )[:, 0]
        return self._unnormalize_action_slice(
            normalized_model_action, 0, self.bspline_action_dim
        )

    def predict_action(
        self,
        obs_dict: Dict[str, torch.Tensor],
        generator: torch.Generator | None = None,
    ) -> Dict[str, torch.Tensor]:
        bspline_action = self.predict_parameters(obs_dict, generator)
        result = {
            "action": bspline_action,
            "action_pred": bspline_action,
            "bspline_action": bspline_action,
        }
        if self.raw_action_concat:
            decoded = self._decode_bspline_prediction(bspline_action, num_actions=self.horizon)
            result["joint_action_pred"] = torch.cat([bspline_action, decoded], dim=-1)
            result["raw_action_pred"] = decoded
        return result

    def compute_loss(
        self,
        batch: Dict[str, torch.Tensor],
        return_info: bool = False,
    ):
        normalized_observation = self.normalizer.normalize(batch["obs"])
        normalized_action = self.normalizer["action"].normalize(
            batch["action"]
        )
        batch_size, horizon, action_dim = normalized_action.shape
        if horizon != self.horizon or action_dim != self.action_dim:
            raise ValueError(
                "Expected normalized B-spline training targets with shape "
                f"[B,{self.horizon},{self.action_dim}], got "
                f"{tuple(normalized_action.shape)}"
            )

        sliced_observation = dict_apply(
            normalized_observation,
            lambda tensor: tensor[:, : self.n_obs_steps].reshape(
                -1, *tensor.shape[2:]
            ),
        )
        observation_features = self.obs_encoder(sliced_observation)
        global_condition = observation_features.reshape(batch_size, -1)
        generated = self._generate_normalized_action(
            global_condition,
            samples_per_observation=self.gen_per_label,
        )

        drifting_target = normalized_action[..., : self.bspline_action_dim]

        total_loss = normalized_action.new_zeros(())
        diagnostics: dict[str, list[torch.Tensor]] = {}
        for timestep in range(horizon):
            timestep_loss, timestep_diagnostics = drift_loss(
                generated[:, :, timestep, :],
                drifting_target[:, timestep, :].unsqueeze(1),
                R_list=self.temperatures,
            )
            total_loss = total_loss + timestep_loss.mean()
            for key, value in timestep_diagnostics.items():
                diagnostics.setdefault(key, []).append(value)
        drifting_loss = total_loss / horizon
        mean_diagnostics = {
            key: torch.stack(values).mean().detach()
            for key, values in diagnostics.items()
        }
        mean_diagnostics["drift_loss"] = drifting_loss.detach()
        loss = drifting_loss
        if self.raw_action_concat:
            consistency_loss = self._decoded_consistency_loss(generated, normalized_action)
            weighted_loss = self.raw_action_loss_weight * consistency_loss
            loss = loss + weighted_loss
            mean_diagnostics.update({
                "raw_action_consistency_loss": consistency_loss.detach(),
                "raw_action_weighted_loss": weighted_loss.detach(),
            })
        if return_info:
            return loss, mean_diagnostics
        return loss
