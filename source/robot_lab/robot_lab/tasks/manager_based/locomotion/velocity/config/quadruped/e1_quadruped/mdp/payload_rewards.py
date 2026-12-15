import torch

from isaaclab.managers import SceneEntityCfg


def base_pitch_l2(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    asset = env.scene[asset_cfg.name]

    gravity_b = asset.data.projected_gravity_b.torch

    return torch.square(gravity_b[:, 0])