"""Train Drifting B-spline Policy on real Franka demonstrations."""

import hydra
from omegaconf import DictConfig, OmegaConf

from bspline_policy.workspace.train_drifting_bspline_image_workspace import (
    TrainDriftingBSplineImageWorkspace,
)


@hydra.main(version_base=None, config_path="configs", config_name="franka_bowl")
def main(cfg: DictConfig) -> None:
    OmegaConf.resolve(cfg)
    workspace = TrainDriftingBSplineImageWorkspace(cfg)
    workspace.run()


if __name__ == "__main__":
    main()
