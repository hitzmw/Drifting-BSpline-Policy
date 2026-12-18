# Drifting B-Spline Policy

Real-robot training and deployment for [Franka Bowl](configs/franka_bowl.yaml) and [Wipe BB](configs/wipe_bb.yaml).

[![Drifting B-Spline Policy overview](paper_figures/fig1_intro_design_space.png)](paper_figures/fig1_intro_design_space.pdf)

## Install

Use Python 3.11 on Linux and run commands from the repository root.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install --no-deps robomimic==0.2.0
```

## Train

Provide your own Zarr demonstrations with cumulative `meta/episode_ends`. Both tasks use `data/D455_color` and `data/D405_color` (side and wrist RGB, 128×128, uint8), `data/ee_pose` (xyz and roll, pitch, yaw) and `data/control`.

| Task | Additional observation | Control target |
| --- | --- | --- |
| `franka_bowl` | `data/gripper_position` | 7 absolute joint angles and a gripper command |
| `wipe_bb` | `data/joint_positions` | 7 absolute joint angles |

```bash
task=franka_bowl  # or wipe_bb
run=data/outputs/${task}
python train.py --config-name="${task}" task.dataset.zarr_path=/path/to/demos.zarr \
  hydra.run.dir="${run}"
```

## Deploy

Export a trusted training checkpoint and check inference locally with synthetic inputs.

```bash
python deploy.py export --checkpoint "${run}/checkpoints/latest.ckpt" --output "${run}/policy.pt"
python deploy.py check --weights "${run}/policy.pt" --device cpu
```

[FrankaPolicy](bspline_policy/deployment/franka.py) takes two consecutive RGB and robot observations at 20 Hz and returns eight targets. The [rollout loop](bspline_policy/deployment/rollout.py) refreshes observations at each tick. It defaults to read-only operation.

```bash
python deploy.py rollout --weights "${run}/policy.pt" --task "${task}" \
  --robot my_controller:connect --steps 100
```

Replace `my_controller:connect` with your site's controller factory. Its `get_observation()` returns the fields above without the `data/` prefix. For direct Linux camera capture, pass `--cameras SIDE_SERIAL WRIST_SERIAL`. For a separate inference process, run `python deploy.py serve --weights "${run}/policy.pt" --port 5555` and replace `--weights ...` in the rollout command with `--port 5555` on the same host.

Execution requires `--execute --limits limits.json`, measured `joint_positions`, a local monotonic acquisition `timestamp`, and controller methods `command_joint_position(target)` and `stop()`. Supply seven values in radians for each JSON field `minimum`, `maximum` and `max_step`. Verify camera alignment, joint order, gripper mapping and controller watchdogs on your hardware. The Bowl gripper command is normalized to [−1, 1].

## Acknowledgments and licenses

Built on [B-spline Policy](https://github.com/B-spline-policy/bspline-policy), [Diffusion Policy](https://github.com/real-stanford/diffusion_policy) and [Drifting Policy](https://github.com/phamtrongthang123/drifting_policy).

[License](LICENSE) · [Diffusion Policy](diffusion_policy/LICENSE) · [Drifting Policy](bspline_policy/model/drifting/LICENSE) · [robomimic](licenses/Robomimic.txt)
