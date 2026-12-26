"""Export, check and deploy a Franka Drifting B-Spline Policy."""

import argparse
from contextlib import ExitStack
from importlib import import_module
import json
from pathlib import Path
from types import SimpleNamespace

from bspline_policy.deployment.franka import ACTION_DIMS, FrankaPolicy, export_policy
from bspline_policy.deployment.rollout import JointLimits, run_episode
from bspline_policy.deployment.transport import PolicyClient, serve


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    export = commands.add_parser("export", help="Read a trusted local training checkpoint")
    export.add_argument("--checkpoint", required=True)
    export.add_argument("--output", required=True)
    for name in ("check", "serve", "rollout"):
        command = commands.add_parser(name)
        command.add_argument("--device", default="cpu" if name == "check" else "cuda:0")
        if name == "rollout":
            source = command.add_mutually_exclusive_group(required=True)
            source.add_argument("--weights")
            source.add_argument("--port", type=int)
            command.add_argument("--task", choices=ACTION_DIMS, required=True)
            command.add_argument("--robot", required=True, help="Local module:factory for the robot")
            command.add_argument("--steps", type=int, required=True)
            command.add_argument("--color-order", choices=("rgb", "bgr"), default="rgb")
            command.add_argument("--cameras", nargs=2, metavar=("SIDE_SERIAL", "WRIST_SERIAL"))
            command.add_argument("--mode", choices=("async", "chunk"), default="async")
            command.add_argument("--lead-ms", type=float, default=60,
                                 help="Fixed lead time for spline requests in ms (default 60)")
            command.add_argument("--execute", action="store_true")
            command.add_argument("--limits", type=Path, help="Site joint limits in JSON")
        else:
            command.add_argument("--weights", required=True)
            if name == "check":
                command.add_argument("--steps", type=int, default=0,
                                     help="Run the async loop with synthetic frames and no hardware")
            if name == "serve":
                command.add_argument("--port", type=int, default=5555)
    args = parser.parse_args()
    if args.command == "export":
        export_policy(args.checkpoint, args.output)
        return

    with ExitStack() as stack:
        if args.weights:
            policy = FrankaPolicy(args.weights, args.device, getattr(args, "color_order", "rgb"))
            print(f"{policy.task} action shape {policy.check()}")
        else:
            policy = PolicyClient(args.task, args.port, args.color_order)
        if args.command == "check" and args.steps:
            reader = SimpleNamespace(get_observation=policy.example_frame)
            count = run_episode(policy, reader, args.steps)
            print(f"Checked {count} targets without hardware")
        elif args.command == "serve":
            serve(policy, args.port)
        elif args.command == "rollout":
            if args.task != policy.task:
                parser.error("Task does not match policy")
            if args.execute and not args.limits:
                parser.error("--execute requires --limits")
            limits = JointLimits(**json.loads(args.limits.read_text())) if args.limits else None
            cameras = None
            if args.cameras:
                from bspline_policy.deployment.cameras import Camera

                if len(set(args.cameras)) != 2 or args.color_order != "rgb":
                    parser.error("--cameras requires distinct serials and RGB preprocessing")
                cameras = [stack.enter_context(Camera(serial)) for serial in args.cameras]
            module, factory = args.robot.split(":", 1)
            robot = getattr(import_module(module), factory)()
            if hasattr(robot, "close"):
                stack.callback(robot.close)
            count = run_episode(
                policy, robot, args.steps, execute=args.execute, limits=limits, cameras=cameras,
                mode=args.mode, lead_ms=args.lead_ms,
            )
            print(f"Processed {count} targets, execution enabled={args.execute}")


if __name__ == "__main__":
    main()
