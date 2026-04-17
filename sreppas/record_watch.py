#!/usr/bin/env python3

import argparse
import importlib
import os
import re
import shutil
import subprocess
import sys
import time
from contextlib import suppress

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import soccer_twos
from soccer_twos.utils import get_agent_class


def resolve_binary(name: str) -> str:
    local_candidate = os.path.join(os.path.dirname(sys.executable), name)
    if os.path.exists(local_candidate) and os.access(local_candidate, os.X_OK):
        return local_candidate
    path_candidate = shutil.which(name)
    if path_candidate:
        return path_candidate
    raise RuntimeError(f"{name} is not installed or not on PATH.")


def find_free_display(start: int = 90, stop: int = 140) -> str:
    for display_num in range(start, stop):
        lock_path = f"/tmp/.X{display_num}-lock"
        socket_path = f"/tmp/.X11-unix/X{display_num}"
        if not os.path.exists(lock_path) and not os.path.exists(socket_path):
            return f":{display_num}"
    raise RuntimeError("No free X display found in the configured range.")


def wait_for_x(display: str, timeout_s: float = 10.0) -> None:
    deadline = time.time() + timeout_s
    socket_path = f"/tmp/.X11-unix/X{display.lstrip(':')}"
    while time.time() < deadline:
        if os.path.exists(socket_path):
            return
        time.sleep(0.1)
    raise RuntimeError(f"Xvfb did not come up on display {display} within {timeout_s} seconds.")


def terminate_process(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
        with suppress(subprocess.TimeoutExpired):
            proc.wait(timeout=5)


def find_window_id(xwininfo_bin: str, env: dict, title: str = "SoccerTwos", timeout_s: float = 20.0) -> str:
    pattern = re.compile(rf"(0x[0-9a-f]+)\s+\"{re.escape(title)}\"")
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        proc = subprocess.run(
            [xwininfo_bin, "-root", "-tree"],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            check=True,
        )
        matches = pattern.findall(proc.stdout)
        if matches:
            return matches[-1]
        time.sleep(0.25)
    raise RuntimeError(f"Could not find the Unity window titled {title!r}.")


def import_modules(args: argparse.Namespace):
    if args.agent:
        blue_module = importlib.import_module(args.agent)
        orange_module = blue_module
    else:
        blue_module = importlib.import_module(args.agent1)
        orange_module = importlib.import_module(args.agent2)
    return blue_module, orange_module


def main() -> int:
    parser = argparse.ArgumentParser(description="Record a Soccer-Twos rollout to MP4.")
    agent_group = parser.add_mutually_exclusive_group(required=False)
    agent_group.add_argument("-m", "--agent", default="sreppas", help="Self-play agent module")
    agent_group.add_argument("--versus", action="store_true", help="Use separate modules for blue and orange teams")
    parser.add_argument("-m1", "--agent1", help="Blue team agent module when using --versus")
    parser.add_argument("-m2", "--agent2", help="Orange team agent module when using --versus")
    parser.add_argument("-o", "--output", default="videos/sreppas_watch_500.mp4", help="Output MP4 path")
    parser.add_argument("--duration", type=float, default=30.0, help="Recording duration in seconds")
    parser.add_argument("--fps", type=int, default=30, help="Capture and output frames per second")
    parser.add_argument("--width", type=int, default=1280, help="Virtual screen width")
    parser.add_argument("--height", type=int, default=720, help="Virtual screen height")
    parser.add_argument("--display", default=None, help="Explicit X display number, e.g. :99")
    parser.add_argument("--base-port", type=int, default=8610, help="ML-Agents base port")
    parser.add_argument("--worker-id", type=int, default=0, help="ML-Agents worker id")
    parser.add_argument("--startup-delay", type=float, default=5.0, help="Seconds to wait before capturing")
    parser.add_argument("--time-scale", type=float, default=1.0, help="Unity simulation speed; 1.0 avoids dropping motion")
    parser.add_argument("--quality-level", type=int, default=5, help="Unity render quality level")
    parser.add_argument("--quality", type=int, default=18, help="libx264 CRF value; lower is higher quality")
    parser.add_argument("--preset", default="veryfast", help="libx264 preset")
    args = parser.parse_args()

    if args.versus:
        if not args.agent1 or not args.agent2:
            parser.error("--versus requires both --agent1 and --agent2")
    elif args.agent1 or args.agent2:
        parser.error("--agent1/--agent2 require --versus")

    xvfb_bin = resolve_binary("Xvfb")
    import_bin = resolve_binary("import")
    ffmpeg_bin = resolve_binary("ffmpeg")
    xwininfo_bin = resolve_binary("xwininfo")

    output_path = os.path.abspath(args.output)
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    display = args.display or find_free_display()
    env_vars = os.environ.copy()
    env_vars["DISPLAY"] = display

    xvfb_proc = subprocess.Popen(
        [xvfb_bin, display, "-screen", "0", f"{args.width}x{args.height}x24"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        env=env_vars,
    )

    env = None
    ffmpeg_proc = None
    try:
        wait_for_x(display)
        os.environ["DISPLAY"] = display

        blue_module, orange_module = import_modules(args)
        env = soccer_twos.make(
            render=True,
            base_port=args.base_port,
            worker_id=args.worker_id,
            time_scale=args.time_scale,
            quality_level=args.quality_level,
        )
        blue_agent = get_agent_class(blue_module)(env)
        orange_agent = get_agent_class(orange_module)(env)

        obs = env.reset()
        time.sleep(args.startup_delay)
        window_id = find_window_id(xwininfo_bin, env_vars, title="SoccerTwos")

        ffmpeg_proc = subprocess.Popen(
            [
                ffmpeg_bin,
                "-y",
                "-f",
                "image2pipe",
                "-vcodec",
                "png",
                "-framerate",
                str(args.fps),
                "-i",
                "-",
                "-an",
                "-vf",
                f"scale={args.width}:{args.height}:flags=neighbor",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-preset",
                args.preset,
                "-crf",
                str(args.quality),
                output_path,
            ],
            stdin=subprocess.PIPE,
            env=env_vars,
        )

        frame_period = 1.0 / args.fps
        deadline = time.time() + args.duration
        while time.time() < deadline:
            step_start = time.time()

            blue_actions = blue_agent.act({0: obs[0], 1: obs[1]})
            orange_actions = orange_agent.act({0: obs[2], 1: obs[3]})
            obs, reward, done, info = env.step(
                {
                    0: blue_actions[0],
                    1: blue_actions[1],
                    2: orange_actions[0],
                    3: orange_actions[1],
                }
            )
            if done["__all__"]:
                obs = env.reset()

            capture = subprocess.run(
                [import_bin, "-silent", "-window", window_id, "png:-"],
                env=env_vars,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                check=True,
            )
            assert ffmpeg_proc.stdin is not None
            ffmpeg_proc.stdin.write(capture.stdout)
            ffmpeg_proc.stdin.flush()

            elapsed = time.time() - step_start
            if elapsed < frame_period:
                time.sleep(frame_period - elapsed)

        if ffmpeg_proc.stdin is not None:
            ffmpeg_proc.stdin.close()
        ffmpeg_proc.wait(timeout=max(15, int(args.duration)))
        return 0
    finally:
        if env is not None:
            with suppress(Exception):
                env.close()
        if ffmpeg_proc is not None and ffmpeg_proc.poll() is None:
            if ffmpeg_proc.stdin is not None and not ffmpeg_proc.stdin.closed:
                with suppress(BrokenPipeError):
                    ffmpeg_proc.stdin.close()
            terminate_process(ffmpeg_proc)
        terminate_process(xvfb_proc)


if __name__ == "__main__":
    raise SystemExit(main())
