"""Safe connectivity/observation smoke test for the reused PiP session tool."""

from __future__ import annotations

import argparse
from pathlib import Path

from resilient_cua.pip_session import PipDesktopEnvironment


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=("local", "coordinator"),
        default="local",
        help="local=current desktop; coordinator=real isolated PiP child session",
    )
    parser.add_argument(
        "--with-ui-tree",
        action="store_true",
        help="also capture Windows UI Automation structure",
    )
    args = parser.parse_args()

    env = PipDesktopEnvironment(mode=args.mode, with_ui_tree=args.with_ui_tree)
    try:
        pong = env.ping()
        print(f"RPC ready: pid={pong.get('pid')} mode={args.mode}")
        try:
            observation = env.observe()
        except RuntimeError as exc:
            print(f"Observation unavailable: {exc}")
            print("The RPC transport works, but this terminal has no capturable interactive desktop.")
            return 2
        print(f"Screenshot: {Path(observation.metadata['screenshot_path'])}")
        print(f"Desktop size: {observation.screenshot.shape[1]}x{observation.screenshot.shape[0]}")
        print(f"UIA controls: {len(observation.dom)}")
        print(f"Isolated child session: {observation.metadata['isolated']}")
        return 0
    finally:
        env.close()


if __name__ == "__main__":
    raise SystemExit(main())
