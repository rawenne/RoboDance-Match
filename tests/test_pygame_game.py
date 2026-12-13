"""Test: play the game with the keyboard (no webcam)."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from game import RoboDanceGame  # noqa: E402


def main() -> int:
    print("Launching Pygame standalone preview (keyboard controls)...")
    print("  SPACE/ENTER : Start / Match current pose (96%)")
    print("  G           : Simulate Good (72%)")
    print("  M           : Simulate Miss (-1 life)")
    print("  1 / 2 / 3   : Jump to Level 1, 2, or 3")
    print("  ESC         : Quit")

    game = RoboDanceGame(webcam_mode=False)
    try:
        while game.handle_events():
            dt = game.tick()
            game.update(dt)
            game.render()
    finally:
        game.close()
        print("Pygame closed cleanly.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
