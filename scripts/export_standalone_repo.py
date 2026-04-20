"""Export the clean DF-SSGNO core project into a standalone directory."""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="Export clean_projects/dfssgno_core into a standalone folder.")
    parser.add_argument("--out", type=str, required=True, help="Destination directory for the standalone repo.")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Delete the destination first if it already exists.",
    )
    return parser.parse_args()


def main() -> None:
    """Copy the clean project into a standalone destination."""
    args = parse_args()
    project_root = Path(__file__).resolve().parents[1]
    destination_root = Path(args.out).expanduser().resolve()

    if destination_root.exists():
        if not args.force:
            raise FileExistsError(
                f"Destination already exists: {destination_root}. Use --force to overwrite it."
            )
        shutil.rmtree(destination_root)

    shutil.copytree(
        project_root,
        destination_root,
        ignore=shutil.ignore_patterns(
            "__pycache__",
            "*.pyc",
            "*.pyo",
            ".pytest_cache",
            ".mypy_cache",
            ".ruff_cache",
            "build",
            "dist",
            "*.egg-info",
        ),
    )
    print(f"Exported standalone clean project to: {destination_root}")


if __name__ == "__main__":
    main()