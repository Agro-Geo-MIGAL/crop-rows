"""Create a config file, or run the pipeline from one."""

from __future__ import annotations

import argparse
from pathlib import Path

from crop_rows.config import ConfigError, load_run_plan, write_template
from crop_rows.pipeline import run_plan


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="crop_rows")
    commands = parser.add_subparsers(dest="command", required=True)

    init = commands.add_parser("init-config", help="write a config file")
    init.add_argument("--path", required=True, help="where to write the config file")

    run = commands.add_parser("run", help="run every image listed by a config file")
    run.add_argument("--config", required=True, help="config file from init-config")

    args = parser.parse_args(argv)
    try:
        if args.command == "init-config":
            path = Path(args.path)
            write_template(path)
            print(f"Wrote {path}")
            return 0
        plan = load_run_plan(Path(args.config))
        results = run_plan(plan)
    except ConfigError as exc:
        print(f"Error: {exc}")
        return 2

    for result in results:
        score = result["S_M"]
        score_text = "none" if score is None else f"{score:.4f}"
        print(f"{result['image']}: accepted={result['accepted']} S_M={score_text}")
    accepted = sum(result["accepted"] for result in results)
    print(f"Accepted {accepted} of {len(results)} images. Output: {plan.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
