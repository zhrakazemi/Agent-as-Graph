"""Command-line entry point for model preparation and local replication."""

import argparse
import json
from pathlib import Path

from .encoder import model_files
from .experiment import run


def main() -> None:
    """Run the requested command with explicit paths and no automatic downloads."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    download = commands.add_parser("download", help="Fetch and verify pinned public model assets")
    evaluate = commands.add_parser("evaluate", help="Run local retrieval and write evidence files")
    for command in (download, evaluate):
        command.add_argument("--model", type=Path, default=Path("models/minilm"))
    evaluate.add_argument("--data", type=Path, default=Path("../data/LiveMCPBench-main"))
    evaluate.add_argument("--mapping", type=Path, default=Path("protocol/alignment.csv"))
    evaluate.add_argument("--out", type=Path, default=Path("runs/local"))
    evaluate.add_argument("--n", type=int, default=527, help="Candidate limit per corpus")
    args = parser.parse_args()
    if args.command == "download":
        model_files(args.model, download=True)
        print("Verified", args.model)
    else:
        print(json.dumps(run(args.data, args.mapping, args.model, args.out, args.n), indent=2))


if __name__ == "__main__":
    main()
