"""Run Python functions on an AMD GPU."""

import argparse

from .client import run_worker, send_to_worker


def parse_entry(value):
    filename, _, name = value.partition("::")
    return filename, name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("check", help="inspect the GPU host")
    run = commands.add_parser("run", help="run a function over SSH")
    for command in (check, run):
        command.add_argument("--host")
    run.add_argument("--image")
    run.add_argument("--device")
    run.add_argument("entry", metavar="file.py::function", type=parse_entry)

    args = parser.parse_args()
    if args.command == "check":
        return run_worker(args.host, "check").returncode
    return send_to_worker(*args.entry, host=args.host, image=args.image, device=args.device).returncode
