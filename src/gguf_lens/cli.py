import argparse
import json
import sys
from .core import inspect_gguf, summarize


def main(argv=None):
    parser = argparse.ArgumentParser(prog="gguf-lens")
    sub = parser.add_subparsers(dest="command", required=True)
    inspect = sub.add_parser("inspect")
    inspect.add_argument("path")
    inspect.add_argument("--json", action="store_true")
    inspect.add_argument("--tensors", action="store_true", help="include every tensor in text output")
    args = parser.parse_args(argv)
    report = inspect_gguf(args.path)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(json.dumps(summarize(report), indent=2))
        if args.tensors:
            for tensor in report["tensors"]:
                print("{} {} {} bytes".format(tensor["name"], tensor["type"], tensor["estimated_bytes"]))
    return 0

if __name__ == "__main__":
    sys.exit(main())
