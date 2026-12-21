"""uv run python -m belegt.ingest <pack> [--fresh]

Downloads what is missing into data/<pack>/raw/, splits it and writes the passages.
--fresh downloads everything again.
"""

import argparse

from . import ingest

parser = argparse.ArgumentParser(prog="python -m belegt.ingest")
parser.add_argument("pack", help="the folder name in packs/, e.g. eu-recht")
parser.add_argument("--fresh", action="store_true", help="download again, even if present")
args = parser.parse_args()
for line in ingest(args.pack, fresh=args.fresh):
    print(line)
