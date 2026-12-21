"""Generate a CycloneDX 1.5 JSON SBOM from uv.lock using only the Python standard library.

uv run python -m belegt.sbom
uv run python -m belegt.sbom --output sbom.cdx.json
"""

import argparse
import json
import tomllib
from collections.abc import Sequence
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
LOCK_FILE = ROOT / "uv.lock"


def _sha256_hashes(pkg: dict[str, Any]) -> list[dict[str, str]]:
    hashes: list[str] = []
    sdist = pkg.get("sdist")
    if isinstance(sdist, dict) and isinstance(sdist.get("hash"), str):
        hashes.append(sdist["hash"])
    if not hashes:
        for wheel in pkg.get("wheels", []):
            if isinstance(wheel, dict) and isinstance(wheel.get("hash"), str):
                hashes.append(wheel["hash"])
                break
    return [
        {"alg": "SHA-256", "content": h.removeprefix("sha256:")}
        for h in hashes
        if h.startswith("sha256:")
    ]


def build_sbom(lock_path: Path = LOCK_FILE) -> dict[str, Any]:
    """Turn uv.lock into a deterministic CycloneDX 1.5 JSON dictionary."""
    data = tomllib.loads(lock_path.read_text(encoding="utf-8"))
    app_version = "0.0.0"
    components: list[dict[str, Any]] = []

    for pkg in data.get("package", []):
        name = pkg["name"]
        version = pkg["version"]
        if "editable" in pkg.get("source", {}):
            if name == "belegt":
                app_version = version
            continue
        components.append(
            {
                "type": "library",
                "name": name,
                "version": version,
                "purl": f"pkg:pypi/{name}@{version}",
                "hashes": _sha256_hashes(pkg),
            }
        )

    components.sort(key=lambda c: (c["name"], c["version"]))
    return {
        "bomFormat": "CycloneDX",
        "specVersion": "1.5",
        "version": 1,
        "metadata": {
            "component": {
                "type": "application",
                "name": "belegt",
                "version": app_version,
            }
        },
        "components": components,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m belegt.sbom",
        description="Write a CycloneDX 1.5 JSON SBOM for every locked package in uv.lock.",
    )
    parser.add_argument(
        "--lock-file",
        type=Path,
        default=LOCK_FILE,
        help="Path to uv.lock (defaults to the repository uv.lock).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional file path to write the SBOM JSON (prints to stdout if omitted).",
    )
    args = parser.parse_args(argv)
    payload = json.dumps(build_sbom(args.lock_file), indent=2) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8")
    else:
        print(payload, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
