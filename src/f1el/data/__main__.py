"""CLI: ``python -m f1el.data build --season 2025 2026``.

Interrupt any time: rerunning resumes where it stopped (downloaded files and
processed sessions are skipped unless ``--force``).
"""

from __future__ import annotations

import argparse
import logging
import sys

from f1el import config
from f1el.config import REPO_ROOT
from f1el.data import build as b
from f1el.data import report

SESSION_NAMES = {"Q": "Qualifying", "R": "Race"}
STEPS = ["download", "process", "report"]


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m f1el.data", description=__doc__)
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="command", required=True)
    bp = sub.add_parser("build", help="build the dataset (catalog, download, process, report)")
    bp.add_argument("--season", type=int, nargs="+", help="default: configs/sessions.yaml")
    bp.add_argument("--session", nargs="+", choices=list(SESSION_NAMES), help="Q and/or R")
    bp.add_argument("--circuit", nargs="+", help="circuit slugs, e.g. albert_park monza")
    bp.add_argument("--step", nargs="+", choices=STEPS, default=STEPS)
    bp.add_argument("--force", action="store_true", help="redo steps already completed")
    bp.add_argument("--offline", action="store_true", help="reuse the cached catalog")
    bp.add_argument("--dry-run", action="store_true", help="only list the sessions")
    return p


def build(args: argparse.Namespace) -> int:
    cfg = config.load("sessions")
    seasons = args.season or cfg["seasons"]
    names = [SESSION_NAMES[s] for s in args.session] if args.session else cfg["sessions"]
    circuits = args.circuit or cfg.get("circuits") or None

    cat = b.load_or_build_catalog(seasons, names, circuits, offline=args.offline)
    print(f"{len(cat.sessions)} sessions in catalog")
    for issue in cat.issues:
        print(f"  note: {issue}")
    if args.dry_run:
        for r in cat.sessions:
            print(f"  {r.label():32s} {r.event_name} (session_key {r.session_key})")
        return 0

    errors: dict[str, str] = {}
    if "download" in args.step:
        errors |= b.download_all(cat.sessions, force=args.force)
    if "process" in args.step:
        errors |= b.process_all(cat.sessions, force=args.force)
    if "report" in args.step:
        out = REPO_ROOT / "reports" / "data"
        table = report.write_report(cat.sessions, errors, cat.issues, out)
        n_len = int(table["length_median_m"].notna().sum())
        print(
            f"report: {out / 'README.md'}\n"
            f"  valid laps {int(table['valid'].sum())}, "
            f"lap-length check {int(table['length_ok'].sum())}/{n_len} sessions, "
            f"errors {len(errors)}"
        )
    return 1 if errors else 0


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    if args.command == "build":
        return build(args)
    return 2  # pragma: no cover


if __name__ == "__main__":
    sys.exit(main())
