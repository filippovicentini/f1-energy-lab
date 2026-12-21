"""Orchestrate the dataset build: catalog -> download -> process -> report."""

from __future__ import annotations

import json
import logging
import time
import traceback
from dataclasses import asdict
from pathlib import Path

from f1el import config
from f1el.data import catalog, openf1, process
from f1el.data.storage import SessionRef

log = logging.getLogger(__name__)


def catalog_path() -> Path:
    return config.data_dir() / "interim" / "catalog.json"


def load_or_build_catalog(
    seasons: list[int],
    session_names: list[str],
    circuits: list[str] | None,
    offline: bool = False,
) -> catalog.Catalog:
    """Build the catalog from the APIs, or reuse the cached one with ``offline``."""
    path = catalog_path()
    if offline:
        data = json.loads(path.read_text(encoding="utf-8"))
        refs = [SessionRef(**r) for r in data["sessions"]]
        refs = [
            r
            for r in refs
            if r.season in seasons
            and r.session_name in session_names
            and (not circuits or r.circuit in circuits)
        ]
        return catalog.Catalog(sessions=refs, issues=data["issues"])
    with openf1.make_client() as of, catalog.make_jolpica_client() as jp:
        cat = catalog.build_catalog(of, jp, seasons, session_names, circuits)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"sessions": [asdict(r) for r in cat.sessions], "issues": cat.issues}
    path.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    return cat


def download_all(refs: list[SessionRef], force: bool = False) -> dict[str, str]:
    """Download every session; returns {label: error} for failures (others succeed)."""
    errors: dict[str, str] = {}
    todo = [r for r in refs if force or not openf1.is_downloaded(r)]
    log.info(
        "download: %d sessions to fetch, %d already complete", len(todo), len(refs) - len(todo)
    )
    t0 = time.monotonic()
    with openf1.make_client() as client:
        for k, ref in enumerate(todo, 1):
            try:
                n = openf1.download_session(client, ref, force=force)
                elapsed = time.monotonic() - t0
                eta = elapsed / k * (len(todo) - k)
                log.info(
                    "[%d/%d] %s: %d files (%.0f min elapsed, ~%.0f min left)",
                    k, len(todo), ref.label(), n, elapsed / 60, eta / 60,
                )  # fmt: skip
            except Exception as exc:  # keep going; the report lists failures
                errors[ref.label()] = f"download: {exc!r}"
                log.error("%s: download failed: %r", ref.label(), exc)
    return errors


def process_all(refs: list[SessionRef], force: bool = False) -> dict[str, str]:
    errors: dict[str, str] = {}
    for k, ref in enumerate(refs, 1):
        if not openf1.is_downloaded(ref):
            errors[ref.label()] = "process: raw data not downloaded"
            continue
        if process.is_processed(ref) and not force:
            continue
        try:
            res = process.process_session(ref)
            process.save_session(ref, res)
            n_valid = int((res.laps["exclusion"] == "").sum())
            log.info("[%d/%d] %s: %d valid laps", k, len(refs), ref.label(), n_valid)
        except Exception as exc:
            errors[ref.label()] = f"process: {exc!r}"
            log.error("%s: processing failed\n%s", ref.label(), traceback.format_exc())
    return errors
