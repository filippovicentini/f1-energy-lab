"""Phase 3 CLI.

    python -m f1el.models prepare               # token cache (~2 min)
    python -m f1el.models train --name base     # GPU recommended
    python -m f1el.models evaluate --name base  # writes reports/phase3/
    python -m f1el.models all --name base       # the three in a row

``--small`` trains a tiny model (CPU smoke run); ``--limit N`` caps laps per split.
"""

from __future__ import annotations

import argparse
import json
import logging
from typing import Any

import numpy as np
import pandas as pd

from f1el import config
from f1el.config import REPO_ROOT
from f1el.models import dataset as ds
from f1el.models import evaluate as ev
from f1el.models.train import RUNS, load_model, train
from f1el.viz import figures as fg
from f1el.viz import phase3 as f3

log = logging.getLogger(__name__)
OUT = REPO_ROOT / "reports" / "phase3"
SMALL = {
    "model": {"d_model": 64, "n_heads": 4, "enc_layers": 2, "dec_layers": 1},
    "train": {"epochs": 3, "warmup_steps": 50},
}


def _denorm(values: np.ndarray, circuit: str, channel: str) -> np.ndarray:
    stats = json.loads((ds.cache_dir() / "stats.json").read_text(encoding="utf-8"))
    chans = stats["channels"]
    k = chans.index(channel)
    v = values[..., k]
    if channel in stats["circuits"][circuit]:
        s = stats["circuits"][circuit][channel]
        return v * s["std"] + s["mean"]
    return v * float(config.load("model")["data"]["scaled_channels"][channel])


def _lap_title(r: pd.Series) -> str:
    return f"{r['circuit']} {r['season']} {r['session']}, {r['driver']} lap {int(r['lap_number'])}"


def run_evaluate(name: str, limit: int | None, device: str | None) -> dict[str, Any]:
    model, cfg = load_model(RUNS / name / "best.pt", device)
    data = ds.TokenData.load()
    rng = np.random.default_rng(0)
    out = OUT / name
    figs = out / "figures"
    out.mkdir(parents=True, exist_ok=True)
    kw: dict[str, Any] = {"device": device}

    def take(split: str, n: int | None) -> np.ndarray:
        idx = data.indices(split)
        return np.sort(rng.permutation(idx)[:n]) if n and len(idx) > n else idx

    test = take("test", limit)
    report: dict[str, Any] = {"name": name, "test_laps": len(test)}
    hist = json.loads((RUNS / name / "metrics.json").read_text(encoding="utf-8"))
    report["training"] = {k: hist[k] for k in ("params", "device", "amp", "best_val", "seconds")}
    report["training"]["epochs"] = len(hist["history"])
    fg.save(f3.loss_curves(hist["history"], f"Training loss ({name})"), figs, "loss")

    # reconstruction ----------------------------------------------------------
    log.info("reconstruction on %d test laps", len(test))
    err = ev.reconstruction(model, data, test, cfg, **kw)
    summ = ev.reconstruction_summary(err)
    summ.to_csv(out / "reconstruction.csv", float_format="%.5f")
    report["reconstruction"] = summ.round(5).to_dict(orient="index")
    chans = ds.channels()
    fg.save(
        f3.error_bars(summ, [*chans, "all"], "Reconstruction error by channel, test circuits"),
        figs,
        "recon_channels",
    )
    fg.save(
        f3.error_bars(summ, ds.SEG_NAMES, "Reconstruction error by segment type, test circuits"),
        figs,
        "recon_segments",
    )
    # one example lap: the fastest dry test qualifying lap
    meta = data.laps.iloc[test]
    q = meta[(meta["session"] == "Q") & meta["use"]]
    ex = int(q.sort_values("lap_duration").index[0]) if len(q) else int(test[0])
    v, f, _ = data.lap(ex)
    m = ev._masks(data, np.array([ex]), cfg)[0]
    rec, _, _ = ev.predict(model, data, np.array([ex]), [m], **kw)
    r = data.laps.iloc[ex]
    p = v.shape[1]
    dist = np.arange(len(f) * p) * 10.0
    flat = lambda a: _denorm(a.reshape(-1, a.shape[-1]), r["circuit"], "speed")  # noqa: E731
    fg.save(
        f3.reconstruction_example(
            dist,
            flat(v),
            {"model": flat(rec[0]), "interp": flat(ev.linear_interp(v, m))},
            m,
            f"Speed reconstruction, {_lap_title(r)}",
            "speed (km/h)",
        ),
        figs,
        "recon_example",
    )

    # anomaly -----------------------------------------------------------------
    unseen = np.sort(np.r_[test, take("val", limit)])
    log.info("anomaly scores on %d unseen laps", len(unseen))
    sm, si = ev.token_scores(model, data, unseen, int(cfg["eval"]["anomaly_passes"]), **kw)
    lm = np.array([ev.lap_score(s) for s in sm])
    li = np.array([ev.lap_score(s) for s in si])
    um = data.laps.iloc[unseen].reset_index(drop=True)
    report["anomaly"] = ev.anomaly_auc(um, lm, li)
    um = um.assign(
        score_model=lm, score_interp=li, worst_frac=[float(np.argmax(s) / len(s)) for s in sm]
    )
    cols = [
        "circuit",
        "season",
        "session",
        "driver",
        "lap_number",
        "score_model",
        "score_interp",
        "worst_frac",
        "yellow_flag",
        "deleted",
        "use",
    ]
    top = um.sort_values("score_model", ascending=False)
    top[cols].head(50).to_csv(out / "anomalies_top50.csv", index=False, float_format="%.4f")
    for k, (j, row) in enumerate(top.head(4).iterrows()):
        i = int(unseen[j])
        v, f, _ = data.lap(i)
        flat_v = v.reshape(-1, v.shape[-1])
        fg.save(
            f3.anomaly_example(
                np.arange(len(flat_v)) * 10.0,
                _denorm(flat_v, row["circuit"], "speed"),
                _denorm(flat_v, row["circuit"], "throttle"),
                sm[j],
                f"Anomaly #{k + 1}: {_lap_title(row)} (score {row['score_model']:.2f})",
            ),
            figs,
            f"anomaly_{k + 1}",
        )

    # probing -------------------------------------------------------------------
    tr = take("train", 12000)
    log.info("probing: %d train laps, %d test laps", len(tr), len(test))
    emb_tr, emb_te = ev.embeddings(model, data, tr, **kw), ev.embeddings(model, data, test, **kw)
    raw_tr, raw_te = ev.raw_features(data, tr), ev.raw_features(data, test)
    mtr = data.laps.iloc[tr].reset_index(drop=True)
    mte = data.laps.iloc[test].reset_index(drop=True)
    probe = ev.probing(emb_tr, raw_tr, mtr, emb_te, raw_te, mte)
    # forecast: will the next straight clip?
    ftr, fte = take("train", 3000), take("test", 2000)
    xm_tr, xr_tr, y_tr, _ = ev.forecast_features(model, data, ftr, **kw)
    xm_te, xr_te, y_te, _ = ev.forecast_features(model, data, fte, **kw)
    if len(np.unique(y_tr)) == 2 and len(np.unique(y_te)) == 2:
        for feats, (a, b) in (("embedding", (xm_tr, xm_te)), ("raw", (xr_tr, xr_te))):
            probe.loc[len(probe)] = {
                "target": "next straight clips",
                "features": feats,
            } | ev._probe("classification", a, y_tr, b, y_te)
    probe.to_csv(out / "probing.csv", index=False, float_format="%.4f")
    report["probing"] = probe.round(4).to_dict(orient="records")
    fg.save(f3.probing_bars(probe, "Linear probes on test circuits"), figs, "probing")

    # similar laps ----------------------------------------------------------------
    k = int(cfg["eval"]["knn"])
    report["similarity"] = {
        f"precision@{k}_same_driver": {
            "embedding": ev.knn_precision(emb_te, mte, k),
            "raw": ev.knn_precision(raw_te, mte, k),
        }
    }
    (out / "metrics.json").write_text(json.dumps(report, indent=1, default=float), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m f1el.models",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("step", choices=["prepare", "train", "evaluate", "all"])
    ap.add_argument("--name", default="base", help="run name (runs/phase3/<name>)")
    ap.add_argument("--small", action="store_true", help="tiny model, 3 epochs (smoke run)")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--limit", type=int, help="laps per split (smoke runs)")
    ap.add_argument("--device", help="cuda or cpu (default: cuda if available)")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    for noisy in ("kaleido", "choreographer"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    if args.step in ("prepare", "all"):
        ds.build()
    if args.step in ("train", "all"):
        over: dict[str, Any] = (
            json.loads(json.dumps(SMALL)) if args.small else {"model": {}, "train": {}}
        )
        if args.epochs:
            over["train"]["epochs"] = args.epochs
        m = train(args.name, over, limit=args.limit, device=args.device)
        n_ep = len(m["history"])
        print(f"train: best val {m['best_val']:.4f} after {n_ep} epochs, {m['seconds']:.0f} s")
    if args.step in ("evaluate", "all"):
        rep = run_evaluate(args.name, args.limit, args.device)
        rc = rep["reconstruction"]
        print(
            "evaluate: test MSE model {:.4f}, interpolation {:.4f}, "
            "mean profile {:.4f} -> {}".format(
                rc["model"]["all"], rc["interp"]["all"], rc["mean"]["all"], OUT / args.name
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
