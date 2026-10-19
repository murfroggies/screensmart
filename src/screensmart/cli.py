"""Command line: `screensmart <command> [--dataset real|demo]` (or `python -m screensmart`)."""
from __future__ import annotations

import argparse
import time

from . import config
from .utils import log, setup_logging


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="screensmart", description=__doc__)
    ap.add_argument("command", choices=["demo-data", "collect", "build", "train", "analyze", "all", "card"])
    ap.add_argument("--dataset", choices=["real", "demo"], default=None,
                    help="default: real if data/real/raw/boxoffice* exists, else demo")
    ap.add_argument("--sources", default="wikipedia,tmdb,omdb,youtube,reddit,trends",
                    help="collect: comma-separated sources")
    ap.add_argument("--limit", type=int, default=None, help="collect: at most N new films per source")
    ap.add_argument("--trials", type=int, default=config.OPTUNA_TRIALS, help="Optuna trials per model")
    ap.add_argument("--skip", default="", help="analyze: comma-separated parts to skip (buzz,causal,fairness)")
    a = ap.parse_args(argv)

    setup_logging()
    config.load_env()
    dataset = a.dataset or ("demo" if a.command == "demo-data" else None)
    paths = config.get_paths(dataset)
    log.info("dataset: %s%s", paths.dataset, " (synthetic demo)" if paths.is_demo else "")
    t0 = time.time()

    if a.command == "demo-data":
        from . import synthetic
        synthetic.generate(config.get_paths("demo"))
    elif a.command == "collect":
        from .acquire.boxoffice import load_films, study_films
        from .acquire.sources import COLLECTORS
        if paths.is_demo:
            raise SystemExit("collect runs on real data: put your Box Office Mojo export in data/real/raw/ first")
        processed = paths.processed / "films.parquet"
        if processed.exists():  # after `build`: only films that survived the exclusions
            import pandas as pd
            films = study_films(pd.read_parquet(processed))[["film_id", "title", "release_date"]]
        else:
            films = study_films(load_films(paths.raw))
        films.to_csv(paths.interim / "film_list.csv", index=False)
        for s in a.sources.split(","):
            COLLECTORS[s.strip()](films, paths, limit=a.limit)
    else:
        from . import pipeline
        skip = tuple(s for s in a.skip.split(",") if s)
        if a.command in ("build", "all"):
            pipeline.build(paths)
        if a.command in ("train", "all"):
            pipeline.train(paths, n_trials=a.trials)
        if a.command in ("analyze", "all"):
            pipeline.analyze(paths, n_trials=a.trials, skip=skip)
        if a.command == "card":
            from .model_card import write_model_card
            print(write_model_card(paths))
    log.info("done in %.0fs", time.time() - t0)


if __name__ == "__main__":
    main()
