"""Command line: `screensmart <command> [--dataset real|demo]` (or `python -m screensmart`)."""
from __future__ import annotations

import argparse
import time

from . import config
from .utils import log, setup_logging


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="screensmart", description=__doc__)
    ap.add_argument("command", choices=["demo-data", "import-tmdb", "collect", "build", "train", "analyze", "all", "card", "bundle", "early"])
    ap.add_argument("--dataset", choices=["real", "demo"], default=None,
                    help="default: real if data/real/raw/boxoffice* exists, else demo")
    ap.add_argument("--sources", default="wikipedia,tmdb,omdb,youtube,reddit,trends",
                    help="collect: comma-separated sources")
    ap.add_argument("--limit", type=int, default=None, help="collect: at most N new films per source")
    ap.add_argument("--trials", type=int, default=config.OPTUNA_TRIALS, help="Optuna trials per model")
    ap.add_argument("--skip", default="", help="analyze: comma-separated parts to skip (buzz,causal,fairness,shap)")
    ap.add_argument("--tmdb-details", help="import-tmdb: path to tmdb_details.csv")
    ap.add_argument("--films-table", help="import-tmdb: path to boxoffice_films_2018_2024.csv")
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
    elif a.command == "import-tmdb":
        from .acquire.import_tmdb import import_tmdb_details
        if not (a.tmdb_details and a.films_table):
            raise SystemExit("import-tmdb needs --tmdb-details and --films-table")
        import_tmdb_details(a.tmdb_details, a.films_table, paths)
    elif a.command == "collect":
        from .acquire.boxoffice import load_films, study_films
        from .acquire.sources import COLLECTORS
        if paths.is_demo:
            raise SystemExit("collect runs on real data: put your Box Office Mojo export in data/real/raw/ first")
        processed = paths.processed / "films.parquet"
        everything = load_films(paths.raw)[["film_id", "title", "release_date"]]
        if processed.exists():  # after `build`: fetch only films that survived the exclusions, but keep
            import pandas as pd  # every cached film in the raw CSVs so the exclusion rules still see them
            everything["_fetch"] = everything["film_id"].isin(set(pd.read_parquet(processed)["film_id"]))
        study = study_films(everything)
        study.drop(columns="_fetch", errors="ignore").to_csv(paths.interim / "film_list.csv", index=False)
        for s in a.sources.split(","):
            s = s.strip()
            # Star power and franchise history look back at earlier films, so TMDb covers every
            # year. The pre-release signals are only needed for the study window.
            films = everything if s == "tmdb" else study
            # Quota-limited sources take days: a random order keeps a partial pull from covering
            # only the oldest films, which would tie missing data to release year.
            if s in ("youtube", "trends"):
                films = films.sample(frac=1, random_state=config.SEED)
            COLLECTORS[s](films, paths, limit=a.limit)
    elif a.command == "early":
        from .early import run
        print(run(paths, a.trials).round(3).to_string(index=False))
    elif a.command == "bundle":
        from .deploy import make_bundle
        if paths.is_demo:
            raise SystemExit("bundle packages the real results for the hosted dashboard: use --dataset real")
        make_bundle(paths)
    else:
        from . import pipeline
        skip =tuple(s for s in a.skip.split(",") if s)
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
