from __future__ import annotations

import argparse
import json
import time

from retrain_loop.config import load_params, paths
from retrain_loop.data import prepare
from retrain_loop.features import load_features


def _print(obj: object) -> None:
    print(json.dumps(obj, indent=2, ensure_ascii=False, default=str))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="retrain-loop")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("prepare", help="découpe les données et simule les lots de production")
    sub.add_parser("bootstrap", help="enregistre le modèle du P8 comme champion v1")
    cycle = sub.add_parser("cycle", help="exécute un cycle mensuel")
    cycle.add_argument("--month", type=int, required=True)
    run = sub.add_parser("run", help="réinitialise puis exécute tous les cycles")
    run.add_argument("--months", type=int, default=None)
    sub.add_parser("report", help="génère l'historique et les graphiques")
    sub.add_parser("rollback", help="restaure la version précédente du champion")
    sub.add_parser("status", help="affiche le registre et l'état")
    args = parser.parse_args(argv)

    p, params = paths(), load_params()
    if args.command == "prepare":
        _print(prepare(p, params, load_features(p.champion_v1 / "model_meta.json")))
        return 0

    from retrain_loop.cycle import Loop, reset

    if args.command == "run":
        reset(p)
        loop = Loop(p, params)
        loop.bootstrap()
        for month in range(1, (args.months or params["split"]["n_batches"]) + 1):
            start = time.perf_counter()
            res = loop.run_cycle(month)
            print(
                f"mois {month}: réentraînement={res['decision']['retrain']} "
                f"promu={res.get('retraining', {}).get('promoted', False)} "
                f"champion=v{res['champion_version_after']} "
                f"({time.perf_counter() - start:.0f} s)",
                flush=True,
            )
        from retrain_loop.report import build

        print(build(p).to_string(index=False))
        return 0

    loop = Loop(p, params)
    if args.command == "bootstrap":
        _print(loop.bootstrap())
    elif args.command == "cycle":
        _print(loop.run_cycle(args.month))
    elif args.command == "report":
        from retrain_loop.report import build

        print(build(p).to_string(index=False))
    elif args.command == "rollback":
        print(f"champion restauré : v{loop.rollback()}")
    elif args.command == "status":
        _print({"registry": loop.registry.describe(), "state": loop.load_state()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
