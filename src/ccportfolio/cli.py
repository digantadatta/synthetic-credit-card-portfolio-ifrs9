"""Command-line interface.

Examples::

    python -m ccportfolio generate --customers 5000 --months 24 --out data/
    python -m ccportfolio validate --data data/
    python -m ccportfolio ecl --data data/ --out outputs/
    python -m ccportfolio dictionary --out docs/data_dictionary.md
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

from ccportfolio import __version__
from ccportfolio.config import load_config
from ccportfolio.dictionary import write_markdown
from ccportfolio.generator import generate_portfolio
from ccportfolio.io import load_portfolio, save_portfolio
from ccportfolio.validation import run_all_checks

logger = logging.getLogger("ccportfolio")


def _setup_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def _cmd_generate(args: argparse.Namespace) -> int:
    overrides: dict = {"generator": {}}
    if args.customers is not None:
        overrides["generator"]["n_customers"] = args.customers
    if args.months is not None:
        overrides["generator"]["n_months"] = args.months
    if args.start_month is not None:
        overrides["generator"]["start_month"] = args.start_month
    if args.seed is not None:
        overrides["seed"] = args.seed
    cfg = load_config(args.config, overrides)

    t0 = time.perf_counter()
    portfolio = generate_portfolio(cfg)
    checks = run_all_checks(portfolio)
    save_portfolio(portfolio, args.out, fmt=args.format)
    checks.to_csv(Path(args.out) / "validation_report.csv", index=False)
    logger.info("Generation finished in %.1fs", time.perf_counter() - t0)
    failed = checks[~checks["passed"]]
    if len(failed):
        logger.error("Failed checks:\n%s", failed.to_string(index=False))
        return 1
    return 0


def _cmd_validate(args: argparse.Namespace) -> int:
    checks = run_all_checks(load_portfolio(args.data))
    print(checks.to_string(index=False))
    return 0 if checks["passed"].all() else 1


def _cmd_ecl(args: argparse.Namespace) -> int:
    from ccportfolio.ifrs9 import run_ecl
    from ccportfolio.report import write_outputs

    cfg = load_config(args.config)
    portfolio = load_portfolio(args.data)
    if portfolio.metadata.get("seed") is not None:
        cfg["seed"] = portfolio.metadata["seed"]
    t0 = time.perf_counter()
    result = run_ecl(portfolio, cfg)
    paths = write_outputs(result, args.out)
    tot = result.summary_by_stage.loc["Total"]
    print(result.summary_by_stage.round(2).to_string())
    print(f"\nProbability-weighted ECL: INR {tot['ecl']:,.0f} | coverage {tot['coverage_pct']:.2f}%")
    print(f"Report: {paths['report']}")
    logger.info("ECL run finished in %.1fs", time.perf_counter() - t0)
    return 0


def _cmd_dictionary(args: argparse.Namespace) -> int:
    path = write_markdown(args.out)
    print(f"Wrote {path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser."""
    parser = argparse.ArgumentParser(
        prog="ccportfolio",
        description="Synthetic Indian credit-card portfolio generator with an IFRS 9 ECL engine.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("--log-level", default="INFO", help="DEBUG, INFO, WARNING or ERROR")
    sub = parser.add_subparsers(dest="command", required=True)

    g = sub.add_parser("generate", help="generate a synthetic portfolio")
    g.add_argument("--customers", type=int, help="number of customers")
    g.add_argument("--months", type=int, help="number of monthly statements")
    g.add_argument("--start-month", help="first statement month, YYYY-MM")
    g.add_argument("--seed", type=int, help="random seed")
    g.add_argument("--config", help="YAML file with configuration overrides")
    g.add_argument("--format", choices=["parquet", "csv", "both"], default="parquet")
    g.add_argument("--out", default="data", help="output directory")
    g.set_defaults(func=_cmd_generate)

    v = sub.add_parser("validate", help="run data-quality checks on a generated portfolio")
    v.add_argument("--data", default="data", help="directory with generated tables")
    v.set_defaults(func=_cmd_validate)

    e = sub.add_parser("ecl", help="run IFRS 9 staging and ECL on a generated portfolio")
    e.add_argument("--data", default="data", help="directory with generated tables")
    e.add_argument("--config", help="YAML file with configuration overrides")
    e.add_argument("--out", default="outputs", help="output directory")
    e.set_defaults(func=_cmd_ecl)

    d = sub.add_parser("dictionary", help="write the data dictionary as Markdown")
    d.add_argument("--out", default="docs/data_dictionary.md")
    d.set_defaults(func=_cmd_dictionary)
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    args = build_parser().parse_args(argv)
    _setup_logging(args.log_level)
    return int(args.func(args))


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
