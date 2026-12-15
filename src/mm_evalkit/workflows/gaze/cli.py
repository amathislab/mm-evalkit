"""Gaze dataset command line interface."""

import argparse
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from zipfile import BadZipFile

import pandas as pd

from ...cli_options import add_plots_dir
from ...datasets.gaze import read_gaze_csv, read_openxr_gaze
from ...policies import load_policy_specs, single_policy_spec
from .pipeline import run_analysis
from .rollout import Study


def build_parser():
    parser = argparse.ArgumentParser(
        prog="mm-evalkit evaluate gaze",
        description="Export a stimulus or compare combined gaze predictions against local measurements.",
    )
    parser.add_argument("--input", type=Path, nargs="+", required=True, help="One or more distinct recordings")
    parser.add_argument("--format", choices=["csv", "unity", "openxr", "gazebasevr"], default="csv")
    parser.add_argument("--session", help="Session label for a Unity archive")
    parser.add_argument("--calibration", nargs=2, metavar=("CHECK", "ATTEMPT"), help="Accepted Unity fixation check")
    parser.add_argument(
        "--include-position",
        "--include_position",
        action="store_true",
        help="Include Unity eye midpoint motion in the stimulus",
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--export_stimulus", "--export-stimulus", type=Path, help="Write stimulus NPZ and exit")
    source.add_argument("--trajectory_path", "--trajectory-path", type=Path, help="One policy NPZ")
    source.add_argument("--policy_config_file", "--policy-config-file", type=Path, help="Policy configuration YAML")
    add_plots_dir(parser, default="mm_evalkit_outputs/gaze")
    parser.add_argument("--reference", default="delayed", help="Control or policy ID for paired differences")
    parser.add_argument("--delay_ms", "--delay-ms", type=float, default=152, help="Analytical control delay")
    parser.add_argument("--pose_delay_ms", "--pose-delay-ms", type=float, default=8)
    parser.add_argument("--warmup_ms", "--warmup-ms", type=float, default=400)
    parser.add_argument("--clock", choices=["arrival", "offset"], default="arrival")
    parser.add_argument("--shift_ms", "--shift-ms", type=float, default=0, help="Shift prediction query time")
    parser.add_argument("--condition", nargs="+", default=[])
    parser.add_argument("--outcome", nargs="+", default=[])
    parser.add_argument("--exclude_initiating", "--exclude-initiating", action="store_true")
    parser.add_argument("--select_policy", "--select-policy", action="store_true", help="Leave one participant out")
    parser.add_argument("--save_samples", "--save-samples", action="store_true")
    parser.add_argument("--no_plots", "--no-plots", action="store_true")
    return parser


def _read(args):
    if args.format == "unity":
        from ...datasets.unity_gaze import read_unity_gaze

        if not args.session:
            raise ValueError("Unity recordings need a session label")
        calibration = (args.calibration[0], int(args.calibration[1])) if args.calibration else None
        return [
            read_unity_gaze(path, session=args.session, calibration=calibration, include_position=args.include_position)
            for path in args.input
        ]
    if args.include_position:
        raise ValueError("--include-position applies to Unity archives")
    if args.session or args.calibration:
        raise ValueError("Session and check arguments apply to Unity archives")
    reader = read_gaze_csv
    if args.format == "openxr":
        reader = read_openxr_gaze
    if args.format == "gazebasevr":
        from ...datasets.gazebasevr import read_gazebasevr

        reader = read_gazebasevr
    return [reader(path) for path in args.input]


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        study = Study.prepare(pd.concat(_read(args), ignore_index=True))
        if args.export_stimulus:
            study.export(args.export_stimulus)
            return 0
        policies = (
            load_policy_specs(args.policy_config_file)
            if args.policy_config_file
            else [replace(single_policy_spec(args.trajectory_path), id="external", label="External")]
        )
        run_analysis(
            study,
            policies,
            Path(args.plots_dir),
            reference=args.reference,
            delay_s=args.delay_ms / 1000,
            pose_delay_s=args.pose_delay_ms / 1000,
            warmup_s=args.warmup_ms / 1000,
            clock=args.clock,
            shift_s=args.shift_ms / 1000,
            conditions=args.condition,
            outcomes=args.outcome,
            exclude_initiating=args.exclude_initiating,
            select_policy=args.select_policy,
            plots=not args.no_plots,
            save_samples=args.save_samples,
        )
    except (ValueError, KeyError, OSError, BadZipFile) as exc:
        parser.error(str(exc))
    return 0
