import os
import sys
import argparse
from typing import Any, Dict, List

import pandas as pd

import export.sweeps
import export.parameters
import export.graphs
import export.render


def parse_kv_pair(s: str):
    """
    Helper to parse key=value strings into a dictionary
    """

    try:
        key, value = s.split("=", 1)
        return (key, value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"Filter must be in 'key=value' format: {s}")


def kv_pair_to_dict(pairs: List[Dict[str, str]]) -> Dict[str, str]:
    selected_parameters = {}
    for key, value in pairs:
        selected_parameters[key] = value

    return selected_parameters


parser = argparse.ArgumentParser(description="export - signed, sealed, delivered")
parser.add_argument("sweeps_dir", help="Directory where all sweeps are stored")
parser.add_argument("selected_sweep", type=str, help="Name of the sweep")
parser.add_argument(
    "--parameter_set",
    type=str,
    help="Specify the parameter set to export graphs for. Not required.",
    default=None,
)
parser.add_argument(
    "--filter",
    nargs="+",
    type=parse_kv_pair,
    help="Filter by parameter name and value. Can be used multiple times. Format: key=value",
)
parser.add_argument(
    "--run",
    type=int,
    help="Filter a specific, single run",
    default=None,
)
parser.add_argument(
    "--aggregate", type=str, help="Aggregate over a specific parameter", default=None
)
parser.add_argument(
    "--aggregate_diy",
    help="Combine overlays yourself to make an aggregate extension graph",
    action="store_true",
    default=False,
)
parser.add_argument(
    "--overlay",
    nargs="+",
    action="append",
    type=parse_kv_pair,
    help="Manually add an overlay group to an aggregate graph. Can be used multiple times. Format: key=value",
)
parser.add_argument(
    "--step", type=float, help="Inspect the model at a specific step", default=None
)
parser.add_argument(
    "--max_step",
    type=float,
    help="Limit runs to a specific step",
    default=None,
)
parser.add_argument(
    "--legend_titles",
    nargs="+",
    help="Set a legend title when aggregating over a specific parameter. For more elaborate legends, multiple titles can be supplied.",
    default=None,
)
parser.add_argument(
    "--legend_colour_labels",
    nargs="+",
    help="List of legend colour labels to override. Must match number of unique colours.",
    default=None,
)
parser.add_argument(
    "--legend_style_labels",
    nargs="+",
    help="List of legend style labels to override. Must match number of unique styles.",
    default=None,
)
parser.add_argument(
    "--legend_colours",
    nargs="+",
    help="List of legend colours. Must match number of groups plotted.",
    default=None,
)
parser.add_argument(
    "--legend_styles",
    nargs="+",
    help="List of legend line styles. Must match number of groups plotted.",
    default=None,
)
parser.add_argument(
    "--legend_bboxes",
    nargs="+",
    help="Set the bounding boxes for each of the legends. Only applies when both colour and style are supplied.",
    default=None,
)
parser.add_argument(
    "export_dir", type=str, help="Directory where figures will be stored"
)
parser.add_argument(
    "output_profile", type=str, help="Name of the profile, will be output prefix"
)
parser.add_argument(
    "--disable_titles",
    action="store_true",
    help="Remove titles from the graphs",
    default=False,
)
args = parser.parse_args()

sweeps = export.sweeps.get_sweeps(args.sweeps_dir)
selected_sweep = args.selected_sweep
aggregate = args.aggregate
aggregate_diy = args.aggregate_diy
parameter_set = args.parameter_set
selected_run = args.run

selected_step = None
if args.step is not None:
    selected_step = float(args.step)

max_step = None
if args.max_step is not None:
    max_step = float(args.max_step)

selected_parameters = {}
if args.filter:
    selected_parameters = kv_pair_to_dict(args.filter)

overlays: List[Dict[str, str]] = []
if args.overlay:
    for overlay in args.overlay:
        overlays.append(kv_pair_to_dict(overlay))

combination_ids = None

run_infos = export.sweeps.get_run_infos(
    args.sweeps_dir, selected_sweep, hashable_safe=True
)
sweep_info = export.sweeps.get_sweep_info(args.sweeps_dir, selected_sweep)

# Get all parameter sets that span across runs in a sweep
if "parameter_set" in run_infos:
    parameter_sets = run_infos["parameter_set"].unique().tolist()

parameter_mapping, constants_mapping = export.parameters.build_mapping(run_infos)

if aggregate is not None:
    if aggregate in selected_parameters:
        selected_parameters = (
            export.parameters.remove_aggregate_parameter_from_selected(
                aggregate, selected_parameters
            )
        )

if parameter_set is not None:
    # Filter run_infos by selected parameter set
    if parameter_set not in parameter_sets:
        raise ValueError("Parameter set not in available parameter sets")

    selected_runs = run_infos[run_infos["parameter_set"] == parameter_set]
else:
    selected_runs = run_infos

selected_runs = export.parameters.find_eligible_runs(
    run_infos=selected_runs, selected_parameters=selected_parameters
)

if selected_runs.shape[0] == 0:
    raise ValueError("No runs found with the selected parameter combination")

# For aggregate diy, there are no main filters
if aggregate_diy is False:
    unique_combination_ids = selected_runs["combination_id"].unique().tolist()
else:
    unique_combination_ids = []

overlay_ids = None
if len(unique_combination_ids) > 1 and aggregate is None and aggregate_diy is None:
    raise ValueError(
        "Parameter selection does not single out a unique parameter combination"
    )
elif (len(unique_combination_ids) > 1 and aggregate is not None) or aggregate_diy:
    combination_ids = unique_combination_ids
    overlay_ids = []

    # Also get the unique IDs for overlays
    for overlay_idx, overlay in enumerate(overlays):
        if "parameter_set" in overlay:
            if overlay["parameter_set"] not in parameter_sets:
                raise ValueError(
                    "Overlay parameter set not in available parameter sets"
                )

            overlay_runs = run_infos[
                run_infos["parameter_set"] == overlay["parameter_set"]
            ]

            del overlay["parameter_set"]
        else:
            overlay_runs = run_infos

        overlay_runs = export.parameters.find_eligible_runs(
            run_infos=overlay_runs, selected_parameters=overlay
        )

        if overlay_runs.shape[0] == 0:
            raise ValueError(
                f"Overlay #{overlay_idx} does not filter any parameter combination"
            )

        selected_overlays = overlay_runs["combination_id"].unique().tolist()
        if len(selected_overlays) != 1:
            raise ValueError(
                f"Overlay #{overlay_idx} does not single out a single parameter combination"
            )

        overlay_ids += selected_overlays
else:
    combination_ids = unique_combination_ids[0]
    # Get the IDs of all runs which belong to the search results
    matched_run_ids = selected_runs["run_id"].unique().tolist()

if aggregate is None and aggregate_diy is False:
    GRAPHS = export.graphs.get_graph_names(
        export.graphs.GraphContext.EXPORT,
        is_single_run=False,
    )
else:
    GRAPHS = export.graphs.get_aggregate_graph_names(export.graphs.GraphContext.EXPORT)

# Convert bounding boxes
legend_bboxes = None
if args.legend_bboxes is not None:
    for bbox in args.legend_bboxes:
        numbers = bbox.split(",")
        numbers = [float(number) for number in numbers]

        if len(numbers) != 2:
            raise ValueError("Every bbox should have a length of exactly 2")

        if any(x < 0 or x > 1 for x in numbers):
            raise ValueError("Bbox values should be between 0 and 1")

        if legend_bboxes is None:
            legend_bboxes = []
        legend_bboxes.append((numbers[0], numbers[1]))

export.render.prerender_profile_graphs(
    args.export_dir,
    args.sweeps_dir,
    selected_sweep,
    combination_ids,
    GRAPHS,
    args.output_profile,
    aggregate_parameter=aggregate,
    aggregate_diy=aggregate_diy,
    overlay_ids=overlay_ids,
    selected_run=selected_run,
    selected_step=selected_step,
    max_step=max_step,
    exporting=True,
    disable_title=args.disable_titles,
    legend_titles_override=args.legend_titles,
    legend_colour_labels_override=args.legend_colour_labels,
    legend_style_labels_override=args.legend_style_labels,
    legend_colours_override=args.legend_colours,
    legend_styles_override=args.legend_styles,
    legend_bboxes=legend_bboxes,
)
