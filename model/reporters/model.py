import numpy as np
import model.enums
import model.success

from dataclasses import dataclass, asdict, field
from typing import Any, Dict, List, Callable, TYPE_CHECKING

if TYPE_CHECKING:
    from model.model import ContaminationModel


# Definition of a single model reporter (for model)
@dataclass
class ModelReporter:
    property_name: str
    reporter_types: List[int]
    associated_enum: object | None = None


# What needs to be done with the tracked data?
class ReporterType:
    AS_IS = 0
    PERCENT_MICRO = 1
    PERCENT_MACRO = 4
    PERCENT_MICROMACRO = 5
    MEAN = 2
    MEDIAN = 3


model_reporters_base = {
    # "chosen_concepts": ModelReporter(
    #     property_name="chosen_concepts", reporter_types=[ReporterType.AS_IS]
    # ),
    # "communication_results_go": ModelReporter(
    #     property_name="__any_outcomes__",
    #     reporter_types=[ReporterType.PERCENT_MICROMACRO],
    #     associated_enum=model.success.CommunicationResult,
    # ),
    # "reduction_outcomes_go": ModelReporter(
    #     property_name="__reduction_outcomes__",
    #     reporter_types=[ReporterType.PERCENT_MICROMACRO],
    #     associated_enum=model.success.CommunicationResult,
    # ),
    # "reentrance_outcomes_go": ModelReporter(
    #     property_name="__reentrance_outcomes__",
    #     reporter_types=[ReporterType.PERCENT_MICROMACRO],
    #     associated_enum=model.success.CommunicationResult,
    # ),
    # "decision_entropy_go": ModelReporter(
    #     property_name="decision_entropy",
    #     reporter_types=[ReporterType.MEAN, ReporterType.MEDIAN],
    # ),
    # "decision_entropy_reentrance_go": ModelReporter(
    #     property_name="decision_entropy_reentrance",
    #     reporter_types=[ReporterType.MEAN, ReporterType.MEDIAN],
    # ),
    "confusion_matrix_a": ModelReporter(
        property_name="__confusion_matrix_a__", reporter_types=[ReporterType.AS_IS]
    ),
    "confusion_matrix_b": ModelReporter(
        property_name="__confusion_matrix_b__", reporter_types=[ReporterType.AS_IS]
    ),
    "confusion_matrix": ModelReporter(
        property_name="__confusion_matrix__", reporter_types=[ReporterType.AS_IS]
    ),
    "prediction_probs": ModelReporter(
        property_name="__prediction_probs__", reporter_types=[ReporterType.AS_IS]
    ),
    "ambiguity_avoidance_rate": ModelReporter(
        property_name="__ambiguity_avoidance_rate__",
        reporter_types=[ReporterType.AS_IS],
    ),
    "constructional_contamination_rate": ModelReporter(
        property_name="__constructional_contamination_rate__",
        reporter_types=[ReporterType.AS_IS],
    ),
    "boost_loss_rate": ModelReporter(
        property_name="__boost_loss_rate__",
        reporter_types=[ReporterType.AS_IS],
    ),
    "decision_entropy": ModelReporter(
        property_name="decision_entropy",
        reporter_types=[ReporterType.MEAN, ReporterType.MEDIAN],
    ),
}

# For the reporter keys
reporter_type_translation = {
    ReporterType.AS_IS: "",
    ReporterType.PERCENT_MICRO: "_share_micro",
    # speaking of which, ik mis de makro. rip makro
    ReporterType.PERCENT_MACRO: "_share_macro",
    ReporterType.PERCENT_MICROMACRO: "_share_micromacro",
    ReporterType.MEAN: "_mean",
    ReporterType.MEDIAN: "_median",
}


def get_model_reporter_key(reporter_name: str, reporter_type: int) -> str:
    """Generates a unique key for a model reporter based on the given parameters.

    Args:
        reporter_name (str): The name of the reporter.
        reporter_type (int): The type of the reporter, will be translated to its corresponding string representation.

    Returns:
        str: The generated key, a concatenation of the reporter name, the string representation of the reporter type,
        and the string representation of the agent type.
    """

    reporter_type_ = reporter_type_translation[reporter_type]

    return f"{reporter_name}{reporter_type_}"


def get_global_reporter_function(property_name: str):
    reporter_function: Callable[["ContaminationModel"], np.ndarray] = (
        lambda model: model.tracker.get_global(property_name)
    )

    return reporter_function


def get_micro_percentage_reporter_function(property_name: str):
    reporter_function: Callable[["ContaminationModel"], np.ndarray] = (
        lambda model: model.tracker.get_global_property_percentages(
            property_name, aggregate=True
        )
    )

    return reporter_function


def get_macro_percentage_reporter_function(property_name: str):
    reporter_function: Callable[["ContaminationModel"], np.ndarray] = (
        lambda model: model.tracker.get_percentage_macro_mean(property_name)
    )

    return reporter_function


def get_micromacro_percentage_reporter_function(property_name: str):
    # first dimension = micro mean
    # second dimension = macro mean
    reporter_function: Callable[["ContaminationModel"], np.ndarray] = (
        lambda model: np.stack(
            [
                model.tracker.get_global_property_percentages(
                    property_name, aggregate=True
                ),
                model.tracker.get_percentage_macro_mean(property_name),
            ]
        )
    )

    return reporter_function


def get_mean_reporter_function(property_name: str):
    reporter_function: Callable[["ContaminationModel"], np.ndarray] = (
        lambda model: model.tracker.get_global_property_mean(property_name)
    )

    return reporter_function


def get_median_reporter_function(property_name: str):
    reporter_function: Callable[["ContaminationModel"], np.ndarray] = (
        lambda model: model.tracker.get_global_property_median(property_name)
    )

    return reporter_function


def get_model_reporters() -> (
    Dict[str, Callable[["ContaminationModel"], np.ndarray | bool]]
):
    model_reporters = {}

    # TODO: technically there is a mistake here since I'm overwriting every reporter type with just
    # the model reporter name. this is currently not a problem since I only define one reporter type
    # if I add multiple reporter types I'm gonna have to autogenerate the keys as well
    for model_reporter_name in model_reporters_base:
        model_reporter_config = model_reporters_base[model_reporter_name]
        for reporter_type in model_reporter_config.reporter_types:
            property_name = model_reporter_config.property_name

            reporter_function = lambda model: "ballekes"
            if reporter_type == ReporterType.AS_IS:
                reporter_function = get_global_reporter_function(property_name)
            elif reporter_type == ReporterType.PERCENT_MICRO:
                reporter_function = get_micro_percentage_reporter_function(
                    property_name
                )
            elif reporter_type == ReporterType.PERCENT_MACRO:
                reporter_function = get_macro_percentage_reporter_function(
                    property_name
                )
            elif reporter_type == ReporterType.PERCENT_MICROMACRO:
                reporter_function = get_micromacro_percentage_reporter_function(
                    property_name
                )
            elif reporter_type == ReporterType.MEAN:
                reporter_function = get_mean_reporter_function(property_name)
            elif reporter_type == ReporterType.MEDIAN:
                reporter_function = get_median_reporter_function(property_name)

            model_reporter_key = get_model_reporter_key(
                model_reporter_name, reporter_type
            )
            model_reporters[model_reporter_key] = reporter_function

    return model_reporters
