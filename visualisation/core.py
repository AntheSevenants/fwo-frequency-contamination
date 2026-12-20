import math

from matplotlib.lines import Line2D

import model.model
import model.reporters.model
import model.reporters.agent

import matplotlib.figure
import matplotlib.axes
import matplotlib.ticker as mtick
import matplotlib.pyplot as plt
import numpy as np

import scipy.stats

from typing import Dict, List, Optional, Union, Any, Tuple, Dict

COLOURS = ["blue", "orange", "green", "red", "purple", "brown"]
LINE_STYLES = ["-", "dotted", "dashdot", "dashed"]


# If there are multiple groups in a graph, this can be either
class MultiGroupContext:
    # ... because we programmed a conservator / innovator distinction
    CONSERVATOR_INNOVATOR = 0
    # ... because we are generalising over multiple combinations
    AGGREGATE_EXTENSION = 1


def get_multi_group_context(aggregate_extension: bool) -> int:
    """Return what multi group context we're in depending on the value for aggregate extension

    Args:
        aggregate_extension (bool): Whether this is an aggregate extension graph

    Returns:
        int: MultiGroupContext enum
    """

    return (
        MultiGroupContext.CONSERVATOR_INNOVATOR
        if not aggregate_extension
        else MultiGroupContext.AGGREGATE_EXTENSION
    )


def unique(x: List[str]):
    return list(dict.fromkeys(x))


def formatter(x: float, pos: float, scale: int):
    del pos
    return str(int(x * scale))


def scale_x_axis(ax: matplotlib.axes.Axes, scale: int = 100):
    # Do nothing if scale is 1
    if scale == 1:
        return

    ax.xaxis.set_major_formatter(lambda x, pos: formatter(x, pos, scale=scale))


def set_y_axis_percent(ax: matplotlib.axes.Axes):
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(xmax=1, decimals=0))


def check_ax(
    ax: Optional[matplotlib.axes.Axes] = None, disable_title: bool = False
) -> Tuple[
    matplotlib.figure.Figure | matplotlib.figure.SubFigure | None, matplotlib.axes.Axes
]:
    """Check if an Axis is defined. If not, create a new subfigure.

    Args:
        ax (Optional[matplotlib.axes.Axes], optional): The axis variable to be checked. Defaults to None.
        disable_title (bool, optional): Whether the title will be disabled for this figure. Defaults to False.

    Returns:
        Tuple[matplotlib.figure.Figure, matplotlib.axes.Axes]: A tuple containing the figure and axis objects
    """

    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 4))

    fig = ax.get_figure()

    if disable_title:
        plt.tight_layout()

        # Make sure axis titles do not clip
        if isinstance(fig, matplotlib.figure.Figure):
            fig.set_layout_engine("tight")

    return fig, ax


def convert_step(exact_step: float | int, total_steps: int) -> int:
    """Convert a fraction to an absolute step, or return an already absolute step as-is.

    Args:
        exact_step (float | int): The fraction or absolute step
        total_steps (int): The total number of steps

    Returns:
        int: An absolute step
    """

    if exact_step > 0 and exact_step < 1:
        return fraction_to_step(exact_step, total_steps)
    else:
        return int(exact_step)


def fraction_to_step(frac: float, total_steps: int) -> int:
    """Convert a fraction (between 0 and 1) to an absolute step number from the total steps

    Args:
        frac (float): The fraction to be converted to a step
        total_steps (int): The total number of steps

    Returns:
        int: The absolute step
    """

    return round(frac * (total_steps - 1))


def check_attributes(attributes: str | List[str]) -> List[str]:
    """Turn an attributes argument into a list, always!

    Args:
        attributes (str | List[str]): _description_

    Returns:
        List[str]: _description_
    """

    if isinstance(attributes, str):
        attributes = [
            attributes
        ]  # Convert single string to list for uniform processing

    return attributes


def get_line_style(index: int, total_groups: int):
    if total_groups == 1:
        return LINE_STYLES[0]
    else:
        return LINE_STYLES[index + 1]


def get_line_style_by_group_context(
    index: int, total_groups: int, multi_group_context: int
):
    return (
        get_line_style(index, total_groups)
        if multi_group_context == MultiGroupContext.CONSERVATOR_INNOVATOR
        else LINE_STYLES[0]
    )


def get_colour(index: int):
    return COLOURS[index % len(COLOURS)]


def make_legend_label(agent_type_index: int, construction_index: int | None = None):
    agent_type_translation = {
        model.reporters.agent.AgentType.INNOVATOR: "innovator",
        model.reporters.agent.AgentType.CONSERVATOR: "conservator",
    }

    construction_type_translation = {0: "new ctx", 1: "old ctx"}

    if construction_index is not None:
        return f"{construction_type_translation[construction_index]} ({agent_type_translation[agent_type_index]})"
    else:
        return agent_type_translation[agent_type_index]


def make_legend_suffix(micro_macro_index: int) -> str:
    legend = ["(MICRO)", "(MACRO)"]

    return f" {legend[micro_macro_index]}"


def make_legend_label_by_group_context(
    attribute_idx: int,
    construction_index: int | None = None,
    aggregate_extension_x: List[str] | None = None,
):
    if aggregate_extension_x is None:
        return make_legend_label(attribute_idx, construction_index)
    else:
        return aggregate_extension_x[attribute_idx]


def get_ax_figure(ax: matplotlib.axes.Axes):
    """Retrieve the associated figure of an axis

    Args:
        ax (matplotlib.axes.Axes): The axis of which to retrieve the figure

    Returns:
        matplotlib.figure.Figure: The associated figure
    """

    if isinstance(ax.figure, matplotlib.figure.SubFigure):
        return ax.figure.figure
    else:
        return ax.figure


def filter_for_agent(
    matrix: np.ndarray, agent_filter: Optional[int] = None
) -> np.ndarray:
    """Filter an input matrix for the data associated with a specific agent

    Args:
        matrix (np.ndarray): The input matrix (from the DataCollector)
        agent_filter (Optional[int], optional): The index of the specified agent. Defaults to None.

    Returns:
        np.ndarray: The filtered matrix
    """

    # If needed, index data for a specific agent
    if agent_filter is not None:
        # 3D matrix
        dimensionality = len(matrix.shape)

        if dimensionality == 3:
            matrix = matrix[:, agent_filter, :]
        else:
            matrix = matrix[:, agent_filter]

    return matrix


def get_value_lists(
    data: (
        model.model.ContaminationModel
        | List[float]
        | List[List[float]]
        | List[List[List[float]]]
    ),
    attributes: str | List[str],
    agent_filter: int | None = None,
    max_step: int | float | None = None,
) -> List[np.ndarray]:
    """Return a list of values based on a model instance or a list of values

    Args:
        data (model.model.ContaminationModel | List[float] | List[List[float]] | List[List[List[float]]]): Either a model instance or a list of values
        attributes (str | List[str]): The names of the series to plot. Always supply, even if input data is not a model, so dimensionality of the data can be assessed.
        agent_filter (int): The index of the agent you want to filter for. If not supplied, no filtering is applied. Defaults to None.
        max_step (int | float): Upper bound step for the graph (on the scale of the datacollector). Can also be a fraction, will be converted to an absolute step. Defaults to None (= all steps).

    Raises:
        ValueError: Attribute must be specified when plotting data from a model instance.

    Returns:
        List[np.ndarray]: List of model result value matrices
    """

    # Convert single string to list for uniform processing
    if isinstance(attributes, str):
        attributes = [attributes]

    if attributes is not None:
        if len(attributes) > len(LINE_STYLES):
            raise ValueError(
                f"Number of attributes cannot exceed number of line styles (= {len (LINE_STYLES)})"
            )

    value_lists = []

    # Model data comes from the model directly
    if isinstance(data, model.model.ContaminationModel):
        # This can only work if the attribute is defined
        if attributes is None:
            raise ValueError(
                "Attribute must be specified when plotting data from a model instance."
            )

        df = data.datacollector.get_model_vars_dataframe()

        for attribute in attributes:
            if attribute is None:
                raise ValueError("Supplied attribute cannot be None")

            value_list = np.stack(df[attribute].tolist())
            # If needed, index data for a specific agent
            value_list = filter_for_agent(value_list, agent_filter)

            value_lists.append(value_list)
    else:
        if len(data) == 0:
            raise ValueError("Supplied value list cannot have zero length")

        # If just a single value list is supplied, wrap in an outer list
        if len(attributes) == 1:
            _data = data
            # _data = [data]
            pass
        else:
            _data = data

        # Go over each inner list and conver to numpy array
        for value_list in _data:
            # Assume a valid list of data
            value_lists.append(np.array(value_list))

    # Truncate dataset length if required
    if max_step is not None:
        _max_step = convert_step(max_step, len(value_lists[0]))

        for i in range(len(value_lists)):
            value_lists[i] = value_lists[i][:_max_step]

    return value_lists


def check_min_max_data(
    data: model.model.ContaminationModel | List[float] | List[List[float]],
    min_data: List[float] | List[List[float]] | None,
    max_data: List[float] | List[List[float]] | None,
    max_step: int | float | None = None,
) -> Union[Tuple[np.ndarray, np.ndarray], Tuple[None, None]]:
    """Check the supplied minimal and maximal value lists and raise errors if the supplied data does not make sense.

    Args:
        data (model.model.ContaminationModel | List[float] | List[List[float]]): Either a model instance or a list of values
        min_data (List[float] | List[List[float]] | None): List of minimal values. Needs to be defined together with max_data.
        max_data (List[float] | List[List[float]] | None): List of maximal values. Needs to be defined together with min_data.
        max_step (int | float): Upper bound step for the graph (on the scale of the datacollector). Can also be a fraction, will be converted to an absolute step. Defaults to None (= all steps).

    Raises:
        ValueError: Data cannot be a model instance if min_data and max_data are defined
        ValueError: max_data cannot be defined if min_data is undefined
        ValueError: min_data cannot be defined if max_data is undefined

    Returns:
        Union[Tuple[np.ndarray, np.ndarray], Tuple[None, None]]: If the check was successful, (min_data, max_data) as numpy arrays, else (None, None)
    """

    if (
        isinstance(data, model.model.ContaminationModel)
        and min_data is not None
        and max_data is not None
    ):
        raise ValueError(
            "Supplied data cannot be a model instance if min_data and max_data are defined"
        )

    if min_data is not None and max_data is None:
        raise ValueError("max_data cannot be None if min_data is set")

    if max_data is not None and min_data is None:
        raise ValueError("min_data cannot be None if max_data is set")

    if max_data is not None and min_data is not None:
        if isinstance(data, model.model.ContaminationModel):
            raise ValueError("This error is to satisfy the type checker")

        # Truncate dataset length if required
        if max_step is not None:
            if isinstance(max_data[0], float):
                _max_step = convert_step(max_step, len(max_data))

                max_data = max_data[:_max_step]
                min_data = min_data[:_max_step]
            elif isinstance(max_data[0], list):
                _max_step = convert_step(max_step, len(max_data[0]))

                for i in range(len(max_data)):
                    max_data[i] = max_data[i][:_max_step]  # type: ignore
                    min_data[i] = min_data[i][:_max_step]  # type: ignore

        return np.array(min_data), np.array(max_data)

    return None, None


def plot_value(
    data: Union[model.model.ContaminationModel, List[float]],
    attributes: str | List[str],
    ylim: Optional[List[float]] = None,
    x_scale_factor: int = 1,
    y_baseline: float | None = None,
    ax: Optional[matplotlib.axes.Axes] = None,
    agent_filter: Optional[int] = None,
    min_data: List[float] | List[List[float]] | None = None,
    max_data: List[float] | List[List[float]] | None = None,
    step: int | float | None = None,
    max_step: int | float | None = None,
    title: Optional[str] = None,
    legend_titles: List[str] | None = None,
    legend_colour_labels: List[str] | None = None,
    legend_style_labels: List[str] | None = None,
    legend_colours: List[str] | None = None,
    legend_styles: List[str] | None = None,
    legend_bboxes: List[Tuple[float, float]] | None = None,
    x_label: str | None = None,
    y_label: str | None = None,
    disable_title: bool = False,
    aggregate_extension_x: List[str] | None = None,
    plot_mean: bool = False,
) -> Tuple[matplotlib.figure.Figure, matplotlib.axes.Axes]:
    """Plot a desired series of values from a model run

    Args:
        data (Union[model.model.ContaminationModel, List[float]]): Either a model instance or a list of values
        attributes (Union[str, List[str]]): The names of the series to model. Always supply, even if input data is not a model, so dimensionality of the data can be assessed.
        ylim (Optional[List[float]], optional): The expected range of values for y axis. Defaults to None.
        x_scale_factor (int, optional): The factor to scale the x axis ticks by. Defaults to 1.
        y_baseline (float | None): Some baseline to show on the y axis. Defaults to None.
        ax (Optional[matplotlib.axes.Axes], optional): A pre-existing axis. Pass if you are building a multi-plot. Defaults to None.
        agent_filter (Optional[int], optional): The index of the agent you want to filter values for. If not supplied, no filtering is applied. Defaults to None.
        min_data (List[float] | List[List[float]] | None, optional): List of minimal values. Needs to be defined together with max_data. Defaults to None.
        max_data (List[float] | List[List[float]] | None, optional): List of maximal values. Needs to be defined together with min_data. Defaults to None.
        step (int | float): Step to highlighted in the graph (on the scale of the datacollector). Can also be a fraction, will be converted to an absolute step. Defaults to None (= no highlight).
        max_step (int | float): Upper bound step for the graph (on the scale of the datacollector). Can also be a fraction, will be converted to an absolute step. Defaults to None (= all steps).
        title (Optional[str], optional): The title for the graph. Defaults to None.
        legend_titles (List[str], optional): The titles for the legends. Defaults to None.
        legend_colour_labels (List[str], optional): The colour labels for the legend. Defaults to None.
        legend_style_labels (List[str], optional): Thestyle  labels for the legend. Defaults to None.
        legend_colours (List[str], optional): The colours for the legend. Defaults to None.
        legend_styles (List[str], optional): The line styles for the legend. Defaults to None.
        legend_bboxes (List[Tuple[float, float]], optional): Set the bboxes when multiple legends are rendered. Defaults to None.
        x_label (str, optional): The label for the X axis. Defaults to None.
        y_label (str, optional): The label for the Y axis. Defaults to None.
        disable_title (bool, optional): Whether to show a title for this graph. Defaults to False.
        aggregate_extension_x (List[str], optional): A list of values for the legend of an aggregate extension graph. Defaults to None.
        plot_mean (bool, optional): Whether to indicate the mean. Defaults to False.

    Returns:
        Tuple[matplotlib.figure.Figure, matplotlib.axes.Axes]: The finished graph
    """

    # Convert single string to list for uniform processing
    attributes = check_attributes(attributes)

    # Get the right data based on the supplied arguments
    value_lists = get_value_lists(data, attributes, agent_filter, max_step)
    num_groups = len(value_lists)
    # Check if min and max data are supplied correctly
    _min_data, _max_data = check_min_max_data(data, min_data, max_data, max_step)

    fig, ax = check_ax(ax, disable_title)

    multi_group_context = get_multi_group_context(aggregate_extension_x is not None)

    for attribute_idx, value_list in enumerate(value_lists):
        # Line colour stays constant with conservator/innovator
        # Across parameter combinations, different colours fit better
        # Can also be overridden manually
        if legend_colours is None:
            line_colour = (
                COLOURS[0]
                if multi_group_context == MultiGroupContext.CONSERVATOR_INNOVATOR
                else get_colour(attribute_idx)
            )
        else:
            line_colour = legend_colours[attribute_idx]

        if legend_styles is None:
            line_style = get_line_style_by_group_context(
                attribute_idx, num_groups, multi_group_context
            )
        else:
            line_style = legend_styles[attribute_idx]

        if legend_colour_labels is None:
            legend_label = make_legend_label_by_group_context(
                attribute_idx, aggregate_extension_x=aggregate_extension_x
            )
        else:
            if legend_style_labels is None:
                legend_label = legend_colour_labels[attribute_idx]
            else:
                legend_label = None

        ax.plot(value_list, color=line_colour, linestyle=line_style, label=legend_label)

        if y_baseline is not None:
            ax.axhline(
                y_baseline,
                color="gray",
                alpha=0.1,
                linestyle="dashed",
            )

        # Plot the shaded area between min and max values
        if _min_data is not None and _max_data is not None:
            ax.fill_between(
                x=range(len(value_list)),
                y1=_min_data[attribute_idx],
                y2=_max_data[attribute_idx],
                color=line_colour,
                alpha=0.2,
            )

        if plot_mean:
            value_mean = float(np.mean(value_list))
            ax.axhline(value_mean, color="gray")

    # Draw step focus line if required
    if step is not None:
        _step = convert_step(step, len(value_lists[0]))
        print(_step)
        ax.axvline(_step, color="red")

    scale_x_axis(ax, x_scale_factor)

    if ylim is not None:
        ax.set_ylim(*ylim)

    if x_label is not None:
        ax.set_xlabel(x_label)
    if y_label is not None:
        ax.set_ylabel(y_label)

    if title is not None and not disable_title:
        ax.set_title(title)

    legend_kwargs = {}
    if legend_titles is not None:
        if len(legend_titles) == 1:
            legend_kwargs["title"] = legend_titles[0]
            ax.legend(**legend_kwargs)
        elif len(legend_titles) == 2:
            if legend_colours is None or legend_styles is None:
                raise ValueError("Legend colours and styles labels cannot be None")

            unique_colours = unique(legend_colours)
            unique_styles = unique(legend_styles)

            colour_lines = [Line2D([0], [0], color=colour) for colour in unique_colours]
            style_lines = [
                Line2D([0], [0], color="black", linestyle=style)  # type: ignore
                for style in unique_styles
            ]

            if legend_colour_labels is None or legend_style_labels is None:
                raise ValueError("Legend colour and style labels cannot be None")

            if legend_bboxes is None:
                legend_bboxes = [(1.0, 1.0), (1.0, 1.0)]
                print(
                    "Warning: no bboxes supplied even though two legends will be made. Your legends will overlap!"
                )

            leg1 = ax.legend(
                colour_lines,
                legend_colour_labels,
                title=legend_titles[0],
                loc="upper right",
                bbox_to_anchor=legend_bboxes[0],
            )
            ax.add_artist(leg1)
            leg2 = ax.legend(
                style_lines,
                legend_style_labels,
                title=legend_titles[1],
                loc="upper right",
                bbox_to_anchor=legend_bboxes[1],
            )
        else:
            raise ValueError("Legend titles count cannot exceed 2")
    elif legend_titles is None and num_groups > 1:
        ax.legend()
    output_fig = get_ax_figure(ax)
    plt.close(output_fig)

    return (output_fig, ax)


def plot_ratio(
    data: Union[model.model.ContaminationModel, List[List[float]]],
    attributes: Union[str, List[str]],
    filter_dimension: int | None = None,
    ylim: List[float] = [0, 1],
    x_scale_factor: int = 1,
    y_baseline: float | None = None,
    ax: Optional[matplotlib.axes.Axes] = None,
    agent_filter: Optional[int] = None,
    min_data: List[float] | List[List[float]] | None = None,
    max_data: List[float] | List[List[float]] | None = None,
    step: int | float | None = None,
    max_step: int | float | None = None,
    title: Optional[str] = None,
    legend_titles: List[str] | None = None,
    legend_colour_labels: List[str] | None = None,
    legend_style_labels: List[str] | None = None,
    legend_colours: List[str] | None = None,
    legend_styles: List[str] | None = None,
    legend_bboxes: List[Tuple[float, float]] | None = None,
    x_label: str | None = None,
    y_label: str | None = None,
    y_axis_percentage: bool = False,
    disable_title: bool = False,
    aggregate_extension_x: List[str] | None = None,
) -> Tuple[matplotlib.figure.Figure, matplotlib.axes.Axes]:
    """Plot a desired series of ratio values from a model run

    Args:
        data (Union[model.model.ContaminationModel, List[List[float]]): Either a model instance or a list of values
        attributes (Union[str, List[str]]): The names of the series to model. Always supply, even if input data is not a model, so dimensionality of the data can be assessed.
        filter_dimension (int | None): Only plot one specific dimension of the array. Defaults to None.
        ylim (List[float], optional): The expected range of values, will be the y axis. Defaults to [0, 1].
        y_baseline (float | None): Some baseline to show on the y axis. Defaults to None.
        ax (Optional[matplotlib.axes.Axes], optional): A pre-existing axis. Pass if you are building a multi-plot. Defaults to None.
        x_scale_factor (int, optional): The factor to scale the x axis ticks by. Defaults to 1.
        ax (Optional[matplotlib.axes.Axes], optional): A pre-existing axis. Pass if you are building a multi-plot. Defaults to None.
        agent_filter (Optional[int], optional): The index of the agent you want to filter values for. If not supplied, no filtering is applied. Defaults to None.
        min_data (List[float] | List[List[float]] | None, optional): List of minimal values. Needs to be defined together with max_data. Defaults to None.
        max_data (List[float] | List[List[float]] | None, optional): List of maximal values. Needs to be defined together with min_data. Defaults to None.
        step (int | float): Step to highlighted in the graph (on the scale of the datacollector). Can also be a fraction, will be converted to an absolute step. Defaults to None (= no highlight).
        max_step (int | float): Upper bound step for the graph (on the scale of the datacollector). Can also be a fraction, will be converted to an absolute step. Defaults to None (= all steps).
        title (Optional[str], optional): The title for the graph. Defaults to None.
        legend_titles (List[str], optional): The titles for the legends. Defaults to None.
        legend_colour_labels (List[str], optional): The colour labels for the legend. Defaults to None.
        legend_style_labels (List[str], optional): Thestyle  labels for the legend. Defaults to None.
        legend_colours (List[str], optional): The colours for the legend. Defaults to None.
        legend_styles (List[str], optional): The line styles for the legend. Defaults to None.
        legend_bboxes (List[Tuple[float, float]], optional): Set the bboxes when multiple legends are rendered. Defaults to None.
        x_label (str, optional): The label for the X axis. Defaults to None.
        y_label (str, optional): The label for the Y axis. Defaults to None.
        y_axis_percentage (bool): Whether the y axis should be formatted as a percentage. Defaults to False.
        disable_title (bool, optional): Whether to show a title for this graph. Defaults to False.
        aggregate_extension_x (List[str], optional): A list of values for the legend of an aggregate extension graph. Defaults to None.


    Raises:
        ValueError: If the number of attributes to plot is larger than the supported number of line styles

    Returns:
        Tuple[matplotlib.figure.Figure, matplotlib.axes.Axes]: The finished graph
    """

    if isinstance(attributes, str):
        attributes = [
            attributes
        ]  # Convert single string to list for uniform processing

    # Get the right data based on the supplied arguments
    value_lists = get_value_lists(data, attributes, agent_filter, max_step)
    num_groups = len(value_lists)
    # Check if min and max data are supplied correctly
    _min_data, _max_data = check_min_max_data(data, min_data, max_data, max_step)

    fig, ax = check_ax(ax, disable_title)

    multi_group_context = get_multi_group_context(aggregate_extension_x is not None)

    # Reduce dimensionality if necessary
    matrix_dimensionality = len(value_lists[0].shape)
    if filter_dimension is None and matrix_dimensionality == 3:
        raise Exception(
            "Matrix shape cannot be 3D while filter dimension is unset. A filter dimension is needed to reduce the dimensionality of the matrix."
        )
    elif filter_dimension is not None and matrix_dimensionality == 3:
        value_lists = [value_list[:, :, filter_dimension] for value_list in value_lists]
        if _min_data is not None:
            _min_data = _min_data[:, :, :, filter_dimension]
        if _max_data is not None:
            _max_data = _max_data[:, :, :, filter_dimension]

    internal_legend_split = (
        len(value_lists) == 1
        and value_lists[0].shape[1] >= 2
        and legend_colour_labels is not None
    )

    for attribute_idx, matrix in enumerate(value_lists):
        for i in range(matrix.shape[1]):
            # Line colour normally indicates the construction
            # Across parameter combinations, we only show the innovative construction
            # so here line colour can encode a specific parameter value
            if legend_colours is None:
                line_colour = (
                    get_colour(i)
                    if multi_group_context == MultiGroupContext.CONSERVATOR_INNOVATOR
                    else get_colour(attribute_idx)
                )
            else:
                line_colour = legend_colours[attribute_idx]

            if legend_styles is None:
                line_style = get_line_style_by_group_context(
                    attribute_idx, num_groups, multi_group_context
                )
            else:
                line_style = legend_styles[attribute_idx]

            if legend_colour_labels is None:
                legend_label = make_legend_label_by_group_context(
                    attribute_idx, aggregate_extension_x=aggregate_extension_x
                )
            else:
                if legend_style_labels is None:
                    if multi_group_context == MultiGroupContext.AGGREGATE_EXTENSION:
                        legend_label = legend_colour_labels[attribute_idx]
                    else:
                        legend_label = legend_colour_labels[i]
                else:
                    legend_label = None

            ax.plot(
                matrix[:, i],
                color=line_colour,
                linestyle=line_style,
                label=legend_label,
            )

            if y_baseline is not None:
                ax.axhline(
                    y_baseline,
                    color="gray",
                    alpha=0.1,
                    linestyle="dashed",
                )

            # Plot the shaded area between min and max values
            if _min_data is not None and _max_data is not None:
                ax.fill_between(
                    x=range(matrix.shape[0]),
                    y1=_min_data[attribute_idx, :, i],
                    y2=_max_data[attribute_idx, :, i],
                    color=line_colour,
                    alpha=0.2,
                )

            # Also break when explicitly asked in a 2D context
            if filter_dimension is not None and matrix_dimensionality == 2:
                break

            # Only show the innovative form in an aggregate extension graph
            if multi_group_context == MultiGroupContext.AGGREGATE_EXTENSION:
                break

    if title is not None and not disable_title:
        ax.set_title(title)

    # Draw step focus line if required
    if step is not None:
        _step = convert_step(step, len(value_lists[0]))
        ax.axvline(_step, color="red")

    scale_x_axis(ax, x_scale_factor)
    if y_axis_percentage:
        set_y_axis_percent(ax)

    ax.set_ylim(*ylim)
    ax.set_yticks(np.arange(ylim[0], ylim[1] + 0.1, 0.1))

    if x_label is not None:
        ax.set_xlabel(x_label)
    if y_label is not None:
        ax.set_ylabel(y_label)

    legend_kwargs = {}
    if legend_titles is not None:
        if len(legend_titles) == 1:
            legend_kwargs["title"] = legend_titles[0]
            ax.legend(**legend_kwargs)
        elif len(legend_titles) == 2:
            if legend_colours is None or legend_styles is None:
                raise ValueError("Legend colours and styles labels cannot be None")

            unique_colours = unique(legend_colours)
            unique_styles = unique(legend_styles)

            colour_lines = [Line2D([0], [0], color=colour) for colour in unique_colours]
            style_lines = [
                Line2D([0], [0], color="black", linestyle=style)  # type: ignore
                for style in unique_styles
            ]

            if legend_colour_labels is None or legend_style_labels is None:
                raise ValueError("Legend colour and style labels cannot be None")

            if legend_bboxes is None:
                legend_bboxes = [(1.0, 1.0), (1.0, 1.0)]
                print(
                    "Warning: no bboxes supplied even though two legends will be made. Your legends will overlap!"
                )

            leg1 = ax.legend(
                colour_lines,
                legend_colour_labels,
                title=legend_titles[0],
                loc="upper right",
                bbox_to_anchor=legend_bboxes[0],
            )
            ax.add_artist(leg1)
            leg2 = ax.legend(
                style_lines,
                legend_style_labels,
                title=legend_titles[1],
                loc="upper right",
                bbox_to_anchor=legend_bboxes[1],
            )
        else:
            raise ValueError("Legend titles count cannot exceed 2")
    elif legend_titles is None and num_groups > 1:
        ax.legend()
    elif internal_legend_split:
        ax.legend()

    output_fig = get_ax_figure(ax)
    plt.close(output_fig)

    return (output_fig, ax)


def check_if_none(variable_name: str, value: Any):
    """Check if a value is None when it should not be.

    Args:
        variable_name (str): Name of the variable that is being checked.
        value (Any): Value of the variable that is being checked.

    Raises:
        ValueError: Raised if the value is None.
    """

    if value is None:
        raise ValueError(f'"{variable_name}" cannot be None')


def plot_histogram(
    data: Union[model.model.ContaminationModel, List[List[float]]],
    attributes: str,
    ax: Optional[matplotlib.axes.Axes] = None,
    bin_range: Optional[List[float]] = None,
    title: Optional[str] = None,
    disable_title: bool = False,
    legend_titles: List[str] | None = None,
    legend_colour_labels: List[str] | None = None,
    legend_style_labels: List[str] | None = None,
    legend_colours: List[str] | None = None,
    legend_styles: List[str] | None = None,
    aggregate_extension_x: Any = None,
    max_step: int | float | None = None,
) -> Tuple[matplotlib.figure.Figure, matplotlib.axes.Axes]:
    """Plot a desired series of values from a model run

    Args:
        data (Union[model.model.ContaminationModel, List[List[float]]]): A list of values
        attribute (Optional[str], optional): The name of the series to model.
        ax (Optional[matplotlib.axes.Axes], optional): A pre-existing axis. Pass if you are building a multi-plot. Defaults to None.
        title (Optional[str], optional): The title for the graph. Defaults to None.
        disable_title (bool, optional): Whether to show a title for this graph. Defaults to False.

    Returns:
        Tuple[matplotlib.figure.Figure, matplotlib.axes.Axes]: The finished graph
    """

    # Get the right data based on the supplied arguments
    value_list = get_value_lists(data, attributes)[0]

    fig, ax = check_ax(ax, disable_title)

    _bins = 10
    if bin_range is not None:
        _bins = bin_range

    ax.hist(value_list, bins=_bins, edgecolor="black")
    ax.set_xlabel("Slope values")
    ax.set_ylabel("Frequency")

    if title is not None and not disable_title:
        ax.set_title(title)

    output_fig = get_ax_figure(ax)
    plt.close(output_fig)

    return (output_fig, ax)


# TODO: max_steps supporten hier (idk hoe dit gebruikt wordt zelfs)
def plot_error_bar(
    data: model.model.ContaminationModel | List[float] | List[List[float]],
    attributes: str | List[str],
    x: List[str] | None = None,
    ylim: Optional[List[float]] = None,
    ax: Optional[matplotlib.axes.Axes] = None,
    min_data: List[float] | List[List[float]] | None = None,
    max_data: List[float] | List[List[float]] | None = None,
    step: int | float = -1,
    n: int | None = None,
    x_label: Optional[str] = None,
    y_label: Optional[str] = None,
    x_label_interval: int | None = None,
    title: Optional[str] = None,
    legend_title: Optional[str] = None,
    legend_labels: List[str] | None = None,
    disable_title: bool = False,
    aggregate_extension_x: List[str] | None = None,
) -> Tuple[matplotlib.figure.Figure, matplotlib.axes.Axes]:
    """Plot a bar chart with values from a model run

    Args:
        data (model.model.ContaminationModel | List[float] | List[List[float]]): A list of values
        attributes (Optional[str], optional): The name of the series to model.
        x (List[str]): A list of values for the X axis
        x_interval (int): Interval for showing the X axis ticks. Defaults to disabled (= None).
        ylim (Optional[List[float]], optional): The expected range of values for y axis. Defaults to None.
        ax (Optional[matplotlib.axes.Axes], optional): A pre-existing axis. Pass if you are building a multi-plot. Defaults to None.
        min_data (List[float] | List[List[float]] | None, optional): List of minimal values. Needs to be defined together with max_data. Defaults to None.
        max_data (List[float] | List[List[float]] | None, optional): List of maximal values. Needs to be defined together with min_data. Defaults to None.
        step (float): Step to get the data from (on the scale of the datacollector). Can also be a fraction, will be converted to an absolute step.
        n (int | None): Maximum number of items in the value lists to be plotted. Can be used for limiting the number of vectors plotted. Defaults to None (= show all items).
        x_label (Optional[str], optional): The label for the X axis. Defaults to None.
        y_label (Optional[str], optional): The label for the Y axis. Defaults to None.
        title (Optional[str], optional): The title for the graph. Defaults to None.
        legend_title (Optional[str], optional): The title for the legend. Defaults to None.
        legend_labels (List[str], optional): The labels for the legend. Defaults to None.
        disable_title (bool, optional): Whether to show a title for this graph. Defaults to False.
        aggregate_extension_x (List[str] | None, optional): Labels for aggregate values, to be used as group labels. Defaults to None.

    Returns:
        Tuple[matplotlib.figure.Figure, matplotlib.axes.Axes]: The finished graph
    """

    # Convert single string to list for uniform processing
    attributes = check_attributes(attributes)

    # Get the right data based on the supplied arguments
    value_lists = get_value_lists(data, attributes)
    num_groups = len(value_lists)

    # Check if min and max data are supplied correctly
    _min_data, _max_data = check_min_max_data(data, min_data, max_data)

    fig, ax = check_ax(ax, disable_title)

    multi_group_context = get_multi_group_context(aggregate_extension_x is not None)

    # For the vectors plot. Quit early if needed!
    _n = n if n is not None else len(value_lists)

    for attribute_idx, value_list in enumerate(value_lists):
        # Convert to absolute step
        _step = convert_step(step, len(value_list))

        # Get the data from the right step
        value_list = value_list[_step, :]

        # TODO: make this work with two-dimensional data

        __min_data, __max_data = None, None
        if _min_data is not None:
            __min_data = _min_data[attribute_idx][step, :]
        if _max_data is not None:
            __max_data = _max_data[attribute_idx][step, :]

        if x is None:
            _x = [str(x + 1) for x in list(range(len(value_list)))]
        else:
            _x = x

        _yerr = (
            None
            if __min_data is None or __max_data is None
            else [np.abs(value_list - __min_data), np.abs(__max_data - value_list)]
        )

        line_colour = get_colour(attribute_idx)
        if legend_labels is None:
            legend_label = make_legend_label_by_group_context(
                attribute_idx, aggregate_extension_x=aggregate_extension_x
            )
        else:
            legend_label = legend_labels[attribute_idx]

        ax.errorbar(
            _x,
            value_list,
            yerr=_yerr,
            fmt="s",
            capsize=5,
            ecolor="lightgray",
            color=line_colour,
            elinewidth=1.5,
            label=legend_label,
        )

        if x_label_interval is not None:
            max_tick_n = len(_x) - 1
            for index, label in enumerate(ax.xaxis.get_ticklabels()):
                if (index + 1) % x_label_interval == 0:
                    continue
                elif index == 0:
                    continue
                elif index == max_tick_n:
                    continue

                label.set_visible(False)

        if (attribute_idx + 1) >= _n:
            break

    if ylim is not None:
        ax.set_ylim(*ylim)

    if x_label is not None:
        ax.set_xlabel(x_label)
    if y_label is not None:
        ax.set_ylabel(y_label)

    if title is not None and not disable_title:
        ax.set_title(title)

    if num_groups > 1:
        legend_kwargs = {}

        if legend_title is not None:
            legend_kwargs["title"] = legend_title

        ax.legend(**legend_kwargs)

    output_fig = get_ax_figure(ax)
    plt.close(output_fig)

    return (output_fig, ax)


# TODO: zelfde als de andere error_bar
def plot_error_bar_horizontal(
    data: model.model.ContaminationModel | List[float] | List[List[float]],
    attributes: str | List[str],
    group_labels: List[str],
    x: List[str] | None = None,
    ylim: Optional[List[float]] = None,
    ax: Optional[matplotlib.axes.Axes] = None,
    min_data: List[float] | List[List[float]] | None = None,
    max_data: List[float] | List[List[float]] | None = None,
    step: int | float = -1,
    n: int | None = None,
    x_label: Optional[str] = None,
    y_label: Optional[str] = None,
    title: Optional[str] = None,
    legend_title: Optional[str] = None,
    legend_labels: List[str] | None = None,
    disable_title: bool = False,
) -> Tuple[matplotlib.figure.Figure, matplotlib.axes.Axes]:
    """Plot a bar chart with values from a model run

    Args:
        data (model.model.ContaminationModel | List[float] | List[List[float]]): A list of values
        attributes (Optional[str], optional): The name of the series to model.
        group_labels (List[str]). Group labels. Makes this graph type incompatible with aggregate extension.
        x (List[str]): A list of values for the X axis
        ylim (Optional[List[float]], optional): The expected range of values for y axis. Defaults to None.
        ax (Optional[matplotlib.axes.Axes], optional): A pre-existing axis. Pass if you are building a multi-plot. Defaults to None.
        min_data (List[float] | List[List[float]] | None, optional): List of minimal values. Needs to be defined together with max_data. Defaults to None.
        max_data (List[float] | List[List[float]] | None, optional): List of maximal values. Needs to be defined together with min_data. Defaults to None.
        step (float): Step to get the data from (on the scale of the datacollector). Can also be a fraction, will be converted to an absolute step.
        n (int | None): Maximum number of items in the value lists to be plotted. Can be used for limiting the number of vectors plotted. Defaults to None (= show all items).
        x_label (Optional[str], optional): The label for the X axis. Defaults to None.
        y_label (Optional[str], optional): The label for the Y axis. Defaults to None.
        title (Optional[str], optional): The title for the graph. Defaults to None.
        legend_title (Optional[str], optional): The title for the legend. Defaults to None.
        legend_labels (List[str], optional): The labels for the legend. Defaults to None.
        disable_title (bool, optional): Whether to show a title for this graph. Defaults to False.

    Returns:
        Tuple[matplotlib.figure.Figure, matplotlib.axes.Axes]: The finished graph
    """

    # Convert single string to list for uniform processing
    attributes = check_attributes(attributes)

    # Get the right data based on the supplied arguments
    value_list = get_value_lists(data, attributes)[0]
    num_groups = len(value_list)

    # Check if min and max data are supplied correctly
    _min_data, _max_data = check_min_max_data(data, min_data, max_data)

    # Convert to absolute step
    _step = convert_step(step, len(value_list))

    # Get the data from the right step
    value_list = value_list[_step, :]

    __min_data, __max_data = None, None
    if _min_data is not None:
        __min_data = _min_data[0, _step]
    if _max_data is not None:
        __max_data = _max_data[0, _step]

    fig, ax = check_ax(ax, disable_title)

    if x is None:
        _x = [str(x) for x in list(range(len(value_list)))]
    else:
        _x = x

    # For the vectors plot. Quit early if needed!
    _n = n if n is not None else len(value_list)

    for attribute_idx, vector in enumerate(value_list):
        _yerr = (
            None
            if __min_data is None or __max_data is None
            else [
                np.abs(vector - __min_data[attribute_idx]),
                np.abs(__max_data[attribute_idx] - vector),
            ]
        )

        line_colour = get_colour(attribute_idx)
        if legend_labels is None:
            legend_label = group_labels[attribute_idx]
        else:
            legend_label = legend_labels[attribute_idx]

        ax.errorbar(
            _x,
            vector,
            yerr=_yerr,
            fmt="s",
            capsize=5,
            ecolor="lightgray",
            color=line_colour,
            elinewidth=1.5,
            label=legend_label,
        )

        if (attribute_idx + 1) >= _n:
            break

    if ylim is not None:
        ax.set_ylim(*ylim)

    if x_label is not None:
        ax.set_xlabel(x_label)
    if y_label is not None:
        ax.set_ylabel(y_label)

    if title is not None and not disable_title:
        ax.set_title(title)

    if num_groups > 1:
        legend_kwargs = {}

        if legend_title is not None:
            legend_kwargs["title"] = legend_title

        ax.legend(**legend_kwargs)

    output_fig = get_ax_figure(ax)
    plt.close(output_fig)

    return (output_fig, ax)


def plot_bar(
    data: model.model.ContaminationModel | List[float],
    attributes: str,
    x: List[str] | None = None,
    ylim: Optional[List[float]] = None,
    ax: Optional[matplotlib.axes.Axes] = None,
    step: int | float = -1,
    x_label: Optional[str] = None,
    y_label: Optional[str] = None,
    title: Optional[str] = None,
    disable_title: bool = False,
    max_step: int | float | None = None,
) -> Tuple[matplotlib.figure.Figure, matplotlib.axes.Axes]:
    """Plot a bar chart with values from a model run

    Args:
        data (List[float]): A list of values
        attributes (Optional[str], optional): The name of the series to model.
        x (List[str]): A list of values for the X axis
        ylim (Optional[List[float]], optional): The expected range of values for y axis. Defaults to None.
        ax (Optional[matplotlib.axes.Axes], optional): A pre-existing axis. Pass if you are building a multi-plot. Defaults to None.
        step (float): Step to get the data from (on the scale of the datacollector). Can also be a fraction, will be converted to an absolute step.
        x_label (Optional[str], optional): The label for the X axis. Defaults to None.
        y_label (Optional[str], optional): The label for the Y axis. Defaults to None.
        title (Optional[str], optional): The title for the graph. Defaults to None.
        disable_title (bool, optional): Whether to show a title for this graph. Defaults to False.

    Returns:
        Tuple[matplotlib.figure.Figure, matplotlib.axes.Axes]: The finished graph
    """

    # Get the right data based on the supplied arguments
    value_list = get_value_lists(data, attributes)[0]
    # Convert to absolute step
    _step = convert_step(step, len(value_list))
    # Get the data from the right step
    value_list = value_list[_step, :]

    fix, ax = check_ax(ax, disable_title)

    if x is None:
        _x = [str(x) for x in list(range(len(value_list)))]
    else:
        _x = x

    ax.bar(_x, value_list, edgecolor="black")

    if ylim is not None:
        ax.set_ylim(*ylim)

    if x_label is not None:
        ax.set_xlabel(x_label)
    if y_label is not None:
        ax.set_ylabel(y_label)

    if title is not None and not disable_title:
        ax.set_title(title)

    output_fig = get_ax_figure(ax)
    plt.close(output_fig)

    return (output_fig, ax)


def plot_confusion(
    data: model.model.ContaminationModel | List[float],
    attributes: str,
    ax: Optional[matplotlib.axes.Axes] = None,
    step: int | float | None = -1,
    n: int | None = None,
    x_label: Optional[str] = None,
    y_label: Optional[str] = None,
    title: Optional[str] = None,
    disable_title: bool = False,
    max_step: int | float | None = None,
    no_fracs: bool = True,
) -> Tuple[matplotlib.figure.Figure, matplotlib.axes.Axes]:
    """Plot a bar chart with values from a model run

    Args:
        data (List[float]): A list of values
        attributes (Optional[str], optional): The name of the series to model.
        ax (Optional[matplotlib.axes.Axes], optional): A pre-existing axis. Pass if you are building a multi-plot. Defaults to None.
        step (int | None): Step to get the data from (on the scale of the datacollector). Can also be a fraction, will be converted to an absolute step. If set to None, will take the mean across all steps.
        n (int | None): Top n constructions to show confusion for. Defaults to None.
        x_label (Optional[str], optional): The label for the X axis. Defaults to None.
        y_label (Optional[str], optional): The label for the Y axis. Defaults to None.
        title (Optional[str], optional): The title for the graph. Defaults to None.
        no_fracs (bool, optional): Whether to round any counts. Defaults to True.

    Returns:
        Tuple[matplotlib.figure.Figure, matplotlib.axes.Axes]: The finished graph
    """

    # Get the right data based on the supplied arguments
    value_list = get_value_lists(data, attributes)[0]

    if step is not None:
        # Get the data from the right step
        # Convert to absolute step
        _step = convert_step(step, len(value_list))
        matrix = value_list[_step, :]

        # Adjust title
        if title is not None:
            title = f"{title} (t={_step})"
    else:
        # Take mean across step axis
        matrix = value_list.mean(axis=0)

    # How many rows to show?
    _n = matrix.shape[0] if n is None else n

    fix, ax = check_ax(ax, disable_title)

    row_sums = matrix.sum(axis=1, keepdims=True)
    normalized_confusion_matrix = np.where(row_sums > 0, matrix / row_sums, 0)
    ax.matshow(normalized_confusion_matrix[0:_n, 0:_n])

    print(matrix)

    # Print counts
    for i in range(_n):
        for j in range(_n):
            # Get count from the confusion matrix
            count = matrix[i, j]

            # Determine color based on background darkness for readability
            # We check the normalized value to decide if text should be white or black
            color = "white" if normalized_confusion_matrix[i, j] < 0.5 else "black"

            # x is the column index, y is the row index
            count_display = f"{count}" if not no_fracs else f"{int(count)}"
            ax.text(j, i, count_display, ha="center", va="center", color=color)

    ax.set_xticks(range(_n))
    ax.set_yticks(range(_n))

    tick_labels = ["TY", "TX", "C", "C??"][:_n]
    ax.set_xticklabels(tick_labels)
    ax.set_yticklabels(tick_labels)

    if x_label is not None:
        ax.set_xlabel(x_label)
    if y_label is not None:
        ax.set_ylabel(y_label)

    if title is not None and not disable_title:
        ax.set_title(title)

    output_fig = get_ax_figure(ax)
    plt.close(output_fig)

    return (output_fig, ax)
