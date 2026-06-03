"""Feature-level anomaly generators for tabular ML experiments.

The helpers in this module are designed to create anomalies that are commonly
surfaced by Evidently-style monitoring and data quality checks, including:

- distribution drift for numerical and categorical features
- missing value spikes
- out-of-range values
- outliers and infinite values
- cardinality and category-balance shifts
- constant-value collapse and precision loss

Each function returns a modified copy of the input ``pandas.Series``.
"""

from __future__ import annotations


_NUMERICAL_ANOMALY_FUNCTIONS = [
    "add_gaussian_noise",
    "collapse_numeric_to_constant",
    "force_numeric_out_of_range",
    "inject_numeric_outliers",
    "quantize_numeric_values",
    "scale_numeric_values",
]


_CATEGORICAL_ANOMALY_FUNCTIONS = [
    "replace_with_random_categories",
    "introduce_unseen_categories",
    "collapse_categories",
    "swap_categories",
    # "merge_categories",
    # "add_category_typos", нестабильная штука
    # "alter_string_case",
    "add_string_affixes",
    # "add_whitespace_noise",
]


_GENERIC_ANOMALY_FUNCTIONS = [
    "replace_ratio_equal_to_value",
    # "shuffle_feature_values",
    "inject_missing_values",
]


ANOMALY_FUNCTIONS_BY_TYPE = {
    "numerical": _NUMERICAL_ANOMALY_FUNCTIONS,
    "categorical": _CATEGORICAL_ANOMALY_FUNCTIONS,
    "generic": _GENERIC_ANOMALY_FUNCTIONS,
}


_ANOMALY_FUNCTION_NAMES = [
    *_NUMERICAL_ANOMALY_FUNCTIONS,
    *_CATEGORICAL_ANOMALY_FUNCTIONS,
    *_GENERIC_ANOMALY_FUNCTIONS,
]


__all__ = [
    "ANOMALY_FUNCTIONS_BY_TYPE",
    "AnomalyStep",
    "DataFrameAnomalyPipeline",
    "apply_anomalies_to_dataframe",
    "build_hard_monitoring_anomaly_dataframe",
    "build_auto_anomaly_params",
    "create_hard_monitoring_anomalies",
    "create_multiple_anomalies",
    "create_singular_anomalies",
    "get_anomaly_registry",
    *_ANOMALY_FUNCTION_NAMES,
]


import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype

RandomState = int | np.random.Generator | None
AnomalyFunction = Callable[..., pd.Series]


# Shared helpers

# функции помощники (странные)
def _validate_series(feature: pd.Series) -> pd.Series:
    if not isinstance(feature, pd.Series):
        raise TypeError("feature must be a pandas Series.")
    return feature


def _get_rng(random_state: RandomState) -> np.random.Generator:
    if isinstance(random_state, np.random.Generator):
        return random_state
    return np.random.default_rng(random_state)


def _validate_ratio(ratio: float) -> float:
    if not 0.0 <= ratio <= 1.0:
        raise ValueError("ratio must be between 0 and 1 inclusive.")
    return ratio


def _resolve_count(pool_size: int, ratio: float) -> int:
    _validate_ratio(ratio)
    if pool_size <= 0 or ratio == 0:
        return 0
    return min(pool_size, max(1, int(math.ceil(pool_size * ratio))))


def _normalize_mask(feature: pd.Series, mask: Any = None) -> np.ndarray:
    if mask is None:
        return np.ones(len(feature), dtype=bool)

    if callable(mask):
        mask = mask(feature)

    if isinstance(mask, pd.Series):
        if len(mask) != len(feature):
            mask = mask.reindex(feature.index, fill_value=False)
        return mask.fillna(False).to_numpy(dtype=bool)

    array_mask = np.asarray(mask, dtype=bool)
    if len(array_mask) != len(feature):
        raise ValueError("mask must have the same length as feature.")
    return array_mask


def _sample_positions(
    feature: pd.Series,
    ratio: float,
    random_state: RandomState = None,
    mask: Any = None,
) -> np.ndarray:
    eligible_mask = _normalize_mask(feature, mask)
    eligible_positions = np.flatnonzero(eligible_mask)
    count = _resolve_count(len(eligible_positions), ratio)
    if count == 0:
        return np.array([], dtype=int)

    rng = _get_rng(random_state)
    positions = np.asarray(
        rng.choice(eligible_positions, size=count, replace=False),
        dtype=int,
    )
    positions.sort()
    return positions


def _scalar_equal(left: Any, right: Any) -> bool:
    if pd.isna(left) and pd.isna(right):
        return True
    return left == right


def _values_equal(feature: pd.Series, target_value: Any) -> np.ndarray:
    if pd.isna(target_value):
        return feature.isna().to_numpy()
    return feature.eq(target_value).fillna(False).to_numpy()


def _safe_assign(
    feature: pd.Series,
    positions: np.ndarray,
    values: Any,
) -> pd.Series:
    result = _prepare_series_for_assignment(feature, values)
    try:
        result.iloc[positions] = values
    except (TypeError, ValueError):
        result = result.astype("object")
        result.iloc[positions] = values
    return result


def _assignment_values_list(values: Any) -> list[Any]:
    if isinstance(values, pd.Series):
        return values.tolist()
    if isinstance(values, np.ndarray):
        return values.reshape(-1).tolist()
    if isinstance(values, (list, tuple)):
        return list(values)
    return [values]


def _is_numeric_scalar(value: Any) -> bool:
    return isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(
        value,
        (bool, np.bool_),
    )


def _prepare_series_for_assignment(feature: pd.Series, values: Any) -> pd.Series:
    result = feature.copy(deep=True)
    assignment_values = _assignment_values_list(values)

    if isinstance(result.dtype, pd.CategoricalDtype):
        return result.astype("object")

    if is_bool_dtype(result):
        if any(not isinstance(value, (bool, np.bool_)) and not pd.isna(value) for value in assignment_values):
            return result.astype("object")
        return result

    if not is_numeric_dtype(result):
        return result

    if any(not _is_numeric_scalar(value) and not pd.isna(value) for value in assignment_values):
        return result.astype("object")

    needs_float = any(
        pd.isna(value)
        or (
            isinstance(value, (float, np.floating))
            and (not np.isfinite(value) or not float(value).is_integer())
        )
        for value in assignment_values
    )
    if needs_float:
        return result.astype(float)

    return result


def _numeric_series(feature: pd.Series, func_name: str) -> pd.Series:
    feature = _validate_series(feature)
    if not is_numeric_dtype(feature) or is_bool_dtype(feature):
        raise TypeError(f"{func_name} expects a numeric pandas Series.")
    return pd.to_numeric(feature, errors="coerce").astype(float).copy(deep=True)


def _finite_mask(feature: pd.Series) -> np.ndarray:
    return np.isfinite(feature.to_numpy())


def _string_positions(feature: pd.Series) -> np.ndarray:
    return np.flatnonzero(
        feature.map(lambda value: isinstance(value, str) and value != "").to_numpy()
    )


def _feature_display_name(feature: pd.Series) -> str:
    return str(feature.name) if feature.name is not None else "unnamed feature"


def _format_percentage(count: int, total: int) -> str:
    if total <= 0:
        return "0%"

    percentage = (count / total) * 100
    return f"{percentage:.1f}".rstrip("0").rstrip(".") + "%"


def _describe_value(value: Any) -> str:
    if isinstance(value, str):
        return f"'{value}'"
    if isinstance(value, pd.Series):
        return repr(value.tolist())
    if isinstance(value, np.ndarray):
        return repr(value.reshape(-1).tolist())
    if isinstance(value, (list, tuple)):
        return repr(list(value))

    try:
        if pd.isna(value):
            return "NaN"
    except TypeError:
        pass

    if isinstance(value, (float, np.floating)):
        if np.isposinf(value):
            return "positive infinity"
        if np.isneginf(value):
            return "negative infinity"

    return repr(value)


def _build_anomaly_summary(feature: pd.Series, modified_count: int, action: str) -> str:
    feature_name = _feature_display_name(feature)
    percentage = _format_percentage(modified_count, len(feature))
    return (
        f"{modified_count} values ({percentage} of variable {feature_name}) {action}."
    )


def _attach_anomaly_explanation(
    result: pd.Series,
    anomaly_explanation: str,
) -> pd.Series:
    result.attrs["anomaly_explanation"] = anomaly_explanation
    return result


def _non_empty_sequence(values: Sequence[Any], arg_name: str) -> list[Any]:
    values = list(values)
    if len(values) == 0:
        raise ValueError(f"{arg_name} must contain at least one value.")
    return values


def _mutate_string_typo(value: str, rng: np.random.Generator) -> str:
    alphabet = "abcdefghijklmnopqrstuvwxyz0123456789"

    if len(value) == 0:
        return value

    operations = ["replace", "insert"]
    if len(value) > 1:
        operations.extend(["delete", "swap"])

    operation = rng.choice(operations)
    position = int(rng.integers(0, len(value)))
    replacement = rng.choice(list(alphabet))

    if operation == "replace":
        return value[:position] + replacement + value[position + 1 :]
    if operation == "insert":
        return value[:position] + replacement + value[position:]
    if operation == "delete":
        return value[:position] + value[position + 1 :]

    swap_position = min(position + 1, len(value) - 1)
    if swap_position == position:
        swap_position = max(position - 1, 0)
    chars = list(value)
    chars[position], chars[swap_position] = chars[swap_position], chars[position]
    return "".join(chars)


@dataclass(slots=True)
class AnomalyStep:
    """One dataframe-level anomaly instruction."""

    function_name: str
    feature_name: str
    params: dict[str, Any] = field(default_factory=dict)


def _normalize_anomaly_step(step: AnomalyStep | Mapping[str, Any]) -> AnomalyStep:
    if isinstance(step, AnomalyStep):
        return step

    if not isinstance(step, Mapping):
        raise TypeError(
            "Each step must be an AnomalyStep or a mapping with function/feature metadata."
        )

    function_name = step.get("function_name", step.get("function", step.get("name")))
    feature_name = step.get("feature_name", step.get("feature", step.get("column")))

    if function_name is None:
        raise ValueError(
            "Each step must provide 'function_name' (or alias 'function'/'name')."
        )
    if feature_name is None:
        raise ValueError(
            "Each step must provide 'feature_name' (or alias 'feature'/'column')."
        )

    raw_params = step.get("params")
    if raw_params is None:
        ignored_keys = {
            "function_name",
            "function",
            "name",
            "feature_name",
            "feature",
            "column",
        }
        raw_params = {key: value for key, value in step.items() if key not in ignored_keys}

    if not isinstance(raw_params, Mapping):
        raise TypeError("Step 'params' must be a mapping if provided.")

    return AnomalyStep(
        function_name=str(function_name),
        feature_name=str(feature_name),
        params=dict(raw_params),
    )


def get_anomaly_registry() -> dict[str, AnomalyFunction]:
    """Return all exported anomaly functions keyed by function name."""

    return {
        name: globals()[name]
        for name in _ANOMALY_FUNCTION_NAMES
        if name in globals() and callable(globals()[name])
    }


def apply_anomalies_to_dataframe(
    dataframe: pd.DataFrame,
    steps: Sequence[AnomalyStep | Mapping[str, Any]],
    *,
    registry: Mapping[str, AnomalyFunction] | None = None,
) -> pd.DataFrame:
    """Apply a sequence of feature-level anomaly functions to a dataframe copy.

    Parameters
    ----------
    dataframe:
        Source dataframe that should remain unchanged.
    steps:
        Sequence of anomaly instructions. Each item can be an ``AnomalyStep`` or
        a mapping like ``{"function_name": "...", "feature_name": "...", "params": {...}}``.
        For convenience, top-level extra keys are also treated as params, e.g.
        ``{"function_name": "shift_numeric_values", "feature_name": "Age", "shift": 10}``.
    registry:
        Optional custom function registry. By default, all functions exported in
        this module are available.

    Returns
    -------
    pandas.DataFrame
        A deep copy of the dataframe with all requested transformations applied
        in order.
    """

    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError("dataframe must be a pandas DataFrame.")

    available_functions = dict(get_anomaly_registry() if registry is None else registry)
    result = dataframe.copy(deep=True)
    anomaly_explanations: list[dict[str, Any]] = []

    for step_index, raw_step in enumerate(steps, start=1):
        step = _normalize_anomaly_step(raw_step)

        if step.feature_name not in result.columns:
            raise KeyError(
                f"Step {step_index}: feature '{step.feature_name}' is not present in the dataframe."
            )

        anomaly_function = available_functions.get(step.function_name)
        if anomaly_function is None:
            available_names = ", ".join(sorted(available_functions))
            raise ValueError(
                f"Step {step_index}: unknown anomaly function '{step.function_name}'. "
                f"Available functions: {available_names}"
            )

        transformed_feature = anomaly_function(result[step.feature_name], **step.params)
        if not isinstance(transformed_feature, pd.Series):
            raise TypeError(
                f"Step {step_index}: anomaly function '{step.function_name}' must return a pandas Series."
            )

        anomaly_explanations.append(
            {
                "step_index": step_index,
                "feature_name": step.feature_name,
                "function_name": step.function_name,
                "anomaly_explanation": str(
                    transformed_feature.attrs.get("anomaly_explanation", "")
                ),
            }
        )
        result[step.feature_name] = transformed_feature

    result.attrs["anomaly_explanations"] = anomaly_explanations
    return result


class DataFrameAnomalyPipeline:
    """Apply named anomaly steps to dataframe columns in sequence."""

    def __init__(self, registry: Mapping[str, AnomalyFunction] | None = None) -> None:
        self.registry = dict(get_anomaly_registry() if registry is None else registry)

    def apply(
        self,
        dataframe: pd.DataFrame,
        steps: Sequence[AnomalyStep | Mapping[str, Any]],
    ) -> pd.DataFrame:
        return apply_anomalies_to_dataframe(
            dataframe,
            steps,
            registry=self.registry,
        )


# Generic anomalies

def replace_ratio_equal_to_value(
    feature: pd.Series,
    target_value: Any,
    replacement_value: Any,
    ratio: float,
    random_state: RandomState = None,
) -> pd.Series:
    """Replace a ratio of rows whose value is equal to ``target_value``."""

    feature = _validate_series(feature)
    target_mask = _values_equal(feature, target_value)
    if not target_mask.any():
        raise ValueError("No rows match target_value.")

    positions = _sample_positions(feature, ratio, random_state, target_mask)
    result = _safe_assign(feature, positions, replacement_value)
    anomaly_explanation = _build_anomaly_summary(
        feature,
        len(positions),
        (
            f"equal to {_describe_value(target_value)} were replaced with "
            f"{_describe_value(replacement_value)}"
        ),
    )
    return _attach_anomaly_explanation(result, anomaly_explanation)


def shuffle_feature_values(
    feature: pd.Series,
    ratio: float = 1.0,
    random_state: RandomState = None,
) -> pd.Series:
    """Shuffle a subset of feature values without changing the value pool."""

    feature = _validate_series(feature)
    rng = _get_rng(random_state)
    positions = _sample_positions(feature, ratio, rng)
    result = feature.copy(deep=True)
    modified_count = 0
    if len(positions) >= 2:
        shuffled_values = feature.iloc[positions].to_numpy(copy=True)
        rng.shuffle(shuffled_values)
        result.iloc[positions] = shuffled_values
        modified_count = len(positions)

    anomaly_explanation = _build_anomaly_summary(
        feature,
        modified_count,
        "were randomly permuted without changing the overall value pool",
    )
    return _attach_anomaly_explanation(result, anomaly_explanation)


def inject_missing_values(
    feature: pd.Series,
    ratio: float,
    random_state: RandomState = None,
    missing_value: Any = np.nan,
) -> pd.Series:
    """Inject missing values into a ratio of currently non-missing rows."""

    feature = _validate_series(feature)
    positions = _sample_positions(feature, ratio, random_state, feature.notna())
    result = _safe_assign(feature, positions, missing_value)
    anomaly_explanation = _build_anomaly_summary(
        feature,
        len(positions),
        f"were replaced with {_describe_value(missing_value)}",
    )
    return _attach_anomaly_explanation(result, anomaly_explanation)


# Numerical feature anomalies

def scale_numeric_values(
    feature: pd.Series,
    factor: float,
    ratio: float = 1.0,
    center: float | None = None,
    random_state: RandomState = None,
) -> pd.Series:
    """Scale numeric values around a center to alter spread/variance."""

    result = _numeric_series(feature, "scale_numeric_values")
    finite_values = result[_finite_mask(result)]
    positions = np.array([], dtype=int)
    anchor = None
    if not finite_values.empty:
        anchor = float(finite_values.mean()) if center is None else float(center)
        positions = _sample_positions(result, ratio, random_state, _finite_mask(result))
        result.iloc[positions] = anchor + (result.iloc[positions] - anchor) * factor

    center_description = f" around the center {anchor}" if anchor is not None else ""
    anomaly_explanation = _build_anomaly_summary(
        feature,
        len(positions),
        f"were rescaled by a factor of {factor}{center_description}",
    )
    return _attach_anomaly_explanation(result, anomaly_explanation)


def add_gaussian_noise(
    feature: pd.Series,
    std: float,
    ratio: float = 1.0,
    mean: float = 0.0,
    random_state: RandomState = None,
) -> pd.Series:
    """Add Gaussian noise to a subset of numeric values."""

    if std < 0:
        raise ValueError("std must be non-negative.")

    result = _numeric_series(feature, "add_gaussian_noise")
    rng = _get_rng(random_state)
    positions = _sample_positions(result, ratio, rng, _finite_mask(result))
    noise = rng.normal(loc=mean, scale=std, size=len(positions))
    result.iloc[positions] = result.iloc[positions] + noise
    anomaly_explanation = _build_anomaly_summary(
        feature,
        len(positions),
        f"received additive Gaussian noise with mean {mean} and standard deviation {std}",
    )
    return _attach_anomaly_explanation(result, anomaly_explanation)


def inject_numeric_outliers(
    feature: pd.Series,
    ratio: float,
    severity: float = 3.0,
    direction: str = "high",
    random_state: RandomState = None,
) -> pd.Series:
    """Create outliers using the feature mean and standard deviation."""

    if severity <= 0:
        raise ValueError("severity must be positive.")

    result = _numeric_series(feature, "inject_numeric_outliers")
    rng = _get_rng(random_state)
    finite_values = result[_finite_mask(result)]
    direction = direction.lower()
    positions = np.array([], dtype=int)
    if finite_values.empty:
        anomaly_explanation = _build_anomaly_summary(
            feature,
            len(positions),
            f"were replaced with {direction} outliers at severity {severity}",
        )
        return _attach_anomaly_explanation(result, anomaly_explanation)

    center = float(finite_values.mean())
    spread = float(finite_values.std(ddof=0))
    if spread == 0:
        spread = max(abs(center) * 0.1, 1.0)

    positions = _sample_positions(result, ratio, rng, _finite_mask(result))
    if direction == "high":
        signs = np.ones(len(positions))
    elif direction == "low":
        signs = -np.ones(len(positions))
    elif direction == "both":
        signs = rng.choice(np.array([-1.0, 1.0]), size=len(positions), replace=True)
    else:
        raise ValueError("direction must be 'high', 'low', or 'both'.")

    magnitudes = severity * spread * rng.uniform(1.0, 1.5, size=len(positions))
    result.iloc[positions] = center + signs * magnitudes
    anomaly_explanation = _build_anomaly_summary(
        feature,
        len(positions),
        f"were replaced with {direction} outliers at severity {severity}",
    )
    return _attach_anomaly_explanation(result, anomaly_explanation)


def force_numeric_out_of_range(
    feature: pd.Series,
    lower_bound: float,
    upper_bound: float,
    ratio: float,
    side: str = "high",
    margin: float = 0.1,
    random_state: RandomState = None,
) -> pd.Series:
    """Replace values with values that fall outside an expected numeric range."""

    if lower_bound >= upper_bound:
        raise ValueError("lower_bound must be smaller than upper_bound.")
    if margin <= 0:
        raise ValueError("margin must be positive.")

    result = _numeric_series(feature, "force_numeric_out_of_range")
    rng = _get_rng(random_state)
    positions = _sample_positions(result, ratio, rng, _finite_mask(result))
    span = upper_bound - lower_bound
    overshoot = span * margin
    side = side.lower()

    if side == "high":
        new_values = rng.uniform(
            upper_bound + overshoot,
            upper_bound + 2 * overshoot,
            size=len(positions),
        )
    elif side == "low":
        new_values = rng.uniform(
            lower_bound - 2 * overshoot,
            lower_bound - overshoot,
            size=len(positions),
        )
    elif side == "both":
        signs = rng.choice(np.array([-1.0, 1.0]), size=len(positions), replace=True)
        high_values = rng.uniform(
            upper_bound + overshoot,
            upper_bound + 2 * overshoot,
            size=len(positions),
        )
        low_values = rng.uniform(
            lower_bound - 2 * overshoot,
            lower_bound - overshoot,
            size=len(positions),
        )
        new_values = np.where(signs > 0, high_values, low_values)
    else:
        raise ValueError("side must be 'high', 'low', or 'both'.")

    result.iloc[positions] = new_values
    anomaly_explanation = _build_anomaly_summary(
        feature,
        len(positions),
        (
            f"were moved outside the range [{lower_bound}, {upper_bound}] "
            f"on the {side} side"
        ),
    )
    return _attach_anomaly_explanation(result, anomaly_explanation)


def collapse_numeric_to_constant(
    feature: pd.Series,
    ratio: float = 1.0,
    constant: float | None = None,
    random_state: RandomState = None,
) -> pd.Series:
    """Collapse a subset of numeric rows to the same constant value."""

    result = _numeric_series(feature, "collapse_numeric_to_constant")
    finite_values = result[_finite_mask(result)]
    positions = np.array([], dtype=int)
    fill_value = None
    if not finite_values.empty:
        fill_value = float(finite_values.median()) if constant is None else float(constant)
        positions = _sample_positions(result, ratio, random_state, _finite_mask(result))
        result.iloc[positions] = fill_value

    fill_description = (
        _describe_value(fill_value) if fill_value is not None else "a constant value"
    )
    anomaly_explanation = _build_anomaly_summary(
        feature,
        len(positions),
        f"were collapsed to the constant value {fill_description}",
    )
    return _attach_anomaly_explanation(result, anomaly_explanation)


def quantize_numeric_values(
    feature: pd.Series,
    step: float,
    ratio: float = 1.0,
    random_state: RandomState = None,
) -> pd.Series:
    """Reduce numeric precision by snapping values to a fixed step size."""

    if step <= 0:
        raise ValueError("step must be positive.")

    result = _numeric_series(feature, "quantize_numeric_values")
    positions = _sample_positions(result, ratio, random_state, _finite_mask(result))
    result.iloc[positions] = np.round(result.iloc[positions] / step) * step
    anomaly_explanation = _build_anomaly_summary(
        feature,
        len(positions),
        f"were quantized to the nearest multiple of {step}",
    )
    return _attach_anomaly_explanation(result, anomaly_explanation)

# Categorical feature anomalies

def replace_with_random_categories(
    feature: pd.Series,
    ratio: float,
    categories: Sequence[Any] | None = None,
    exclude_current: bool = False,
    random_state: RandomState = None,
) -> pd.Series:
    """Replace categorical values with random categories from a given pool."""

    feature = _validate_series(feature)
    rng = _get_rng(random_state)
    result = feature.astype("object").copy(deep=True)
    positions = _sample_positions(result, ratio, rng, result.notna())

    if categories is None:
        pool = list(pd.unique(result.dropna()))
    else:
        pool = _non_empty_sequence(categories, "categories")

    if not pool:
        raise ValueError("No categories available for replacement.")

    if exclude_current:
        for position in positions:
            current_value = result.iat[position]
            allowed_values = [value for value in pool if not _scalar_equal(value, current_value)]
            if not allowed_values:
                raise ValueError("exclude_current=True leaves no replacement choices.")
            result.iat[position] = rng.choice(allowed_values)
        anomaly_explanation = _build_anomaly_summary(
            feature,
            len(positions),
            "were replaced with randomly sampled categories different from their original values",
        )
        return _attach_anomaly_explanation(result, anomaly_explanation)

    replacements = rng.choice(np.asarray(pool, dtype=object), size=len(positions), replace=True)
    result.iloc[positions] = replacements
    anomaly_explanation = _build_anomaly_summary(
        feature,
        len(positions),
        "were replaced with randomly sampled categories",
    )
    return _attach_anomaly_explanation(result, anomaly_explanation)


def introduce_unseen_categories(
    feature: pd.Series,
    ratio: float,
    new_categories: Sequence[Any],
    random_state: RandomState = None,
) -> pd.Series:
    """Inject categories that are absent or rare in the original feature."""

    feature = _validate_series(feature)
    pool = _non_empty_sequence(new_categories, "new_categories")
    existing_values = set(pd.unique(feature.dropna()))
    if all(category in existing_values for category in pool if not pd.isna(category)):
        raise ValueError("Provide at least one category that is not already present.")

    rng = _get_rng(random_state)
    result = feature.astype("object").copy(deep=True)
    positions = _sample_positions(result, ratio, rng, result.notna())
    replacements = rng.choice(np.asarray(pool, dtype=object), size=len(positions), replace=True)
    result.iloc[positions] = replacements
    anomaly_explanation = _build_anomaly_summary(
        feature,
        len(positions),
        f"were replaced with unseen categories drawn from {_describe_value(pool)}",
    )
    return _attach_anomaly_explanation(result, anomaly_explanation)


def collapse_categories(
    feature: pd.Series,
    dominant_category: Any,
    ratio: float = 1.0,
    random_state: RandomState = None,
) -> pd.Series:
    """Collapse a subset of rows to the same category."""

    feature = _validate_series(feature)
    result = feature.astype("object").copy(deep=True)
    positions = _sample_positions(result, ratio, random_state, result.notna())
    result.iloc[positions] = dominant_category
    anomaly_explanation = _build_anomaly_summary(
        feature,
        len(positions),
        f"were collapsed into the dominant category {_describe_value(dominant_category)}",
    )
    return _attach_anomaly_explanation(result, anomaly_explanation)


def swap_categories(
    feature: pd.Series,
    first_category: Any,
    second_category: Any,
    ratio: float = 1.0,
    random_state: RandomState = None,
) -> pd.Series:
    """Swap two categories for a subset of rows."""

    feature = _validate_series(feature)
    result = feature.astype("object").copy(deep=True)
    category_mask = _values_equal(result, first_category) | _values_equal(result, second_category)
    if not category_mask.any():
        raise ValueError("No rows contain first_category or second_category.")

    positions = _sample_positions(result, ratio, random_state, category_mask)
    for position in positions:
        if _scalar_equal(result.iat[position], first_category):
            result.iat[position] = second_category
        elif _scalar_equal(result.iat[position], second_category):
            result.iat[position] = first_category
    anomaly_explanation = _build_anomaly_summary(
        feature,
        len(positions),
        (
            f"were swapped between {_describe_value(first_category)} and "
            f"{_describe_value(second_category)}"
        ),
    )
    return _attach_anomaly_explanation(result, anomaly_explanation)


def merge_categories(
    feature: pd.Series,
    source_categories: Sequence[Any],
    merged_category: Any,
    ratio: float = 1.0,
    random_state: RandomState = None,
) -> pd.Series:
    """Merge several categories into a single label."""

    feature = _validate_series(feature)
    sources = _non_empty_sequence(source_categories, "source_categories")
    result = feature.astype("object").copy(deep=True)
    source_mask = result.map(
        lambda value: any(_scalar_equal(value, source) for source in sources)
    ).to_numpy(dtype=bool)
    if not source_mask.any():
        raise ValueError("No rows contain source_categories.")

    positions = _sample_positions(result, ratio, random_state, source_mask)
    result.iloc[positions] = merged_category
    anomaly_explanation = _build_anomaly_summary(
        feature,
        len(positions),
        (
            f"belonging to {_describe_value(sources)} were merged into "
            f"{_describe_value(merged_category)}"
        ),
    )
    return _attach_anomaly_explanation(result, anomaly_explanation)


def add_category_typos(
    feature: pd.Series,
    ratio: float,
    random_state: RandomState = None,
) -> pd.Series:
    """Create label noise by injecting simple typos into string categories."""

    feature = _validate_series(feature)
    result = feature.astype("object").copy(deep=True)
    string_positions = _string_positions(result)
    if len(string_positions) == 0:
        raise ValueError("feature does not contain non-empty string values.")

    rng = _get_rng(random_state)
    mask = np.zeros(len(result), dtype=bool)
    mask[string_positions] = True
    positions = _sample_positions(result, ratio, rng, mask)
    for position in positions:
        result.iat[position] = _mutate_string_typo(result.iat[position], rng)
    anomaly_explanation = _build_anomaly_summary(
        feature,
        len(positions),
        "received synthetic typographical errors",
    )
    return _attach_anomaly_explanation(result, anomaly_explanation)


def alter_string_case(
    feature: pd.Series,
    ratio: float,
    mode: str = "upper",
    random_state: RandomState = None,
) -> pd.Series:
    """Alter case formatting in a subset of string categories."""

    feature = _validate_series(feature)
    result = feature.astype("object").copy(deep=True)
    string_positions = _string_positions(result)
    if len(string_positions) == 0:
        raise ValueError("feature does not contain non-empty string values.")

    mode = mode.lower()
    transforms = {
        "upper": str.upper,
        "lower": str.lower,
        "title": str.title,
        "swapcase": str.swapcase,
    }
    if mode not in transforms:
        raise ValueError("mode must be 'upper', 'lower', 'title', or 'swapcase'.")

    mask = np.zeros(len(result), dtype=bool)
    mask[string_positions] = True
    positions = _sample_positions(result, ratio, random_state, mask)
    transform = transforms[mode]
    for position in positions:
        result.iat[position] = transform(result.iat[position])
    anomaly_explanation = _build_anomaly_summary(
        feature,
        len(positions),
        f"had their string case transformed using the {mode} mode",
    )
    return _attach_anomaly_explanation(result, anomaly_explanation)


def add_string_affixes(
    feature: pd.Series,
    ratio: float,
    prefix: str = "",
    suffix: str = "",
    random_state: RandomState = None,
) -> pd.Series:
    """Add prefixes or suffixes to a subset of string categories."""

    if not prefix and not suffix:
        raise ValueError("At least one of prefix or suffix must be provided.")

    feature = _validate_series(feature)
    result = feature.astype("object").copy(deep=True)
    string_positions = _string_positions(result)
    if len(string_positions) == 0:
        raise ValueError("feature does not contain non-empty string values.")

    mask = np.zeros(len(result), dtype=bool)
    mask[string_positions] = True
    positions = _sample_positions(result, ratio, random_state, mask)
    for position in positions:
        result.iat[position] = f"{prefix}{result.iat[position]}{suffix}"
    anomaly_explanation = _build_anomaly_summary(
        feature,
        len(positions),
        (
            f"received the prefix {_describe_value(prefix)} and suffix "
            f"{_describe_value(suffix)}"
        ),
    )
    return _attach_anomaly_explanation(result, anomaly_explanation)


def add_whitespace_noise(
    feature: pd.Series,
    ratio: float,
    mode: str = "pad",
    random_state: RandomState = None,
) -> pd.Series:
    """Inject whitespace corruption into string categories."""

    feature = _validate_series(feature)
    result = feature.astype("object").copy(deep=True)
    string_positions = _string_positions(result)
    if len(string_positions) == 0:
        raise ValueError("feature does not contain non-empty string values.")

    mode = mode.lower()
    if mode not in {"pad", "surround", "double", "strip"}:
        raise ValueError("mode must be 'pad', 'surround', 'double', or 'strip'.")

    mask = np.zeros(len(result), dtype=bool)
    mask[string_positions] = True
    positions = _sample_positions(result, ratio, random_state, mask)
    for position in positions:
        value = result.iat[position]
        if mode == "pad":
            result.iat[position] = f"{value} "
        elif mode == "surround":
            result.iat[position] = f" {value} "
        elif mode == "double":
            result.iat[position] = value.replace(" ", "  ")
        else:
            result.iat[position] = value.strip()
    anomaly_explanation = _build_anomaly_summary(
        feature,
        len(positions),
        f"received whitespace corruption using the {mode} mode",
    )
    return _attach_anomaly_explanation(result, anomaly_explanation)


def _sample_ratio_for_anomaly(rng: np.random.Generator) -> float:
    return round(float(rng.uniform(0.2, 0.8)), 4)


def _sample_random_state(rng: np.random.Generator) -> int:
    return int(rng.integers(0, np.iinfo(np.int32).max))


def _slugify_name(value: Any) -> str:
    slug = re.sub(r"[^0-9A-Za-z]+", "_", str(value)).strip("_").lower()
    return slug or "feature"


def _get_non_missing_values(feature: pd.Series) -> pd.Series:
    return _validate_series(feature).dropna()


def _feature_has_strings(feature: pd.Series) -> bool:
    feature = _validate_series(feature).astype("object")
    return len(_string_positions(feature)) > 0


def _choose_mode_value(feature: pd.Series) -> Any:
    observed = _get_non_missing_values(feature)
    if observed.empty:
        raise ValueError("feature does not contain non-missing values.")

    return observed.value_counts(dropna=True).index.tolist()[0]


def _choose_distinct_observed_value(
    feature: pd.Series,
    current_value: Any,
    rng: np.random.Generator,
) -> Any | None:
    unique_values = [
        value
        for value in pd.unique(_get_non_missing_values(feature))
        if not _scalar_equal(value, current_value)
    ]
    if not unique_values:
        return None
    return rng.choice(np.asarray(unique_values, dtype=object))


def _build_unseen_categories(feature: pd.Series, count: int = 1) -> list[Any]:
    observed = _get_non_missing_values(feature)
    existing_values = set(pd.unique(observed))
    if count <= 0:
        return []

    if is_numeric_dtype(observed) and not is_bool_dtype(observed):
        numeric_observed = pd.to_numeric(observed, errors="coerce")
        finite_values = numeric_observed[np.isfinite(numeric_observed)]
        start_value = int(math.ceil(float(finite_values.max()))) + 1 if not finite_values.empty else 1
        generated: list[Any] = []
        candidate = start_value
        while len(generated) < count:
            if candidate not in existing_values:
                generated.append(candidate)
            candidate += 1
        return generated

    generated = []
    candidate_index = 1
    while len(generated) < count:
        candidate = f"__ANOMALY_CATEGORY_{candidate_index}__"
        if candidate not in existing_values:
            generated.append(candidate)
        candidate_index += 1
    return generated


def _numeric_feature_stats(feature: pd.Series) -> dict[str, Any]:
    numeric_feature = _numeric_series(feature, "_numeric_feature_stats")
    finite_values = numeric_feature[_finite_mask(numeric_feature)]
    if finite_values.empty:
        raise ValueError("feature does not contain finite numeric values.")

    mean = float(finite_values.mean())
    median = float(finite_values.median())
    min_value = float(finite_values.min())
    max_value = float(finite_values.max())
    q1 = float(finite_values.quantile(0.25))
    q3 = float(finite_values.quantile(0.75))
    std = float(finite_values.std(ddof=0))
    span = max_value - min_value
    iqr = q3 - q1
    reference_scale = max(std, iqr, span * 0.25, abs(mean) * 0.1, 1.0)
    integer_like = bool(
        np.allclose(finite_values.to_numpy(dtype=float), np.round(finite_values.to_numpy(dtype=float)))
    )

    return {
        "mean": mean,
        "median": median,
        "min": min_value,
        "max": max_value,
        "q1": q1,
        "q3": q3,
        "std": std,
        "span": span,
        "iqr": iqr,
        "reference_scale": float(reference_scale),
        "integer_like": integer_like,
        "unique_count": int(finite_values.nunique(dropna=True)),
    }


def _choose_case_mode(feature: pd.Series, rng: np.random.Generator) -> str:
    string_values = [
        value
        for value in _get_non_missing_values(feature).tolist()
        if isinstance(value, str) and value != ""
    ]
    if not string_values:
        raise ValueError("feature does not contain non-empty string values.")

    transforms = {
        "upper": str.upper,
        "lower": str.lower,
        "title": str.title,
        "swapcase": str.swapcase,
    }
    valid_modes = [
        mode
        for mode, transform in transforms.items()
        if any(transform(value) != value for value in string_values)
    ]
    if not valid_modes:
        raise ValueError("feature does not have string values that can change case.")

    return str(rng.choice(np.asarray(valid_modes, dtype=object)))


def _build_replace_ratio_params(
    feature: pd.Series,
    feature_type: str,
    ratio: float,
    random_state: int,
    rng: np.random.Generator,
) -> dict[str, Any]:
    target_value = _choose_mode_value(feature)

    if feature_type == "numerical":
        stats = _numeric_feature_stats(feature)
        replacement_value = float(target_value) + (
            float(rng.choice(np.array([-1.0, 1.0])))
            * rng.uniform(0.5, 1.5)
            * stats["reference_scale"]
        )
    else:
        replacement_value = _choose_distinct_observed_value(feature, target_value, rng)
        if replacement_value is None:
            replacement_value = _build_unseen_categories(feature, count=1)[0]

    return {
        "target_value": target_value,
        "replacement_value": replacement_value,
        "ratio": ratio,
        "random_state": random_state,
    }


def build_auto_anomaly_params(
    feature: pd.Series,
    function_name: str,
    feature_type: str,
    rng: RandomState = None,
) -> dict[str, Any]:
    """Infer anomaly parameters directly from the feature values."""

    feature = _validate_series(feature)
    rng = _get_rng(rng)
    ratio = _sample_ratio_for_anomaly(rng)
    random_state = _sample_random_state(rng)
    function_name = str(function_name)
    feature_type = str(feature_type)
    observed = _get_non_missing_values(feature)
    unique_count = int(observed.nunique(dropna=True))

    if function_name == "inject_missing_values": # добавление пропущенных значений
        if observed.empty:
            raise ValueError("inject_missing_values requires at least one non-missing value.")
        return {"ratio": ratio, "random_state": random_state}

    if function_name == "shuffle_feature_values": # перемешивает значения внутри признака
        if unique_count < 2:
            raise ValueError("shuffle_feature_values requires at least two distinct values.")
        return {"ratio": ratio, "random_state": random_state}

    if function_name == "replace_ratio_equal_to_value": # замена части значений на константу
        return _build_replace_ratio_params(feature, feature_type, ratio, random_state, rng)

    if feature_type == "numerical":
        stats = _numeric_feature_stats(feature)

        if function_name == "scale_numeric_values":
            factor = rng.uniform(1.5, 3.0) if rng.random() >= 0.5 else rng.uniform(0.15, 0.6)
            center = (
                stats["mean"]
                if stats["unique_count"] > 1
                else stats["mean"] - stats["reference_scale"]
            )
            return {
                "factor": float(factor),
                "center": float(center),
                "ratio": ratio,
                "random_state": random_state,
            }

        if function_name == "add_gaussian_noise":
            std = max(stats["reference_scale"] * rng.uniform(0.25, 1.0), 1e-6)
            return {
                "std": float(std),
                "mean": 0.0,
                "ratio": ratio,
                "random_state": random_state,
            }

        if function_name == "inject_numeric_outliers":
            return {
                "ratio": ratio,
                "severity": float(rng.uniform(3.0, 6.0)),
                "direction": str(rng.choice(np.asarray(["high", "low", "both"], dtype=object))),
                "random_state": random_state,
            }

        if function_name == "force_numeric_out_of_range":
            lower_bound = stats["min"]
            upper_bound = stats["max"]
            if lower_bound == upper_bound:
                lower_bound -= stats["reference_scale"]
                upper_bound += stats["reference_scale"]

            return {
                "lower_bound": float(lower_bound),
                "upper_bound": float(upper_bound),
                "ratio": ratio,
                "side": str(rng.choice(np.asarray(["high", "low", "both"], dtype=object))),
                "margin": float(rng.uniform(0.1, 0.4)),
                "random_state": random_state,
            }

        if function_name == "collapse_numeric_to_constant":
            if stats["unique_count"] > 1:
                constant = rng.choice(
                    np.asarray([stats["median"], stats["q1"], stats["q3"]], dtype=float)
                )
            else:
                constant = stats["mean"] + stats["reference_scale"]

            return {
                "ratio": ratio,
                "constant": float(constant),
                "random_state": random_state,
            }

        if function_name == "quantize_numeric_values":
            if stats["integer_like"]:
                step = max(1.0, round(stats["reference_scale"] * rng.uniform(0.5, 1.5)))
            else:
                step = max(stats["reference_scale"] * rng.uniform(0.25, 0.75), 1e-6)

            return {"step": float(step), "ratio": ratio, "random_state": random_state}

        raise ValueError(f"'{function_name}' is not configured as a numerical anomaly.")

    if feature_type != "categorical":
        raise ValueError("feature_type must be either 'numerical' or 'categorical'.")

    if observed.empty:
        raise ValueError("categorical feature does not contain non-missing values.")

    unique_values = list(pd.unique(observed))

    if function_name == "replace_with_random_categories":
        categories = unique_values + _build_unseen_categories(feature, count=1)
        return {
            "ratio": ratio,
            "categories": categories,
            "exclude_current": True,
            "random_state": random_state,
        }

    if function_name == "introduce_unseen_categories":
        return {
            "ratio": ratio,
            "new_categories": _build_unseen_categories(feature, count=2),
            "random_state": random_state,
        }

    if function_name == "collapse_categories":
        dominant_category = (
            _choose_mode_value(feature) if unique_count > 1 else _build_unseen_categories(feature, 1)[0]
        )
        return {
            "dominant_category": dominant_category,
            "ratio": ratio,
            "random_state": random_state,
        }

    if function_name == "swap_categories":
        if unique_count < 2:
            raise ValueError("swap_categories requires at least two distinct categories.")
        most_common = observed.value_counts(dropna=True).index.tolist()[:2]
        return {
            "first_category": most_common[0],
            "second_category": most_common[1],
            "ratio": ratio,
            "random_state": random_state,
        }

    if function_name == "merge_categories":
        source_categories = unique_values[: min(2, len(unique_values))]
        return {
            "source_categories": source_categories,
            "merged_category": _build_unseen_categories(feature, count=1)[0],
            "ratio": ratio,
            "random_state": random_state,
        }

    if function_name == "add_category_typos":
        if not _feature_has_strings(feature):
            raise ValueError("add_category_typos requires string values.")
        return {"ratio": ratio, "random_state": random_state}

    if function_name == "alter_string_case":
        return {
            "ratio": ratio,
            "mode": _choose_case_mode(feature, rng),
            "random_state": random_state,
        }

    if function_name == "add_string_affixes":
        if not _feature_has_strings(feature):
            raise ValueError("add_string_affixes requires string values.")
        affix_options = np.asarray(
            [
                ("broken_", ""),
                ("", "_drift"),
                ("anomaly_", "_shift"),
            ],
            dtype=object,
        )
        prefix, suffix = affix_options[int(rng.integers(0, len(affix_options)))]
        return {
            "ratio": ratio,
            "prefix": str(prefix),
            "suffix": str(suffix),
            "random_state": random_state,
        }

    if function_name == "add_whitespace_noise":
        if not _feature_has_strings(feature):
            raise ValueError("add_whitespace_noise requires string values.")
        return {
            "ratio": ratio,
            "mode": str(rng.choice(np.asarray(["pad", "surround"], dtype=object))),
            "random_state": random_state,
        }

    raise ValueError(f"'{function_name}' is not configured as a categorical anomaly.")


def create_singular_anomalies(
    df: pd.DataFrame,
    numerical_features: Sequence[str],
    categorical_features: Sequence[str],
    path: str | Path,
    random_state: RandomState = 42,
) -> pd.DataFrame:
    """Create one anomalous dataset per feature/function pair and save it to disk.

    The function applies every suitable anomaly from ``ANOMALY_FUNCTIONS_BY_TYPE``
    to each provided feature separately. Ratios are sampled uniformly from
    ``[0.2, 0.8]`` and the remaining parameters are inferred from the feature
    values automatically.
    """

    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame.")

    output_dir = Path(path)
    output_dir.mkdir(parents=True, exist_ok=True)

    rng = _get_rng(random_state)
    manifest_columns = [
        "feature_type",
        "feature_name",
        "function_name",
        "status",
        "output_path",
        "params",
        "anomaly_explanation",
        "message",
    ]
    records: list[dict[str, Any]] = []
    feature_groups = (
        ("numerical", list(numerical_features)),
        ("categorical", list(categorical_features)),
    )

    for feature_type, feature_names in feature_groups:
        function_names = (
            ANOMALY_FUNCTIONS_BY_TYPE[feature_type] + ANOMALY_FUNCTIONS_BY_TYPE["generic"]
        )

        for feature_name in feature_names:
            if feature_name not in df.columns:
                raise KeyError(f"Feature '{feature_name}' is not present in the dataframe.")

            feature = df[feature_name]

            for function_name in function_names:
                try:
                    params = build_auto_anomaly_params(
                        feature=feature,
                        function_name=function_name,
                        feature_type=feature_type,
                        rng=rng,
                    )
                    steps = [
                        {
                            "function_name": function_name,
                            "feature_name": feature_name,
                            "params": params,
                        }
                    ]
                    df_broken = apply_anomalies_to_dataframe(df, steps)
                except Exception as exc:
                    records.append(
                        {
                            "feature_type": feature_type,
                            "feature_name": feature_name,
                            "function_name": function_name,
                            "status": "skipped",
                            "output_path": "",
                            "params": {},
                            "anomaly_explanation": "",
                            "message": str(exc),
                        }
                    )
                    continue

                explanation_records = df_broken.attrs.get("anomaly_explanations", [])
                anomaly_explanation = ""
                if explanation_records:
                    anomaly_explanation = str(
                        explanation_records[-1].get("anomaly_explanation", "")
                    )

                file_name = (
                    f"{feature_type}__{_slugify_name(feature_name)}__"
                    f"{_slugify_name(function_name)}.csv"
                )
                output_path = output_dir / file_name
                df_broken.to_csv(output_path, index=False)

                records.append(
                    {
                        "feature_type": feature_type,
                        "feature_name": feature_name,
                        "function_name": function_name,
                        "status": "created",
                        "output_path": str(output_path),
                        "params": params,
                        "anomaly_explanation": anomaly_explanation,
                        "message": "",
                    }
                )

    manifest = pd.DataFrame(records, columns=manifest_columns)
    manifest_to_save = manifest.copy()
    manifest_to_save["params"] = manifest_to_save["params"].map(
        lambda value: (
            json.dumps(value, ensure_ascii=False, default=str)
            if isinstance(value, dict)
            else ""
        )
    )
    manifest_to_save.to_csv(output_dir / "anomaly_manifest.csv", index=False)
    return manifest


def create_multiple_anomalies(
    df: pd.DataFrame,
    numerical_features: Sequence[str],
    categorical_features: Sequence[str],
    path: str | Path,
    n: int,
    random_state: RandomState = 42,
    output_filename: str = "multiple_anomalies.csv",
) -> pd.DataFrame:
    """Create one dataset with random anomalies in ``n`` random features.

    The function samples ``n`` distinct features from ``numerical_features`` and
    ``categorical_features`` combined. For each sampled feature it chooses one
    suitable anomaly function at random, infers parameters with
    ``build_auto_anomaly_params``, applies all selected anomalies to the same
    dataframe copy, and saves the resulting dataset plus a manifest to ``path``.
    """

    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame.")
    if not isinstance(n, int):
        raise TypeError("n must be an integer.")
    if n < 0:
        raise ValueError("n must be non-negative.")

    output_dir = Path(path)
    output_dir.mkdir(parents=True, exist_ok=True)

    feature_pool: list[tuple[str, str]] = []
    seen_features: set[str] = set()
    for feature_type, feature_names in (
        ("numerical", numerical_features),
        ("categorical", categorical_features),
    ):
        for feature_name in feature_names:
            feature_name = str(feature_name)
            if feature_name in seen_features:
                continue
            if feature_name not in df.columns:
                raise KeyError(f"Feature '{feature_name}' is not present in the dataframe.")
            feature_pool.append((feature_type, feature_name))
            seen_features.add(feature_name)

    if n > len(feature_pool):
        raise ValueError(
            f"n cannot be greater than the number of available features ({len(feature_pool)})."
        )

    rng = _get_rng(random_state)
    manifest_columns = [
        "feature_type",
        "feature_name",
        "function_name",
        "status",
        "output_path",
        "params",
        "anomaly_explanation",
        "message",
    ]
    records: list[dict[str, Any]] = []
    steps: list[dict[str, Any]] = []

    if n > 0:
        sampled_indices = rng.choice(len(feature_pool), size=n, replace=False)
    else:
        sampled_indices = np.array([], dtype=int)

    for sampled_index in sampled_indices:
        feature_type, feature_name = feature_pool[int(sampled_index)]
        feature = df[feature_name]
        function_names = list(
            ANOMALY_FUNCTIONS_BY_TYPE[feature_type] + ANOMALY_FUNCTIONS_BY_TYPE["generic"]
        )
        rng.shuffle(function_names)

        last_error = ""
        for function_name in function_names:
            try:
                params = build_auto_anomaly_params(
                    feature=feature,
                    function_name=function_name,
                    feature_type=feature_type,
                    rng=rng,
                )
            except Exception as exc:
                last_error = str(exc)
                continue

            steps.append(
                {
                    "function_name": function_name,
                    "feature_name": feature_name,
                    "params": params,
                }
            )
            records.append(
                {
                    "feature_type": feature_type,
                    "feature_name": feature_name,
                    "function_name": function_name,
                    "status": "created",
                    "output_path": "",
                    "params": params,
                    "anomaly_explanation": "",
                    "message": "",
                }
            )
            break
        else:
            records.append(
                {
                    "feature_type": feature_type,
                    "feature_name": feature_name,
                    "function_name": "",
                    "status": "skipped",
                    "output_path": "",
                    "params": {},
                    "anomaly_explanation": "",
                    "message": last_error or "No suitable anomaly function could be built.",
                }
            )

    output_path = output_dir / output_filename
    if steps:
        df_broken = apply_anomalies_to_dataframe(df, steps)
    else:
        df_broken = df.copy(deep=True)
        df_broken.attrs["anomaly_explanations"] = []

    df_broken.to_csv(output_path, index=False)

    explanation_records = df_broken.attrs.get("anomaly_explanations", [])
    explanation_by_step = {
        int(record["step_index"]): str(record.get("anomaly_explanation", ""))
        for record in explanation_records
    }
    created_step_index = 0
    for record in records:
        if record["status"] != "created":
            continue
        created_step_index += 1
        record["output_path"] = str(output_path)
        record["anomaly_explanation"] = explanation_by_step.get(created_step_index, "")

    manifest = pd.DataFrame(records, columns=manifest_columns)
    manifest_to_save = manifest.copy()
    manifest_to_save["params"] = manifest_to_save["params"].map(
        lambda value: (
            json.dumps(value, ensure_ascii=False, default=str)
            if isinstance(value, dict)
            else ""
        )
    )
    manifest_to_save.to_csv(output_dir / "anomaly_manifest.csv", index=False)
    return manifest


def _sample_index(index: pd.Index, ratio: float, rng: np.random.Generator) -> np.ndarray:
    _validate_ratio(ratio)
    if len(index) == 0 or ratio == 0:
        return np.array([], dtype=int)

    count = max(1, int(round(len(index) * ratio)))
    return rng.choice(index.to_numpy(), size=min(count, len(index)), replace=False)


def _require_columns(df: pd.DataFrame, columns: Sequence[str]) -> None:
    missing_columns = [column for column in columns if column not in df.columns]
    if missing_columns:
        raise KeyError(f"These columns are missing in the dataframe: {missing_columns}")


def _make_incident(
    incident: str,
    feature_names: Sequence[str],
    evidence_terms: Sequence[str],
    params: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "incident": incident,
        "feature_names": list(feature_names),
        "evidence_terms": list(evidence_terms),
        "params": dict(params),
    }


def build_hard_monitoring_anomaly_dataframe(
    df: pd.DataFrame,
    profile: str = "hard_mixed",
    random_state: RandomState = 31415,
    *,
    target_column: str = "Heart Disease",
    positive_label: Any = "Presence",
    negative_label: Any = "Absence",
    max_hr_feature: str = "Max HR",
    st_depression_feature: str = "ST depression",
    thallium_feature: str = "Thallium",
    bp_feature: str = "BP",
    sex_feature: str = "Sex",
    exercise_angina_feature: str = "Exercise angina",
    chest_pain_type_feature: str = "Chest pain type",
    cholesterol_feature: str = "Cholesterol",
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Build combined anomalies designed to be hard for monitoring analysis.

    These profiles intentionally mix obvious failed drift tests with weaker
    class-conditional, target-label, and distractor shifts. That creates cases
    where a single LLM call that only scans failed tests often misses part of
    the true incident.

    Profiles
    --------
    ``easy_multi``:
        Several obvious anomalies. Useful as a sanity check that a model can
        solve non-adversarial multi-anomaly monitoring.
    ``hard_mixed``:
        A balanced hard case: obvious Max HR/Thallium signals plus subtle
        class-conditional and target-label corruption.
    ``adversarial``:
        More weak/borderline shifts and distractors. Useful when the previous
        profile is still too easy.
    """

    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame.")

    profile = str(profile)
    rng = _get_rng(random_state)
    result = df.copy(deep=True)
    incidents: list[dict[str, Any]] = []

    _require_columns(result, [target_column])
    target_as_string = result[target_column].astype(str)
    positive_idx = result.index[target_as_string == str(positive_label)]
    negative_idx = result.index[target_as_string == str(negative_label)]

    if len(positive_idx) == 0:
        raise ValueError(f"No rows found for positive_label={positive_label!r}.")
    if len(negative_idx) == 0:
        raise ValueError(f"No rows found for negative_label={negative_label!r}.")

    if profile == "easy_multi":
        _require_columns(result, [max_hr_feature, thallium_feature, bp_feature])

        ratio = 0.45
        idx = _sample_index(positive_idx, ratio, rng)
        decrease = rng.integers(35, 65, size=len(idx))
        result.loc[idx, max_hr_feature] = np.maximum(71, result.loc[idx, max_hr_feature] - decrease)
        incidents.append(
            _make_incident(
                "Class-conditional Max HR degradation for Presence rows",
                [max_hr_feature, target_column],
                [max_hr_feature, "Recall", "FNR"],
                {"ratio": ratio, "row_filter": f"{target_column} == {positive_label!r}"},
            )
        )

        ratio = 0.28
        idx = _sample_index(result.index, ratio, rng)
        result.loc[idx, thallium_feature] = 8
        incidents.append(
            _make_incident(
                "Unseen Thallium category injected",
                [thallium_feature],
                [thallium_feature],
                {"ratio": ratio, "replacement_value": 8},
            )
        )

        ratio = 0.18
        idx = _sample_index(result.index, ratio, rng)
        result.loc[idx, bp_feature] = np.nan
        incidents.append(
            _make_incident(
                "BP missing-value/data-quality corruption",
                [bp_feature],
                [bp_feature],
                {"ratio": ratio, "replacement_value": np.nan},
            )
        )

    elif profile == "hard_mixed":
        _require_columns(
            result,
            [
                max_hr_feature,
                st_depression_feature,
                thallium_feature,
                sex_feature,
            ],
        )

        ratio = 0.32
        idx = _sample_index(positive_idx, ratio, rng)
        result.loc[idx, max_hr_feature] = np.maximum(
            71,
            result.loc[idx, max_hr_feature] - rng.integers(18, 38, size=len(idx)),
        )
        result[st_depression_feature] = result[st_depression_feature].astype(float)
        result.loc[idx, st_depression_feature] = np.maximum(
            0.0,
            result.loc[idx, st_depression_feature] - rng.uniform(0.4, 1.2, size=len(idx)),
        )
        incidents.append(
            _make_incident(
                "Positive-class feature relationship corrupted: Max HR and ST depression shifted only for Presence",
                [max_hr_feature, st_depression_feature, target_column],
                [max_hr_feature, st_depression_feature, "Presence", "Recall", "FNR"],
                {"ratio": ratio, "row_filter": f"{target_column} == {positive_label!r}"},
            )
        )

        ratio = 0.16
        idx = _sample_index(result.index, ratio, rng)
        result.loc[idx, thallium_feature] = rng.choice([8, 9], size=len(idx), replace=True)
        incidents.append(
            _make_incident(
                "Moderate unseen-category drift in Thallium",
                [thallium_feature],
                [thallium_feature],
                {"ratio": ratio, "replacement_values": [8, 9]},
            )
        )

        ratio = 0.22
        idx = _sample_index(negative_idx, ratio, rng)
        result.loc[idx, sex_feature] = 0
        incidents.append(
            _make_incident(
                "Mostly benign Sex distribution shift used as a distractor",
                [sex_feature, target_column],
                [sex_feature],
                {"ratio": ratio, "row_filter": f"{target_column} == {negative_label!r}"},
            )
        )

        ratio = 0.12
        idx = _sample_index(positive_idx, ratio, rng)
        result.loc[idx, target_column] = negative_label
        incidents.append(
            _make_incident(
                "Target-label corruption: a minority of Presence labels flipped to Absence",
                [target_column],
                [target_column, "target", "FNR", "Recall"],
                {
                    "ratio": ratio,
                    "source_label": positive_label,
                    "replacement_label": negative_label,
                },
            )
        )

    elif profile == "adversarial":
        _require_columns(
            result,
            [
                max_hr_feature,
                exercise_angina_feature,
                thallium_feature,
                chest_pain_type_feature,
                cholesterol_feature,
            ],
        )

        ratio = 0.28
        idx = _sample_index(positive_idx, ratio, rng)
        result.loc[idx, max_hr_feature] = np.maximum(
            71,
            result.loc[idx, max_hr_feature] - rng.integers(12, 30, size=len(idx)),
        )
        result.loc[idx, exercise_angina_feature] = 0
        incidents.append(
            _make_incident(
                "Conditional concept drift for Presence: Max HR decreases and Exercise angina is suppressed",
                [max_hr_feature, exercise_angina_feature, target_column],
                [max_hr_feature, exercise_angina_feature, "Presence", "Recall", "FNR"],
                {"ratio": ratio, "row_filter": f"{target_column} == {positive_label!r}"},
            )
        )

        ratio = 0.13
        idx = _sample_index(result.index, ratio, rng)
        result.loc[idx, thallium_feature] = 8
        incidents.append(
            _make_incident(
                "Small unseen Thallium category injection",
                [thallium_feature],
                [thallium_feature],
                {"ratio": ratio, "replacement_value": 8},
            )
        )

        ratio = 0.20
        idx = _sample_index(negative_idx, ratio, rng)
        result.loc[idx, chest_pain_type_feature] = 3
        incidents.append(
            _make_incident(
                "Chest pain type distribution shift concentrated in Absence rows",
                [chest_pain_type_feature, target_column],
                [chest_pain_type_feature],
                {"ratio": ratio, "row_filter": f"{target_column} == {negative_label!r}"},
            )
        )

        ratio = 0.10
        idx = _sample_index(result.index, ratio, rng)
        result[cholesterol_feature] = result[cholesterol_feature].astype(float)
        result.loc[idx, cholesterol_feature] = (
            result.loc[idx, cholesterol_feature] + rng.normal(15, 8, size=len(idx))
        )
        incidents.append(
            _make_incident(
                "Weak Cholesterol numeric drift near the detection boundary",
                [cholesterol_feature],
                [cholesterol_feature],
                {"ratio": ratio, "noise_mean": 15, "noise_std": 8},
            )
        )

        ratio = 0.09
        idx = _sample_index(positive_idx, ratio, rng)
        result.loc[idx, target_column] = negative_label
        incidents.append(
            _make_incident(
                "Subtle target-label corruption for Presence rows",
                [target_column],
                [target_column, "target", "Presence"],
                {
                    "ratio": ratio,
                    "source_label": positive_label,
                    "replacement_label": negative_label,
                },
            )
        )

    else:
        raise ValueError("profile must be one of: easy_multi, hard_mixed, adversarial.")

    return result, incidents


def _format_hard_monitoring_explanation(incidents: Sequence[Mapping[str, Any]]) -> str:
    return " ".join(
        f"{index}. {incident['incident']}."
        for index, incident in enumerate(incidents, start=1)
    )


def create_hard_monitoring_anomalies(
    df: pd.DataFrame,
    path: str | Path,
    profile: str = "hard_mixed",
    random_state: RandomState = 31415,
    output_filename: str | None = None,
    *,
    target_column: str = "Heart Disease",
    positive_label: Any = "Presence",
    negative_label: Any = "Absence",
    max_hr_feature: str = "Max HR",
    st_depression_feature: str = "ST depression",
    thallium_feature: str = "Thallium",
    bp_feature: str = "BP",
    sex_feature: str = "Sex",
    exercise_angina_feature: str = "Exercise angina",
    chest_pain_type_feature: str = "Chest pain type",
    cholesterol_feature: str = "Cholesterol",
) -> pd.DataFrame:
    """Create a hard monitoring benchmark dataset and manifest.

    The returned manifest is intentionally one row per generated dataset, so it
    can be used by the existing notebook loop that expects ``manifest.output_path``
    and ``manifest.anomaly_explanation``.
    """

    output_dir = Path(path)
    output_dir.mkdir(parents=True, exist_ok=True)

    output_filename = output_filename or f"{_slugify_name(profile)}_anomalies.csv"
    output_path = output_dir / output_filename

    df_broken, incidents = build_hard_monitoring_anomaly_dataframe(
        df=df,
        profile=profile,
        random_state=random_state,
        target_column=target_column,
        positive_label=positive_label,
        negative_label=negative_label,
        max_hr_feature=max_hr_feature,
        st_depression_feature=st_depression_feature,
        thallium_feature=thallium_feature,
        bp_feature=bp_feature,
        sex_feature=sex_feature,
        exercise_angina_feature=exercise_angina_feature,
        chest_pain_type_feature=chest_pain_type_feature,
        cholesterol_feature=cholesterol_feature,
    )
    df_broken.to_csv(output_path, index=False)

    anomaly_explanation = _format_hard_monitoring_explanation(incidents)
    record = {
        "profile": profile,
        "status": "created",
        "output_path": str(output_path),
        "params": {
            "profile": profile,
            "random_state": random_state,
            "target_column": target_column,
            "positive_label": positive_label,
            "negative_label": negative_label,
            "incidents": incidents,
        },
        "anomaly_explanation": anomaly_explanation,
        "message": "",
    }

    manifest = pd.DataFrame(
        [record],
        columns=[
            "profile",
            "status",
            "output_path",
            "params",
            "anomaly_explanation",
            "message",
        ],
    )
    manifest_to_save = manifest.copy()
    manifest_to_save["params"] = manifest_to_save["params"].map(
        lambda value: json.dumps(value, ensure_ascii=False, default=str)
    )
    manifest_to_save.to_csv(output_dir / "anomaly_manifest.csv", index=False)

    incidents_path = output_dir / f"{_slugify_name(profile)}_incidents.json"
    incidents_path.write_text(
        json.dumps(
            {
                "profile": profile,
                "output_path": str(output_path),
                "anomaly_explanation": anomaly_explanation,
                "incidents": incidents,
            },
            ensure_ascii=False,
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )

    return manifest
