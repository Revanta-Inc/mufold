import math
from abc import ABC, abstractmethod

import numpy as np

__all__ = [
    "ExponentialInterpolation",
    "ParameterSchedule",
    "PiecewiseStepFunction",
    "steering_times",
    "table",
]


class ParameterSchedule(ABC):
    @abstractmethod
    def compute(self, t: float) -> float: ...


class ExponentialInterpolation(ParameterSchedule):
    def __init__(self, start: float, end: float, alpha: float) -> None:
        self.start = start
        self.end = end
        self.alpha = alpha

    def compute(self, t: float) -> float:
        if self.alpha != 0:
            return self.start + (self.end - self.start) * (math.exp(self.alpha * t) - 1) / (math.exp(self.alpha) - 1)
        return self.start + (self.end - self.start) * t


class PiecewiseStepFunction(ParameterSchedule):
    def __init__(self, thresholds: list[float], values: list[float]) -> None:
        if not thresholds or len(values) != len(thresholds) + 1:
            raise ValueError("need len(values) == len(thresholds) + 1 >= 2")
        self.thresholds = thresholds
        self.values = values

    def compute(self, t: float) -> float:
        idx = 0
        while idx < len(self.thresholds) and t > self.thresholds[idx]:
            idx += 1
        return self.values[idx]


def steering_times(num_sampling_steps: int) -> list[float]:
    return [1.0 - (step_idx / num_sampling_steps) for step_idx in range(num_sampling_steps)]


def table(value: ParameterSchedule | float, num_sampling_steps: int) -> np.ndarray:
    """A parameter's value at every step, as float32 (constants are broadcast)."""
    times = steering_times(num_sampling_steps)
    if isinstance(value, ParameterSchedule):
        return np.asarray([value.compute(t) for t in times], np.float32)
    return np.full(num_sampling_steps, value, np.float32)
