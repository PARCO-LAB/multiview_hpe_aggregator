

from collections import deque
from typing import Any, List, Union

from ._base_types import Filter, FilterFactory, FillStrategy, FillStrategyFactory
from ._base_types import Frame as Detection
import numpy as np
import numpy.typing as npt

import scipy.signal as signal

class SavGolFilter(Filter):
    coeffs: npt.NDArray | List[float]
    _xs: deque
    
    def __init__(self, coeffs: npt.NDArray[Any] | List[float], strategy: FillStrategy):
        """Initialize live filter based on difference equation.

        Args:
            b (array-like): numerator coefficients obtained from scipy.
            a (array-like): denominator coefficients obtained from scipy.
        """
        super().__init__(strategy)
    
        self.coeffs = coeffs
        self._xs = deque([0] * len(coeffs), maxlen=len(coeffs))

    def blueprint(self) -> 'SavGolFilter':
        return SavGolFilter(self.coeffs, self.fill_strategy.blueprint())

    def __call__(self, x: Union[float, np.floating]):
        return self.process(x)
    
    def process(self, x: Union[float, np.floating]):
        """
        Base class for live filters.
        """
        x = self.fill_strategy.next(x)
        if not self.fill_strategy.should_filter():
            return x

        return self._process(x)


    def _process(self, x: Union[float, np.floating]):
        """Filter incoming data with standard difference equations.
        """
        self._xs.appendleft(x)
        y = np.dot(self.coeffs, self._xs)#type:ignore

        return y

class SavgolFilterFactory(FilterFactory):
    coeffs: List[float]
    strategy: FillStrategyFactory

    def __init__(self, window_length: int, polyorder: int, strategy: FillStrategyFactory):
        self.coeffs = signal.savgol_coeffs(window_length, polyorder, use='dot')
        self.strategy = strategy

    def create(self) -> Filter:
        return SavGolFilter(self.coeffs, self.strategy.create())