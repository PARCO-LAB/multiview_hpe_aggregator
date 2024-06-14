

from collections import deque
from typing import Any, List, Union

from .fillstrategy import FillStrategyUpTo

from ._base_types import Filter, FilterFactory, FillStrategy, FillStrategyFactory, Detection
# from ..track import HungarianTracker
import numpy as np
import numpy.typing as npt
import math

import scipy.signal as signal

class ButterworthFilter(Filter):
    a: npt.NDArray | List[float]
    b: npt.NDArray | List[float]
    _xs: deque
    _ys: deque

    def __init__(self, b: npt.NDArray[Any] | List[float], a: npt.NDArray[Any] | List[float], strategy: FillStrategy = FillStrategyUpTo()):
        super().__init__(strategy)
    
        """Initialize live filter based on difference equation.

        Args:
            b (array-like): numerator coefficients obtained from scipy.
            a (array-like): denominator coefficients obtained from scipy.
        """
        self.b = b
        self.a = a
        self._xs = deque([0] * len(b), maxlen=len(b))
        self._ys = deque([0] * (len(a) - 1), maxlen=len(a)-1)

    def blueprint(self) -> 'ButterworthFilter':
        return ButterworthFilter(self.b, self.a, self.fill_strategy.blueprint())
    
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
        y = np.dot(self.b, self._xs) - np.dot(self.a[1:], self._ys)#type:ignore # 
        y = y / self.a[0]
        self._ys.appendleft(y)

        return y

class ButterworthFilterFactory(FilterFactory):
    a: List[float]
    b: List[float]

    strategy: FillStrategyFactory

    def __init__(self, order: int, cutoff: float, frequency_sampling: int, strategy: FillStrategyFactory):
        self.b, self.a = signal.butter(
            N=order, Wn=cutoff, 
            btype='low', analog=False, fs=frequency_sampling)
        self.strategy = strategy

    def create(self) -> Filter:
        return ButterworthFilter(self.b, self.a, strategy=self.strategy.create())