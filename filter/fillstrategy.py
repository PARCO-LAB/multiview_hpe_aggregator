from typing import Union
import numpy as np
import math
from ._base_types import FillStrategy, FillStrategyFactory

# this class is the same as FillStrategyUpTo(1)
class NoFillStrategy(FillStrategy):
    _last_ok: bool

    def __init__(self):
        self._last_ok = False

    def next(self, current_value: Union[float, np.floating]) -> Union[float, np.floating]:
        self._last_ok = math.isnan(current_value)
        return current_value
    
    def should_filter(self):
        return self._last_ok
    
class FillStrategyUpTo(FillStrategy, FillStrategyFactory):
    max_consecutive_nan: int
    _current_consecutive_nan: int
    _last_valid_value: Union[float, np.floating]
    _last_ok: bool

    def __init__(self, max_consecutive_nan=15):
        self.max_consecutive_nan = max_consecutive_nan
        self._current_consecutive_nan = 0
        self._last_valid_value = 0
        self._last_ok = False

    def next(self, current_value: Union[float, np.floating]) -> Union[float, np.floating]:
        if(math.isnan(current_value)):
            self._current_consecutive_nan += 1
            if self._current_consecutive_nan >= self.max_consecutive_nan:
                self._last_ok = False
                return current_value
            else:
                self._last_ok = True
                return self._last_valid_value
        else:
            self._last_ok = True
            self._last_valid_value = current_value
            return current_value
    
    def should_filter(self):
        return self._last_ok

    def create(self):
        return FillStrategyUpTo(self.max_consecutive_nan)
    def blueprint(self):
        return FillStrategyUpTo(self.max_consecutive_nan)