from abc import ABC, abstractmethod
import numpy as np


class TrackerBase(ABC):
    @abstractmethod
    def process(self, frame: np.ndarray) -> np.ndarray:
        pass
