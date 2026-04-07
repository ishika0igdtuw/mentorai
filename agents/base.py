from abc import ABC, abstractmethod
from typing import Dict, Any

class BaseAgent(ABC):
    """
    Abstract Base Class for all specialized AI mentor agents.
    Each agent takes a shared context, performs its atomic operation,
    and returns a mutated context passed down the pipeline.
    """
    @abstractmethod
    def run(self, context: Dict[str, Any]) -> Dict[str, Any]:
        pass
