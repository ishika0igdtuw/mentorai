from typing import Dict, Any
from .base import BaseAgent
from llm_utils import call_llm

class DecisionSimulatorAgent(BaseAgent):
    """Simulates the long-term impact of adopting the strategy over 6 months."""
    
    def run(self, context: Dict[str, Any]) -> Dict[str, Any]:
        strategy = context.get("strategy", "")
        language = context.get("language", "English")
        
        system_prompt = (
            f"You are a startup decision simulator. You MUST respond in {language}. "
            "Simulate the likely outcome of the proposed strategy if executed over the next 6 months."
        )
        
        prompt = (
            f"Proposed Strategy:\n{strategy}\n\n"
            f"Task: Output a section titled '### Decision Simulation' in {language} summarizing the best-case (upside) and worst-case (downside) scenarios over the next 6 months assuming the founder executes the strategy."
        )
        
        simulation = call_llm(prompt, system_prompt=system_prompt)
        context["simulation"] = simulation
        return context
