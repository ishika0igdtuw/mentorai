from typing import Dict, Any
from .base import BaseAgent
from llm_utils import call_llm

class RiskAnalystAgent(BaseAgent):
    """Evaluates the proposed strategy and highlights critical risks and mitigations."""
    
    def run(self, context: Dict[str, Any]) -> Dict[str, Any]:
        strategy = context.get("strategy", "")
        language = context.get("language", "English")
        
        system_prompt = (
            f"You are a startup risk analyst. You MUST respond in {language}. "
            "Review the proposed strategy and identify the 2 biggest risks and how to mitigate them."
        )
        
        prompt = (
            f"Proposed Strategy:\n{strategy}\n\n"
            f"Task: Output a section titled '### Risk Analysis' in {language} detailing 2 critical operational, financial, or strategic risks hidden in the strategy, and their practical mitigations."
        )
        
        risk_analysis = call_llm(prompt, system_prompt=system_prompt)
        context["risk_analysis"] = risk_analysis
        return context
