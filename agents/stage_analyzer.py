from typing import Dict, Any
from .base import BaseAgent
from llm_utils import call_llm

class StageAnalyzerAgent(BaseAgent):
    """Classifies the startup stage based on the user's input."""
    
    def run(self, context: Dict[str, Any]) -> Dict[str, Any]:
        question = context.get("question", "")
        history = context.get("history", "")
        
        system_prompt = (
            "You are an expert startup stage classifier. Based on the user's input and history, "
            "return EXACTLY one of: 'Idea stage', 'MVP stage', 'Early growth', 'Scaling stage'. "
            "If unsure, return 'Idea stage'. Do not return any other text."
        )
        prompt = f"History:\n{history}\n\nCurrent Question:\n{question}"
        
        try:
            category = call_llm(prompt, system_prompt=system_prompt).strip()
        except Exception:
            category = "Idea stage"
            
        valid_categories = ["Idea stage", "MVP stage", "Early growth", "Scaling stage"]
        stage = next((v for v in valid_categories if v.lower() in category.lower()), "Idea stage")
        
        context["stage"] = stage
        return context
