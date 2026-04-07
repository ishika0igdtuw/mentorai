from typing import Dict, Any
from .base import BaseAgent
from llm_utils import call_llm

class LanguageDetectorAgent(BaseAgent):
    """Detects whether the user is speaking Hindi (including Hinglish) or English."""
    
    def run(self, context: Dict[str, Any]) -> Dict[str, Any]:
        question = context.get("question", "")
        
        system_prompt = (
            "You are a language detector. Does the following text predominantly use Hindi "
            "(including Hinglish/Latin script Hindi) or English? "
            "Return EXACTLY 'Hindi' or 'English'."
        )
        
        try:
            detected = call_llm(question, system_prompt=system_prompt).strip()
        except Exception:
            detected = "English"
            
        language = "Hindi" if "hindi" in detected.lower() else "English"
        context["language"] = language
        
        return context
