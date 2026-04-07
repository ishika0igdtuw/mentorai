from typing import Dict, Any
from .base import BaseAgent
from rag_pipeline import retrieve_startups

class ResearcherAgent(BaseAgent):
    """Retrieves relevant case studies from the Chroma knowledge base."""
    
    def run(self, context: Dict[str, Any]) -> Dict[str, Any]:
        question = context.get("question", "")
        
        try:
            cases = retrieve_startups(question, k=5)
        except Exception:
            cases = []
            
        chunks = []
        for c in cases:
            chunks.append(
                f"- Company: {c.get('name')}\n"
                f"  Industry: {c.get('category_list')}\n"
                f"  Funding: {c.get('funding_total_usd')}\n"
                f"  Status: {c.get('status')}\n"
                f"  Document:\n{c.get('document')}\n"
            )
            
        context["cases_text"] = "\n".join(chunks) if chunks else "No direct case studies retrieved."
        return context
