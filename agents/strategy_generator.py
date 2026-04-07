from typing import Dict, Any
from .base import BaseAgent
from llm_utils import call_llm

STAGE_ADVICE_MAP = {
    "Idea stage": "validation advice (e.g., finding a real problem, customer discovery, testing hypotheses)",
    "MVP stage": "user acquisition advice (e.g., finding early adopters, iterating on the product, getting first paying customers)",
    "Early growth": "scaling strategies (e.g., optimizing channels, building a repeatable sales motion, improving retention)",
    "Scaling stage": "advanced scaling and operational strategies (e.g., organizational scaling, market expansion, leadership, raising growth capital)"
}

class StrategyGeneratorAgent(BaseAgent):
    """Generates a deep, analytical core strategy customized for the startup stage."""
    
    def run(self, context: Dict[str, Any]) -> Dict[str, Any]:
        question = context.get("question", "")
        stage = context.get("stage", "Idea stage")
        cases_text = context.get("cases_text", "")
        language = context.get("language", "English")
        file_data = context.get("file_data")
        
        file_text = ""
        if file_data and file_data["type"] == "text":
            file_text = f"\nUser Uploaded Document Context:\n{file_data['content']}\n"
        elif file_data and file_data["type"] == "image":
            file_text = f"\nUser Uploaded an Image for context.\n"
        
        stage_advice = STAGE_ADVICE_MAP.get(stage, STAGE_ADVICE_MAP["Idea stage"])
        
        system_prompt = (
            f"You are a sophisticated, world-class startup mentor AI—think of yourself as a Y-Combinator partner or a seasoned serial entrepreneur. Your advice must be deep, analytical, and incredibly practical.\n"
            f"You MUST respond in {language}. Use professional, insightful language that builds immediate trust with both first-time founders and experienced entrepreneurs.\n"
            "DO NOT use robotic or repetitive phrasing. Your core strength is the ability to analyze the REAL LIFE startup case studies provided and translate their specific 'won/lost' moments into a precise, actionable strategy for the user."
        )
        
        prompt = f"""
I have a founder seeking expert-level mentorship. Here is the context:

Startup Stage: {stage}
Required Strategy Focus: {stage_advice}

Founder's Detailed Question:
{question}
{file_text}

Real-Life Startup Case Studies from Knowledge Base (USE THESE):
{cases_text}

TASK:
Write a comprehensive, professional, and deeply analytical mentor response in {language}. 
Your response must be structured to provide 'Aha!' moments for the founder.

STRICT MARKDOWN STRUCTURE TO FOLLOW:

### Understanding the Problem
<Provide a deep-dive 2-3 paragraph analysis of the founder's situation. Don't just restate the question—uncover the root business problems, market dynamics, and stage-specific constraints they are facing. Speak with the authority of an expert.>

### Relevant Startup Case Study
<Pick the single most strategically relevant startup from the list provided. Describe its context (funding, status, industry) and precisely why its trajectory parallels the user's current situation.>

### What That Startup Did
<Detail the 2-4 critical strategic moves, pivots, or experiments this company performed. Be specific about their 'Go-to-Market' or product choices.>

### Why It Worked
<Provide an analytical breakdown of why those moves were successful (or why they failed). Discuss unit economics, market timing, or customer psychology in the context of that industry.>

### Strategy for the User
<Translate these lessons into a high-level strategic playbook for the user. Explicitly connect the 'What They Did' to the user's 'What to Do'. Suggest specific frameworks (e.g. Lean Startup, Blue Ocean, 10x Feature) that apply.>

### Action Plan
<A numbered list of 5 concrete, high-impact steps the user should execute in the next 14 days. These must be 'Prominent Entrepreneur' level advice—practical, measurable, and strategically sound.>
"""
        strategy = call_llm(
            prompt, 
            system_prompt=system_prompt, 
            image_data=file_data if file_data and file_data["type"] == "image" else None
        )
        context["strategy"] = strategy
        return context
