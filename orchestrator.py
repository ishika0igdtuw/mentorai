import logging
from typing import Dict, Any, Optional

from memory import memory_store
from agents.language_detector import LanguageDetectorAgent
from agents.stage_analyzer import StageAnalyzerAgent
from agents.researcher import ResearcherAgent
from agents.strategy_generator import StrategyGeneratorAgent
from agents.risk_analyst import RiskAnalystAgent
from agents.decision_simulator import DecisionSimulatorAgent

logger = logging.getLogger(__name__)

class MentorOrchestrator:
    def __init__(self):
        self.agents = [
            ResearcherAgent(),
            StrategyGeneratorAgent()
        ]

    def process_query(self, session_id: str, question: str, file_data: Optional[Dict[str, Any]] = None) -> str:
        # Retrieve history
        history = memory_store.get_history(session_id)
        
        context: Dict[str, Any] = {
            "session_id": session_id,
            "question": question,
            "history": history,
            "file_data": file_data
        }
        
        # Pipeline execution
        # 1. First, ResearcherAgent gets the data.
        # 2. Then, StrategyGeneratorAgent (Master Mentor) produces the entire high-quality response.
        for agent in self.agents:
            agent_name = agent.__class__.__name__
            try:
                context = agent.run(context)
            except Exception as e:
                logger.error(f"Agent {agent_name} failed: {e}")
                
        # The StrategyGeneratorAgent now produces the complete, consolidated response
        final_response = context.get("strategy") or context.get("answer")
        
        if not final_response:
            final_response = "I encountered an error formulating your advice. Please try again."
            
        # Save to memory
        memory_store.add_interaction(session_id, "user", question)
        memory_store.add_interaction(session_id, "assistant", final_response)
        
        return final_response

# Singleton Orchestrator instance
mentor_orchestrator = MentorOrchestrator()
