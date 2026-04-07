import time
from typing import List, Dict

class ConversationMemory:
    def __init__(self):
        # Maps session_id to list of messages
        self.sessions: Dict[str, List[Dict[str, str]]] = {}

    def add_interaction(self, session_id: str, role: str, content: str):
        if session_id not in self.sessions:
            self.sessions[session_id] = []
        self.sessions[session_id].append({
            "role": role, 
            "content": content, 
            "timestamp": str(time.time())
        })

    def get_history(self, session_id: str, last_n: int = 5) -> str:
        if session_id not in self.sessions:
            return ""
        
        history = self.sessions[session_id][-last_n:]
        formatted = []
        for msg in history:
            formatted.append(f"{msg['role'].capitalize()}: {msg['content']}")
            
        return "\n".join(formatted)

# Global in-memory store for development
memory_store = ConversationMemory()
