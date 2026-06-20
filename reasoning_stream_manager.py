# reasoning_stream_manager.py - Simple reasoning stream manager for task decomposer

from typing import Dict, List
import json
import time
from threading import Lock


class ReasoningStreamManager:
    """Simple manager for streaming task decomposer reasoning to frontend"""
    
    def __init__(self):
        self.reasoning_buffers: Dict[str, List[Dict]] = {}
        self.last_reasoning: Dict[str, str] = {}  # Track last reasoning to prevent duplicates
        self.lock = Lock()
    
    def add_reasoning(self, thread_id: str, stage: str, reasoning_text: str):
        """Add reasoning message to the stream buffer (prevents duplicates)"""
        with self.lock:
            # Prevent duplicate reasoning for same thread
            if thread_id in self.last_reasoning and self.last_reasoning[thread_id] == reasoning_text:
                return  # Skip duplicate
                
            if thread_id not in self.reasoning_buffers:
                self.reasoning_buffers[thread_id] = []
            
            reasoning_entry = {
                "stage": stage,
                "text": reasoning_text,
                "timestamp": time.time()
            }
            
            self.reasoning_buffers[thread_id].append(reasoning_entry)
            self.last_reasoning[thread_id] = reasoning_text
    
    def get_reasoning(self, thread_id: str) -> List[Dict]:
        """Get all reasoning messages for a thread and clear the buffer"""
        with self.lock:
            reasoning = self.reasoning_buffers.get(thread_id, [])
            if thread_id in self.reasoning_buffers:
                self.reasoning_buffers[thread_id] = []  # Clear after reading
            return reasoning
    
    def clear_reasoning(self, thread_id: str):
        """Clear reasoning buffer for a thread"""
        with self.lock:
            if thread_id in self.reasoning_buffers:
                del self.reasoning_buffers[thread_id]
            if thread_id in self.last_reasoning:
                del self.last_reasoning[thread_id]


# Global instance
reasoning_stream_manager = ReasoningStreamManager()