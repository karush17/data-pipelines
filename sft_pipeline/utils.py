
from typing import List, Dict
from dataclasses import dataclass, asdict

@dataclass
class Conversation:
    model: str
    language: str
    redacted: bool
    conversation: List[Dict[str]]

    @property
    def turns(self):
        return len(self.conversation) // 2

    def compute_turns(self):
        self.user_turns = 0
        self.assistant_turns = 0
        for i, part in enumerate(self.conversation):
            if part["role"] == "user":
                self.user_turns += 1
            elif part["role"] == "assistant":
                self.assistant_turns += 1

    def get_dict(self):
        return asdict(self)




