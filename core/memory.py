from langchain.memory import ConversationBufferMemory


class ConversationMemory:
    """Manages conversation memory for the assistant."""

    def __init__(self):
        self.memory = ConversationBufferMemory(
            memory_key="chat_history",
            return_messages=True
        )

    def save_context(self, input_text, output_text):
        """Save a conversation exchange to memory."""
        self.memory.save_context({"input": input_text}, {"output": output_text})

    def get_history(self):
        """Retrieve conversation history."""
        history = self.memory.load_memory_variables({})
        return history.get("chat_history", [])

    def clear(self):
        """Clear the conversation memory."""
        self.memory.clear()