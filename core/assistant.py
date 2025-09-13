from langchain_core.messages import HumanMessage
from langchain_ollama import ChatOllama
from tools.web_search import WebSearchTool  # Absolute import
from core.memory import ConversationMemory  # Absolute import
from core.query_enhancer import QueryEnhancer  # Absolute import
from config.settings import DEFAULT_MODEL, DEFAULT_TEMPERATURE, ENHANCEMENT_MODEL, OLLAMA_BASE_URL  # Absolute import


class OllamaSearchAssistant:
    """A reliable agentless assistant that combines Ollama with web search capabilities."""

    def __init__(self, model_name=DEFAULT_MODEL, temperature=DEFAULT_TEMPERATURE):
        self.search_tool = WebSearchTool()
        self.memory = ConversationMemory()
        self.query_enhancer = QueryEnhancer()

        # Main LLM for response generation
        self.llm = ChatOllama(
            model=model_name,
            temperature=temperature,
            base_url=OLLAMA_BASE_URL
        )

        # Enhancement LLM
        self.enhancement_llm = ChatOllama(
            model=ENHANCEMENT_MODEL,
            temperature=0.1,
            base_url=OLLAMA_BASE_URL
        )

    def process_query(self, query):
        """Process a user query and return a response."""
        # Enhance query with context
        enhanced_query = self.query_enhancer.enhance_with_context(
            query, self.memory, self.enhancement_llm
        )

        try:
            # Determine if we need web search
            if self.search_tool.needs_web_search(enhanced_query):
                search_results = self.search_tool.run(enhanced_query)
                response = self.generate_response(query, search_results)
            else:
                response = self.generate_response(query)

            # Save to conversation memory
            self.memory.save_context(query, response)
            return response

        except Exception as e:
            return f"I apologize, but I encountered an error: {str(e)}"

    def generate_response(self, query, search_results=None):
        """Generate a response using the Ollama model with conversation context."""
        # Get conversation history
        chat_history = self.memory.get_history()

        # Build the messages list
        messages = []

        # Add system message
        system_message = """You are a helpful AI assistant. You have access to conversation history"""
        if search_results:
            system_message += """ and search results. Use the search results to provide current information when needed."""
        system_message += """ Be concise and helpful in your responses. Maintain conversation context."""

        messages.append(("system", system_message))

        # Add conversation history
        messages.extend(chat_history)

        # Add current query with search results if available
        if search_results:
            messages.append(HumanMessage(
                content=f"Query: {query}\n\nSearch Results: {search_results}\n\nPlease provide a helpful response:"))
        else:
            messages.append(HumanMessage(content=query))

        # Invoke the main LLM with the messages
        response = self.llm.invoke(messages)
        return response.content

    def clear_memory(self):
        """Clear the conversation memory."""
        self.memory.clear()