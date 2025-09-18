from langchain_core.messages import HumanMessage
from langchain_ollama import ChatOllama
from tools.web_search import WebSearchTool
from core.memory import ConversationMemory
from config.settings import DEFAULT_MODEL, DEFAULT_TEMPERATURE, OLLAMA_BASE_URL
import time  # Add this import


class OllamaSearchAssistant:
    """A reliable agentless assistant that combines Ollama with web search capabilities."""

    def __init__(self, model_name=DEFAULT_MODEL, temperature=DEFAULT_TEMPERATURE):
        self.search_tool = WebSearchTool()
        self.memory = ConversationMemory()

        # Main LLM for response generation
        self.llm = ChatOllama(
            model=model_name,
            temperature=temperature,
            base_url=OLLAMA_BASE_URL
        )

    def process_query(self, query):
        """Process a user query and return a response."""
        process_start_time = time.time()

        try:
            # Time the search decision
            search_check_time = time.time()
            needs_search = self.search_tool.needs_web_search(query)
            search_check_time = time.time() - search_check_time

            response = None
            search_time = 0
            llm_time = 0

            if needs_search:
                # Time the web search
                search_start = time.time()
                search_results = self.search_tool.run(query)
                search_time = time.time() - search_start

                # Time the LLM response with search
                llm_start = time.time()
                response = self.generate_response(query, search_results)
                llm_time = time.time() - llm_start
            else:
                # Time the LLM response without search
                llm_start = time.time()
                response = self.generate_response(query)
                llm_time = time.time() - llm_start

            # Save to conversation memory
            self.memory.save_context(query, response)

            # Calculate total time
            total_time = time.time() - process_start_time

            # Print performance metrics
            print(f"🚀 Performance Metrics:")
            print(f"   - Search check: {search_check_time:.3f}s")
            if needs_search:
                print(f"   - Web search: {search_time:.3f}s")
            print(f"   - LLM processing: {llm_time:.3f}s")
            print(f"   - Total response time: {total_time:.3f}s")
            print(f"   - Search used: {'Yes' if needs_search else 'No'}")
            print(f"   - Query: '{query}'")
            print("-" * 50)

            return response

        except Exception as e:
            error_time = time.time() - process_start_time
            print(f"❌ Error after {error_time:.2f}s: {e}")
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