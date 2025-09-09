import os
from dotenv import load_dotenv
from langchain_community.utilities import SerpAPIWrapper
from langchain_core.messages import HumanMessage
from langchain_ollama import ChatOllama
from langchain.memory import ConversationBufferMemory

# Load environment variables
load_dotenv()


class OllamaSearchAssistant:
    """
    A reliable agentless assistant that combines Ollama with web search capabilities.
    """

    def __init__(self, model_name="llama3:8b", temperature=0.1):
        """
        Initialize the assistant with Ollama model and search tool.

        Args:
            model_name: Name of the Ollama model to use for responses
            temperature: Creativity level (0.0 to 1.0)
        """
        self.search = SerpAPIWrapper()

        # Main LLM for response generation
        self.llm = ChatOllama(
            model=model_name,
            temperature=temperature,
            base_url="http://localhost:11434"
        )

        # Phi-3-mini for query enhancement - better at instruction following
        self.enhancement_llm = ChatOllama(
            model="phi3:3.8b",  # Much better at instruction following
            temperature=0.1,  # Low temperature for predictable enhancements
            base_url="http://localhost:11434"
        )

        self.memory = ConversationBufferMemory(
            memory_key="chat_history",
            return_messages=True
        )

    def needs_web_search(self, query):
        """
        Determine if a query likely requires current web information.
        """
        search_keywords = [
            'weather', 'current', 'today', 'recent', 'latest', 'news',
            'now', 'current events', 'live', 'update', 'score', 'breaking',
            'stock', 'price', 'forecast', 'schedule', 'results', 'next'
        ]

        query_lower = query.lower()
        return any(keyword in query_lower for keyword in search_keywords)

    def generate_response(self, query, search_results=None):
        """
        Generate a response using the Ollama model with conversation context.
        """
        # Get conversation history from memory
        history = self.memory.load_memory_variables({})
        chat_history = history.get("chat_history", [])

        # Build the messages list correctly
        messages = []

        # Add system message
        if search_results:
            messages.append(("system", """You are a helpful AI assistant. You have access to conversation history and search results.
                   Use the search results to provide current information when needed.
                   Be concise and helpful in your responses. Maintain conversation context."""))
        else:
            messages.append(("system", """You are a helpful AI assistant. Use the conversation history to maintain context.
                   Provide clear, concise responses based on your knowledge."""))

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

    def process_query(self, query):
        """
        Process a user query and return a response.
        """
        print(f"🔍 Original query: {query}")
        print("-" * 60)

        # Enhance query with context using Phi-3
        enhanced_query = self.enhance_query_with_context(query)

        try:
            # Determine if we need web search using the ENHANCED query
            if self.needs_web_search(enhanced_query):
                print("🌐 Searching for current information...")
                search_results = self.search.run(enhanced_query)

                print(f"📊 Search completed. Generating response...")
                # Use original query for response generation to maintain context
                response = self.generate_response(query, search_results)
            else:
                print("💭 Using model's knowledge...")
                response = self.generate_response(query)

            # Save to conversation memory with original query
            self.memory.save_context({"input": query}, {"output": response})

            return response

        except Exception as e:
            error_msg = f"❌ Error processing query: {str(e)}"
            print(error_msg)
            return f"I apologize, but I encountered an error: {str(e)}"

    def enhance_query_with_context(self, query):
        """
        Enhance the search query with context from conversation history using Phi-3.
        Phi-3 is much better at instruction following than TinyLlama.
        """
        # Get conversation history
        history = self.memory.load_memory_variables({})
        chat_history = history.get("chat_history", [])

        # If no history or history is empty, return original query
        if not chat_history or len(chat_history) == 0:
            return query

        # Extract the last few messages for context
        context_messages = []
        for msg in chat_history[-4:]:  # Last 2 exchanges (4 messages)
            # Keep context concise to avoid overwhelming the model
            content = msg.content
            if len(content) > 100:
                content = content[:100] + "..."
            context_messages.append(f"{msg.type}: {content}")

        context_text = "\n".join(context_messages)

        # Create a clear, directive prompt for Phi-3
        enhancement_prompt = f"""Transform this query into a better web search query based on the conversation context.
Return ONLY the enhanced search query, no other text or explanations.

Conversation context:
{context_text}

Original query: "{query}"

Enhanced search query:"""

        try:
            # Use Phi-3 for enhancement (not the main LLM)
            response = self.enhancement_llm.invoke(enhancement_prompt)
            enhanced_query = response.content.strip()

            # Clean up the response
            if "\n" in enhanced_query:
                enhanced_query = enhanced_query.split("\n")[0].strip()

            # Remove quotes and ensure it's clean
            enhanced_query = enhanced_query.replace('"', '').replace("'", "").strip()

            # Remove any introductory phrases Phi-3 might add
            intro_phrases = [
                "sure,", "okay,", "here is", "the enhanced query:",
                "enhanced query:", "search query:", "better query:"
            ]
            for phrase in intro_phrases:
                if enhanced_query.lower().startswith(phrase):
                    enhanced_query = enhanced_query[len(phrase):].strip()
                    break

            # Validation - ensure we have a reasonable enhanced query
            if (not enhanced_query or
                    enhanced_query == query or
                    len(enhanced_query) < 3 or
                    len(enhanced_query) > 100 or
                    "sorry" in enhanced_query.lower() or
                    "cannot" in enhanced_query.lower() or
                    "i don't" in enhanced_query.lower()):
                return query

            print(f"🎯 Enhanced: '{query}' → '{enhanced_query}'")
            return enhanced_query

        except Exception as e:
            print(f"⚠️  Enhancement failed, using original query: {e}")
            return query

    def clear_memory(self):
        """
        Clear the conversation memory.
        """
        self.memory.clear()
        print("🧹 Conversation memory cleared!")


def main():
    """
    Main function to run the assistant.
    """
    # Check if SerpAPI key is set
    if not os.getenv("SERPAPI_API_KEY"):
        print("❌ Error: SERPAPI_API_KEY not found in environment variables.")
        print("   Please add it to your .env file or set it as an environment variable.")
        print("   Get a free API key from: https://serpapi.com/")
        return

    # Initialize assistant
    print("🚀 Initializing Ollama Search Assistant with Phi-3 enhancement...")
    assistant = OllamaSearchAssistant(model_name="llama3:8b", temperature=0.1)
    print("✅ Assistant ready! Using Llama3 for responses and Phi-3 for enhancement.\n")

    # First, pull Phi-3 if not already available
    print("💡 Make sure you have Phi-3 installed: run 'ollama pull phi3:3.8b'")
    print("💡 Test conversation sequence: 'Weather in Tokyo' → 'What about Paris?' → 'Should I pack an umbrella?'\n")

    # Example queries to demonstrate different behaviors
    test_queries = [
        "What is the weather like in Frankfurt today?",
        "Explain the theory of relativity in simple terms",
        "What are the latest developments in AI?",
        "Who wrote the novel '1984' and what is it about?",
        "What's the current price of Bitcoin?"
    ]

    print("🧪 Testing with sample queries:\n")

    for i, query in enumerate(test_queries, 1):
        print(f"{i}. {query}")

    print(f"\n{'=' * 80}")

    # Interactive mode
    while True:
        try:
            print("\n💬 Enter your query (or 'quit' to exit):")
            user_query = input("> ").strip()

            if user_query.lower() in ['quit', 'exit', 'q']:
                print("👋 Goodbye!")
                break

            if not user_query:
                continue

            # Process the query
            response = assistant.process_query(user_query)

            print(f"\n✅ Response:")
            print(f"{'=' * 50}")
            print(response)
            print(f"{'=' * 50}")

        except KeyboardInterrupt:
            print("\n👋 Goodbye!")
            break
        except Exception as e:
            print(f"❌ Unexpected error: {e}")


if __name__ == "__main__":
    main()