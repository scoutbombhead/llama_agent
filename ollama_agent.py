"""
This is a simple angentless example of using Langchain with ollama model and SerpAPI to make serches. Keywords are used
to determine if a web search is needed
"""


import os
from dotenv import load_dotenv
from langchain_community.utilities import SerpAPIWrapper
from langchain_ollama import ChatOllama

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
            model_name: Name of the Ollama model to use
            temperature: Creativity level (0.0 to 1.0)
        """
        self.search = SerpAPIWrapper()
        self.llm = ChatOllama(
            model=model_name,
            temperature=temperature,
            base_url="http://localhost:11434"
        )

    def needs_web_search(self, query):
        """
        Determine if a query likely requires current web information.W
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
        Generate a response using the Ollama model.
        """
        if search_results:
            prompt = f"""You are a helpful AI assistant. Based on these search results, 
            provide a clear, concise answer to the query: {query}

            SEARCH RESULTS:
            {search_results}

            Please provide a helpful response that summarizes the most relevant information.
            If the search results don't contain the answer, say so politely."""
        else:
            prompt = f"""You are a helpful AI assistant. Please answer this query: {query}

            Provide a clear, concise response based on your knowledge."""

        response = self.llm.invoke(prompt)
        return response.content

    def process_query(self, query):
        """
        Process a user query and return a response.
        """
        print(f"🔍 Query: {query}")
        print("-" * 60)

        try:
            # Determine if we need web search
            if self.needs_web_search(query):
                print("🌐 Searching for current information...")
                search_results = self.search.run(query)
                print(f"📊 Search completed. Generating response...")

                response = self.generate_response(query, search_results)
            else:
                print("💭 Using model's knowledge...")
                response = self.generate_response(query)

            return response

        except Exception as e:
            error_msg = f"❌ Error processing query: {str(e)}"
            print(error_msg)
            return f"I apologize, but I encountered an error: {str(e)}"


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
    print("🚀 Initializing Ollama Search Assistant...")
    assistant = OllamaSearchAssistant(model_name="llama3:8b", temperature=0.1)
    print("✅ Assistant ready!\n")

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