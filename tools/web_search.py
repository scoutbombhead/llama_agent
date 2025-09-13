from langchain_community.utilities import SerpAPIWrapper
from config.settings import SERPAPI_API_KEY  # CHANGE THIS LINE to absolute import


class WebSearchTool:
    """Handles web search functionality using SerpAPI."""

    def __init__(self):
        self.search = SerpAPIWrapper(serpapi_api_key=SERPAPI_API_KEY)

    def needs_web_search(self, query):
        """Determine if a query likely requires current web information."""
        from config.settings import SEARCH_KEYWORDS  # Absolute import here too

        query_lower = query.lower()
        return any(keyword in query_lower for keyword in SEARCH_KEYWORDS)

    def run(self, query):
        """Execute a web search."""
        return self.search.run(query)