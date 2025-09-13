import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# API Keys
SERPAPI_API_KEY = os.getenv("SERPAPI_API_KEY")

# Model defaults
DEFAULT_MODEL = "llama3:8b"
DEFAULT_TEMPERATURE = 0.1
ENHANCEMENT_MODEL = "phi3:3.8b"

# Search configuration
SEARCH_KEYWORDS = [
    'weather', 'current', 'today', 'recent', 'latest', 'news',
    'now', 'current events', 'live', 'update', 'score', 'breaking',
    'stock', 'price', 'forecast', 'schedule', 'results', 'next'
]

# Ollama configuration
OLLAMA_BASE_URL = "http://localhost:11434"