Agentless AI Assistant
A lightweight Python application that combines local Ollama language models with real-time web search capabilities using a simple keyword-based approach.

Features
🤖 Local AI Processing: Uses Ollama's llama3:8b model running on your local machine

🌐 Smart Web Integration: Automatically detects when queries need current information and performs web searches

⚡ Lightweight & Efficient: No complex agent frameworks - simple, predictable behavior

🔧 Easy to Customize: Modify keyword lists and prompts for different use cases

💬 Interactive Interface: Clean command-line interface for testing and interaction

How It Works
Receives user queries

Analyzes for time-sensitive keywords (weather, news, current events, etc.)

Decides whether to use web search or model knowledge

Returns intelligent responses combining both information sources

Prerequisites
Python 3.8+ installed on your system

Ollama installed (download here)

SerpAPI account (free account here)

Installation
Clone or create project directory

bash
mkdir agentless-ai-assistant
cd agentless-ai-assistant
Set up virtual environment (recommended)

bash
# Create virtual environment
python -m venv ai-assistant-env

# Activate on Windows
ai-assistant-env\Scripts\activate

# Activate on macOS/Linux
source ai-assistant-env/bin/activate
Install requirements

bash
pip install -r requirements.txt
Set up Ollama

bash
# Pull the required model
ollama pull llama3:8b

# Ensure Ollama service is running (in a separate terminal)
ollama serve
Configure environment variables
Create a .env file in your project root:

env
# Required: Get your free API key from https://serpapi.com/
SERPAPI_API_KEY=your_serpapi_api_key_here

# Optional: Customize Ollama settings
OLLAMA_MODEL=llama3:8b
OLLAMA_BASE_URL=http://localhost:11434
Usage
bash
# Run the application
python ollama_assistant.py

# The application will start in interactive mode
Example Queries to Try:
Queries that trigger web search:

"What's the weather in Tokyo today?"

"Latest Bitcoin price"

"News about artificial intelligence"

"When is the next Olympics?"

"Current stock prices for Apple"

Queries using model knowledge only:

"Explain quantum computing"

"Who wrote Hamlet?"

"What is machine learning?"

"How does photosynthesis work?"

"Describe the theory of relativity"

Project Structure
text
agentless-ai-assistant/
├── ollama_assistant.py     # Main application file
├── requirements.txt        # Python dependencies
├── .env                   # Environment variables (not included in repo)
└── README.md              # This file
Requirements
The project requires the following Python packages (see requirements.txt):

langchain-community==0.0.29

langchain-ollama==0.1.0

python-dotenv==1.0.0

google-search-results==2.4.2

How to Customize
Modify Search Keywords
Edit the search_keywords list in the needs_web_search() method to add or remove triggers for web searches:

python
search_keywords = [
    'weather', 'current', 'today', 'recent', 'latest', 'news',
    'now', 'current events', 'live', 'update', 'score', 'breaking',
    'stock', 'price', 'forecast', 'schedule', 'results', 'next'
]
Change Model Settings
Modify the model parameters in the OllamaSearchAssistant initialization:

python
assistant = OllamaSearchAssistant(
    model_name="llama3:8b",  # Change to other Ollama models
    temperature=0.1          # Adjust creativity (0.0 to 1.0)
)
Troubleshooting
Common Issues
"SERPAPI_API_KEY not found"

Ensure you've created a .env file with your SerpAPI key

Get a free API key from serpapi.com

Ollama connection errors

Make sure ollama serve is running in a separate terminal

Verify the model is downloaded: ollama pull llama3:8b

Module not found errors

Ensure you've activated your virtual environment

Run pip install -r requirements.txt to install dependencies

License
This project is open source and available under the MIT License.

Contributing
Feel free to submit issues and enhancement requests!

