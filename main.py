import streamlit as st
from config.settings import SERPAPI_API_KEY
from core.assistant import OllamaSearchAssistant
from utils.stream_utils import stream_with_effect


def main():
    st.title("🦙🔗 Ollama Search Assistant")

    # Initialize session state
    if "assistant" not in st.session_state:
        # Check if SerpAPI key is set
        if not SERPAPI_API_KEY:
            st.error("""❌ Error: SERPAPI_API_KEY not found in environment variables.
                   Please add it to your .env file or set it as an environment variable.
                   Get a free API key from: https://serpapi.com/""")
            st.stop()

        st.session_state.assistant = OllamaSearchAssistant()
        st.session_state.messages = []

    # Display chat messages
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Chat input
    if prompt := st.chat_input("Ask me anything..."):
        # Add user message to chat history
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # Process query and get response
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                response = st.session_state.assistant.process_query(prompt)

            # Use typewriter effect for the response
            st.write_stream(stream_with_effect(response))

        # Add assistant response to chat history
        st.session_state.messages.append({"role": "assistant", "content": response})

    # Sidebar with clear conversation button
    with st.sidebar:
        st.header("Controls")

        if st.button("Clear Conversation", type="secondary"):
            st.session_state.assistant.clear_memory()
            st.session_state.messages = []
            st.success("Conversation cleared!")
            st.rerun()


if __name__ == "__main__":
    main()