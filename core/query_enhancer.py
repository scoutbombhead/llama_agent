from config.settings import SEARCH_KEYWORDS


class QueryEnhancer:
    """Handles query enhancement for better search results."""

    def needs_web_search(self, query):
        """Determine if a query likely requires current web information."""
        query_lower = query.lower()
        return any(keyword in query_lower for keyword in SEARCH_KEYWORDS)

    def enhance_with_context(self, query, memory, enhancement_llm):
        """
        Enhance the search query with context from conversation history.
        Phi-3 is much better at instruction following than TinyLlama.
        """
        # Get conversation history
        chat_history = memory.get_history()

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

        # Create a clear, directive prompt for enhancement
        enhancement_prompt = f"""Transform this query into a better web search query based on the conversation context.
Return ONLY the enhanced search query, no other text or explanations.

Conversation context:
{context_text}

Original query: "{query}"

Enhanced search query:"""

        try:
            # Use enhancement LLM
            response = enhancement_llm.invoke(enhancement_prompt)
            enhanced_query = response.content.strip()

            # Clean up the response
            enhanced_query = self._clean_enhanced_query(enhanced_query, query)
            return enhanced_query

        except Exception as e:
            return query

    def _clean_enhanced_query(self, enhanced_query, original_query):
        """Clean and validate the enhanced query."""
        # Clean up the response
        if "\n" in enhanced_query:
            enhanced_query = enhanced_query.split("\n")[0].strip()

        # Remove quotes and ensure it's clean
        enhanced_query = enhanced_query.replace('"', '').replace("'", "").strip()

        # Remove any introductory phrases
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
                enhanced_query == original_query or
                len(enhanced_query) < 3 or
                len(enhanced_query) > 100 or
                "sorry" in enhanced_query.lower() or
                "cannot" in enhanced_query.lower() or
                "i don't" in enhanced_query.lower()):
            return original_query

        return enhanced_query