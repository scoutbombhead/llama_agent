import os
import time
from dotenv import load_dotenv
from ollama_agent import OllamaSearchAssistant  # Import your assistant class

# Load environment variables
load_dotenv()


def run_context_tests():
    """
    Run three key tests to verify context memory is working
    """
    print("🧪 Starting Context Memory Tests...")
    print("=" * 60)

    # Initialize assistant
    assistant = OllamaSearchAssistant(model_name="llama3:8b", temperature=0.1)

    test_results = {
        "weather_context": False,
        "topic_continuation": False,
        "pronoun_resolution": False
    }

    # Test 1: Weather Context Maintenance
    print("\n1️⃣  Testing Weather Context Maintenance...")
    print("-" * 40)

    queries = [
        "What's the weather in Tokyo right now?",
        "How about Paris?",
        "Which city is warmer?"
    ]

    responses = []
    enhanced_queries = []  # Track enhanced queries to verify context understanding

    for query in queries:
        print(f"   Query: {query}")
        response = assistant.process_query(query)
        responses.append(response)
        print(f"   Response: {response[:80]}...")
        time.sleep(2)  # Brief pause between queries

    # Check 1: Did the assistant understand "How about Paris?" refers to weather?
    # Look for weather-related content in the Paris response
    paris_response = responses[1].lower()
    weather_understanding = any(word in paris_response for word in [
        'weather', 'temperature', 'forecast', 'rain', 'sunny', 'cloudy', 'humidity'
    ])

    # Check 2: Did the assistant understand "Which city is warmer?" refers to Tokyo vs Paris?
    comparison_response = responses[2].lower()
    comparison_understanding = any(word in comparison_response for word in [
        'warmer', 'colder', 'compare', 'temperature', 'tokyo', 'paris'
    ])

    # Check 3: Were both cities mentioned in the overall conversation?
    full_conversation = " ".join([r.lower() for r in responses])
    both_cities_mentioned = "tokyo" in full_conversation and "paris" in full_conversation

    if weather_understanding and comparison_understanding and both_cities_mentioned:
        test_results["weather_context"] = True
        print("   ✅ PASS: Weather context maintained")
    else:
        print("   ❌ FAIL: Weather context broken")
        print(f"      Weather understanding: {weather_understanding}")
        print(f"      Comparison understanding: {comparison_understanding}")
        print(f"      Both cities mentioned: {both_cities_mentioned}")

    # Clear memory for next test
    assistant.clear_memory()
    time.sleep(1)

    # Test 2: Topic Continuation
    print("\n2️⃣  Testing Topic Continuation...")
    print("-" * 40)

    queries = [
        "Explain what quantum computing is",
        "How does it differ from classical computing?",
        "What are qubits?"
    ]

    responses = []
    for query in queries:
        print(f"   Query: {query}")
        response = assistant.process_query(query)
        responses.append(response)
        print(f"   Response: {response[:80]}...")
        time.sleep(2)

    # Check if quantum computing topic was continued throughout
    quantum_continuation = all("quantum" in r.lower() for r in responses[1:])
    classical_mentioned = any("classical" in r.lower() for r in responses[1:])
    qubits_mentioned = any("qubit" in r.lower() for r in responses[2:])

    if quantum_continuation and classical_mentioned and qubits_mentioned:
        test_results["topic_continuation"] = True
        print("   ✅ PASS: Topic continuation working")
    else:
        print("   ❌ FAIL: Topic continuation broken")
        print(f"      Quantum continuation: {quantum_continuation}")
        print(f"      Classical mentioned: {classical_mentioned}")
        print(f"      Qubits mentioned: {qubits_mentioned}")

    # Clear memory for next test
    assistant.clear_memory()
    time.sleep(1)

    # Test 3: Pronoun Resolution
    print("\n3️⃣  Testing Pronoun Resolution...")
    print("-" * 40)

    queries = [
        "Who is the CEO of Microsoft?",
        "How long has he been CEO?",
        "What was his previous role?"
    ]

    responses = []
    for query in queries:
        print(f"   Query: {query}")
        response = assistant.process_query(query)
        responses.append(response)
        print(f"   Response: {response[:80]}...")
        time.sleep(2)

    # Check if pronouns were resolved to Satya Nadella
    ceo_identified = any("satya" in r.lower() or "nadella" in r.lower() for r in responses[1:])
    tenure_mentioned = any("year" in r.lower() or "since" in r.lower() for r in responses[1:])
    previous_role_mentioned = any("previous" in r.lower() or "before" in r.lower() for r in responses[2:])
    no_confusion = not any("who is he" in r.lower() for r in responses[1:])

    if ceo_identified and tenure_mentioned and previous_role_mentioned and no_confusion:
        test_results["pronoun_resolution"] = True
        print("   ✅ PASS: Pronoun resolution working")
    else:
        print("   ❌ FAIL: Pronoun resolution broken")
        print(f"      CEO identified: {ceo_identified}")
        print(f"      Tenure mentioned: {tenure_mentioned}")
        print(f"      Previous role mentioned: {previous_role_mentioned}")
        print(f"      No confusion: {no_confusion}")

    # Print final results
    print("\n" + "=" * 60)
    print("📊 FINAL TEST RESULTS")
    print("=" * 60)

    passed = sum(test_results.values())
    total = len(test_results)

    for test_name, result in test_results.items():
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"{test_name.replace('_', ' ').title():<25} {status}")

    print(f"\nOverall: {passed}/{total} tests passed")

    if passed == total:
        print("🎉 Excellent! Context memory is working perfectly!")
    elif passed >= 2:
        print("👍 Good! Context memory is mostly working.")
    else:
        print("⚠️  Context memory needs improvement.")

    return test_results


def quick_interactive_test():
    """
    Quick interactive test to manually verify context
    """
    print("\n" + "=" * 60)
    print("🔍 Quick Interactive Test")
    print("=" * 60)

    assistant = OllamaSearchAssistant()

    print("Try this sequence:")
    print("1. 'What's the weather in Berlin?'")
    print("2. 'How about Munich?'")
    print("3. 'Which one has better weather for hiking?'")
    print("4. Type 'quit' to exit")
    print("-" * 40)

    while True:
        try:
            query = input("\n💬 Enter query: ").strip()
            if query.lower() in ['quit', 'exit', 'q']:
                break
            if query:
                response = assistant.process_query(query)
                print(f"🤖 {response}")
        except KeyboardInterrupt:
            break
        except Exception as e:
            print(f"❌ Error: {e}")


if __name__ == "__main__":
    # Check if SerpAPI key is available
    if not os.getenv("SERPAPI_API_KEY"):
        print("❌ SERPAPI_API_KEY not found. Please set it in your .env file.")
    else:
        # Run automated tests
        results = run_context_tests()

        # Offer interactive test
        if input("\nRun interactive test? (y/n): ").lower() == 'y':
            quick_interactive_test()

        print("\n🧪 Testing complete!")