#!/usr/bin/env python3
"""
Free model usage example for job-parser-llm library.
This example demonstrates how to use the library with a mock/free model
that doesn't require downloading large model files.
"""

import json
from job_parser_llm.models.mock import MockModel, create_mock_model_config
from job_parser_llm.schemas.job import JobData, BudgetInfo
from job_parser_llm.extractors.prompts import create_extraction_prompt
from job_parser_llm.chunking.strategies import create_chunker, ChunkingStrategy


def main():
    """Demonstrate usage with a free mock model."""

    print("🆓 Job Parser LLM - Free Model Usage Example")
    print("=" * 55)

    # Sample job posting text
    job_text = """
    Senior Python Developer - Remote Position
    Posted 2 days ago

    We are looking for an experienced Python developer to join our team.

    Requirements:
    - 5+ years of Python experience
    - Experience with Django, FastAPI
    - Knowledge of PostgreSQL, Redis
    - Docker and AWS experience preferred

    Budget: $80-120/hour
    Duration: 6 months contract
    Location: Remote (US timezone)
    Experience Level: Expert
    """

    try:
        # Create a mock model configuration
        print("🤖 Setting up mock model...")
        mock_config = create_mock_model_config("free-mock-model")
        model = MockModel(mock_config, device="cpu", quantized=True)

        # Set up realistic mock responses for job parsing
        mock_responses = [
            json.dumps({
                "title": "Senior Python Developer",
                "description": "We are looking for an experienced Python developer to join our team.",
                "skills": ["Python", "Django", "FastAPI", "PostgreSQL", "Redis", "Docker", "AWS"],
                "budget": {
                    "type": "hourly",
                    "min": 80.0,
                    "max": 120.0,
                    "currency": "USD"
                },
                "experience_level": "Expert",
                "duration": "6 months contract",
                "location": "Remote (US timezone)",
                "company": None,
                "proposals_count": None,
                "posted_time": "2 days ago"
            })
        ]

        model.set_responses(mock_responses)

        # Load the model
        print("📥 Loading mock model...")
        model.load()
        print("✅ Mock model loaded successfully!")

        # Create chunker and process text
        print("📄 Processing job text...")
        chunker = create_chunker(ChunkingStrategy.HYBRID)
        chunks = chunker.chunk_text(job_text)
        print(f"📝 Created {len(chunks)} text chunks")

        # Create extraction prompt
        extraction_prompt = create_extraction_prompt(
            chunks[0].text if chunks else job_text,
            model_name="free-mock-model",
            fields=["title", "skills", "budget", "experience_level", "duration", "location"]
        )

        # Generate response using mock model
        print("🔄 Extracting job information...")
        response = model.generate(extraction_prompt)
        print("✅ Extraction completed!")

        # Parse the response
        try:
            parsed_data = json.loads(response)

            print("\n📋 Extracted Information:")
            print("-" * 35)

            if parsed_data.get("title"):
                print(f"📌 Title: {parsed_data['title']}")

            if parsed_data.get("skills"):
                skills = parsed_data["skills"]
                print(f"🛠️  Skills ({len(skills)}): {', '.join(skills[:5])}")
                if len(skills) > 5:
                    print(f"    ... and {len(skills) - 5} more")

            if parsed_data.get("budget"):
                budget = parsed_data["budget"]
                if budget.get("type") == "hourly" and budget.get("min") and budget.get("max"):
                    print(f"💰 Budget: ${budget['min']:.0f}-${budget['max']:.0f}/hour")
                elif budget.get("type") == "fixed" and budget.get("min"):
                    print(f"💰 Budget: ${budget['min']:.0f} (fixed)")

            if parsed_data.get("experience_level"):
                print(f"🎓 Experience Level: {parsed_data['experience_level']}")

            if parsed_data.get("duration"):
                print(f"⏰ Duration: {parsed_data['duration']}")

            if parsed_data.get("location"):
                print(f"🌍 Location: {parsed_data['location']}")

            if parsed_data.get("posted_time"):
                print(f"📅 Posted: {parsed_data['posted_time']}")

            print(f"\n🤖 Model Info:")
            print(f"   Name: {model.config.name}")
            print(f"   Memory: {model.config.memory_requirement_gb}GB")
            print(f"   Context: {model.config.context_length} tokens")
            print(f"   Provider: {model.config.provider}")

            print(f"\n✨ Advantages of Free Model:")
            print("   • No model downloads required")
            print("   • Instant startup time")
            print("   • Perfect for testing and development")
            print("   • Consistent, predictable responses")
            print("   • Zero computational requirements")

        except json.JSONDecodeError as e:
            print(f"❌ Failed to parse JSON response: {e}")
            print(f"Raw response: {response}")

    except Exception as e:
        print(f"❌ Error: {e}")
        return 1

    return 0


def demonstrate_error_handling():
    """Demonstrate error handling with mock model."""
    print("\n🚨 Error Handling Demonstration:")
    print("-" * 35)

    try:
        # Create a mock model that will fail
        mock_config = create_mock_model_config("failing-mock-model")
        failing_model = MockModel(mock_config, device="cpu")
        failing_model.set_failure_mode(True, "Simulated network error")

        # Try to load the failing model
        failing_model.load()

    except Exception as e:
        print(f"✅ Caught expected error: {e}")
        print("   The library handles failures gracefully")


def demonstrate_custom_responses():
    """Demonstrate custom mock responses."""
    print("\n🎛️  Custom Response Demonstration:")
    print("-" * 38)

    # Create model with custom responses
    mock_config = create_mock_model_config("custom-mock")
    model = MockModel(mock_config, device="cpu")

    # Set multiple responses to demonstrate cycling
    custom_responses = [
        json.dumps({"title": "Frontend Developer", "skills": ["React", "TypeScript"]}),
        json.dumps({"title": "Data Scientist", "skills": ["Python", "Pandas", "Scikit-learn"]}),
        json.dumps({"title": "DevOps Engineer", "skills": ["Docker", "Kubernetes", "AWS"]})
    ]

    model.set_responses(custom_responses)
    model.load()

    # Generate multiple responses
    for i in range(3):
        response = model.generate(f"Parse job posting {i+1}")
        data = json.loads(response)
        print(f"   Response {i+1}: {data['title']} - {', '.join(data['skills'])}")


if __name__ == "__main__":
    # Run main example
    result = main()

    # Run additional demonstrations
    demonstrate_error_handling()
    demonstrate_custom_responses()

    print(f"\n🎉 Free model example completed!")
    print("💡 Use this approach for:")
    print("   • Testing your integration")
    print("   • Development without GPU requirements")
    print("   • CI/CD pipelines")
    print("   • Offline environments")

    exit(result)