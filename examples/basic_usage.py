#!/usr/bin/env python3
"""
Basic usage example for job-parser-llm library.
"""

from job_parser_llm import parse_job

def main():
    """Demonstrate basic usage of the library."""

    # Sample job posting text
    job_text = """
    AI Engineer for Fine-Tuning and Full-Stack Development
    Posted 4 weeks ago
    Worldwide

    Summary
    We are seeking a skilled and experienced AI Engineer to assist with a critical project:
    building an AI assistant named "LawMatrix." The goal is to fine-tune a Large Language
    Model (LLM) on a custom dataset of Nigerian legal documents and integrate it into a
    functional, user-friendly web application.

    Required Skills & Experience
    Machine Learning/AI Engineering:
    - Strong experience with LLMs and the fine-tuning process
    - Expertise in the Hugging Face ecosystem, including transformers, datasets, and peft
    - Experience with Parameter-Efficient Fine-Tuning (PEFT) and LoRA
    - Proficiency in Python

    Full-Stack Development:
    - Solid experience with modern web development frameworks (React, Next.js)
    - Experience with backend API development (Node.js, Python, etc.)
    - Experience with the Vercel AI SDK is a significant plus

    DevOps & Deployment:
    - Experience deploying AI models to the cloud (e.g., Hugging Face Inference Endpoints, AWS, GCP)
    - Familiarity with Vercel deployment workflows

    Budget: $5000 - $10000 Fixed Price
    Experience Level: Expert
    Duration: 3-6 months
    """

    print("🚀 Job Parser LLM - Basic Usage Example")
    print("=" * 50)

    try:
        # Parse the job text
        print("📄 Parsing job posting...")
        result = parse_job(
            text=job_text,
            model="auto",  # Automatically select best model
            return_confidence=True
        )

        print("\n✅ Parsing completed!")
        print(f"⏱️  Processing time: {result.metadata.processing_time:.2f} seconds")
        print(f"🤖 Model used: {result.metadata.model_used}")
        print(f"📊 Confidence: {result.metadata.confidence:.2f}")
        print(f"🧩 Chunks processed: {result.metadata.chunks_processed}")

        print("\n📋 Extracted Information:")
        print("-" * 30)

        if result.title:
            print(f"📌 Title: {result.title}")

        if result.description:
            print(f"📝 Description: {result.description[:100]}...")

        if result.skills:
            print(f"🛠️  Skills ({len(result.skills)}): {', '.join(result.skills[:5])}")
            if len(result.skills) > 5:
                print(f"    ... and {len(result.skills) - 5} more")

        if result.budget:
            budget = result.budget
            if budget.type == "range" and budget.min and budget.max:
                print(f"💰 Budget: ${budget.min:,.0f} - ${budget.max:,.0f} ({budget.type})")
            elif budget.type == "fixed" and budget.min:
                print(f"💰 Budget: ${budget.min:,.0f} ({budget.type})")
            elif budget.type == "hourly" and budget.min:
                print(f"💰 Budget: ${budget.min:,.0f}/hour ({budget.type})")

        if result.experience_level:
            print(f"🎓 Experience Level: {result.experience_level}")

        if result.duration:
            print(f"⏰ Duration: {result.duration}")

        if result.location:
            print(f"🌍 Location: {result.location}")

        print(f"\n📈 Overall Quality: {'🟢 High' if result.metadata.confidence > 0.8 else '🟡 Medium' if result.metadata.confidence > 0.6 else '🔴 Low'}")

        # Demonstrate JSON export
        print(f"\n🔧 JSON Export available:")
        json_data = result.to_dict()
        print(f"   Fields extracted: {len([k for k, v in json_data.items() if v is not None and k != 'metadata'])}")

    except Exception as e:
        print(f"❌ Error: {e}")
        return 1

    return 0

if __name__ == "__main__":
    exit(main())