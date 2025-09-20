#!/usr/bin/env python3
"""
Lightweight open-source model usage example for job-parser-llm library.
This example demonstrates how to use the library with TinyLlama, a genuinely free
1.1B parameter model that requires only ~637MB when quantized.
"""

from job_parser_llm import parse_job
from job_parser_llm.models.registry import model_registry
import time
import psutil


def main():
    """Demonstrate usage with TinyLlama - a real free open-source LLM."""

    print("🦙 Job Parser LLM - TinyLlama Example")
    print("=" * 45)

    # Sample job posting text
    job_text = """
    Full-Stack Developer - React & Node.js
    Posted 1 day ago - Remote

    We're looking for a talented full-stack developer to join our startup team.

    Requirements:
    - 3+ years experience with React and Node.js
    - Experience with TypeScript, MongoDB, AWS
    - Understanding of RESTful APIs and GraphQL
    - Docker and CI/CD experience preferred
    - Strong communication skills

    What we offer:
    - Competitive salary: $90,000 - $130,000
    - Equity package
    - Remote work flexibility
    - Health and dental benefits

    Duration: Full-time permanent position
    Start date: Immediate
    """

    try:
        # Display system info
        memory = psutil.virtual_memory()
        print(f"💻 System Info:")
        print(f"   Available RAM: {memory.available / (1024**3):.1f}GB")
        print(f"   Total RAM: {memory.total / (1024**3):.1f}GB")

        # Check TinyLlama compatibility
        print(f"\n🔍 Model Compatibility Check:")
        compatibility = model_registry.check_model_compatibility("tinyllama")
        print(f"   TinyLlama: {compatibility['reason']}")

        if not compatibility["compatible"]:
            print(f"❌ TinyLlama not compatible: {compatibility['reason']}")
            return 1

        # Show model details
        config = model_registry.get_model_config("tinyllama")
        print(f"\n📊 TinyLlama Model Details:")
        print(f"   Repository: {config.repository_id}")
        print(f"   Parameters: 1.1B")
        print(f"   Memory (full): {config.memory_requirement_gb:.1f}GB")
        print(f"   Memory (quantized): {config.quantized_memory_gb:.1f}GB")
        print(f"   Context length: {config.context_length} tokens")
        print(f"   Max output: {config.max_tokens} tokens")

        # Parse the job text with TinyLlama
        print(f"\n📄 Parsing job posting with TinyLlama...")
        print("   (First run may take longer due to model download)")

        start_time = time.time()
        result = parse_job(
            text=job_text,
            model="tinyllama",  # Explicitly use TinyLlama
            return_confidence=True
        )
        end_time = time.time()

        print(f"\n✅ Parsing completed!")
        print(f"⏱️  Processing time: {result.metadata.processing_time:.2f} seconds")
        print(f"⏱️  Total time (with overhead): {end_time - start_time:.2f} seconds")
        print(f"🤖 Model used: {result.metadata.model_used}")
        print(f"📊 Confidence: {result.metadata.confidence:.2f}")
        print(f"🧩 Chunks processed: {result.metadata.chunks_processed}")

        print(f"\n📋 Extracted Information:")
        print("-" * 35)

        if result.title:
            print(f"📌 Title: {result.title}")

        if result.description:
            desc_preview = result.description[:100] + "..." if len(result.description) > 100 else result.description
            print(f"📝 Description: {desc_preview}")

        if result.skills:
            print(f"🛠️  Skills ({len(result.skills)}): {', '.join(result.skills[:6])}")
            if len(result.skills) > 6:
                print(f"    ... and {len(result.skills) - 6} more")

        if result.budget:
            budget = result.budget
            if budget.type == "range" and budget.min and budget.max:
                print(f"💰 Budget: ${budget.min:,.0f} - ${budget.max:,.0f} ({budget.type})")
            elif budget.type == "fixed" and budget.min:
                print(f"💰 Budget: ${budget.min:,.0f} ({budget.type})")
            elif budget.type == "hourly" and budget.min:
                hourly_str = f"${budget.min:.0f}"
                if budget.max:
                    hourly_str += f"-${budget.max:.0f}"
                print(f"💰 Budget: {hourly_str}/hour ({budget.type})")

        if result.experience_level:
            print(f"🎓 Experience Level: {result.experience_level}")

        if result.duration:
            print(f"⏰ Duration: {result.duration}")

        if result.location:
            print(f"🌍 Location: {result.location}")

        if result.posted_time:
            print(f"📅 Posted: {result.posted_time}")

        # Quality assessment
        quality_emoji = "🟢" if result.metadata.confidence > 0.7 else "🟡" if result.metadata.confidence > 0.4 else "🔴"
        quality_text = "High" if result.metadata.confidence > 0.7 else "Medium" if result.metadata.confidence > 0.4 else "Low"
        print(f"\n📈 Extraction Quality: {quality_emoji} {quality_text}")

        # Show advantages of TinyLlama
        print(f"\n✨ TinyLlama Advantages:")
        print("   • Genuinely free and open-source")
        print("   • Only 637MB when quantized")
        print("   • Runs on CPU without GPU requirements")
        print("   • Good performance for a 1.1B parameter model")
        print("   • Fast inference on modest hardware")
        print("   • No API keys or cloud dependencies")

        # JSON export demonstration
        json_data = result.to_dict()
        extracted_fields = [k for k, v in json_data.items() if v is not None and k != 'metadata']
        print(f"\n🔧 Export & Integration:")
        print(f"   JSON fields extracted: {len(extracted_fields)}")
        print(f"   Available for: databases, APIs, analytics")

        return 0

    except Exception as e:
        print(f"❌ Error: {e}")
        print(f"\n💡 Troubleshooting:")
        print("   • Ensure stable internet for first-time model download")
        print("   • Try with more available RAM if memory errors occur")
        print("   • Check that transformers and torch are properly installed")
        return 1


def compare_model_sizes():
    """Compare different model sizes and requirements."""
    print(f"\n📊 Model Size Comparison:")
    print("-" * 50)

    models_info = [
        ("TinyLlama-1.1B", "0.7GB", "2K tokens", "Free"),
        ("Qwen2.5-1.5B", "2.0GB", "32K tokens", "Free"),
        ("Qwen2.5-7B", "7.0GB", "32K tokens", "Free"),
        ("GPT-3.5-turbo", "N/A", "16K tokens", "$0.001/1K tokens"),
        ("GPT-4", "N/A", "128K tokens", "$0.01/1K tokens"),
    ]

    for name, memory, context, cost in models_info:
        emoji = "🦙" if "TinyLlama" in name else "🤖"
        print(f"   {emoji} {name:<15} | {memory:<6} | {context:<9} | {cost}")


def demonstrate_use_cases():
    """Show practical use cases for TinyLlama."""
    print(f"\n🎯 Perfect Use Cases for TinyLlama:")
    print("-" * 40)

    use_cases = [
        "🏢 Internal job board processing",
        "🔬 Research and prototyping",
        "🎓 Educational projects and learning",
        "💻 Edge computing deployments",
        "📱 Mobile app backends",
        "🔒 Privacy-sensitive environments",
        "⚡ Real-time processing pipelines",
        "🧪 A/B testing different models"
    ]

    for use_case in use_cases:
        print(f"   {use_case}")


if __name__ == "__main__":
    # Run main example
    result = main()

    # Show additional information
    compare_model_sizes()
    demonstrate_use_cases()

    print(f"\n🎉 TinyLlama example completed!")
    print(f"💡 Next steps:")
    print("   • Try with your own job postings")
    print("   • Integrate into your application")
    print("   • Compare with other model sizes")
    print("   • Fine-tune for your specific domain")

    exit(result)