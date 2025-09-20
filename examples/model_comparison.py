#!/usr/bin/env python3
"""
Model comparison example for job-parser-llm library.
This example showcases all available models from the local cache and compares their performance.
"""

from job_parser_llm import parse_job
from job_parser_llm.models.registry import model_registry
import time
import psutil


def main():
    """Compare all available models on job parsing task."""

    print("🔬 Job Parser LLM - Model Comparison")
    print("=" * 50)

    # Sample job posting for testing
    job_text = """
    Senior Machine Learning Engineer - AI Startup
    Posted 3 days ago - San Francisco, CA (Remote OK)

    We are seeking a Senior ML Engineer to join our cutting-edge AI startup.

    Requirements:
    - 5+ years experience in machine learning and Python
    - Expertise in PyTorch, TensorFlow, and Scikit-learn
    - Experience with MLOps, Docker, and cloud platforms (AWS/GCP)
    - Strong background in NLP and computer vision
    - PhD in Computer Science or related field preferred

    Responsibilities:
    - Design and implement ML models for production
    - Build scalable ML pipelines and infrastructure
    - Collaborate with product team on AI features
    - Mentor junior engineers

    Compensation:
    - Base salary: $180,000 - $250,000
    - Equity: 0.1% - 0.5%
    - Full benefits package

    Duration: Full-time permanent position
    Start date: ASAP
    """

    # Display system info
    memory = psutil.virtual_memory()
    print(f"💻 System Info:")
    print(f"   Available RAM: {memory.available / (1024**3):.1f}GB")
    print(f"   Total RAM: {memory.total / (1024**3):.1f}GB")

    # Get all available models
    models = model_registry.list_models()
    print(f"\n📊 Available Models ({len(models)} total):")
    print("-" * 70)

    for name, config in models.items():
        print(f"   {name:<15} | {config.repository_id:<35} | {config.quantized_memory_gb:.1f}GB")

    print(f"\n🧪 Performance Comparison:")
    print("=" * 80)

    results = []

    # Test models from smallest to largest
    model_order = ["opt-125m", "dialogpt-small", "tinyllama", "phi-3-mini"]

    for model_name in model_order:
        if model_name not in models:
            continue

        config = models[model_name]
        print(f"\nTesting {model_name} ({config.repository_id})...")
        print(f"📊 Size: {config.quantized_memory_gb:.1f}GB | Context: {config.context_length} tokens")

        try:
            start_time = time.time()
            result = parse_job(
                text=job_text,
                model=model_name,
                return_confidence=True
            )
            end_time = time.time()

            processing_time = end_time - start_time

            # Collect results for comparison
            results.append({
                'model': model_name,
                'time': processing_time,
                'confidence': result.metadata.confidence,
                'model_used': result.metadata.model_used,
                'title': result.title,
                'skills_count': len(result.skills) if result.skills else 0,
                'budget': result.budget.min if result.budget else None,
                'experience': result.experience_level,
                'memory_gb': config.quantized_memory_gb
            })

            print(f"   ✅ Success! Time: {processing_time:.2f}s")
            print(f"   📌 Title: {result.title or 'None'}")
            if result.skills:
                skills_preview = ', '.join(result.skills[:4])
                if len(result.skills) > 4:
                    skills_preview += f" ... (+{len(result.skills)-4} more)"
                print(f"   🛠️  Skills: {skills_preview}")
            else:
                print(f"   🛠️  Skills: None")

            if result.budget and result.budget.min:
                if result.budget.max:
                    print(f"   💰 Budget: ${result.budget.min:,.0f} - ${result.budget.max:,.0f}")
                else:
                    print(f"   💰 Budget: ${result.budget.min:,.0f}")
            else:
                print(f"   💰 Budget: None")

            print(f"   🎓 Experience: {result.experience_level or 'None'}")
            print(f"   📊 Confidence: {result.metadata.confidence:.2f}")

        except Exception as e:
            print(f"   ❌ Failed: {str(e)[:80]}...")
            results.append({
                'model': model_name,
                'time': float('inf'),
                'confidence': 0.0,
                'error': str(e)[:50],
                'memory_gb': config.quantized_memory_gb
            })

    # Display comparison summary
    print(f"\n📈 Performance Summary:")
    print("=" * 80)
    print(f"{'Model':<15} | {'Time (s)':<8} | {'Confidence':<10} | {'Memory (GB)':<10} | {'Status'}")
    print("-" * 80)

    successful_results = [r for r in results if 'error' not in r]
    failed_results = [r for r in results if 'error' in r]

    for result in successful_results:
        status = "✅ Success"
        print(f"{result['model']:<15} | {result['time']:<8.2f} | {result['confidence']:<10.2f} | {result['memory_gb']:<10.1f} | {status}")

    for result in failed_results:
        status = f"❌ {result['error']}"
        print(f"{result['model']:<15} | {'N/A':<8} | {'N/A':<10} | {result['memory_gb']:<10.1f} | {status}")

    if successful_results:
        print(f"\n🏆 Best Performance:")
        # Best by speed
        fastest = min(successful_results, key=lambda x: x['time'])
        print(f"   ⚡ Fastest: {fastest['model']} ({fastest['time']:.2f}s)")

        # Best by confidence
        most_confident = max(successful_results, key=lambda x: x['confidence'])
        print(f"   🎯 Highest confidence: {most_confident['model']} ({most_confident['confidence']:.2f})")

        # Most efficient (best confidence per second)
        if all(r['time'] > 0 for r in successful_results):
            most_efficient = max(successful_results, key=lambda x: x['confidence'] / x['time'])
            efficiency = most_efficient['confidence'] / most_efficient['time']
            print(f"   ⚖️  Most efficient: {most_efficient['model']} ({efficiency:.3f} conf/sec)")

    print(f"\n💡 Model Selection Guide:")
    print("   • opt-125m: Ultra-fast, minimal memory, basic extraction")
    print("   • dialogpt-small: Conversational model, good for chat-based parsing")
    print("   • tinyllama: Best balance of size and capability")
    print("   • phi-3-mini: Higher accuracy, more memory required")
    print("   • qwen models: Best overall performance (when memory available)")

    return 0


def show_model_details():
    """Show detailed information about each model."""
    print(f"\n📚 Detailed Model Information:")
    print("=" * 60)

    models = model_registry.list_models()

    for name, config in models.items():
        print(f"\n🤖 {name.upper()}")
        print(f"   Repository: {config.repository_id}")
        print(f"   Provider: {config.provider}")
        print(f"   Memory (full): {config.memory_requirement_gb:.1f}GB")
        print(f"   Memory (quantized): {config.quantized_memory_gb:.1f}GB")
        print(f"   Context length: {config.context_length:,} tokens")
        print(f"   Max output: {config.max_tokens:,} tokens")
        print(f"   Quantization: {'✅ Supported' if config.supports_quantization else '❌ Not supported'}")

        # Check compatibility
        compat = model_registry.check_model_compatibility(name)
        if compat['compatible']:
            print(f"   Status: ✅ {compat['reason']}")
        else:
            print(f"   Status: ❌ {compat['reason']}")


def show_tier_recommendations():
    """Show model recommendations by tier."""
    print(f"\n🎯 Model Tier Recommendations:")
    print("=" * 50)

    from job_parser_llm.models.registry import MODEL_TIERS, ModelTier

    tier_descriptions = {
        ModelTier.OPTIMAL: "Best accuracy, requires more resources",
        ModelTier.BALANCED: "Good accuracy/resource balance",
        ModelTier.LIGHTWEIGHT: "Fast processing, lower resource usage",
        ModelTier.FALLBACK: "Minimal resources, basic capability"
    }

    for tier, description in tier_descriptions.items():
        models = MODEL_TIERS.get(tier, [])
        if models:
            print(f"\n📊 {tier.value.upper()} - {description}")
            for model in models:
                config = model_registry.get_model_config(model)
                if config:
                    print(f"   • {model} ({config.quantized_memory_gb:.1f}GB)")


if __name__ == "__main__":
    # Run main comparison
    result = main()

    # Show additional information
    show_model_details()
    show_tier_recommendations()

    print(f"\n🎉 Model comparison completed!")
    print(f"💡 Choose the model that best fits your:")
    print("   • Available memory and compute resources")
    print("   • Required processing speed")
    print("   • Desired extraction accuracy")
    print("   • Deployment environment constraints")

    exit(result)