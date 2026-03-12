"""
Test Script for End-to-End Distillation Integration

This script demonstrates the complete distillation flow:
1. Teacher and student run on same tasks
2. Insights are extracted from student failures
3. Insights are accumulated and injected into student's planner
4. Student progressively improves
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables
env_path = Path(__file__).parent / "examples" / "fastworkflow.env"
passwords_path = Path(__file__).parent / "examples" / "fastworkflow.passwords.env"

if env_path.exists():
    load_dotenv(env_path)
    print(f"✅ Loaded environment from {env_path}")
else:
    print(f"⚠️  Warning: {env_path} not found")

if passwords_path.exists():
    load_dotenv(passwords_path, override=True)
    print(f"✅ Loaded passwords from {passwords_path}")
else:
    print(f"⚠️  Warning: {passwords_path} not found")

from tau_bench.types import RunConfig
from tau_bench.run import run


def test_distillation_on_few_tasks():
    """
    Test distillation mode on a small number of training tasks.
    """
    print("\n" + "="*80)
    print("TESTING DISTILLATION INTEGRATION")
    print("="*80 + "\n")

    # Configure distillation run
    config = RunConfig(
        # Environment
        env="retail",
        task_split="train",
        start_index=0,
        end_index=5,  # Run on first 5 training tasks

        # Student model (smaller model to improve)
        model_provider="openai",
        model="gpt-3.5-turbo",  # Student
        agent_strategy="fastworkflow",
        temperature=0.0,

        # User simulator
        user_model_provider="openai",
        user_model="gpt-4o-mini",
        user_strategy="llm",

        # Distillation mode enabled
        distillation_mode=True,

        # Teacher model (larger, more capable model)
        teacher_model="gpt-4o",
        teacher_provider="openai",

        # Insights extractor (uses GPT-4o to analyze failures)
        insights_extractor_model="gpt-4o",
        insights_extractor_provider="openai",

        # Insights configuration
        insights_output_path="insights/test_rules.json",
        max_insights_per_task=3,

        # Trajectory saving
        save_trajectories=True,
        trajectories_output_dir="insights/test_runs",

        # Output
        log_dir="results/distillation_test",
        max_concurrency=1,  # Run sequentially for clearer output
        seed=42,
    )

    print("Configuration:")
    print(f"  Environment: {config.env}")
    print(f"  Tasks: {config.start_index} to {config.end_index}")
    print(f"  Teacher: {config.teacher_model}")
    print(f"  Student: {config.model}")
    print(f"  Insights Extractor: {config.insights_extractor_model}")
    print(f"  Insights Path: {config.insights_output_path}")
    print("\n")

    # Run distillation
    print("Starting distillation run...\n")
    results = run(config)

    # Display results
    print("\n" + "="*80)
    print("DISTILLATION TEST COMPLETE")
    print("="*80 + "\n")

    print(f"Ran {len(results)} tasks")

    success_count = sum(1 for r in results if abs(r.reward - 1.0) < 1e-6)
    print(f"Student successes: {success_count}/{len(results)}")

    avg_reward = sum(r.reward for r in results) / len(results) if results else 0
    print(f"Average reward: {avg_reward:.3f}")

    # Check insights file
    insights_path = Path(config.insights_output_path)
    if insights_path.exists():
        import json
        with open(insights_path) as f:
            data = json.load(f)
            insights = data.get('insights', [])
            print(f"\n📚 Accumulated {len(insights)} insights:")
            for i, insight in enumerate(insights[:5], 1):  # Show first 5
                text = insight.get('text', '')[:100]
                task_idx = insight.get('task_index', '?')
                print(f"  {i}. [Task {task_idx}] {text}...")
    else:
        print("\n⚠️  No insights file created")

    print("\n" + "="*80 + "\n")
    return results


if __name__ == "__main__":
    # Check for required API key
    if not os.getenv("OPENAI_API_KEY"):
        print("❌ Error: OPENAI_API_KEY not set")
        print("Please set it in fastworkflow.env or your environment")
        exit(1)

    print("🔑 API key found\n")

    # Run the test
    results = test_distillation_on_few_tasks()

    print("✅ Test script completed")
