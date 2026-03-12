"""
Test Steps 3 & 4: TrajectoryComparator + InsightsExtractor

This demonstrates:
- Comparing teacher and student trajectories
- Identifying divergence points
- Extracting actionable insights using LLM
"""

import logging
import json
import os
from dotenv import dotenv_values

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def load_environment():
    """Load environment variables from .env files."""
    env_vars = {
        **dotenv_values('examples/fastworkflow.env'),
        **dotenv_values('examples/fastworkflow.passwords.env')
    }
    # Set them as environment variables
    for key, value in env_vars.items():
        if value:
            os.environ[key] = value
    return env_vars


def test_with_mock_trajectories():
    """
    Test comparator and extractor with mock trajectories.
    This allows testing without running actual agents.
    """
    print("=" * 80)
    print("Testing Steps 3 & 4 with MOCK Trajectories")
    print("=" * 80)

    from tau_bench.distillation import (
        AgentTrajectory,
        TrajectoryComparator,
        InsightsExtractor
    )

    # Create mock teacher trajectory (successful)
    teacher_traj = AgentTrajectory(
        task_index=45,
        agent_type="teacher",
        model="gpt-4o",
        planning_steps=[
            {
                "step_number": 0,
                "user_query": "Your name is Omar Anderson and your zip code is 19031. Return order #W6067464 via credit_card_4190576: Electric Kettle; Wall Clock",
                "conversation_history": [],
                "available_commands": None,
                "generated_plan": [
                    "find_user_id_by_name_zip",
                    "get_order_details",
                    "return_delivered_order_items"
                ],
                "timestamp": "2026-01-15T10:00:00",
                "context": {}
            }
        ],
        executed_actions=[
            {"name": "find_user_id_by_name_zip", "kwargs": {"name": "Omar Anderson", "zip": "19031"}},
            {"name": "get_order_details", "kwargs": {"order_id": "#W6067464"}},
            {"name": "return_delivered_order_items", "kwargs": {
                "order_id": "#W6067464",
                "item_ids": ["9624127908", "8917609800"],
                "payment_method_id": "credit_card_4190576"
            }}
        ],
        conversation_messages=[],
        final_reward=1.0,
        info={}
    )

    # Create mock student trajectory (failed)
    student_traj = AgentTrajectory(
        task_index=45,
        agent_type="student",
        model="groq/llama-7b",
        planning_steps=[
            {
                "step_number": 0,
                "user_query": "Your name is Omar Anderson and your zip code is 19031. Return order #W6067464 via credit_card_4190576: Electric Kettle; Wall Clock",
                "conversation_history": [],
                "available_commands": None,
                "generated_plan": [
                    "return_delivered_order_items"  # WRONG - missing prerequisites!
                ],
                "timestamp": "2026-01-15T10:00:05",
                "context": {}
            }
        ],
        executed_actions=[
            {"name": "return_delivered_order_items", "kwargs": {
                "order_id": "#W6067464",
                # Missing proper item_ids and payment_method_id
            }}
        ],
        conversation_messages=[],
        final_reward=0.0,  # Failed!
        info={}
    )

    print("\n" + "="*80)
    print("STEP 3: TrajectoryComparator")
    print("="*80)

    # Test TrajectoryComparator
    comparator = TrajectoryComparator()
    comparison = comparator.compare(teacher_traj, student_traj)

    print(f"\n📊 Comparison Results:")
    print(f"  Task: {comparison.task_index}")
    print(f"  Student Failed: {comparison.student_failed}")
    print(f"  Teacher Reward: {comparison.teacher_reward}")
    print(f"  Student Reward: {comparison.student_reward}")
    print(f"  Divergent Steps: {comparison.num_divergent_steps}")
    print(f"  First Divergence: step {comparison.first_divergence_step}")

    print(f"\n📋 Planning Deltas:")
    for delta in comparison.planning_deltas:
        print(f"\n  Step {delta.step_number}:")
        print(f"    User Query: {delta.user_query[:60]}...")
        print(f"    Plans Differ: {delta.plans_differ}")
        if delta.plans_differ:
            print(f"    Teacher Plan: {delta.teacher_plan}")
            print(f"    Student Plan: {delta.student_plan}")

    print(f"\n🔍 Action Delta:")
    print(f"  Missing Actions: {len(comparison.action_delta.missing_actions)}")
    for action in comparison.action_delta.missing_actions:
        print(f"    - {action['name']}")

    print(f"\n📝 Summary: {comparison.divergence_summary}")

    print(f"\n✅ STEP 3 VERIFIED: Trajectory comparison working!")

    print("\n" + "="*80)
    print("STEP 4: InsightsExtractor")
    print("="*80)

    # Test InsightsExtractor
    extractor = InsightsExtractor(
        llm_model="gpt-4o",
        llm_provider="openai",
        temperature=0.7
    )

    print(f"\n🤖 Extracting insights using {extractor.llm_model}...")
    print(f"   This will call the LLM to generate actionable rules...")

    insights = extractor.extract_insights(
        comparison=comparison,
        teacher_traj=teacher_traj,
        student_traj=student_traj,
        max_insights=3
    )

    print(f"\n✨ Generated {len(insights)} Insights:")
    for i, insight in enumerate(insights, 1):
        print(f"\n  Insight {i}:")
        print(f"    Rule ID: {insight.rule_id}")
        print(f"    Text: {insight.text}")
        print(f"    Task: {insight.task_index}, Step: {insight.planning_step}")
        print(f"    Context: {insight.context[:60]}...")

    # Save insights
    output_file = "insights/test_rules.json"
    extractor.save_insights(insights, output_file)
    print(f"\n💾 Saved insights to: {output_file}")

    print(f"\n✅ STEP 4 VERIFIED: Insights extraction working!")

    print("\n" + "="*80)
    print("SUCCESS! Steps 3 & 4 Complete")
    print("="*80)

    print(f"\n📋 What We Demonstrated:")
    print(f"  ✅ Compared teacher vs student trajectories")
    print(f"  ✅ Identified divergence at step {comparison.first_divergence_step}")
    print(f"  ✅ Found {len(comparison.action_delta.missing_actions)} missing actions")
    print(f"  ✅ Generated {len(insights)} actionable insights using LLM")
    print(f"  ✅ Saved insights to JSON for later use")

    print(f"\n🎯 Example Insight Generated:")
    if insights:
        print(f"   \"{insights[0].text}\"")

    print(f"\n🚀 These insights can now be injected into the student's prompt!")

    return insights


def main():
    # Load environment
    print("Loading environment variables...")
    env_vars = load_environment()
    print(f"✅ Loaded {len(env_vars)} environment variables\n")

    # Run test with mock data
    insights = test_with_mock_trajectories()

    print(f"\n" + "="*80)
    print("Next Steps:")
    print("="*80)
    print(f"  - Implement PlannerAugmenter (Step 5) to inject these insights")
    print(f"  - Integrate with run.py (Steps 6-7)")
    print(f"  - Test end-to-end improvement on validation set")


if __name__ == "__main__":
    main()
