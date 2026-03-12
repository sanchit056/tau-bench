"""
Test Simplified Distillation Approach

Shows how the LLM analyzes both complete trajectories to extract insights.
"""

import logging
import os
from dotenv import dotenv_values

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def load_environment():
    env_vars = {
        **dotenv_values('examples/fastworkflow.env'),
        **dotenv_values('examples/fastworkflow.passwords.env')
    }
    for key, value in env_vars.items():
        if value:
            os.environ[key] = value
    return env_vars


def test_simplified_approach():
    print("=" * 80)
    print("Testing SIMPLIFIED Distillation Approach")
    print("=" * 80)

    from tau_bench.distillation.dual_agent_runner import AgentTrajectory
    from tau_bench.distillation.trajectory_comparator_v2 import TrajectoryComparator
    from tau_bench.distillation.insights_extractor_v2 import InsightsExtractor

    # Create mock trajectories
    teacher_traj = AgentTrajectory(
        task_index=45,
        agent_type="teacher",
        model="gpt-4o",
        planning_steps=[
            {
                "step_number": 0,
                "user_query": "Your name is Omar Anderson and your zip is 19031. Return order #W6067464 via credit_card_4190576: Electric Kettle; Wall Clock",
                "generated_plan": [
                    "find_user_id_by_name_zip",
                    "get_order_details",
                    "return_delivered_order_items"
                ],
            }
        ],
        executed_actions=[
            {"name": "find_user_id_by_name_zip", "kwargs": {"name": "Omar Anderson", "zip": "19031"}},
            {"name": "get_order_details", "kwargs": {"order_id": "#W6067464"}},
            {"name": "return_delivered_order_items", "kwargs": {"order_id": "#W6067464", "item_ids": ["9624127908", "8917609800"], "payment_method_id": "credit_card_4190576"}}
        ],
        conversation_messages=[],
        final_reward=1.0,
        info={}
    )

    student_traj = AgentTrajectory(
        task_index=45,
        agent_type="student",
        model="groq/llama-7b",
        planning_steps=[
            {
                "step_number": 0,
                "user_query": "Your name is Omar Anderson and your zip is 19031. Return order #W6067464 via credit_card_4190576: Electric Kettle; Wall Clock",
                "generated_plan": [
                    "return_delivered_order_items"  # WRONG - missing prerequisites!
                ],
            }
        ],
        executed_actions=[
            {"name": "return_delivered_order_items", "kwargs": {"order_id": "#W6067464"}}  # FAILS - missing user_id
        ],
        conversation_messages=[],
        final_reward=0.0,
        info={}
    )

    ground_truth = [
        {"name": "find_user_id_by_name_zip", "kwargs": {"name": "Omar Anderson", "zip": "19031"}},
        {"name": "get_order_details", "kwargs": {"order_id": "#W6067464"}},
        {"name": "return_delivered_order_items", "kwargs": {}}
    ]

    print("\n" + "=" * 80)
    print("STEP 1: Package Trajectories")
    print("=" * 80)

    comparator = TrajectoryComparator()
    comparison = comparator.compare(teacher_traj, student_traj, ground_truth)

    print(f"\n✓ Comparison created:")
    print(f"  Task: {comparison.task_index}")
    print(f"  Student Failed: {comparison.student_failed}")
    print(f"  Teacher steps: {len(comparison.teacher_conversation)}")
    print(f"  Student steps: {len(comparison.student_conversation)}")

    print("\n" + "=" * 80)
    print("STEP 2: Format for LLM")
    print("=" * 80)

    formatted = comparator.format_for_llm(comparison)
    print("\nFormatted output (first 1000 chars):")
    print(formatted[:1000])
    print("...")

    print("\n" + "=" * 80)
    print("STEP 3: Extract Insights (LLM Analysis)")
    print("=" * 80)

    extractor = InsightsExtractor(llm_model="gpt-4o", llm_provider="openai")

    print(f"\n🤖 Sending full trajectories to {extractor.llm_model}...")
    print(f"   The LLM will:")
    print(f"   1. Analyze both conversation flows")
    print(f"   2. Identify where student went wrong")
    print(f"   3. Generate actionable rules")

    insights = extractor.extract_insights_from_trajectories(
        comparison=comparison,
        max_insights=3
    )

    print(f"\n✨ Generated {len(insights)} Insights:")
    for i, insight in enumerate(insights, 1):
        print(f"\n  Insight {i}:")
        print(f"    {insight.text}")

    # Save
    extractor.save_insights(insights, "insights/simplified_test_rules.json")

    print("\n" + "=" * 80)
    print("SUCCESS!")
    print("=" * 80)

    print(f"\n✅ Simplified approach working!")
    print(f"   - LLM analyzed both full trajectories")
    print(f"   - Generated {len(insights)} actionable rules")
    print(f"   - Rules are specific and prescriptive")

    if insights:
        print(f"\n🎯 Example Rule:")
        print(f'   "{insights[0].text}"')

    return insights


def main():
    print("Loading environment...")
    load_environment()
    print("✅ Environment loaded\n")

    insights = test_simplified_approach()

    print(f"\n" + "=" * 80)
    print("WHAT THIS DEMONSTRATES")
    print("=" * 80)
    print(f"""
The LLM receives BOTH complete conversation flows:

TEACHER'S FLOW:
  Step 0: User: "Omar Anderson, zip 19031, return order..."
          Plan: ["find_user_id", "get_order", "return_items"]
          ✓ Executed all 3 actions

STUDENT'S FLOW:
  Step 0: User: "Omar Anderson, zip 19031, return order..."
          Plan: ["return_items"]  ← WRONG!
          ✗ Failed - missing user_id

The LLM analyzes this and generates rules like:
  "When user provides name+zip, MUST call find_user_id_by_name_zip first"

This is MUCH simpler than trying to detect context divergence in code!
The LLM handles all the complexity:
  - Understanding context
  - Identifying root causes
  - Generating specific rules
    """)


if __name__ == "__main__":
    main()
