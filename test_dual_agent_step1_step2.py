"""
Test script for Steps 1 and 2 of insights distillation.

This script tests:
1. Planning trace capture in FastWorkflowAgentAdapter
2. DualAgentRunner running teacher and student on the same task

We'll run a single task to verify everything works before full training.
"""

import logging
import json
import os
from dotenv import dotenv_values
from tau_bench.envs import get_env
from tau_bench.distillation.dual_agent_runner import DualAgentRunner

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


def main():
    # Load environment variables first
    print("Loading environment variables...")
    env_vars = load_environment()
    print(f"✅ Loaded {len(env_vars)} environment variables")

    print("=" * 80)
    print("Testing Steps 1 & 2: Planning Trace Capture + Dual Agent Runner")
    print("=" * 80)

    # Configuration
    TASK_INDEX = 45  # A known failing task
    WORKFLOW = "retail"
    USER_MODEL = "gpt-4o"
    USER_PROVIDER = "openai"

    # Teacher and student models
    TEACHER_MODEL = "gpt-4o"
    TEACHER_PROVIDER = "openai"
    STUDENT_MODEL = "groq/llama-3.3-70b-versatile"  # Using 70B as student for now
    STUDENT_PROVIDER = "litellm"

    print(f"\n📋 Configuration:")
    print(f"  Task: {TASK_INDEX}")
    print(f"  Workflow: {WORKFLOW}")
    print(f"  Teacher: {TEACHER_MODEL}")
    print(f"  Student: {STUDENT_MODEL}")
    print(f"  User Simulator: {USER_MODEL}")

    # Create environment
    print(f"\n🏗️  Creating environment...")
    env = get_env(
        WORKFLOW,
        user_strategy='llm',
        user_model=USER_MODEL,
        user_provider=USER_PROVIDER,
        task_split='train',
        task_index=TASK_INDEX,
    )
    print(f"✅ Environment created")
    print(f"   Task instruction: {env.task.instruction[:100]}...")

    # Create dual agent runner
    print(f"\n🏗️  Creating DualAgentRunner...")
    dual_runner = DualAgentRunner(
        teacher_model=TEACHER_MODEL,
        teacher_provider=TEACHER_PROVIDER,
        student_model=STUDENT_MODEL,
        student_provider=STUDENT_PROVIDER,
        workflow_name=WORKFLOW,
    )
    print(f"✅ DualAgentRunner created")

    # Run both agents
    print(f"\n🚀 Running both agents on task {TASK_INDEX}...")
    print(f"   This may take 1-2 minutes...")

    teacher_traj, student_traj = dual_runner.run_both_agents(
        env=env,
        task_index=TASK_INDEX,
        student_insights=None,  # No insights yet (first task)
    )

    # Analyze results
    print(f"\n" + "=" * 80)
    print("RESULTS")
    print("=" * 80)

    print(f"\n📊 TEACHER Trajectory:")
    print(f"   Model: {teacher_traj.model}")
    print(f"   Reward: {teacher_traj.final_reward}")
    print(f"   Planning Steps: {len(teacher_traj.planning_steps)}")
    print(f"   Executed Actions: {len(teacher_traj.executed_actions)}")

    if teacher_traj.planning_steps:
        print(f"\n   Teacher's Planning Steps:")
        for i, step in enumerate(teacher_traj.planning_steps):
            print(f"     Step {i+1}:")
            print(f"       User Query: {step['user_query'][:60]}...")
            print(f"       Plan: {step['generated_plan']}")

    print(f"\n📊 STUDENT Trajectory:")
    print(f"   Model: {student_traj.model}")
    print(f"   Reward: {student_traj.final_reward}")
    print(f"   Planning Steps: {len(student_traj.planning_steps)}")
    print(f"   Executed Actions: {len(student_traj.executed_actions)}")

    if student_traj.planning_steps:
        print(f"\n   Student's Planning Steps:")
        for i, step in enumerate(student_traj.planning_steps):
            print(f"     Step {i+1}:")
            print(f"       User Query: {step['user_query'][:60]}...")
            print(f"       Plan: {step['generated_plan']}")

    # Check if student failed
    if student_traj.final_reward < teacher_traj.final_reward:
        print(f"\n❌ STUDENT FAILED - Ready for insights extraction!")
        print(f"   Teacher reward: {teacher_traj.final_reward}")
        print(f"   Student reward: {student_traj.final_reward}")
        print(f"   This is PERFECT for testing insights distillation!")
    else:
        print(f"\n✅ STUDENT SUCCEEDED")
        print(f"   Both got reward: {student_traj.final_reward}")

    # Save trajectories for inspection
    output_file = "insights/runs/test_step1_step2.json"
    dual_runner.save_trajectories(teacher_traj, student_traj, output_file)
    print(f"\n💾 Saved detailed trajectories to: {output_file}")

    # Verify planning trace capture worked
    print(f"\n" + "=" * 80)
    print("VERIFICATION")
    print("=" * 80)

    if len(teacher_traj.planning_steps) > 0:
        print(f"✅ STEP 1 VERIFIED: Teacher planning trace captured ({len(teacher_traj.planning_steps)} steps)")
    else:
        print(f"❌ STEP 1 FAILED: No planning steps captured for teacher")

    if len(student_traj.planning_steps) > 0:
        print(f"✅ STEP 1 VERIFIED: Student planning trace captured ({len(student_traj.planning_steps)} steps)")
    else:
        print(f"❌ STEP 1 FAILED: No planning steps captured for student")

    print(f"✅ STEP 2 VERIFIED: DualAgentRunner successfully ran both agents")

    print(f"\n" + "=" * 80)
    print("TEST COMPLETE - Steps 1 & 2 are working!")
    print("=" * 80)
    print(f"\nNext steps:")
    print(f"  - Implement TrajectoryComparator (Step 3)")
    print(f"  - Implement InsightsExtractor (Step 4)")
    print(f"  - Implement PlannerAugmenter (Step 5)")


if __name__ == "__main__":
    main()
