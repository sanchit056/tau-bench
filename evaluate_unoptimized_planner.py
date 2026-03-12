"""
Evaluate unoptimized planner using dspy.Evaluate with end-to-end approach.

Flow:
1. Load DSPy examples (user_query + ground_truth_actions)
2. Create DSPy module that wraps the planner
3. Create metric that:
   - Runs agent with planner's next_steps
   - Compares executed_actions vs ground_truth_actions
4. Use dspy.Evaluate to score the planner
"""

import sys
import dspy
from pathlib import Path
from typing import List, Dict, Any
from dotenv import dotenv_values

# Add paths
sys.path.insert(0, str(Path(__file__).parent))

from tau_bench.envs import get_env
from tau_bench.agents.fastworkflow_adapter import FastWorkflowAgentAdapter
from tau_bench.envs.user import UserStrategy


def get_available_commands_metadata() -> str:
    """Get metadata for all available retail workflow commands."""
    commands = [
        "find_user_id_by_name_zip - Find user ID using name and zip code",
        "find_user_id_by_email - Find user ID using email address",
        "get_user_details - Get detailed user information",
        "get_order_details - Get detailed order information",
        "get_product_details - Get detailed product information",
        "list_all_product_types - List all available product types",
        "return_delivered_order_items - Return items from a delivered order",
        "exchange_delivered_order_items - Exchange items from a delivered order",
        "cancel_pending_order - Cancel a pending order",
        "modify_pending_order_items - Modify items in a pending order",
        "modify_pending_order_payment - Modify payment method for pending order",
        "modify_pending_order_address - Modify delivery address for pending order",
        "modify_user_address - Update user's address",
        "calculate - Perform calculations",
        "transfer_to_human_agents - Transfer to human agent",
    ]
    return "\n".join(commands)


class TaskPlannerSignature(dspy.Signature):
    """
    Carefully review the user_query and generate a next steps sequence based only on available commands.
    Walk the graph of commands based on the 'available_from' hints to build the most appropriate command sequence.
    Avoid specifying 'ask user' because 9 times out of 10, you can find the information via available commands.
    """
    user_query: str = dspy.InputField()
    available_commands: str = dspy.InputField()
    next_steps: List[str] = dspy.OutputField(desc="task descriptions as short sentences")


class PlannerModule(dspy.Module):
    """DSPy module that wraps the planner."""

    def __init__(self):
        super().__init__()
        self.planner = dspy.ChainOfThought(TaskPlannerSignature)

    def forward(self, user_query, available_commands):
        """Generate next steps for the given user query."""
        return self.planner(
            user_query=user_query,
            available_commands=available_commands
        )


def normalize_kwargs(kwargs: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize kwargs for comparison (sort lists, etc)."""
    normalized = {}
    for k, v in kwargs.items():
        if isinstance(v, list):
            normalized[k] = sorted(v) if all(isinstance(x, str) for x in v) else v
        else:
            normalized[k] = v
    return normalized


def actions_match(exec_action: Dict, gt_action: Any) -> bool:
    """Check if an executed action matches a ground truth action."""
    # Handle both dict and tau_bench.Action objects
    gt_name = gt_action.name if hasattr(gt_action, 'name') else gt_action['name']
    gt_kwargs_raw = gt_action.kwargs if hasattr(gt_action, 'kwargs') else gt_action.get('kwargs', {})

    if exec_action['name'] != gt_name:
        return False

    exec_kwargs = normalize_kwargs(exec_action.get('kwargs', {}))
    gt_kwargs = normalize_kwargs(gt_kwargs_raw if gt_kwargs_raw else {})

    for key, value in gt_kwargs.items():
        if key not in exec_kwargs or exec_kwargs[key] != value:
            return False

    return True


def calculate_action_match_score(executed_actions: List[Dict[str, Any]],
                                 ground_truth_actions: List[Any]) -> float:
    """
    Score = 1.0 if ALL ground truth actions found in executed actions.
    Order doesn't matter.
    """
    if not ground_truth_actions:
        return 1.0
    if not executed_actions:
        return 0.0

    gt_found = [False] * len(ground_truth_actions)

    for i, gt_action in enumerate(ground_truth_actions):
        for exec_action in executed_actions:
            if actions_match(exec_action, gt_action):
                gt_found[i] = True
                break

    return 1.0 if all(gt_found) else 0.0


# Global cache for task execution
TASK_EXECUTION_CACHE = {}


def run_agent_and_get_actions(user_query: str, task_index: int) -> List[Dict[str, Any]]:
    """
    Run the agent on a task and return executed actions.
    Uses caching to avoid re-running the same task.
    """
    cache_key = (user_query, task_index)

    if cache_key in TASK_EXECUTION_CACHE:
        return TASK_EXECUTION_CACHE[cache_key]

    # Load environment variables
    env_vars = {
        **dotenv_values('examples/fastworkflow.env'),
        **dotenv_values('examples/fastworkflow.passwords.env')
    }

    # Get models from env
    agent_model = env_vars.get('LLM_AGENT', 'groq/openai/gpt-oss-20b')

    # Use gpt-5 for user (as in launch.json)
    user_model = 'gpt-5'
    user_provider = 'openai'

    # Create environment
    env = get_env(
        'retail',
        user_strategy='llm',
        user_model=user_model,
        user_provider=user_provider,
        task_split='train',
        task_index=task_index,
    )

    # Create agent (agent uses groq via litellm)
    agent = FastWorkflowAgentAdapter(
        tools_info=env.tools_info,
        wiki=env.wiki,
        model=agent_model,
        provider='litellm',
        temperature=0.0,
        use_reasoning=True,
        workflow_name='retail',
    )

    # Run agent
    result = agent.solve(env=env, task_index=task_index)

    # Extract executed actions
    executed_actions = result.info.get('executed_actions', [])

    # Cache result
    TASK_EXECUTION_CACHE[cache_key] = executed_actions

    return executed_actions


def metric(example, prediction, trace=None):
    """
    Metric function for dspy.Evaluate.

    Args:
        example: dspy.Example with user_query and ground_truth_actions
        prediction: Prediction from planner with next_steps
        trace: Execution trace (optional)

    Returns:
        Score (1.0 if all ground truth actions executed, 0.0 otherwise)
    """
    # Get the task index from the example (we'll add this when creating examples)
    task_index = getattr(example, 'task_index', 0)

    try:
        # Run agent and get executed actions
        executed_actions = run_agent_and_get_actions(example.user_query, task_index)

        # Compare with ground truth
        score = calculate_action_match_score(executed_actions, example.ground_truth_actions)

        print(f"  Task {task_index}: Score={score:.2f}, "
              f"Executed={len(executed_actions)}, GT={len(example.ground_truth_actions)}")

        return score

    except Exception as e:
        print(f"  Task {task_index}: Error - {e}")
        return 0.0


def main():
    print("=" * 80)
    print("Evaluating Unoptimized Planner")
    print("=" * 80)

    # Load environment variables
    env_vars = {
        **dotenv_values('examples/fastworkflow.env'),
        **dotenv_values('examples/fastworkflow.passwords.env')
    }

    api_key = env_vars.get('LITELLM_API_KEY_PLANNER') or env_vars.get('OPENAI_API_KEY')
    model = env_vars.get('LLM_PLANNER', 'openai/gpt-4o-mini')

    print(f"\n📋 Configuration:")
    print(f"  Planner Model: {model}")

    # Configure DSPy
    lm = dspy.LM(model=model, api_key=api_key, temperature=1.0, max_tokens=4000)
    dspy.configure(lm=lm)

    # Load training examples
    print("\n📚 Loading training examples...")
    import sys
    sys.path.insert(0, 'training_data')
    from training_data.train_examples_dspy import examples as train_examples

    # Add available_commands and task_index to each example
    available_commands = get_available_commands_metadata()
    for i, ex in enumerate(train_examples):
        ex.available_commands = available_commands
        ex.task_index = i

    print(f"   Loaded {len(train_examples)} training examples")

    # For initial evaluation, use a small subset
    num_eval_examples = 5
    eval_examples = train_examples[:num_eval_examples]
    print(f"\n⚠️  Evaluating on first {num_eval_examples} examples for speed")

    # Create planner module
    print("\n🏗️  Creating planner module...")
    planner = PlannerModule()
    print("✅ Planner module created")

    # Create evaluator
    print("\n📊 Creating evaluator...")
    evaluator = dspy.Evaluate(
        devset=eval_examples,
        metric=metric,
        num_threads=1,  # Sequential to avoid conflicts
        display_progress=True,
        display_table=5,
    )

    # Evaluate
    print("\n🔄 Running evaluation...")
    print("=" * 80)
    result = evaluator(planner)

    # Get score
    score = result.score if hasattr(result, 'score') else float(result)
    avg_score = score / len(eval_examples)

    print("\n" + "=" * 80)
    print("📊 Unoptimized Planner Results:")
    print(f"   Examples Evaluated: {len(eval_examples)}")
    print(f"   Total Score: {score:.2f}")
    print(f"   Average Score: {avg_score:.2%}")
    print(f"   Perfect Matches: {int(score)}/{len(eval_examples)}")
    print("=" * 80)

    # Save results to JSON file
    import json
    import os
    from datetime import datetime

    time_str = datetime.now().strftime("%m%d%H%M%S")
    safe_model_name = model.replace('/', '_').replace(':', '_')
    results_dir = "results"
    os.makedirs(results_dir, exist_ok=True)

    output_file = f"{results_dir}/planner_eval_unoptimized-{safe_model_name}_range_0-{num_eval_examples}_{time_str}.json"

    # Prepare results data
    results_data = {
        "evaluation_config": {
            "planner_model": model,
            "num_examples": num_eval_examples,
            "total_score": float(score),
            "average_score": float(avg_score),
            "perfect_matches": int(score),
            "timestamp": datetime.now().isoformat()
        },
        "results": []
    }

    # Add individual task results
    for i, ex in enumerate(eval_examples):
        task_result = {
            "task_id": i,
            "user_query": ex.user_query,
            "ground_truth_actions": ex.ground_truth_actions,
            "task_index": ex.task_index,
        }

        # Try to get executed actions from cache if available
        if (ex.user_query, ex.task_index) in TASK_EXECUTION_CACHE:
            task_result["executed_actions"] = TASK_EXECUTION_CACHE[(ex.user_query, ex.task_index)]
            task_result["score"] = calculate_action_match_score(
                task_result["executed_actions"],
                ex.ground_truth_actions
            )

        results_data["results"].append(task_result)

    # Save to file
    with open(output_file, 'w') as f:
        json.dump(results_data, f, indent=2)

    print(f"\n💾 Results saved to: {output_file}")
    print("\n✅ Evaluation complete!")
    print("\nNext steps:")
    print("  1. If score is low, proceed with GEPA optimization")
    print("  2. Run optimization on training set")
    print("  3. Re-evaluate optimized planner")


if __name__ == "__main__":
    main()
