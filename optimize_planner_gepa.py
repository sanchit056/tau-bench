"""
Optimize FastWorkflow planner using DSPy GEPA optimizer.

GEPA (Generalized Error-based Prompt Annotation) improves the planner by:
1. Running planner on training examples
2. Getting feedback on failures (where executed actions != ground truth)
3. Using that feedback to refine the planner's instructions/prompts

Key insight from notebooks:
- Need metric_with_feedback that returns dspy.Prediction(score=float, feedback=str)
- Feedback should explain what went wrong and provide the correct answer
- GEPA uses this feedback to learn better prompts

Flow:
1. Load training and validation examples
2. Create PlannerModule
3. Define metric_with_feedback that:
   - Runs agent to get executed_actions
   - Compares with ground_truth_actions
   - Returns score + detailed feedback
4. Run GEPA optimization
5. Save optimized planner
6. Evaluate on validation set
"""

import sys
import dspy
import os
import json
from pathlib import Path
from typing import List, Dict, Any
from dotenv import dotenv_values
from datetime import datetime

# Add paths
sys.path.insert(0, str(Path(__file__).parent))

from tau_bench.envs import get_env
from tau_bench.agents.fastworkflow_adapter import FastWorkflowAgentAdapter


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
    result = agent.solve(env=env, task_index=task_index, max_num_steps=50)

    # Extract executed actions
    executed_actions = result.info.get('executed_actions', [])

    # Cache result
    TASK_EXECUTION_CACHE[cache_key] = executed_actions

    return executed_actions


def metric_with_feedback(example, prediction, trace=None, pred_name=None, pred_trace=None):
    """
    Metric function with feedback for GEPA optimization.

    Returns dspy.Prediction with:
    - score: float between 0 and 1
    - feedback: string explaining what went wrong and how to improve

    This follows the pattern from index.ipynb and dspy_optimizations.ipynb.
    """
    task_index = getattr(example, 'task_index', 0)

    try:
        # Run agent and get executed actions
        executed_actions = run_agent_and_get_actions(example.user_query, task_index)

        # Compare with ground truth
        score = calculate_action_match_score(executed_actions, example.ground_truth_actions)

        # Generate feedback based on score
        feedback_text = ""

        if score == 1.0:
            feedback_text = "Your plan led to correct execution! All required actions were performed successfully."
        else:
            # Identify which actions were missing or incorrect
            gt_actions_str = []
            for gt_action in example.ground_truth_actions:
                gt_name = gt_action.name if hasattr(gt_action, 'name') else gt_action['name']
                gt_kwargs = gt_action.kwargs if hasattr(gt_action, 'kwargs') else gt_action.get('kwargs', {})
                gt_actions_str.append(f"{gt_name}({gt_kwargs})")

            executed_actions_str = []
            for exec_action in executed_actions:
                executed_actions_str.append(f"{exec_action['name']}({exec_action.get('kwargs', {})})")

            # Find missing actions
            missing_actions = []
            for gt_action in example.ground_truth_actions:
                found = any(actions_match(exec_action, gt_action) for exec_action in executed_actions)
                if not found:
                    gt_name = gt_action.name if hasattr(gt_action, 'name') else gt_action['name']
                    gt_kwargs = gt_action.kwargs if hasattr(gt_action, 'kwargs') else gt_action.get('kwargs', {})
                    missing_actions.append(f"{gt_name}({gt_kwargs})")

            feedback_text = f"Your plan was incomplete or incorrect.\n\n"
            feedback_text += f"Required actions: {', '.join(gt_actions_str)}\n\n"
            feedback_text += f"Actions actually executed: {', '.join(executed_actions_str) if executed_actions_str else 'None'}\n\n"

            if missing_actions:
                feedback_text += f"Missing actions: {', '.join(missing_actions)}\n\n"

            feedback_text += "Key lessons:\n"
            feedback_text += "1. Make sure to identify all required operations from the user query\n"
            feedback_text += "2. Include specific details like order IDs, item IDs, and payment methods\n"
            feedback_text += "3. For returns/exchanges: get user ID, order details, then perform the action\n"
            feedback_text += "4. For modifications: get user ID, order details, then modify as requested\n"
            feedback_text += "5. For cancellations: provide the proper reason (e.g., 'no longer needed', 'ordered by mistake')\n"

        return dspy.Prediction(score=score, feedback=feedback_text)

    except Exception as e:
        feedback_text = f"Error during evaluation: {str(e)}\n\n"
        feedback_text += "Make sure your plan includes clear, actionable steps that the agent can execute."
        return dspy.Prediction(score=0.0, feedback=feedback_text)


def main():
    print("=" * 80)
    print("Optimizing Planner with DSPy GEPA")
    print("=" * 80)

    # Load environment variables
    env_vars = {
        **dotenv_values('examples/fastworkflow.env'),
        **dotenv_values('examples/fastworkflow.passwords.env')
    }

    api_key = env_vars.get('LITELLM_API_KEY_PLANNER') or os.getenv('OPENAI_API_KEY')
    model = env_vars.get('LLM_PLANNER', 'groq/openai/gpt-oss-20b')

    print(f"\n📋 Configuration:")
    print(f"  Planner Model: {model}")
    print(f"  API Key: {'*' * 10}{api_key[-4:] if api_key else 'NOT SET'}")

    # Configure DSPy
    lm = dspy.LM(model=model, api_key=api_key, temperature=1.0, max_tokens=4000)
    dspy.configure(lm=lm)
    print("✅ DSPy configured")

    # Load training examples
    print("\n📚 Loading training examples...")
    sys.path.insert(0, 'training_data')
    from training_data.train_examples_dspy import examples as train_examples

    # Add available_commands and task_index to each example
    available_commands = get_available_commands_metadata()
    for i, ex in enumerate(train_examples):
        ex.available_commands = available_commands
        ex.task_index = i

    print(f"   Loaded {len(train_examples)} training examples")

    # Load validation examples
    print("\n📚 Loading validation examples...")
    from training_data.val_examples_dspy import examples as val_examples

    for i, ex in enumerate(val_examples):
        ex.available_commands = available_commands
        ex.task_index = i + 30  # Val examples are tasks 30-59

    print(f"   Loaded {len(val_examples)} validation examples")

    # Use smaller subsets for faster optimization
    num_train = 5  # Start small for testing
    num_val = 3
    train_subset = train_examples[:num_train]
    val_subset = val_examples[:num_val]

    print(f"\n⚠️  Using subsets for optimization:")
    print(f"   Training: {num_train} examples")
    print(f"   Validation: {num_val} examples")

    # Create planner module
    print("\n🏗️  Creating planner module...")
    planner = PlannerModule()
    print("✅ Planner module created")

    # Run GEPA optimization
    print("\n🔬 Starting GEPA optimization...")
    print("=" * 80)

    from dspy import GEPA

    # Use same model for reflection (or could use a more powerful one)
    reflection_lm = dspy.LM(model="gpt-5", api_key=os.environ.get("OPENAI_API_KEY", ""), temperature=1.0, max_tokens=20000)

    # Conservative GEPA settings for faster testing
    # Using max_full_evals to limit the optimization budget
    optimizer = GEPA(
        metric=metric_with_feedback,
        # Limit to ~10 full evaluations for faster testing
        max_full_evals=5,  # Only 10 full evals instead of 49
        # OR use max_metric_calls=80 to limit total metric calls (10 evals * 8 examples)
        reflection_minibatch_size=2,  # Smaller batches for reflection
        num_threads=1,  # Sequential to avoid conflicts
        track_stats=True,
        reflection_lm=reflection_lm
    )

    # Note: For production use, you can increase:
    # - max_full_evals=30 for more thorough optimization
    # - Or use auto="light" (~49 evals), auto="medium" (~100 evals), auto="heavy" (~200 evals)

    print("   Using GEPA optimizer with feedback-based learning")
    print(f"   Training on {len(train_subset)} examples...")
    print(f"   Validating on {len(val_subset)} examples...")

    optimized_planner = optimizer.compile(
        planner,
        trainset=train_subset,
        valset=val_subset,
    )

    print("\n✅ Optimization complete!")

    # Save optimized planner
    output_dir = Path("optimized_planners")
    output_dir.mkdir(exist_ok=True)

    time_str = datetime.now().strftime("%m%d%H%M%S")
    safe_model_name = model.replace('/', '_').replace(':', '_')
    output_file = output_dir / f"planner_optimized_{safe_model_name}_{time_str}.json"

    # Save the optimized planner's state
    optimized_planner.save(str(output_file))

    print(f"\n💾 Optimized planner saved to: {output_file}")

    # Print the optimized instructions
    print("\n📝 Optimized Instructions:")
    print("=" * 80)
    try:
        # Access the nested signature
        if hasattr(optimized_planner.planner, 'extended_signature'):
            print(optimized_planner.planner.extended_signature.instructions)
        elif hasattr(optimized_planner.planner, 'predict') and hasattr(optimized_planner.planner.predict, 'signature'):
            print(optimized_planner.planner.predict.signature.instructions)
        else:
            # Fallback: inspect the saved file
            import json
            with open(output_file, 'r') as f:
                saved_data = json.load(f)
                if 'planner' in saved_data and 'extended_signature' in saved_data['planner']:
                    print(saved_data['planner']['extended_signature'].get('instructions', 'Not found'))
                else:
                    print("Instructions saved in file. Use optimized_planner.load() to view.")
    except Exception as e:
        print(f"Could not print instructions: {e}")
        print("Optimized planner saved successfully. Check the saved JSON file for details.")
    print("=" * 80)

    # Evaluate optimized planner on validation set
    print("\n📊 Evaluating optimized planner on validation set...")

    # Use simple metric (without feedback) for final evaluation
    def simple_metric(example, prediction, trace=None):
        task_index = getattr(example, 'task_index', 0)
        try:
            executed_actions = run_agent_and_get_actions(example.user_query, task_index)
            score = calculate_action_match_score(executed_actions, example.ground_truth_actions)
            return score
        except Exception as e:
            print(f"  Error in metric for task {task_index}: {e}")
            return 0.0

    evaluator = dspy.Evaluate(
        devset=val_subset,
        metric=simple_metric,
        num_threads=1,
        display_progress=True,
    )

    result = evaluator(optimized_planner)
    score = result if isinstance(result, (int, float)) else (result.score if hasattr(result, 'score') else float(result))
    avg_score = score / len(val_subset)

    print("\n" + "=" * 80)
    print("📊 Optimized Planner Results (Validation Set):")
    print(f"   Examples Evaluated: {len(val_subset)}")
    print(f"   Total Score: {score:.2f}")
    print(f"   Average Score: {avg_score:.2%}")
    print(f"   Perfect Matches: {int(score)}/{len(val_subset)}")
    print("=" * 80)

    print("\n✅ Optimization complete!")
    print("\nNext steps:")
    print("  1. Review optimized planner prompts above")
    print("  2. Evaluate on full test set using evaluate_optimized_planner.py")
    print("  3. Compare with baseline results")


if __name__ == "__main__":
    main()
