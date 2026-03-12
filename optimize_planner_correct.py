"""
DSPy optimization for FastWorkflow's build_query_with_next_steps function.

CORRECT APPROACH:
1. Run fastworkflow on tau-bench tasks
2. Extract executed actions from the agent
3. Compare executed actions vs ground truth actions (name + kwargs)
4. Score = 1.0 if all ground truth actions were executed with correct parameters
5. Optimize the planner's prompts using GEPA
"""

import os
import sys
import json
import dspy
from pathlib import Path
from typing import List, Dict, Any, Set
from dotenv import dotenv_values

# Add tau_bench to path
sys.path.insert(0, str(Path(__file__).parent))

from tau_bench.envs.retail.tasks_train import TASKS_TRAIN
from tau_bench.envs.retail.tasks_test import TASKS_TEST
from tau_bench.envs.retail import RetailEnv
from tau_bench.agents.fastworkflow_adapter import FastWorkflowAgentAdapter


def normalize_kwargs(kwargs: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize kwargs for comparison (sort lists, etc)."""
    normalized = {}
    for k, v in kwargs.items():
        if isinstance(v, list):
            # Sort lists for consistent comparison
            normalized[k] = sorted(v) if all(isinstance(x, str) for x in v) else v
        else:
            normalized[k] = v
    return normalized


def actions_match(executed_action: Dict[str, Any], ground_truth_action: Any) -> bool:
    """
    Check if an executed action matches a ground truth action.

    Args:
        executed_action: Dict with 'name' and 'kwargs' keys
        ground_truth_action: tau_bench Action object with name and kwargs attributes

    Returns:
        True if action names match and all kwargs match
    """
    # Check name match
    if executed_action['name'] != ground_truth_action.name:
        return False

    # Normalize kwargs for comparison
    exec_kwargs = normalize_kwargs(executed_action.get('kwargs', {}))
    gt_kwargs = normalize_kwargs(ground_truth_action.kwargs if ground_truth_action.kwargs else {})

    # Check if all ground truth kwargs are present and match
    for key, value in gt_kwargs.items():
        if key not in exec_kwargs:
            return False
        if exec_kwargs[key] != value:
            return False

    return True


def calculate_action_match_score(executed_actions: List[Dict[str, Any]],
                                 ground_truth_actions: List[Any]) -> float:
    """
    Calculate score based on how many ground truth actions were executed correctly.

    Score = 1.0 if ALL ground truth actions are found in executed actions with correct parameters.
    Order doesn't matter.

    Args:
        executed_actions: List of dicts with 'name' and 'kwargs' keys
        ground_truth_actions: List of tau_bench Action objects

    Returns:
        1.0 if all GT actions found, otherwise fraction of GT actions found
    """
    if not ground_truth_actions:
        return 1.0

    if not executed_actions:
        return 0.0

    # Track which GT actions were found
    gt_found = [False] * len(ground_truth_actions)

    # For each GT action, check if it appears in executed actions
    for i, gt_action in enumerate(ground_truth_actions):
        for exec_action in executed_actions:
            if actions_match(exec_action, gt_action):
                gt_found[i] = True
                break

    # Return 1.0 only if ALL GT actions were found
    matched_count = sum(gt_found)
    if matched_count == len(ground_truth_actions):
        return 1.0
    else:
        # Partial credit
        return matched_count / len(ground_truth_actions)


def run_task_and_get_actions(env: RetailEnv, agent: FastWorkflowAgentAdapter,
                             task_index: int) -> List[Dict[str, Any]]:
    """
    Run a single task and extract the executed actions.

    Returns:
        List of executed actions with 'name' and 'kwargs'
    """
    result = agent.solve(env, task_index=task_index, max_num_steps=5000)

    # Extract executed actions from result
    executed_actions = result.info.get('executed_actions', [])

    return executed_actions


def evaluate_planner_on_tasks(tasks: List, task_indices: List[int],
                              agent: FastWorkflowAgentAdapter) -> Dict[str, Any]:
    """
    Evaluate the planner on a set of tasks.

    Returns:
        Dict with scores and detailed results
    """
    results = []
    total_score = 0.0

    for task_idx in task_indices:
        task = tasks[task_idx]

        # Create environment for this task
        env = RetailEnv()

        # Run the task
        executed_actions = run_task_and_get_actions(env, agent, task_idx)

        # Calculate score
        score = calculate_action_match_score(executed_actions, task.actions)
        total_score += score

        results.append({
            'task_index': task_idx,
            'score': score,
            'ground_truth_actions': [{'name': a.name, 'kwargs': a.kwargs} for a in task.actions],
            'executed_actions': executed_actions,
        })

    avg_score = total_score / len(task_indices) if task_indices else 0.0

    return {
        'total_score': total_score,
        'avg_score': avg_score,
        'num_tasks': len(task_indices),
        'results': results,
    }


def main():
    print("=" * 80)
    print("DSPy Planner Optimization for FastWorkflow (CORRECT APPROACH)")
    print("=" * 80)

    # Load environment variables
    env_vars = {
        **dotenv_values('examples/fastworkflow.env'),
        **dotenv_values('examples/fastworkflow.passwords.env')
    }

    print("\n📋 Configuration:")
    print(f"  Planner Model: {env_vars.get('LLM_PLANNER', 'Not set')}")
    print(f"  Agent Model: {env_vars.get('LLM_AGENT', 'Not set')}")

    # Initialize agent
    print("\n🤖 Initializing FastWorkflow agent...")

    # Create retail env to get tools info
    retail_env = RetailEnv()

    agent = FastWorkflowAgentAdapter(
        tools_info=retail_env.tools_info,
        wiki=retail_env.wiki,
        model=env_vars.get('LLM_AGENT', 'openai/gpt-4o-mini'),
        provider='openai',
        temperature=0.0,
        use_reasoning=True,
        workflow_name='retail',
    )

    print("✅ Agent initialized")

    # Select tasks for evaluation
    print("\n📚 Selecting tasks...")
    # Use first 5 test tasks for quick evaluation
    test_task_indices = list(range(5))

    print(f"  Test tasks: {len(test_task_indices)}")

    # Evaluate baseline planner
    print("\n📊 Evaluating baseline planner...")
    print("=" * 80)

    baseline_results = evaluate_planner_on_tasks(
        tasks=TASKS_TEST,
        task_indices=test_task_indices,
        agent=agent,
    )

    print("\n" + "=" * 80)
    print("🎯 Baseline Planner Results:")
    print(f"   Total Score: {baseline_results['total_score']:.2f}")
    print(f"   Average Score: {baseline_results['avg_score']:.2%}")
    print(f"   Tasks Evaluated: {baseline_results['num_tasks']}")
    print("=" * 80)

    # Show detailed results
    print("\n📋 Detailed Results:")
    for result in baseline_results['results']:
        print(f"\nTask {result['task_index']}:")
        print(f"  Score: {result['score']:.2f}")
        print(f"  GT Actions: {len(result['ground_truth_actions'])}")
        print(f"  Executed Actions: {len(result['executed_actions'])}")
        if result['score'] < 1.0:
            print(f"  Missing/Incorrect:")
            for gt_action in result['ground_truth_actions']:
                found = any(
                    exec_action['name'] == gt_action['name'] and
                    normalize_kwargs(exec_action.get('kwargs', {})) == normalize_kwargs(gt_action['kwargs'])
                    for exec_action in result['executed_actions']
                )
                if not found:
                    print(f"    - {gt_action['name']} {gt_action['kwargs']}")

    # Save results
    results_file = Path("planner_baseline_results_correct.json")
    with open(results_file, "w") as f:
        json.dump(baseline_results, f, indent=2)

    print(f"\n💾 Results saved to {results_file}")
    print("\n✅ Evaluation complete!")
    print("\nNext steps:")
    print("  1. Wrap build_query_with_next_steps as DSPy module")
    print("  2. Create feedback metric for GEPA")
    print("  3. Run GEPA optimization")
    print("  4. Evaluate optimized planner")


if __name__ == "__main__":
    main()
