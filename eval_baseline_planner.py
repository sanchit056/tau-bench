"""
Simple script to evaluate the current (unoptimized) planner.

This uses the existing tau-bench infrastructure to run tasks and
analyzes the results to understand baseline performance.
"""

import json
from pathlib import Path
from typing import List, Dict, Any

from tau_bench.envs.retail.tasks_test import TASKS_TEST


def normalize_kwargs(kwargs: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize kwargs for comparison."""
    normalized = {}
    for k, v in kwargs.items():
        if isinstance(v, list):
            normalized[k] = sorted(v) if all(isinstance(x, str) for x in v) else v
        else:
            normalized[k] = v
    return normalized


def action_matches(exec_action: Dict, gt_action: Any) -> bool:
    """Check if executed action matches ground truth."""
    if exec_action['name'] != gt_action.name:
        return False

    exec_kwargs = normalize_kwargs(exec_action.get('kwargs', {}))
    gt_kwargs = normalize_kwargs(gt_action.kwargs if gt_action.kwargs else {})

    for key, value in gt_kwargs.items():
        if key not in exec_kwargs or exec_kwargs[key] != value:
            return False

    return True


def calculate_score(exec_actions: List[Dict], gt_actions: List[Any]) -> float:
    """
    Score = 1.0 if all GT actions found in executed actions.
    Order doesn't matter.
    """
    if not gt_actions:
        return 1.0
    if not exec_actions:
        return 0.0

    matched = 0
    for gt_action in gt_actions:
        if any(action_matches(exec_action, gt_action) for exec_action in exec_actions):
            matched += 1

    return 1.0 if matched == len(gt_actions) else matched / len(gt_actions)


def analyze_results_file(results_file: Path, tasks: List) -> Dict[str, Any]:
    """
    Analyze a results JSON file from tau-bench run.

    Returns:
        Dict with scores and statistics
    """
    with open(results_file, 'r') as f:
        results = json.load(f)

    total_score = 0.0
    perfect_scores = 0
    task_results = []

    for result in results:
        task_idx = result['task_id']
        task = tasks[task_idx]

        # Get executed actions
        exec_actions = result.get('info', {}).get('executed_actions', [])

        # Calculate score
        score = calculate_score(exec_actions, task.actions)
        total_score += score

        if score == 1.0:
            perfect_scores += 1

        task_results.append({
            'task_id': task_idx,
            'score': score,
            'reward': result.get('reward', 0.0),
            'gt_actions_count': len(task.actions),
            'exec_actions_count': len(exec_actions),
        })

    avg_score = total_score / len(results) if results else 0.0

    return {
        'results_file': str(results_file),
        'num_tasks': len(results),
        'total_score': total_score,
        'avg_score': avg_score,
        'perfect_scores': perfect_scores,
        'perfect_rate': perfect_scores / len(results) if results else 0.0,
        'task_results': task_results,
    }


def main():
    print("=" * 80)
    print("Baseline Planner Evaluation")
    print("=" * 80)

    # Find most recent results file
    results_dir = Path("results")
    if not results_dir.exists():
        print(f"\n❌ Results directory not found: {results_dir}")
        print("\nPlease run tau-bench first:")
        print("  python tau_bench/run.py --agent-strategy fastworkflow ...")
        return

    # Get most recent fastworkflow results file
    result_files = sorted(results_dir.glob("fastworkflow-*.json"))
    if not result_files:
        print(f"\n❌ No results files found in {results_dir}")
        print("\nPlease run tau-bench with fastworkflow agent first.")
        return

    latest_file = result_files[-1]
    print(f"\n📁 Analyzing: {latest_file.name}")

    # Analyze
    analysis = analyze_results_file(latest_file, TASKS_TEST)

    # Print results
    print("\n" + "=" * 80)
    print("📊 Results:")
    print(f"  Tasks Evaluated: {analysis['num_tasks']}")
    print(f"  Average Score: {analysis['avg_score']:.2%}")
    print(f"  Perfect Scores: {analysis['perfect_scores']}/{analysis['num_tasks']} ({analysis['perfect_rate']:.2%})")
    print("=" * 80)

    # Show per-task breakdown
    print("\n📋 Per-Task Breakdown:")
    for task in analysis['task_results'][:10]:  # Show first 10
        status = "✅" if task['score'] == 1.0 else "❌"
        print(f"  Task {task['task_id']}: {status} Score={task['score']:.2f} "
              f"(GT={task['gt_actions_count']}, Exec={task['exec_actions_count']})")

    if len(analysis['task_results']) > 10:
        print(f"  ... and {len(analysis['task_results']) - 10} more tasks")

    # Save analysis
    output_file = Path("baseline_planner_analysis.json")
    with open(output_file, 'w') as f:
        json.dump(analysis, f, indent=2)

    print(f"\n💾 Full analysis saved to: {output_file}")

    print("\n✅ Evaluation complete!")
    print("\nNext steps:")
    print("  1. If score is low, proceed with optimization")
    print("  2. Extract planner as DSPy module")
    print("  3. Run GEPA optimization")
    print("  4. Re-evaluate with optimized planner")


if __name__ == "__main__":
    main()
