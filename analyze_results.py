#!/usr/bin/env python3
"""
Analyze tau-bench results from JSON file.
Calculates success/failure rates and scores.
"""

import json
import sys
from typing import Dict, List, Tuple

def analyze_results(json_path: str) -> Dict:
    """Analyze results from tau-bench JSON output."""

    with open(json_path, 'r') as f:
        data = json.load(f)

    total_tasks = len(data)
    successes = 0
    failures = 0

    total_r_actions = 0.0
    total_r_outputs = 0.0
    total_r_total = 0.0

    failed_tasks = []

    for task_idx, task_data in enumerate(data):
        # if task_idx < 404:
        #     continue
        info = task_data.get('info', {})

        # Check if reward data is nested in reward_info
        reward_info = info.get('reward_info', {})
        if reward_info:
            reward_data = reward_info.get('info', {})
            r_actions = reward_data.get('r_actions', 0.0)
            r_outputs = reward_data.get('r_outputs', 0.0)
            r_total = reward_info.get('reward', 0.0)
        else:
            # Fallback to old format
            r_actions = info.get('r_actions', 0.0)
            r_outputs = info.get('r_outputs', 0.0)
            r_total = info.get('r_total', 0.0)

        total_r_actions += r_actions
        total_r_outputs += r_outputs
        total_r_total += r_total

        # Task succeeds if r_total == 1.0
        if r_total == 1.0:
            successes += 1
        else:
            failures += 1
            failed_tasks.append({
                'task_index': task_idx,
                'task_id': task_data.get('task_id', 'N/A'),
                'r_actions': r_actions,
                'r_outputs': r_outputs,
                'r_total': r_total
            })

    # Calculate averages
    avg_r_actions = total_r_actions / total_tasks if total_tasks > 0 else 0
    avg_r_outputs = total_r_outputs / total_tasks if total_tasks > 0 else 0
    avg_r_total = total_r_total / total_tasks if total_tasks > 0 else 0

    success_rate = (successes / total_tasks * 100) if total_tasks > 0 else 0
    failure_rate = (failures / total_tasks * 100) if total_tasks > 0 else 0

    return {
        'total_tasks': total_tasks,
        'successes': successes,
        'failures': failures,
        'success_rate': success_rate,
        'failure_rate': failure_rate,
        'avg_r_actions': avg_r_actions,
        'avg_r_outputs': avg_r_outputs,
        'avg_r_total': avg_r_total,
        'total_r_actions': total_r_actions,
        'total_r_outputs': total_r_outputs,
        'total_r_total': total_r_total,
        'failed_tasks': failed_tasks
    }

def print_results(results: Dict, show_failures: bool = True):
    """Pretty print the results."""

    print("=" * 80)
    print("TAU-BENCH RESULTS ANALYSIS")
    print("=" * 80)
    print()

    print(f"📊 OVERALL SUMMARY")
    print("-" * 80)
    print(f"Total Tasks:        {results['total_tasks']}")
    print(f"Successes:          {results['successes']} ({results['success_rate']:.2f}%)")
    print(f"Failures:           {results['failures']} ({results['failure_rate']:.2f}%)")
    print()

    print(f"📈 SCORES")
    print("-" * 80)
    print(f"Total r_actions:    {results['total_r_actions']:.2f}")
    print(f"Total r_outputs:    {results['total_r_outputs']:.2f}")
    print(f"Total r_total:      {results['total_r_total']:.2f}")
    print()
    print(f"Average r_actions:  {results['avg_r_actions']:.4f}")
    print(f"Average r_outputs:  {results['avg_r_outputs']:.4f}")
    print(f"Average r_total:    {results['avg_r_total']:.4f} (FINAL SCORE)")
    print()

    if show_failures and results['failed_tasks']:
        print(f"❌ FAILED TASKS ({len(results['failed_tasks'])})")
        print("-" * 80)
        print(f"{'Index':<8} {'Task ID':<15} {'r_actions':<12} {'r_outputs':<12} {'r_total':<10}")
        print("-" * 80)

        for task in results['failed_tasks']:
            print(f"{task['task_index']:<8} "
                  f"{str(task['task_id']):<15} "
                  f"{task['r_actions']:<12.4f} "
                  f"{task['r_outputs']:<12.4f} "
                  f"{task['r_total']:<10.4f}")
        print()

    print("=" * 80)

def main():
    if len(sys.argv) < 2:
        print("Usage: python analyze_results.py <path_to_results.json> [--no-failures]")
        sys.exit(1)

    json_path = sys.argv[1]
    show_failures = '--no-failures' not in sys.argv

    try:
        results = analyze_results(json_path)
        print_results(results, show_failures)

        # Return exit code based on success
        if results['failures'] == 0:
            sys.exit(0)
        else:
            sys.exit(1)

    except FileNotFoundError:
        print(f"Error: File not found: {json_path}")
        sys.exit(1)
    except json.JSONDecodeError as e:
        print(f"Error: Invalid JSON file: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
