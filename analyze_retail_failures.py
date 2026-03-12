import json
import sys

# Read the results file
with open('results/fastworkflow-gpt-5-0.0_range_0--1_user-gpt-5-llm_1102134148 (Test Set).json', 'r') as f:
    results = json.load(f)

print(f"Total entries in results: {len(results)}")
print(f"Failed tasks (reward=0): {sum(1 for r in results if r['reward'] == 0)}")
print(f"Successful tasks (reward=1): {sum(1 for r in results if r['reward'] == 1)}")
print("\n" + "="*80 + "\n")

# Analyze each failed task
failed_tasks = [r for r in results if r['reward'] == 0]
print(f"FAILED TASKS ANALYSIS ({len(failed_tasks)} tasks)\n")

for entry in failed_tasks:
    task_id = entry['task_id']
    info = entry['info']

    print(f"TASK ID: {task_id}")
    print(f"Task Index: {info.get('task_index', 'N/A')}")
    print(f"Steps: {info.get('steps', 'N/A')}")
    print(f"Reward: {entry['reward']}")

    # Get reward info
    reward_info = info.get('reward_info', {})
    print(f"\nReward Info:")
    for key, value in reward_info.items():
        print(f"  {key}: {value}")

    # Get executed actions
    executed_actions = info.get('executed_actions', [])
    print(f"\nExecuted Actions ({len(executed_actions)}):")
    for i, action in enumerate(executed_actions):
        print(f"  {i+1}. {action.get('name', 'N/A')}")
        if action.get('kwargs'):
            print(f"     kwargs: {action['kwargs']}")

    print("\n" + "-"*80 + "\n")
