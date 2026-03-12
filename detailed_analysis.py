import json
import ast

# Read the results file
with open('results/fastworkflow-gpt-5-0.0_range_0--1_user-gpt-5-llm_1102134148 (Test Set).json', 'r') as f:
    results = json.load(f)

# Read the tasks_test.py file
with open('tau_bench/envs/retail/tasks_test.py', 'r') as f:
    tasks_content = f.read()

# Extract task ID -> ground truth mapping
# Parse tasks
import re
tasks_pattern = r'Task\((.*?)\)'

# Manually inspect failed task IDs
failed_ids = [3, 4, 19, 21, 24, 28, 34, 36, 37, 45, 46, 54, 60, 63, 96, 98, 104, 109]

print("DETAILED FAILURE ANALYSIS\n")
print("="*100)

for task_id in failed_ids:
    entry = results[task_id]
    info = entry['info']
    reward_info = info.get('reward_info', {})

    print(f"\n{'='*100}")
    print(f"TASK {task_id}")
    print(f"{'='*100}")

    # Ground truth actions
    gt_actions = reward_info.get('actions', [])
    print(f"\nGROUND TRUTH ACTIONS ({len(gt_actions)}):")
    for i, action in enumerate(gt_actions):
        print(f"  {i+1}. {action.get('name')}")
        if action.get('kwargs'):
            kwargs_str = str(action['kwargs'])
            if len(kwargs_str) > 100:
                kwargs_str = kwargs_str[:100] + "..."
            print(f"     {kwargs_str}")

    # Executed actions
    executed_actions = info.get('executed_actions', [])
    print(f"\nEXECUTED ACTIONS ({len(executed_actions)}):")
    for i, action in enumerate(executed_actions):
        print(f"  {i+1}. {action.get('name')}")
        if action.get('kwargs'):
            kwargs_str = str(action['kwargs'])
            if len(kwargs_str) > 100:
                kwargs_str = kwargs_str[:100] + "..."
            print(f"     {kwargs_str}")

    # Reward details
    print(f"\nREWARD DETAILS:")
    print(f"  Final Reward: {entry['reward']}")
    print(f"  r_outputs: {reward_info.get('r_outputs', 'N/A')}")
    print(f"  r_actions: {reward_info.get('r_actions', 'N/A')}")

    if 'outputs' in reward_info:
        print(f"  Expected Outputs: {reward_info['outputs']}")

    if 'info' in reward_info and isinstance(reward_info['info'], dict):
        print(f"  Additional Info: {reward_info['info']}")

    print(f"\nSTEPS TAKEN: {info.get('steps')}")
