import json

# Manual categorization based on detailed analysis
categorization = {
    "Category 1: User Simulator Issues": {
        "description": "Cases where the user simulator made mistakes or didn't behave correctly",
        "tasks": []
    },
    "Category 2: Evaluation Issues (Preliminary Actions)": {
        "description": "Cases where the agent did the right eventual action but tau bench is counting preliminary actions that weren't in train/dev sets",
        "tasks": [
            {
                "task_id": 3,
                "reason": "Agent executed correct final action (modify_pending_order_items) but failed on output '10'. The agent did not retrieve all necessary orders to count tshirts (missing #W6679257, #W2378156). However, all the preliminary actions match, just missing some get_order_details calls."
            },
            {
                "task_id": 4,
                "reason": "Agent executed both correct final actions (modify_pending_order_items for both orders) but failed on output '10'. Similar to task 3, agent did not retrieve all orders needed to count tshirts correctly."
            },
            {
                "task_id": 45,
                "reason": "Agent did exchange_delivered_order_items correctly but exchanged to wrong product (2872451762 vs ground truth 7958300294). Also missing calculate action. Appears to be a product selection issue."
            },
            {
                "task_id": 60,
                "reason": "Agent executed modify_pending_order_items correctly but with wrong new_item_id (8555936349 vs ground truth 6077640618). Ground truth has 4 actions, agent has 7 (includes error corrections and list_all_product_types which was not in ground truth)."
            },
            {
                "task_id": 96,
                "reason": "Agent completed 1 of 2 required exchanges correctly but failed to complete second exchange for order #W4073673. Agent did preliminary actions (find_user_id_by_email, etc) that were not in ground truth which expects direct exchange actions."
            }
        ]
    },
    "Category 3: Agent Errors": {
        "description": "Legitimate agent failures (wrong actions, incorrect parameters, etc.)",
        "tasks": [
            {
                "task_id": 19,
                "reason": "Agent performed extra exchange actions (steps 6, 8) that were not required. Ground truth only requires return_delivered_order_items for one item, but agent tried multiple exchanges first."
            },
            {
                "task_id": 21,
                "reason": "Agent confused product_id with order_id (step 2: get_order_details with order_id '#4107812777' which is actually a product_id). Then performed wrong actions - exchange instead of modify on wrong order."
            },
            {
                "task_id": 24,
                "reason": "Ground truth has 0 actions (expected agent to provide output without taking actions), but agent took 6 exploratory actions. Failed to provide correct output 'polyester' (said False, should be True)."
            },
            {
                "task_id": 28,
                "reason": "Agent cancelled order #W7181492 (step 5) when it should have returned items from it. Then returned wrong items. Also calculated wrong total."
            },
            {
                "task_id": 34,
                "reason": "Agent cancelled order #W6111398 when ground truth requires modifying address of order #W1845024. Complete wrong action - cancellation instead of address modification."
            },
            {
                "task_id": 36,
                "reason": "Agent went into loop trying to cancel order multiple times (9 cancel attempts) instead of modifying items. Eventually modified items but with wrong item_ids."
            },
            {
                "task_id": 37,
                "reason": "Agent only completed 4 preliminary actions and stopped. Never attempted the final modify_pending_order_items action. Incomplete task execution."
            },
            {
                "task_id": 46,
                "reason": "Agent returned wrong item_ids (['9534205511', '2872451762'] vs ground truth ['6259501109', '9534205511']). Also calculated wrong amounts."
            },
            {
                "task_id": 54,
                "reason": "Agent performed many extraneous actions (48 vs ground truth 12). Did exchange_delivered_order_items when not required. Made calculation errors. Eventually transferred to human agents (not in ground truth)."
            },
            {
                "task_id": 63,
                "reason": "Agent tried to modify_pending_order_payment multiple times (with errors) when ground truth requires modify_pending_order_items. Wrong action type entirely. Got stuck in error loop."
            },
            {
                "task_id": 98,
                "reason": "Agent executed 0 actions out of 2 required (modify_pending_order_address and modify_pending_order_items). Complete failure - no actions taken at all despite 109 steps."
            },
            {
                "task_id": 104,
                "reason": "Agent completed first 3 actions correctly (2 returns, 1 address modify) but failed on final modify_pending_order_items. Got stuck trying to modify items with empty new_item_ids array repeatedly (30+ attempts), then tried cancelling 9 times."
            },
            {
                "task_id": 109,
                "reason": "Agent got wrong order (searched #W2806889 vs ground truth #W1679211). Ground truth has only 1 action but agent took 5 exploratory actions on wrong order. Complete misdirection."
            }
        ]
    },
    "Category 4: Other Issues": {
        "description": "Any other failure patterns",
        "tasks": []
    }
}

# Print categorized results
print("="*100)
print("RETAIL TASK TEST RESULTS - FAILURE CATEGORIZATION")
print("="*100)
print()

for category, data in categorization.items():
    print(f"\n{category}")
    print("-" * 100)
    print(f"Description: {data['description']}")
    print(f"Total Tasks: {len(data['tasks'])}")
    print()

    if data['tasks']:
        for task in data['tasks']:
            print(f"  Task {task['task_id']}:")
            print(f"    {task['reason']}")
            print()

# Summary
print("\n" + "="*100)
print("SUMMARY")
print("="*100)
total_failures = sum(len(data['tasks']) for data in categorization.values())
print(f"Total Failures: {total_failures}")
print()
for category, data in categorization.items():
    count = len(data['tasks'])
    percentage = (count / total_failures * 100) if total_failures > 0 else 0
    print(f"{category}: {count} tasks ({percentage:.1f}%)")
    if data['tasks']:
        task_ids = [str(task['task_id']) for task in data['tasks']]
        print(f"  Task IDs: {', '.join(task_ids)}")
    print()
