"""
Create DSPy test examples from tau-bench retail TASKS_TEST.

Each example contains:
- user_query (INPUT): task instruction
- available_commands (INPUT): list of commands
- ground_truth_actions (LABEL): list of Action objects from task

This creates test set examples for evaluating the optimized planner.
"""

import dspy
from pathlib import Path

from tau_bench.envs.retail.tasks_test import TASKS_TEST


def get_available_commands_metadata() -> str:
    """
    Get metadata for all available retail workflow commands.
    This is what the planner sees in production.
    """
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


def create_dspy_example_from_task(task, available_commands: str) -> dspy.Example:
    """
    Create a DSPy Example from a tau-bench task.

    Args:
        task: tau-bench Task object with instruction and actions

    Returns:
        dspy.Example with:
        - user_query (input)
        - available_commands (input)
        - ground_truth_actions (label for evaluation)
    """
    example = dspy.Example(
        user_query=task.instruction,
        available_commands=available_commands,
        ground_truth_actions=task.actions,  # This is the ground truth for evaluation
    ).with_inputs("user_query", "available_commands")

    return example


def write_examples_as_python(examples, filename):
    """Write examples to a Python file with dspy.Example format."""
    with open(filename, 'w') as f:
        f.write("import dspy\n\n")
        f.write("examples = [\n")
        for ex in examples:
            # Escape quotes in user_query
            user_query_escaped = ex.user_query.replace('"', '\\"').replace("'", "\\'")
            f.write("    dspy.Example(\n")
            f.write(f'        user_query="{user_query_escaped}",\n')
            f.write("        ground_truth_actions=[\n")
            for action in ex.ground_truth_actions:
                f.write("            {\n")
                f.write(f'                "name": "{action.name}",\n')
                f.write(f"                \"kwargs\": {repr(action.kwargs)}\n")
                f.write("            },\n")
            f.write("        ]\n")
            f.write('    ).with_inputs("user_query", "available_commands"),\n\n')
        f.write("]\n")


def main():
    print("=" * 80)
    print("Creating DSPy Test Examples from Tau-Bench TASKS_TEST")
    print("=" * 80)

    # Get available commands metadata (same for all examples)
    available_commands = get_available_commands_metadata()

    print(f"\n📚 Loading tasks from TASKS_TEST...")
    print(f"   Total tasks available: {len(TASKS_TEST)}")

    # Create examples from first 40 tasks for test set
    test_examples = []

    print(f"\n🔨 Converting first 40 tasks to DSPy examples...")
    for i, task in enumerate(TASKS_TEST[:40]):
        example = create_dspy_example_from_task(task, available_commands)
        test_examples.append(example)

        if i < 3:  # Show first 3 examples
            print(f"\n  Example {i}:")
            print(f"    User query: {example.user_query[:80]}...")
            print(f"    Ground truth actions ({len(example.ground_truth_actions)} actions):")
            for j, action in enumerate(example.ground_truth_actions[:3], 1):
                print(f"      {j}. {action.name}({list(action.kwargs.keys()) if action.kwargs else []})")
            if len(example.ground_truth_actions) > 3:
                print(f"      ... and {len(example.ground_truth_actions) - 3} more actions")

    print(f"\n✅ Created {len(test_examples)} test examples")

    # Save to file
    output_dir = Path("training_data")
    output_dir.mkdir(exist_ok=True)

    # Save as Python file with dspy.Example format
    test_py = output_dir / "test_examples_dspy.py"
    write_examples_as_python(test_examples, test_py)

    print(f"\n💾 Saved examples to:")
    print(f"   Test (dspy.py): {test_py}")

    # Statistics
    print(f"\n📊 Statistics:")
    test_actions = [len(ex.ground_truth_actions) for ex in test_examples]

    print(f"   Test set:")
    print(f"     Examples: {len(test_examples)}")
    print(f"     Avg actions per example: {sum(test_actions)/len(test_actions):.2f}")
    print(f"     Min/Max actions: {min(test_actions)}/{max(test_actions)}")

    print("\n✅ Test examples created successfully!")
    print("\nNext steps:")
    print("  1. Run evaluation on unoptimized planner (training set)")
    print("  2. Use GEPA to optimize planner on training set")
    print("  3. Evaluate optimized planner on test set using test_examples_dspy.py")


if __name__ == "__main__":
    main()
