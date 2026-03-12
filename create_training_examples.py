"""
Create DSPy training examples from tau-bench retail tasks.

Each example contains:
- user_query (INPUT): task instruction
- available_commands (INPUT): list of commands
- ground_truth_actions (LABEL): list of Action objects from task

We'll use dspy.Evaluate to score the planner by:
1. Running planner to get predicted next_steps
2. Running agent with those steps to get executed actions
3. Comparing executed actions vs ground_truth_actions using our metric
"""

import json
import pickle
import dspy
from pathlib import Path
from typing import List

from tau_bench.envs.retail.tasks_train import TASKS_TRAIN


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


def main():
    print("=" * 80)
    print("Creating DSPy Training Examples from Tau-Bench Tasks")
    print("=" * 80)

    # Get available commands metadata (same for all examples)
    available_commands = get_available_commands_metadata()

    print(f"\n📚 Loading tasks from TASKS_TRAIN...")
    print(f"   Total tasks available: {len(TASKS_TRAIN)}")

    # Create examples from first 60 tasks
    # Split: 30 for training, 30 for validation
    all_examples = []

    print(f"\n🔨 Converting first 60 tasks to DSPy examples...")
    for i, task in enumerate(TASKS_TRAIN[:60]):
        example = create_dspy_example_from_task(task, available_commands)
        all_examples.append(example)

        if i < 3:  # Show first 3 examples
            print(f"\n  Example {i}:")
            print(f"    User query: {example.user_query[:80]}...")
            print(f"    Ground truth actions ({len(example.ground_truth_actions)} actions):")
            for j, action in enumerate(example.ground_truth_actions[:3], 1):
                print(f"      {j}. {action.name}({list(action.kwargs.keys()) if action.kwargs else []})")
            if len(example.ground_truth_actions) > 3:
                print(f"      ... and {len(example.ground_truth_actions) - 3} more actions")

    # Split into train and validation
    train_examples = all_examples[:30]
    val_examples = all_examples[30:60]

    print(f"\n✅ Created {len(all_examples)} examples:")
    print(f"   Training set: {len(train_examples)} examples")
    print(f"   Validation set: {len(val_examples)} examples")

    # Save to files
    output_dir = Path("training_data")
    output_dir.mkdir(exist_ok=True)

    # Save as Python pickle for easy loading in optimization script
    train_pkl = output_dir / "train_examples.pkl"
    val_pkl = output_dir / "val_examples.pkl"

    with open(train_pkl, 'wb') as f:
        pickle.dump(train_examples, f)

    with open(val_pkl, 'wb') as f:
        pickle.dump(val_examples, f)

    print(f"\n💾 Saved examples to:")
    print(f"   Training: {train_pkl}")
    print(f"   Validation: {val_pkl}")

    # Save as Python files with dspy.Example format
    def write_examples_as_python(examples, filename):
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
                f.write('    ).with_inputs("user_query"),\n\n')
            f.write("]\n")

    train_py = output_dir / "train_examples_dspy.py"
    val_py = output_dir / "val_examples_dspy.py"

    write_examples_as_python(train_examples, train_py)
    write_examples_as_python(val_examples, val_py)

    print(f"   Training (dspy.py): {train_py}")
    print(f"   Validation (dspy.py): {val_py}")

    # Statistics
    print(f"\n📊 Statistics:")
    train_actions = [len(ex.ground_truth_actions) for ex in train_examples]
    val_actions = [len(ex.ground_truth_actions) for ex in val_examples]

    print(f"   Training set:")
    print(f"     Min actions per task: {min(train_actions)}")
    print(f"     Max actions per task: {max(train_actions)}")
    print(f"     Avg actions per task: {sum(train_actions) / len(train_actions):.1f}")

    print(f"   Validation set:")
    print(f"     Min actions per task: {min(val_actions)}")
    print(f"     Max actions per task: {max(val_actions)}")
    print(f"     Avg actions per task: {sum(val_actions) / len(val_actions):.1f}")

    print("\n✅ Training examples created successfully!")
    print("\nNext steps:")
    print("  1. Extract planner as standalone DSPy module")
    print("  2. Create metric that runs agent and compares actions")
    print("  3. Use dspy.Evaluate to score unoptimized planner")
    print("  4. Run GEPA optimization")


if __name__ == "__main__":
    main()
