#!/usr/bin/env python3
"""
Test script to verify the conversation structure in results
"""
import json
import sys

def analyze_conversation(result_file):
    with open(result_file) as f:
        data = json.load(f)

    for task in data[:3]:  # First 3 tasks
        task_id = task['task_id']
        print(f"\n{'='*80}")
        print(f"TASK {task_id}")
        print(f"{'='*80}")
        print(f"Reward: {task['reward']}")
        print(f"Steps: {task['info'].get('steps', 'N/A')}")
        print(f"Actions: {len(task['info'].get('executed_actions', []))}")
        print(f"\nConversation structure:")

        for i, msg in enumerate(task['traj']):
            role = msg['role']
            content_preview = str(msg['content'])[:100]
            content_len = len(str(msg['content']))
            print(f"  {i}. [{role:10s}] {content_preview}... (len={content_len})")

        print()

if __name__ == "__main__":
    if len(sys.argv) > 1:
        analyze_conversation(sys.argv[1])
    else:
        print("Usage: python test_conversation_structure.py <result.json>")
