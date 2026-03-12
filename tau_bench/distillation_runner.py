"""
Per-message insights distillation runner for tau-bench.

Uses FastWorkflow's built-in distill_message() to run teacher and student
agents on each user message within a task. When teacher and student diverge,
insights (planning rules and execution anti-patterns) are automatically
extracted and persisted to the FastWorkflow Insights directory.

Teacher/student/distillation models are configured via fastworkflow.env:
    LLM_TEACHER_AGENT, LLM_TEACHER_PLANNER
    LLM_STUDENT_AGENT, LLM_STUDENT_PLANNER
    LLM_DISTILLATION

Usage:
    python run.py --agent-strategy fastworkflow --distillation-mode \
        --task-split dev --env retail
"""

import json
import logging
import os
import traceback
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any

from tau_bench.envs import get_env
from tau_bench.types import RunConfig, EnvRunResult
from tau_bench.agents.fastworkflow_adapter import FastWorkflowAgentAdapter

logger = logging.getLogger(__name__)


def _load_insights_content(workflow_path: str, insight_type: str) -> str:
    """Load existing insights file content for display."""
    filename_map = {
        "execution_agent": "execution_agent_anti_patterns.md",
        "planning_agent": "planning_agent_insights.md",
    }
    filename = filename_map.get(insight_type, "")
    if not filename:
        return ""
    workflow_name = Path(workflow_path).name
    insights_file = Path(workflow_path) / "Insights" / workflow_name / filename
    if insights_file.exists():
        return insights_file.read_text(encoding="utf-8")
    return ""


def run_with_distillation(config: RunConfig) -> List[EnvRunResult]:
    """Run per-message insights distillation on the dev set.

    For each task, runs a single FastWorkflow agent with generate_insights=True.
    Each user message is processed through FastWorkflow's distill_message(),
    which internally runs both teacher and student agents, compares their
    ReAct trajectories / planning traces / executed actions, and extracts
    insights when they diverge.
    """
    assert config.distillation_mode, "distillation_mode must be True"
    assert config.env in ["retail", "airline"], "Only retail and airline envs supported"
    assert config.agent_strategy == "fastworkflow", "Distillation requires fastworkflow strategy"

    # --- Setup paths ---
    time_str = datetime.now().strftime("%m%d%H%M%S")

    log_dir = Path(config.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = log_dir / f"distill_{config.env}_{time_str}.json"

    workflow_path = os.path.join(os.getcwd(), "examples", f"{config.env}_workflow")

    print(f"\n{'='*70}")
    print(f" INSIGHTS DISTILLATION (per-message, via FastWorkflow)")
    print(f"{'='*70}")
    print(f"  Env        : {config.env} ({config.task_split} split)")
    print(f"  Insights   : {workflow_path}/Insights/")
    print(f"  Checkpoint : {ckpt_path}")
    print(f"  Models configured in: examples/fastworkflow.env")
    print(f"{'='*70}\n")

    # --- Create base env to read tasks ---
    base_env = get_env(
        config.env,
        user_strategy=config.user_strategy,
        user_model=config.user_model,
        user_provider=config.user_model_provider,
        task_split=config.task_split,
    )

    # --- Create adapter with insights generation enabled ---
    agent = FastWorkflowAgentAdapter(
        tools_info=base_env.tools_info,
        wiki=base_env.wiki,
        model=config.model,
        provider=config.model_provider,
        temperature=config.temperature,
        workflow_name=config.env,
        generate_insights=True,
    )

    # --- Determine task indices ---
    end_index = (
        len(base_env.tasks) if config.end_index == -1 else min(config.end_index, len(base_env.tasks))
    )
    if config.task_ids and len(config.task_ids) > 0:
        task_indices = config.task_ids
    else:
        task_indices = list(range(config.start_index, end_index))

    print(f"Running distillation on {len(task_indices)} tasks: {task_indices}\n")

    # --- Counters ---
    results: List[EnvRunResult] = []
    total_insights = 0

    # --- Main distillation loop ---
    for task_idx in task_indices:
        print(f"\n{'='*70}")
        print(f" TASK {task_idx}")
        print(f"{'='*70}")

        try:
            task_env = get_env(
                config.env,
                user_strategy=config.user_strategy,
                user_model=config.user_model,
                task_split=config.task_split,
                user_provider=config.user_model_provider,
                task_index=task_idx,
            )

            solve_result = agent.solve(env=task_env, task_index=task_idx)

            insights_extracted = solve_result.info.get("distillation_insights_extracted", 0)
            total_insights += insights_extracted

            result = EnvRunResult(
                task_id=task_idx,
                reward=0.0,  # Not meaningful in distillation mode
                info={
                    "distillation_insights_extracted": insights_extracted,
                    "steps": solve_result.info.get("steps", 0),
                },
                traj=solve_result.messages,
                trial=0,
            )
            results.append(result)

            # Checkpoint
            with open(ckpt_path, "w") as f:
                json.dump([r.model_dump() for r in results], f, indent=2)

            print(f"  Insights extracted: {insights_extracted}")
            print(f"  [DONE] Task {task_idx}")

        except Exception as e:
            logger.error(f"Task {task_idx} error: {e}\n{traceback.format_exc()}")
            result = EnvRunResult(
                task_id=task_idx,
                reward=0.0,
                info={"error": str(e), "traceback": traceback.format_exc()},
                traj=[],
                trial=0,
            )
            results.append(result)
            print(f"  [ERROR] Task {task_idx}: {e}")

    # --- Final summary ---
    print(f"\n{'='*70}")
    print(f" DISTILLATION COMPLETE")
    print(f"{'='*70}")
    print(f"  Tasks run      : {len(results)}")
    print(f"  Total insights : {total_insights}")
    print(f"  Checkpoint     : {ckpt_path}")
    print(f"  Insights dir   : {workflow_path}/Insights/")

    # Show accumulated insights
    exec_content = _load_insights_content(workflow_path, "execution_agent")
    plan_content = _load_insights_content(workflow_path, "planning_agent")
    if exec_content:
        print(f"\n  --- Execution Anti-Patterns ---")
        print(f"  {exec_content[:500]}{'...' if len(exec_content) > 500 else ''}")
    if plan_content:
        print(f"\n  --- Planning Insights ---")
        print(f"  {plan_content[:500]}{'...' if len(plan_content) > 500 else ''}")

    print(f"{'='*70}\n")

    return results
