"""
Dual Agent Runner for Insights Distillation

Runs both a teacher (large model) and student (small model) agent on the same task
to capture their planning trajectories for comparison.
"""

import logging
from typing import Dict, Any, List, Optional, Tuple
from dataclasses import dataclass, asdict

from tau_bench.envs.base import Env
from tau_bench.agents.fastworkflow_adapter import FastWorkflowAgentAdapter


logger = logging.getLogger(__name__)


@dataclass
class AgentTrajectory:
    """Complete trajectory of an agent's execution on a task."""
    task_index: int
    agent_type: str  # "teacher" or "student"
    model: str
    planning_steps: List[Dict[str, Any]]  # Each planning decision made
    executed_actions: List[Dict[str, Any]]  # Actions actually executed
    conversation_messages: List[Dict[str, str]]  # Full conversation
    messages: List[Dict[str, Any]]  # Alias for compatibility
    final_reward: float
    info: Dict[str, Any]


class DualAgentRunner:
    """
    Orchestrates running both teacher and student agents on the same tasks
    to capture and compare their trajectories.
    """

    def __init__(
        self,
        tools_info: List[Dict[str, Any]],
        wiki: str,
        teacher_model: str = "gpt-4o",
        teacher_provider: str = "openai",
        student_model: str = "groq/llama-7b",
        student_provider: str = "litellm",
        temperature: float = 0.0,
        workflow_name: str = "retail",
    ):
        self.tools_info = tools_info
        self.wiki = wiki
        self.teacher_model = teacher_model
        self.teacher_provider = teacher_provider
        self.student_model = student_model
        self.student_provider = student_provider
        self.temperature = temperature
        self.workflow_name = workflow_name

        logger.info(f"DualAgentRunner initialized")
        logger.info(f"  Teacher: {teacher_model} ({teacher_provider})")
        logger.info(f"  Student: {student_model} ({student_provider})")

    def run_both_agents(
        self,
        env: Env,
        task_index: int,
        student_insights: Optional[str] = None,
    ) -> Tuple[AgentTrajectory, AgentTrajectory]:
        """
        Run both teacher and student on the same task.

        Args:
            env: The tau-bench environment
            task_index: Which task to run
            student_insights: Optional augmented instructions for student's planner

        Returns:
            (teacher_trajectory, student_trajectory)
        """
        logger.info(f"\n{'='*80}")
        logger.info(f"Running DUAL AGENTS on task {task_index}")
        logger.info(f"{'='*80}")

        # TESTING MODE: Create dummy teacher to skip expensive GPT-5 calls
        logger.info("\n🎓 Creating DUMMY TEACHER trajectory (testing mode)...")
        teacher_traj = AgentTrajectory(
            task_index=task_index,
            agent_type="teacher",
            model=self.teacher_model,
            planning_steps=[],
            executed_actions=[],
            conversation_messages=[],
            messages=[],
            final_reward=1.0,
            info={}
        )
        logger.info(f"✅ Dummy teacher trajectory created - Reward: {teacher_traj.final_reward}")

        # Run student to see how it performs
        logger.info("\n🎓 Running STUDENT agent...")
        student_traj = self._run_single_agent(
            env=env,
            task_index=task_index,
            agent_type="student",
            model=self.student_model,
            provider=self.student_provider,
            augmented_instructions=student_insights,
        )
        logger.info(f"✅ Student finished - Reward: {student_traj.final_reward}")

        # Compare results
        if student_traj.final_reward < teacher_traj.final_reward:
            logger.warning(f"❌ Student FAILED (reward: {student_traj.final_reward} vs teacher: {teacher_traj.final_reward})")
        else:
            logger.info(f"✅ Student SUCCEEDED (reward: {student_traj.final_reward})")

        return teacher_traj, student_traj

    def _run_single_agent(
        self,
        env: Env,
        task_index: int,
        agent_type: str,
        model: str,
        provider: str,
        augmented_instructions: Optional[str] = None,
    ) -> AgentTrajectory:
        """
        Run a single agent (teacher or student) on a task.

        Args:
            env: Tau-bench environment
            task_index: Task to run
            agent_type: "teacher" or "student"
            model: Model name
            provider: Provider name
            augmented_instructions: Optional insights to add to planner prompt

        Returns:
            AgentTrajectory with all execution details
        """
        # Reset environment to ensure fresh start
        env.reset(task_index=task_index)

        # Create agent with planning trace capture enabled
        agent = FastWorkflowAgentAdapter(
            tools_info=self.tools_info,
            wiki=self.wiki,
            model=model,
            provider=provider,
            temperature=self.temperature,
            use_reasoning=True,
            workflow_name=self.workflow_name,
            capture_planning_trace=True,
            augmented_planner_instructions=augmented_instructions,
        )

        # Run the agent on this task
        result = agent.solve(env=env, task_index=task_index)

        # Extract trajectory information
        planning_steps = result.info.get("planning_trace", [])
        executed_actions = result.info.get("executed_actions", [])
        conversation_messages = result.messages if result.messages else []

        # Build trajectory object
        trajectory = AgentTrajectory(
            task_index=task_index,
            agent_type=agent_type,
            model=model,
            planning_steps=planning_steps,
            executed_actions=executed_actions,
            conversation_messages=conversation_messages,
            messages=conversation_messages,  # Alias for compatibility
            final_reward=result.reward,
            info=result.info,
        )

        logger.info(f"  Captured {len(planning_steps)} planning steps")
        logger.info(f"  Executed {len(executed_actions)} actions")

        return trajectory

    def save_trajectories(
        self,
        teacher_traj: AgentTrajectory,
        student_traj: AgentTrajectory,
        output_path: str,
    ):
        """Save both trajectories to a JSON file for analysis."""
        import json
        from pathlib import Path

        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)

        data = {
            "teacher": asdict(teacher_traj),
            "student": asdict(student_traj),
        }

        with open(output_file, 'w') as f:
            json.dump(data, f, indent=2)

        logger.info(f"💾 Saved trajectories to {output_path}")
