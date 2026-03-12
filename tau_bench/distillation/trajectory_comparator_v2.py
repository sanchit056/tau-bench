"""
Trajectory Comparator for Insights Distillation (Simplified V2)

Packages both complete trajectories (conversation + plans) for LLM analysis.
The LLM sees both conversations evolving in parallel and can identify where things went wrong.
"""

import logging
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, asdict


logger = logging.getLogger(__name__)


@dataclass
class ConversationStep:
    """One step in an agent's conversation with planning."""
    step_number: int
    user_query: str
    generated_plan: List[str]
    actions_executed: List[str]  # Action names executed at this step
    agent_response: Optional[str] = None


@dataclass
class TrajectoryComparison:
    """
    Complete package for LLM analysis.
    Shows both conversations evolving in parallel.
    """
    task_index: int
    teacher_reward: float
    student_reward: float
    student_failed: bool

    # Teacher's conversation flow
    teacher_conversation: List[ConversationStep]

    # Student's conversation flow
    student_conversation: List[ConversationStep]

    # Ground truth (what should have been executed)
    ground_truth_actions: List[Dict[str, Any]]

    # Final outcomes
    teacher_final_actions: List[Dict[str, Any]]
    student_final_actions: List[Dict[str, Any]]


class TrajectoryComparator:
    """
    Simplified comparator - packages both conversations for LLM to analyze.
    """

    def compare(
        self,
        teacher_traj,  # AgentTrajectory
        student_traj,  # AgentTrajectory
        ground_truth_actions: Optional[List[Dict[str, Any]]] = None
    ) -> TrajectoryComparison:
        """
        Package both complete conversations for LLM analysis.

        The LLM will see:
        - How teacher's conversation evolved (queries → plans → actions)
        - How student's conversation evolved (queries → plans → actions)
        - Ground truth (what should have been done)
        - Final outcomes

        Then LLM analyzes:
        - Did contexts diverge? Where and why?
        - Where did student go wrong?
        - What's the root cause?
        - What rules would prevent this?
        """
        logger.info(f"Packaging trajectories for task {teacher_traj.task_index}")

        # Check if student failed
        student_failed = student_traj.final_reward < teacher_traj.final_reward

        # Build conversation flows
        teacher_conversation = self._build_conversation_flow(
            teacher_traj.planning_steps,
            teacher_traj.executed_actions
        )

        student_conversation = self._build_conversation_flow(
            student_traj.planning_steps,
            student_traj.executed_actions
        )

        # Package everything
        comparison = TrajectoryComparison(
            task_index=teacher_traj.task_index,
            teacher_reward=teacher_traj.final_reward,
            student_reward=student_traj.final_reward,
            student_failed=student_failed,
            teacher_conversation=teacher_conversation,
            student_conversation=student_conversation,
            ground_truth_actions=ground_truth_actions or [],
            teacher_final_actions=teacher_traj.executed_actions,
            student_final_actions=student_traj.executed_actions
        )

        if student_failed:
            logger.info(f"✗ Student failed (reward: {student_traj.final_reward} vs {teacher_traj.final_reward})")
            logger.info(f"  Teacher: {len(teacher_conversation)} conversation steps")
            logger.info(f"  Student: {len(student_conversation)} conversation steps")
        else:
            logger.info(f"✓ Student succeeded (reward: {student_traj.final_reward})")

        return comparison

    def _build_conversation_flow(
        self,
        planning_steps: List[Dict[str, Any]],
        executed_actions: List[Dict[str, Any]]
    ) -> List[ConversationStep]:
        """
        Build the conversation flow showing planning and execution at each step.

        Returns list of steps showing:
        - What user said
        - What agent planned
        - What actions were executed
        """
        conversation = []

        for i, plan_step in enumerate(planning_steps):
            # Extract action names executed (simplified - could map to steps better)
            action_names = [act['name'] for act in executed_actions]

            step = ConversationStep(
                step_number=i,
                user_query=plan_step['user_query'],
                generated_plan=plan_step['generated_plan'],
                actions_executed=action_names,  # All actions for simplicity
                agent_response=None  # Could extract from conversation_messages if needed
            )

            conversation.append(step)

        return conversation

    def format_for_llm(self, comparison: TrajectoryComparison) -> str:
        """
        Format the comparison in a readable way for the LLM.

        Shows both conversations side-by-side so LLM can easily see:
        - Where they diverged
        - What each agent planned
        - What each agent executed
        """
        output = []

        output.append("=" * 80)
        output.append("TRAJECTORY COMPARISON")
        output.append("=" * 80)

        output.append(f"\nTask: {comparison.task_index}")
        output.append(f"Teacher Reward: {comparison.teacher_reward}")
        output.append(f"Student Reward: {comparison.student_reward}")
        output.append(f"Student Failed: {comparison.student_failed}")

        output.append("\n" + "=" * 80)
        output.append("TEACHER'S CONVERSATION FLOW")
        output.append("=" * 80)

        for step in comparison.teacher_conversation:
            output.append(f"\nStep {step.step_number}:")
            output.append(f"  User Query: {step.user_query}")
            output.append(f"  Teacher's Plan: {step.generated_plan}")
            output.append(f"  Actions Executed: {step.actions_executed}")

        output.append("\n" + "=" * 80)
        output.append("STUDENT'S CONVERSATION FLOW")
        output.append("=" * 80)

        for step in comparison.student_conversation:
            output.append(f"\nStep {step.step_number}:")
            output.append(f"  User Query: {step.user_query}")
            output.append(f"  Student's Plan: {step.generated_plan}")
            output.append(f"  Actions Executed: {step.actions_executed}")

        output.append("\n" + "=" * 80)
        output.append("GROUND TRUTH (What should have been done)")
        output.append("=" * 80)

        for i, action in enumerate(comparison.ground_truth_actions):
            # Handle both Action objects and dictionaries
            if hasattr(action, 'name'):
                # Action object
                action_name = action.name
                action_kwargs = getattr(action, 'kwargs', {})
            else:
                # Dictionary
                action_name = action.get('name', str(action))
                action_kwargs = action.get('kwargs', {})
            output.append(f"  {i+1}. {action_name} with {action_kwargs}")

        output.append("\n" + "=" * 80)
        output.append("FINAL ACTIONS COMPARISON")
        output.append("=" * 80)

        output.append("\nTeacher's Final Actions:")
        for action in comparison.teacher_final_actions:
            output.append(f"  - {action['name']}")

        output.append("\nStudent's Final Actions:")
        for action in comparison.student_final_actions:
            output.append(f"  - {action['name']}")

        return "\n".join(output)
