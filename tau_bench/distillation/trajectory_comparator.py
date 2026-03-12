"""
Trajectory Comparator for Insights Distillation

Compares teacher and student trajectories to identify divergence points
and extract actionable differences.
"""

import logging
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, asdict


logger = logging.getLogger(__name__)


@dataclass
class PlanningDelta:
    """Represents a difference in planning between teacher and student at a specific step."""
    step_number: int
    user_query: str
    teacher_plan: List[str]
    student_plan: List[str]
    plans_differ: bool
    context: Dict[str, Any]


@dataclass
class ActionDelta:
    """Represents differences in executed actions."""
    missing_actions: List[Dict[str, Any]]  # Actions teacher did but student didn't
    extra_actions: List[Dict[str, Any]]    # Actions student did but teacher didn't
    mismatched_actions: List[Dict[str, Any]]  # Actions with wrong parameters


@dataclass
class TrajectoryComparison:
    """Complete comparison between teacher and student trajectories."""
    task_index: int
    teacher_reward: float
    student_reward: float
    student_failed: bool

    # Planning-level differences
    planning_deltas: List[PlanningDelta]
    first_divergence_step: Optional[int]

    # Action-level differences
    action_delta: ActionDelta

    # Summary
    num_divergent_steps: int
    divergence_summary: str


class TrajectoryComparator:
    """
    Compares teacher and student trajectories to identify where and why
    the student failed.
    """

    def compare(
        self,
        teacher_traj,  # AgentTrajectory
        student_traj,  # AgentTrajectory
    ) -> TrajectoryComparison:
        """
        Compare two trajectories and identify all differences.

        Args:
            teacher_traj: The teacher's trajectory (ground truth)
            student_traj: The student's trajectory (to evaluate)

        Returns:
            TrajectoryComparison with all identified differences
        """
        logger.info(f"Comparing trajectories for task {teacher_traj.task_index}")

        # Check if student failed
        student_failed = student_traj.final_reward < teacher_traj.final_reward

        # Compare planning steps
        planning_deltas = self._compare_planning_steps(
            teacher_traj.planning_steps,
            student_traj.planning_steps
        )

        # Find first divergence
        first_divergence = None
        for delta in planning_deltas:
            if delta.plans_differ:
                first_divergence = delta.step_number
                break

        # Compare executed actions
        action_delta = self._compare_actions(
            teacher_traj.executed_actions,
            student_traj.executed_actions
        )

        # Count divergent steps
        num_divergent = sum(1 for d in planning_deltas if d.plans_differ)

        # Create summary
        summary = self._create_summary(
            student_failed,
            num_divergent,
            first_divergence,
            action_delta
        )

        comparison = TrajectoryComparison(
            task_index=teacher_traj.task_index,
            teacher_reward=teacher_traj.final_reward,
            student_reward=student_traj.final_reward,
            student_failed=student_failed,
            planning_deltas=planning_deltas,
            first_divergence_step=first_divergence,
            action_delta=action_delta,
            num_divergent_steps=num_divergent,
            divergence_summary=summary
        )

        logger.info(f"Comparison complete: {summary}")

        return comparison

    def _compare_planning_steps(
        self,
        teacher_steps: List[Dict[str, Any]],
        student_steps: List[Dict[str, Any]]
    ) -> List[PlanningDelta]:
        """
        Compare planning steps between teacher and student.

        Returns list of PlanningDelta objects, one per step.
        """
        deltas = []

        # Handle case where they have different numbers of planning steps
        max_steps = max(len(teacher_steps), len(student_steps))

        for i in range(max_steps):
            teacher_step = teacher_steps[i] if i < len(teacher_steps) else None
            student_step = student_steps[i] if i < len(student_steps) else None

            if teacher_step is None:
                # Student planned more steps than teacher (rare)
                deltas.append(PlanningDelta(
                    step_number=i,
                    user_query=student_step['user_query'],
                    teacher_plan=[],
                    student_plan=student_step['generated_plan'],
                    plans_differ=True,
                    context={"note": "Student planned extra step"}
                ))
            elif student_step is None:
                # Teacher planned more steps than student
                deltas.append(PlanningDelta(
                    step_number=i,
                    user_query=teacher_step['user_query'],
                    teacher_plan=teacher_step['generated_plan'],
                    student_plan=[],
                    plans_differ=True,
                    context={"note": "Student stopped planning early"}
                ))
            else:
                # Both have this step - compare plans
                teacher_plan = teacher_step['generated_plan']
                student_plan = student_step['generated_plan']

                # Normalize plans for comparison (case-insensitive, strip whitespace)
                teacher_plan_normalized = [p.strip().lower() for p in teacher_plan]
                student_plan_normalized = [p.strip().lower() for p in student_plan]

                plans_differ = teacher_plan_normalized != student_plan_normalized

                deltas.append(PlanningDelta(
                    step_number=i,
                    user_query=teacher_step['user_query'],
                    teacher_plan=teacher_plan,
                    student_plan=student_plan,
                    plans_differ=plans_differ,
                    context={
                        "teacher_timestamp": teacher_step.get('timestamp', ''),
                        "student_timestamp": student_step.get('timestamp', '')
                    }
                ))

        return deltas

    def _compare_actions(
        self,
        teacher_actions: List[Dict[str, Any]],
        student_actions: List[Dict[str, Any]]
    ) -> ActionDelta:
        """
        Compare executed actions to find missing, extra, or mismatched actions.

        Args:
            teacher_actions: Actions executed by teacher
            student_actions: Actions executed by student

        Returns:
            ActionDelta with categorized differences
        """
        missing_actions = []
        extra_actions = []
        mismatched_actions = []

        # Find actions teacher did but student didn't
        for teacher_action in teacher_actions:
            matched = self._find_matching_action(teacher_action, student_actions)
            if not matched:
                missing_actions.append(teacher_action)

        # Find actions student did but teacher didn't
        for student_action in student_actions:
            matched = self._find_matching_action(student_action, teacher_actions)
            if not matched:
                extra_actions.append(student_action)

        # Find actions with same name but different parameters
        for teacher_action in teacher_actions:
            for student_action in student_actions:
                if (teacher_action['name'] == student_action['name'] and
                    not self._actions_match(teacher_action, student_action)):
                    mismatched_actions.append({
                        "action_name": teacher_action['name'],
                        "teacher_kwargs": teacher_action.get('kwargs', {}),
                        "student_kwargs": student_action.get('kwargs', {})
                    })

        return ActionDelta(
            missing_actions=missing_actions,
            extra_actions=extra_actions,
            mismatched_actions=mismatched_actions
        )

    def _find_matching_action(
        self,
        target_action: Dict[str, Any],
        action_list: List[Dict[str, Any]]
    ) -> bool:
        """Check if target_action exists in action_list (exact match)."""
        for action in action_list:
            if self._actions_match(target_action, action):
                return True
        return False

    def _actions_match(
        self,
        action1: Dict[str, Any],
        action2: Dict[str, Any]
    ) -> bool:
        """
        Check if two actions match (same name and parameters).

        Returns True if actions are identical.
        """
        if action1['name'] != action2['name']:
            return False

        kwargs1 = self._normalize_kwargs(action1.get('kwargs', {}))
        kwargs2 = self._normalize_kwargs(action2.get('kwargs', {}))

        return kwargs1 == kwargs2

    def _normalize_kwargs(self, kwargs: Dict[str, Any]) -> Dict[str, Any]:
        """
        Normalize kwargs for comparison.
        - Sort lists
        - Normalize strings (strip, lower)
        """
        normalized = {}
        for key, value in kwargs.items():
            if isinstance(value, list):
                # Sort lists if all elements are strings
                if all(isinstance(x, str) for x in value):
                    normalized[key] = sorted([x.strip().lower() for x in value])
                else:
                    normalized[key] = sorted(value) if value else value
            elif isinstance(value, str):
                normalized[key] = value.strip().lower()
            else:
                normalized[key] = value
        return normalized

    def _create_summary(
        self,
        student_failed: bool,
        num_divergent: int,
        first_divergence: Optional[int],
        action_delta: ActionDelta
    ) -> str:
        """Create a human-readable summary of the comparison."""
        if not student_failed:
            return "Student succeeded (same reward as teacher)"

        parts = [f"Student failed with {num_divergent} divergent planning steps"]

        if first_divergence is not None:
            parts.append(f"first divergence at step {first_divergence}")

        if action_delta.missing_actions:
            parts.append(f"{len(action_delta.missing_actions)} missing actions")

        if action_delta.extra_actions:
            parts.append(f"{len(action_delta.extra_actions)} extra actions")

        if action_delta.mismatched_actions:
            parts.append(f"{len(action_delta.mismatched_actions)} mismatched actions")

        return "; ".join(parts)

    def get_critical_deltas(
        self,
        comparison: TrajectoryComparison,
        max_deltas: int = 3
    ) -> List[PlanningDelta]:
        """
        Get the most critical planning deltas for insight generation.

        Prioritizes:
        1. First divergence point (most impactful)
        2. Steps with largest plan differences
        3. Steps leading to missing actions

        Args:
            comparison: The trajectory comparison
            max_deltas: Maximum number of deltas to return

        Returns:
            List of most critical PlanningDelta objects
        """
        divergent_deltas = [d for d in comparison.planning_deltas if d.plans_differ]

        if not divergent_deltas:
            return []

        # Always include first divergence
        critical = []
        if comparison.first_divergence_step is not None:
            first_delta = divergent_deltas[0]
            critical.append(first_delta)

        # Add other significant divergences
        remaining = [d for d in divergent_deltas if d != first_delta]

        # Sort by size of difference (number of missing/extra steps)
        remaining.sort(
            key=lambda d: abs(len(d.teacher_plan) - len(d.student_plan)),
            reverse=True
        )

        # Add up to max_deltas total
        critical.extend(remaining[:max_deltas - len(critical)])

        logger.info(f"Selected {len(critical)} critical deltas for insight generation")

        return critical
