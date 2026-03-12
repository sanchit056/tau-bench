"""
Insights Distillation Module

This module implements training-time distillation from a larger teacher model
to a smaller student model by extracting actionable insights from trajectory
comparisons.

Key Components:
- dual_agent_runner: Runs teacher and student agents in parallel
- trajectory_comparator: Compares planning decisions at each step
- insights_extractor: Generates rules from failures using LLM
- planner_augmenter: Injects insights into student's planner prompts
"""

from tau_bench.distillation.dual_agent_runner import DualAgentRunner, AgentTrajectory
from tau_bench.distillation.trajectory_comparator import (
    TrajectoryComparator,
    TrajectoryComparison,
    PlanningDelta,
    ActionDelta
)
from tau_bench.distillation.insights_extractor import InsightsExtractor, Insight
from tau_bench.distillation.planner_augmenter import PlannerAugmenter

__all__ = [
    'DualAgentRunner',
    'AgentTrajectory',
    'TrajectoryComparator',
    'TrajectoryComparison',
    'PlanningDelta',
    'ActionDelta',
    'InsightsExtractor',
    'Insight',
    'PlannerAugmenter',
]
