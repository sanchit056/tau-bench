"""
Planner Augmenter for Insights Distillation

Loads accumulated insights from JSON and injects them into the student's
planner prompt as numbered rules.
"""

import logging
import json
from typing import List, Dict, Any, Optional
from pathlib import Path
from dataclasses import asdict


logger = logging.getLogger(__name__)


class PlannerAugmenter:
    """
    Loads insights and augments the student's planner prompt with learned rules.
    """

    def __init__(self, insights_path: str = "insights/rules.json"):
        """
        Initialize the augmenter.

        Args:
            insights_path: Path to the JSON file containing accumulated insights
        """
        self.insights_path = insights_path
        self.insights: List[Dict[str, Any]] = []
        self.load_insights()

    def load_insights(self):
        """Load insights from JSON file."""
        insights_file = Path(self.insights_path)

        if not insights_file.exists():
            logger.info(f"No insights file found at {self.insights_path} - starting fresh")
            self.insights = []
            return

        try:
            with open(insights_file, 'r') as f:
                data = json.load(f)
                self.insights = data.get('insights', [])

            logger.info(f"✅ Loaded {len(self.insights)} insights from {self.insights_path}")

        except Exception as e:
            logger.error(f"Failed to load insights: {e}")
            self.insights = []

    def get_augmented_instructions(
        self,
        base_instructions: Optional[str] = None,
        max_insights: int = 20
    ) -> str:
        """
        Get augmented planner instructions with learned rules.

        Args:
            base_instructions: Original planner instructions (if None, uses default)
            max_insights: Maximum number of insights to include (use most recent)

        Returns:
            Augmented instructions string with learned rules appended
        """
        # Default base instructions (from TaskPlannerSignature in workflow_agent.py)
        if base_instructions is None:
            base_instructions = """Carefully review the user_query and generate a next steps sequence based only on available commands.
Walk the graph of commands based on the 'available_from' hints to build the most appropriate command sequence.

IMPORTANT: 9 times out of 10 information can be found via available commands. However, when generating the plan:
- If required information is missing and cannot be found via commands, explicitly specify in the plan that the user needs to be consulted
- If confirmation is needed before proceeding, explicitly specify in the plan that user confirmation is required
- Example: "Ask user for their preferred delivery date" or "Confirm with user before canceling reservation\""""

        # If no insights, return base instructions
        if not self.insights:
            logger.debug("No insights available - returning base instructions")
            return base_instructions

        # Select most recent insights (more relevant)
        recent_insights = self.insights[-max_insights:] if len(self.insights) > max_insights else self.insights

        # Format insights as rules
        rules_section = self._format_insights_as_rules(recent_insights)

        # Combine
        augmented = f"""{base_instructions}

{rules_section}"""

        logger.info(f"📝 Augmented instructions with {len(recent_insights)} learned rules")

        return augmented

    def _format_insights_as_rules(self, insights: List[Dict[str, Any]]) -> str:
        """
        Format insights as numbered rules for the prompt.

        Returns:
            Formatted string with all rules
        """
        rules_header = "LEARNED RULES (apply these when planning):"
        rules_lines = [rules_header]

        for i, insight in enumerate(insights, 1):
            rule_text = insight.get('text', '')
            if rule_text:
                rules_lines.append(f"{i}. {rule_text}")

        return "\n".join(rules_lines)

    def add_insights(self, new_insights: List[Any], save: bool = True):
        """
        Add new insights to the collection.

        Args:
            new_insights: List of Insight objects or dicts
            save: Whether to save to file immediately
        """
        # Convert Insight objects to dicts if needed
        insights_dicts = []
        for insight in new_insights:
            if hasattr(insight, '__dict__'):
                # It's an Insight object with dataclass
                try:
                    from dataclasses import asdict
                    insights_dicts.append(asdict(insight))
                except:
                    insights_dicts.append(insight.__dict__)
            else:
                # Already a dict
                insights_dicts.append(insight)

        self.insights.extend(insights_dicts)

        logger.info(f"Added {len(new_insights)} new insights (total: {len(self.insights)})")

        if save:
            self.save_insights()

    def save_insights(self):
        """Save current insights to JSON file."""
        from datetime import datetime

        insights_file = Path(self.insights_path)
        insights_file.parent.mkdir(parents=True, exist_ok=True)

        data = {
            "insights": self.insights,
            "metadata": {
                "total_insights": len(self.insights),
                "last_updated": datetime.now().isoformat(),
            }
        }

        with open(insights_file, 'w') as f:
            json.dump(data, f, indent=2)

        logger.info(f"💾 Saved {len(self.insights)} insights to {self.insights_path}")

    def clear_insights(self):
        """Clear all insights (useful for testing)."""
        self.insights = []
        logger.info("Cleared all insights")

    def get_insights_count(self) -> int:
        """Get number of accumulated insights."""
        return len(self.insights)

    def prune_ineffective_insights(
        self,
        validation_scores: Dict[str, float],
        threshold: float = 0.0
    ):
        """
        Remove insights that don't improve performance.

        Args:
            validation_scores: Dict mapping insight_id to score delta
            threshold: Minimum score delta to keep an insight

        This would be used after running validation to remove rules that don't help.
        For now, this is a placeholder for future optimization.
        """
        # TODO: Implement pruning based on validation results
        # For now, we keep all insights
        logger.info("Pruning not yet implemented - keeping all insights")
        pass

    def get_insights_summary(self) -> str:
        """
        Get a summary of accumulated insights.

        Returns:
            Human-readable summary
        """
        if not self.insights:
            return "No insights accumulated yet."

        summary_lines = [
            f"Total Insights: {len(self.insights)}",
            "",
            "Recent Insights:"
        ]

        # Show last 5 insights
        recent = self.insights[-5:] if len(self.insights) > 5 else self.insights

        for i, insight in enumerate(recent, 1):
            task_idx = insight.get('task_index', '?')
            text = insight.get('text', '')[:100]  # Truncate
            summary_lines.append(f"  {i}. [Task {task_idx}] {text}...")

        return "\n".join(summary_lines)
