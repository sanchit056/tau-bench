"""
Insights Extractor for Distillation

Uses an LLM to analyze trajectory deltas and generate actionable rules
that will help the student agent improve.
"""

import logging
import json
import uuid
from typing import List, Dict, Any, Optional
from datetime import datetime
from dataclasses import dataclass, asdict
from litellm import completion


logger = logging.getLogger(__name__)


@dataclass
class Insight:
    """A single actionable rule extracted from a failure."""
    rule_id: str
    text: str
    task_index: int
    planning_step: int
    teacher_plan: List[str]
    student_plan: List[str]
    context: str
    created_at: str
    validation_score_delta: Optional[float] = None
    times_applied: int = 0


class InsightsExtractor:
    """
    Analyzes trajectory differences and generates actionable insights
    using an LLM.
    """

    def __init__(
        self,
        llm_model: str = "gpt-4o",
        llm_provider: str = "openai",
        temperature: float = 0.7,
    ):
        """
        Initialize the insights extractor.

        Args:
            llm_model: Model to use for insight generation (needs to be smart)
            llm_provider: Provider for the LLM
            temperature: Temperature for generation (0.7 for creativity)
        """
        self.llm_model = llm_model
        self.llm_provider = llm_provider
        self.temperature = temperature

        logger.info(f"InsightsExtractor initialized with {llm_model}")

    def extract_insights(
        self,
        comparison,  # TrajectoryComparison
        teacher_traj,  # AgentTrajectory
        student_traj,  # AgentTrajectory
        max_insights: int = 3
    ) -> List[Insight]:
        """
        Extract actionable insights from a trajectory comparison.

        Args:
            comparison: TrajectoryComparison with identified deltas
            teacher_traj: Teacher's full trajectory (for context)
            student_traj: Student's full trajectory (for context)
            max_insights: Maximum insights to generate

        Returns:
            List of Insight objects with actionable rules
        """
        if not comparison.student_failed:
            logger.info("Student succeeded - no insights needed")
            return []

        logger.info(f"Extracting insights for task {comparison.task_index}")
        logger.info(f"  Divergent steps: {comparison.num_divergent_steps}")
        logger.info(f"  First divergence: step {comparison.first_divergence_step}")

        # Get the most critical deltas to analyze
        from tau_bench.distillation.trajectory_comparator import TrajectoryComparator
        comparator = TrajectoryComparator()
        critical_deltas = comparator.get_critical_deltas(comparison, max_deltas=max_insights)

        if not critical_deltas:
            logger.warning("No critical deltas found - cannot extract insights")
            return []

        # Generate insights for each critical delta
        insights = []
        for delta in critical_deltas:
            # Build context for this delta
            context_info = self._build_context(
                delta,
                teacher_traj,
                student_traj,
                comparison
            )

            # Generate insights using LLM
            delta_insights = self._generate_insights_for_delta(
                delta,
                context_info,
                task_index=comparison.task_index
            )

            insights.extend(delta_insights)

        logger.info(f"Generated {len(insights)} insights")

        return insights[:max_insights]  # Cap at max_insights

    def _build_context(
        self,
        delta,  # PlanningDelta
        teacher_traj,  # AgentTrajectory
        student_traj,  # AgentTrajectory
        comparison  # TrajectoryComparison
    ) -> Dict[str, Any]:
        """
        Build rich context for insight generation.

        Includes:
        - User query at this step
        - Teacher's plan vs student's plan
        - Actions actually executed by each
        - Missing actions
        - Task outcome
        """
        # Get executed actions up to this step
        teacher_actions = teacher_traj.executed_actions
        student_actions = student_traj.executed_actions

        # Get missing actions from comparison
        missing_actions = comparison.action_delta.missing_actions

        context = {
            "user_query": delta.user_query,
            "step_number": delta.step_number,
            "teacher_plan": delta.teacher_plan,
            "student_plan": delta.student_plan,
            "teacher_actions": [a['name'] for a in teacher_actions],
            "student_actions": [a['name'] for a in student_actions],
            "missing_actions": [a['name'] for a in missing_actions],
            "teacher_reward": comparison.teacher_reward,
            "student_reward": comparison.student_reward,
        }

        return context

    def _generate_insights_for_delta(
        self,
        delta,  # PlanningDelta
        context: Dict[str, Any],
        task_index: int
    ) -> List[Insight]:
        """
        Generate insights for a single planning delta using LLM.

        Args:
            delta: PlanningDelta with the divergence
            context: Rich context information
            task_index: Task index for tracking

        Returns:
            List of Insight objects (1-3 insights)
        """
        # Build the prompt for the LLM
        prompt = self._build_extraction_prompt(delta, context)

        logger.debug(f"Generating insights for step {delta.step_number}")

        try:
            # Call LLM to generate insights
            response = completion(
                model=self.llm_model,
                custom_llm_provider=self.llm_provider,
                temperature=self.temperature,
                messages=[
                    {
                        "role": "system",
                        "content": "You are an expert AI trainer analyzing why a student agent failed compared to a teacher agent. Generate specific, actionable rules to help the student improve."
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ]
            )

            # Extract response
            rules_text = response.choices[0].message.content

            # Parse rules from response
            rules = self._parse_rules(rules_text)

            # Create Insight objects
            insights = []
            for rule_text in rules:
                insight = Insight(
                    rule_id=f"ins_{uuid.uuid4().hex[:8]}",
                    text=rule_text,
                    task_index=task_index,
                    planning_step=delta.step_number,
                    teacher_plan=delta.teacher_plan,
                    student_plan=delta.student_plan,
                    context=context['user_query'][:200],  # Truncate for storage
                    created_at=datetime.now().isoformat(),
                    validation_score_delta=None,
                    times_applied=0
                )
                insights.append(insight)

            logger.info(f"Generated {len(insights)} insights from LLM")

            return insights

        except Exception as e:
            logger.error(f"Failed to generate insights: {e}")
            return []

    def _build_extraction_prompt(
        self,
        delta,  # PlanningDelta
        context: Dict[str, Any]
    ) -> str:
        """
        Build the prompt for LLM to extract insights.

        This is CRITICAL - the prompt quality determines insight quality.
        """
        prompt = f"""You are analyzing why a student AI agent failed compared to a teacher agent on a customer service task.

CONTEXT:
Task: Handle customer request in a retail/e-commerce environment
User Query: "{context['user_query']}"

PLANNING STEP {context['step_number']}:

Teacher's Plan (CORRECT):
{self._format_plan(context['teacher_plan'])}

Student's Plan (INCORRECT):
{self._format_plan(context['student_plan'])}

EXECUTION RESULTS:

Teacher's Executed Actions:
{self._format_actions(context['teacher_actions'])}

Student's Executed Actions:
{self._format_actions(context['student_actions'])}

Missing Actions (student didn't execute):
{self._format_actions(context['missing_actions'])}

Final Result:
- Teacher Reward: {context['teacher_reward']} (SUCCESS)
- Student Reward: {context['student_reward']} (FAILURE)

TASK:
Generate 1-3 specific, actionable rules that would help the student generate the correct plan.

REQUIREMENTS:
1. Be SPECIFIC - reference exact command names, parameters, or patterns
2. Be PRESCRIPTIVE - use "MUST", "ALWAYS", "BEFORE" etc.
3. Focus on the ROOT CAUSE - why did the student's plan fail?
4. Make it ACTIONABLE - the student can directly apply this rule

GOOD EXAMPLES:
✅ "When user provides name and zip code, you MUST call find_user_id_by_name_zip BEFORE any order operations (return, cancel, modify)"
✅ "For return_delivered_order_items, ALWAYS call get_order_details first to retrieve the actual item_ids - never extract from user's text"
✅ "When canceling orders, extract the reason from user's message (look for: 'ordered by mistake', 'no longer needed', 'changed mind')"

BAD EXAMPLES:
❌ "Be more careful with planning" (too vague)
❌ "Think about the order of operations" (not actionable)
❌ "Consider user information" (not specific)

FORMAT YOUR RESPONSE AS:
Rule 1: [specific, actionable instruction]
Rule 2: [specific, actionable instruction]
Rule 3: [specific, actionable instruction]

Generate the rules now:"""

        return prompt

    def _format_plan(self, plan: List[str]) -> str:
        """Format a plan as a numbered list."""
        if not plan:
            return "  (empty plan)"
        return "\n".join([f"  {i+1}. {step}" for i, step in enumerate(plan)])

    def _format_actions(self, actions: List[str]) -> str:
        """Format actions as a bulleted list."""
        if not actions:
            return "  (none)"
        return "\n".join([f"  - {action}" for action in actions])

    def _parse_rules(self, llm_response: str) -> List[str]:
        """
        Parse rules from LLM response.

        Expected format:
        Rule 1: ...
        Rule 2: ...
        Rule 3: ...

        Returns:
            List of rule texts (cleaned)
        """
        rules = []

        # Split by lines
        lines = llm_response.strip().split('\n')

        for line in lines:
            line = line.strip()

            # Look for "Rule N:" pattern
            if line.lower().startswith('rule'):
                # Extract the rule text after the colon
                if ':' in line:
                    rule_text = line.split(':', 1)[1].strip()
                    if rule_text:
                        rules.append(rule_text)

        # If parsing failed, try to extract any numbered list
        if not rules:
            for line in lines:
                line = line.strip()
                # Check for numbered list (1., 2., etc.)
                if line and line[0].isdigit() and '.' in line[:3]:
                    rule_text = line.split('.', 1)[1].strip()
                    if rule_text:
                        rules.append(rule_text)

        # If still no rules, log the response for debugging
        if not rules:
            logger.warning(f"Could not parse rules from LLM response: {llm_response[:200]}")

        return rules

    def save_insights(
        self,
        insights: List[Insight],
        output_path: str
    ):
        """
        Save insights to a JSON file.

        Args:
            insights: List of insights to save
            output_path: Path to save to (e.g., "insights/rules.json")
        """
        from pathlib import Path
        import json

        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)

        # Load existing insights if file exists
        existing_insights = []
        if output_file.exists():
            with open(output_file, 'r') as f:
                data = json.load(f)
                existing_insights = data.get('insights', [])

        # Add new insights
        all_insights = existing_insights + [asdict(i) for i in insights]

        # Save back
        data = {
            "insights": all_insights,
            "metadata": {
                "total_insights": len(all_insights),
                "last_updated": datetime.now().isoformat(),
            }
        }

        with open(output_file, 'w') as f:
            json.dump(data, f, indent=2)

        logger.info(f"Saved {len(insights)} new insights to {output_path}")
        logger.info(f"Total insights now: {len(all_insights)}")
