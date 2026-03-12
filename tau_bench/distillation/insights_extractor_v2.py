"""
Insights Extractor V2 (Simplified)

Uses LLM to analyze FULL trajectories and extract insights.
The LLM does all the heavy lifting:
- Understands context divergence
- Identifies root causes
- Generates actionable rules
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
    context: str  # Brief context
    created_at: str
    validation_score_delta: Optional[float] = None
    times_applied: int = 0


class InsightsExtractor:
    """
    Analyzes full trajectories using LLM to extract insights.
    """

    def __init__(
        self,
        llm_model: str = "gpt-4o",
        llm_provider: str = "openai",
        temperature: float = 0.7,
    ):
        self.llm_model = llm_model
        self.llm_provider = llm_provider

        # GPT-5 models only support temperature=1.0
        reasoning_models = ['gpt-5', 'o1-preview', 'o1-mini', 'o1', 'o3-mini']
        is_reasoning_model = any(rm in llm_model.lower() for rm in reasoning_models)
        self.temperature = 1.0 if is_reasoning_model else temperature

        logger.info(f"InsightsExtractor V2 initialized with {llm_model}")
        if is_reasoning_model:
            logger.info(f"  Using temperature=1.0 for reasoning model")

    def extract_insights_from_trajectories(
        self,
        comparison,  # TrajectoryComparison from v2
        max_insights: int = 3
    ) -> List[Insight]:
        """
        Extract insights by having LLM analyze both full trajectories.

        The LLM will:
        1. Understand both conversation flows
        2. Identify if/where contexts diverged
        3. Find the root cause of failure
        4. Generate specific, actionable rules

        Args:
            comparison: TrajectoryComparison with both full trajectories
            max_insights: Maximum number of insights to generate

        Returns:
            List of Insight objects
        """
        if not comparison.student_failed:
            logger.info("Student succeeded - no insights needed")
            return []

        logger.info(f"Extracting insights for task {comparison.task_index}")

        # Format trajectories for LLM
        from tau_bench.distillation.trajectory_comparator_v2 import TrajectoryComparator
        comparator = TrajectoryComparator()
        formatted_trajectories = comparator.format_for_llm(comparison)

        # Build the prompt
        prompt = self._build_analysis_prompt(
            formatted_trajectories,
            max_insights
        )

        logger.debug("Sending full trajectories to LLM for analysis...")

        try:
            # Call LLM
            response = completion(
                model=self.llm_model,
                custom_llm_provider=self.llm_provider,
                temperature=self.temperature,
                messages=[
                    {
                        "role": "system",
                        "content": "You are an expert AI trainer analyzing agent failures. Your job is to understand WHY a student agent failed and generate specific, actionable rules to prevent future failures."
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ]
            )

            # Parse response
            rules_text = response.choices[0].message.content
            logger.debug(f"LLM response: {rules_text[:200]}...")

            # Extract rules
            rules = self._parse_rules(rules_text)

            # Create Insight objects
            insights = []
            for rule_text in rules[:max_insights]:
                insight = Insight(
                    rule_id=f"ins_{uuid.uuid4().hex[:8]}",
                    text=rule_text,
                    task_index=comparison.task_index,
                    context=comparison.teacher_conversation[0].user_query[:200] if comparison.teacher_conversation else "",
                    created_at=datetime.now().isoformat(),
                    validation_score_delta=None,
                    times_applied=0
                )
                insights.append(insight)

            logger.info(f"✨ Generated {len(insights)} insights from LLM analysis")

            return insights

        except Exception as e:
            logger.error(f"Failed to generate insights: {e}")
            import traceback
            traceback.print_exc()
            return []

    def _build_analysis_prompt(
        self,
        formatted_trajectories: str,
        max_insights: int
    ) -> str:
        """
        Build comprehensive prompt for LLM to analyze trajectories.

        The LLM sees:
        - Both complete conversation flows
        - All planning decisions
        - All actions executed
        - Ground truth

        And must:
        - Identify root cause
        - Generate actionable rules
        """
        prompt = f"""You are analyzing why a student AI agent failed on a customer service task while a teacher agent succeeded.

Below are the COMPLETE CONVERSATION FLOWS for both agents. Study them carefully to understand:
1. Did the conversations diverge (did users respond differently)? If so, WHY?
2. Where did the student first go wrong?
3. What is the ROOT CAUSE of the failure?
4. What specific rules would prevent this failure?

{formatted_trajectories}

================================================================================
YOUR TASK
================================================================================

Analyze the trajectories above and:

1. **Identify Context Divergence**:
   - Do the user queries match at each step?
   - If they diverge, at what step and why?
   - Was the divergence CAUSED by the student's wrong plan?

2. **Find Root Cause**:
   - Look at Step 0 (initial planning) - this is usually where things go wrong
   - What did the student plan that was incorrect?
   - What did the teacher plan that was correct?
   - What actions are MISSING from student's execution?

3. **Generate {max_insights} Specific, Actionable Rules**:
   - Rules should be PRESCRIPTIVE
   - Rules should reference SPECIFIC command names
   - Rules should prevent THIS EXACT failure from happening again
   - Focus on the ROOT CAUSE, not symptoms

GOOD RULE EXAMPLES:
✅ "When user provides name and zip code, you MUST call find_user_id_by_name_zip BEFORE any order operations (return, cancel, modify)"
✅ "For return_delivered_order_items command, ALWAYS call get_order_details first to retrieve the correct item_ids from the system"
✅ "Before executing order operations, the required sequence is: 1) get user_id, 2) get order details, 3) perform operation"

BAD RULE EXAMPLES:
❌ "Be more careful" (too vague)
❌ "Think before acting" (not actionable)
❌ "Consider all options" (not specific)

FORMAT YOUR RESPONSE:

Analysis:
[Brief analysis of what went wrong and why - 2-3 sentences focusing on root cause]

Rule 1: [Specific, prescriptive instruction]
Rule 2: [Specific, prescriptive instruction]
Rule 3: [Specific, prescriptive instruction]

Generate your analysis now:"""

        return prompt

    def _parse_rules(self, llm_response: str) -> List[str]:
        """
        Parse rules from LLM response.

        Expected format:
        Analysis: ...
        Rule 1: ...
        Rule 2: ...
        """
        rules = []

        lines = llm_response.strip().split('\n')

        for line in lines:
            line = line.strip()

            # Look for "Rule N:" pattern
            if line.lower().startswith('rule'):
                if ':' in line:
                    rule_text = line.split(':', 1)[1].strip()
                    if rule_text:
                        rules.append(rule_text)

        # Fallback: numbered list
        if not rules:
            for line in lines:
                line = line.strip()
                if line and line[0].isdigit() and '.' in line[:3]:
                    rule_text = line.split('.', 1)[1].strip()
                    if rule_text and not rule_text.lower().startswith('analysis'):
                        rules.append(rule_text)

        if not rules:
            logger.warning(f"Could not parse rules from LLM response: {llm_response[:200]}")

        return rules

    def save_insights(
        self,
        insights: List[Insight],
        output_path: str
    ):
        """Save insights to JSON file."""
        from pathlib import Path

        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)

        # Load existing
        existing_insights = []
        if output_file.exists():
            with open(output_file, 'r') as f:
                data = json.load(f)
                existing_insights = data.get('insights', [])

        # Add new
        all_insights = existing_insights + [asdict(i) for i in insights]

        # Save
        data = {
            "insights": all_insights,
            "metadata": {
                "total_insights": len(all_insights),
                "last_updated": datetime.now().isoformat(),
            }
        }

        with open(output_file, 'w') as f:
            json.dump(data, f, indent=2)

        logger.info(f"💾 Saved {len(insights)} new insights to {output_path}")
        logger.info(f"📊 Total insights now: {len(all_insights)}")
