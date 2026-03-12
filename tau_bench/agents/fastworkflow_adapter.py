# FastWorkflow Agent Adapter for Tau Bench
import contextlib
import json
import logging
import os
import time
import queue
import copy
from datetime import datetime
from typing import List, Dict, Any, Optional, Tuple
from dotenv import dotenv_values
from dataclasses import dataclass, asdict

from tau_bench.agents.base import Agent
from tau_bench.types import SolveResult, Action as TauAction, RESPOND_ACTION_NAME, RESPOND_ACTION_FIELD_NAME
from tau_bench.envs.base import Env


logger = logging.getLogger(__name__)


@dataclass
class PlanningStep:
    """Captures a single planning decision made by the agent."""
    step_number: int
    user_query: str
    conversation_history: List[Dict[str, str]]
    available_commands: Optional[str]
    generated_plan: List[str]
    timestamp: str
    context: Optional[Dict[str, Any]] = None


def _json_deepcopy(obj: Any) -> Any:
    with contextlib.suppress(Exception):
        return json.loads(json.dumps(obj))
    return copy.deepcopy(obj)


def _collect_diffs(agent: Any, gt: Any, path: str, diffs: List[Dict[str, Any]], limit: int) -> None:
    if len(diffs) >= limit:
        return
    if type(agent) != type(gt):
        diffs.append({"path": path, "agent": str(agent), "gt": str(gt)})
        return
    if isinstance(agent, dict):
        keys = set(agent.keys()) | set(gt.keys())
        for k in sorted(keys):
            if len(diffs) >= limit:
                break
            np = f"{path}.{k}" if path else str(k)
            if k not in agent:
                diffs.append({"path": np, "agent": "<missing>", "gt": str(gt[k])})
            elif k not in gt:
                diffs.append({"path": np, "agent": str(agent[k]), "gt": "<missing>"})
            else:
                _collect_diffs(agent[k], gt[k], np, diffs, limit)
        return
    if isinstance(agent, list):
        if len(agent) != len(gt):
            diffs.append({"path": path, "agent_len": len(agent), "gt_len": len(gt)})
        # Compare element-wise up to limit
        for i, (av, gv) in enumerate(zip(agent, gt)):
            if len(diffs) >= limit:
                break
            _collect_diffs(av, gv, f"{path}[{i}]" if path else f"[{i}]", diffs, limit)
        return
    if agent != gt:
        diffs.append({"path": path, "agent": str(agent), "gt": str(gt)})


def _simulate_gt_data(env: Env) -> Dict[str, Any]:
    data = env.data_load_func()
    for action in env.task.actions:
        if action.name in getattr(env, "terminate_tools", []):
            continue
        tool_cls = env.tools_map.get(action.name)
        if tool_cls is None:
            continue
        with contextlib.suppress(Exception):
            tool_cls.invoke(data=data, **action.kwargs)
    return data


class FastWorkflowAgentAdapter(Agent):
    """
    FastWorkflow agent adapter that integrates with Tau Bench.
    
    This adapter now consumes FastWorkflow's command trace queue to obtain
    executed commands (name, parameters, responses) and steps the Tau Bench env
    directly to compute rewards, so Tau Bench's run.py works as-is.

    It also drains the FastWorkflow command_output_queue to relay agent
    questions to the Tau Bench user simulator, and pushes user replies into
    fastworkflow.chat_session.user_message_queue to avoid hangs.
    """
    
    def __init__(
        self,
        tools_info: List[Dict[str, Any]],
        wiki: str,
        model: str = "mistral-small-latest",
        provider: str = "mistral",
        temperature: float = 0.0,
        use_reasoning: bool = True,
        workflow_name: str = "retail",
        capture_planning_trace: bool = False,
        augmented_planner_instructions: Optional[str] = None,
        env_var_overrides: Optional[Dict[str, str]] = None,
        generate_insights: bool = False,
        **kwargs
    ):
        self.tools_info = tools_info
        self.wiki = wiki
        self.model = model
        self.provider = provider
        self.temperature = temperature
        self.use_reasoning = use_reasoning
        self.workflow_name = workflow_name

        # Planning trace capture for distillation
        self.capture_planning_trace = capture_planning_trace
        self.planning_steps: List[PlanningStep] = []
        self.augmented_planner_instructions = augmented_planner_instructions

        # Optional env var overrides (e.g. teacher model for distillation)
        self.env_var_overrides = env_var_overrides or {}

        # Insights generation mode: enables per-message teacher/student distillation
        self.generate_insights = generate_insights

        # Find the workflow path
        self.workflow_path = self._find_workflow_path(workflow_name)

        logger.info(f"FastWorkflow adapter initialized with model {model} from {provider}")
        logger.info(f"Using {workflow_name} workflow at: {self.workflow_path}")
        if capture_planning_trace:
            logger.info("Planning trace capture ENABLED for distillation")
        if generate_insights:
            logger.info("Insights generation mode ENABLED (per-message teacher/student distillation)")
    
    def _find_workflow_path(self, workflow_name: str) -> str:
        """Find the path to the specified workflow."""
        current_dir = os.getcwd()
        workflow_path = os.path.join(current_dir, "examples", f"{workflow_name}_workflow")

        if os.path.exists(workflow_path):
            return workflow_path

        raise FileNotFoundError(
            f"Could not find {workflow_name} workflow. Expected at: {workflow_path}. "
            f"Run 'fastworkflow examples fetch {workflow_name}_workflow' to install it."
        )
    
    def _to_plain_kwargs(self, params: Any) -> Dict[str, Any]:
        """Best-effort conversion of parameters to a plain dict compatible with Tau Bench tools."""
        if params is None:
            return {}
        if isinstance(params, dict):
            return params
        # pydantic models
        with contextlib.suppress(Exception):
            return params.model_dump()
        with contextlib.suppress(Exception):
            return params.dict()
        # generic objects
        with contextlib.suppress(Exception):
            return dict(params)
        return {}

    def _build_query_with_augmented_instructions(self, user_query, chat_session_obj, with_agent_inputs_and_trajectory, workflow_agent_module):
        """
        Custom planner that uses augmented instructions from distillation.
        This replicates FastWorkflow's build_query_with_next_steps but with custom DSPy Signatures.
        """
        import dspy
        from fastworkflow.command_metadata_api import CommandMetadataAPI
        from fastworkflow import get_internal_workflow_path
        from fastworkflow.utils import dspy_utils

        # Define custom signatures with augmented instructions
        class AugmentedTaskPlannerSignature(dspy.Signature):
            __doc__ = self.augmented_planner_instructions
            user_query: str = dspy.InputField()
            available_commands: list[str] = dspy.InputField()
            next_steps: list[str] = dspy.OutputField(desc="task descriptions as short sentences")

        class AugmentedTaskPlannerWithTrajectorySignature(dspy.Signature):
            __doc__ = self.augmented_planner_instructions
            agent_inputs: dict = dspy.InputField()
            agent_trajectory: dict = dspy.InputField()
            user_response: str = dspy.InputField()
            available_commands: list[str] = dspy.InputField()
            next_steps: list[str] = dspy.OutputField(desc="task descriptions as short sentences")

        # Get available commands (same as original)
        current_workflow = chat_session_obj.get_active_workflow()
        available_commands = CommandMetadataAPI.get_command_display_text(
            subject_workflow_path=current_workflow.folderpath,
            cme_workflow_path=get_internal_workflow_path("command_metadata_extraction"),
            active_context_name=current_workflow.current_command_context_name,
        )

        # Use the planner LM
        planner_lm = dspy_utils.get_lm("LLM_PLANNER", "LITELLM_API_KEY_PLANNER")
        with dspy.context(lm=planner_lm):
            if with_agent_inputs_and_trajectory:
                workflow_tool_agent = chat_session_obj.workflow_tool_agent
                task_planner_func = dspy.ChainOfThought(AugmentedTaskPlannerWithTrajectorySignature)
                prediction = task_planner_func(
                    agent_inputs=workflow_tool_agent.inputs,
                    agent_trajectory=workflow_tool_agent.current_trajectory,
                    user_response=user_query,
                    available_commands=available_commands
                )
            else:
                task_planner_func = dspy.ChainOfThought(AugmentedTaskPlannerSignature)
                prediction = task_planner_func(
                    user_query=user_query,
                    available_commands=available_commands
                )

            if not prediction.next_steps:
                logger.info(f"📋 No plan generated for user query: {user_query}")
                return user_query

            steps_list = '\n'.join([f'{i + 1}. {task}' for i, task in enumerate(prediction.next_steps)])
            user_query_and_next_steps = f"{user_query}\n\nExecute these next steps:\n{steps_list}"

            # Log to both logger and console
            logger.info(f"📋 Generated Plan with Augmented Instructions:")
            logger.info(f"   User Query: {user_query}")
            logger.info(f"   Next Steps: {prediction.next_steps}")

            print(f"\n{'='*80}")
            print(f"📋 PLANNING WITH AUGMENTED INSTRUCTIONS")
            print(f"{'='*80}")
            print(f"User Query: {user_query}")
            print(f"\nGenerated Plan:")
            for i, step in enumerate(prediction.next_steps, 1):
                print(f"  {i}. {step}")
            print(f"{'='*80}\n")

            return user_query_and_next_steps

    def _setup_planning_hook(self, fastworkflow_module, conversation_messages: List[Dict[str, str]]):
        """
        Hook into FastWorkflow's build_query_with_next_steps to capture planning decisions.
        This monkey-patches the function to intercept and log all planning steps.
        """
        # Store reference to conversation for context
        self._conversation_ref = conversation_messages

        # Store current adapter instance globally so the wrapper can access it
        fastworkflow_module._current_adapter = self

        if not hasattr(fastworkflow_module, '_original_build_query_with_next_steps'):
            try:
                from fastworkflow import workflow_agent

                # Store the original function
                original_build_query = workflow_agent.build_query_with_next_steps
                fastworkflow_module._original_build_query_with_next_steps = original_build_query

                # Create wrapper that captures planning AND injects augmented instructions
                def wrapped_build_query(user_query, chat_session_obj, with_agent_inputs_and_trajectory=False):
                    # Get the current adapter instance (updated for each agent run)
                    current_adapter = getattr(fastworkflow_module, '_current_adapter', None)
                    if not current_adapter:
                        return original_build_query(user_query, chat_session_obj, with_agent_inputs_and_trajectory)

                    # Use augmented planner if we have augmented instructions
                    if current_adapter.augmented_planner_instructions:
                        logger.debug("✨ Using augmented planner instructions")
                        result = current_adapter._build_query_with_augmented_instructions(
                            user_query,
                            chat_session_obj,
                            with_agent_inputs_and_trajectory,
                            workflow_agent
                        )
                    else:
                        # No augmented instructions, use original planner
                        result = original_build_query(user_query, chat_session_obj, with_agent_inputs_and_trajectory)

                    # Extract the plan from the result
                    # The result format is: "user_query\n\nExecute these next steps:\n1. step1\n2. step2..."
                    plan = []
                    if "Execute these next steps:" in result:
                        steps_section = result.split("Execute these next steps:")[1]
                        for line in steps_section.strip().split('\n'):
                            if line.strip() and line.strip()[0].isdigit():
                                # Remove number prefix like "1. "
                                step = line.strip().split('. ', 1)[1] if '. ' in line else line.strip()
                                plan.append(step)

                    # Capture this planning decision
                    current_adapter._capture_planning_decision(
                        user_query=user_query,
                        plan=plan,
                        conversation_history=current_adapter._conversation_ref
                    )

                    return result

                # Replace with wrapped version
                workflow_agent.build_query_with_next_steps = wrapped_build_query

                logger.info("✅ Planning hook installed on build_query_with_next_steps")
                if self.augmented_planner_instructions:
                    logger.info("✨ Augmented planner instructions will be used")
            except Exception as e:
                logger.warning(f"Could not install planning hook: {e}")

    def _capture_planning_decision(
        self,
        user_query: str,
        plan: List[str],
        conversation_history: List[Dict[str, str]]
    ):
        """Record a planning decision."""
        if not self.capture_planning_trace:
            return

        planning_step = PlanningStep(
            step_number=len(self.planning_steps),
            user_query=user_query,
            conversation_history=conversation_history.copy() if conversation_history else [],
            available_commands=None,  # Can be added if needed
            generated_plan=plan.copy() if isinstance(plan, list) else [],
            timestamp=datetime.now().isoformat(),
            context={}
        )

        self.planning_steps.append(planning_step)
        logger.debug(f"📝 Captured planning step {len(self.planning_steps)}: {plan}")
    
    def _drain_command_trace(
        self,
        fastworkflow,
        env: Env,
        max_drain: int,
        aggregated_response_texts: List[str],
        actions_executed: List[Dict[str, Any]],
    ) -> int:
        """Drain the command_trace_queue; step env for tool calls; collect texts.
        Returns number of items processed.
        """
        processed = 0
        while processed < max_drain:
            try:
                evt = fastworkflow.chat_session.command_trace_queue.get_nowait()
            except queue.Empty:
                break

            processed += 1

            is_agent_to_workflow = (
                getattr(evt, "direction", None)
                == getattr(fastworkflow, "CommandTraceEventDirection", None).AGENT_TO_WORKFLOW
                if hasattr(fastworkflow, "CommandTraceEventDirection")
                else False
            )

            if not is_agent_to_workflow:
                cmd_name = getattr(evt, "command_name", None)
                params = self._to_plain_kwargs(getattr(evt, "parameters", None))
                response_text = getattr(evt, "response_text", None)

                if isinstance(response_text, str) and len(response_text) > 0:
                    aggregated_response_texts.append(response_text)

                if isinstance(cmd_name, str) and len(cmd_name) > 0:
                    actions_executed.append({
                        "name": cmd_name,
                        "kwargs": params,
                        "response_text": response_text,
                        "success": getattr(evt, "success", None),
                    })
                    # Step Tau Bench env with tool
                    env.step(TauAction(name=cmd_name, kwargs=params))
        return processed

    def _drain_and_discard_trace(self, fastworkflow, max_drain: int = 200) -> int:
        """Drain command_trace_queue without stepping the env.

        Used in distillation mode where both teacher and student commands are
        mixed in the queue and we cannot meaningfully step the tau-bench env.
        """
        processed = 0
        while processed < max_drain:
            try:
                fastworkflow.chat_session.command_trace_queue.get_nowait()
            except queue.Empty:
                break
            processed += 1
        return processed

    def _drain_agent_outputs_and_respond(
        self,
        fastworkflow,
        env: Env,
        max_drain: int,
        aggregated_response_texts: List[str],
        conversation_messages: List[Dict[str, str]],
    ) -> Tuple[int, bool, Optional[Any]]:
        """Drain FastWorkflow's command_output_queue.
        For each agent output (question), generate a user reply via env.user and
        feed it back through user_message_queue. Returns (processed_count, done, final_response).
        final_response contains the EnvResponse when done=True (includes reward).
        """
        processed = 0
        done = False
        final_response = None
        while processed < max_drain:
            try:
                out = fastworkflow.chat_session.command_output_queue.get_nowait()
            except queue.Empty:
                break

            processed += 1

            # CommandOutput objects carry one or more CommandResponses
            agent_texts: List[str] = []
            if hasattr(out, "command_responses") and isinstance(out.command_responses, list):
                for cr in out.command_responses:
                    txt = getattr(cr, "response", None)
                    if isinstance(txt, str) and txt.strip():
                        agent_texts.append(txt.strip())
            elif isinstance(out, str) and out.strip():
                agent_texts.append(out.strip())

            if not agent_texts:
                continue

            # Stitch and record
            agent_text = "\n".join(agent_texts)
            aggregated_response_texts.append(agent_text)
            conversation_messages.append({"role": "assistant", "content": agent_text})

            # Let Tau Bench user simulator respond
            res = env.step(
                TauAction(name=RESPOND_ACTION_NAME, kwargs={RESPOND_ACTION_FIELD_NAME: agent_text})
            )
            # Feed user's reply back to FastWorkflow
            user_reply = res.observation
            if isinstance(user_reply, str) and user_reply:
                fastworkflow.chat_session.user_message_queue.put(user_reply)
                aggregated_response_texts.append(user_reply)
                conversation_messages.append({"role": "user", "content": user_reply})
            if getattr(res, "done", False):
                done = True
                final_response = res
                break
        return processed, done, final_response

    def solve(
        self,
        env: Env,
        task_index: Optional[int] = None,
        max_num_steps: int = 15000
    ) -> SolveResult:
        """
        Solve a task using FastWorkflow's agent, consuming the command trace and outputs to step the Tau Bench env and user.
        """
        if task_index in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]:
            logger.info(f"⏭️  Skipping task {task_index} (already completed)")
            return SolveResult(
                reward=0.0,
                messages=[{"role": "system", "content": f"Task {task_index} skipped (already completed)"}],
                info={"task_index": task_index, "skipped": True},
            )

        try:
            # Load environment variables like CLI
            env_vars = {
                **dotenv_values('examples/fastworkflow.env'),
                **dotenv_values('examples/fastworkflow.passwords.env'),
                **self.env_var_overrides,
            }

            # Set AWS credentials in os.environ for boto3 (used by LiteLLM for Bedrock)
            # boto3 looks for these in os.environ, not in the env_vars dict
            for key in ['AWS_ACCESS_KEY_ID', 'AWS_SECRET_ACCESS_KEY', 'AWS_REGION_NAME']:
                if key in env_vars:
                    os.environ[key] = env_vars[key]
                    logger.info(f"Set {key} in os.environ for Bedrock authentication")

            # Override with the specific model we want to use for this agent run
            # This allows distillation to use different models (teacher vs student)
            # Only add provider prefix if model doesn't already contain it
            # if "/" in self.model:
            #     # Model already has provider prefix (e.g., "openrouter/mistralai/mistral-7b")
            #     model_string = self.model
            # elif self.provider != "openai":
            #     # Add provider prefix for non-OpenAI models
            #     model_string = f"{self.provider}/{self.model}"
            # else:
            #     # OpenAI models don't need prefix
            #     model_string = self.model

            # # Override models based on provider
            # env_vars['LLM_PLANNER'] = model_string

            # if self.provider == "openai":
            #     # For teacher (OpenAI): Use mistral-small-latest for support tasks
            #     env_vars['LLM_AGENT'] = 'mistral/mistral-small-latest'
            #     env_vars['LLM_PARAM_EXTRACTION'] = 'mistral/mistral-small-latest'
            #     env_vars['LLM_RESPONSE_GEN'] = 'mistral/mistral-small-latest'

            #     # Use OpenAI API key for planner only
            #     openai_key = os.environ.get("OPENAI_API_KEY", "")
            #     if openai_key:
            #         env_vars['LITELLM_API_KEY_PLANNER'] = openai_key

            #     # Use Mistral API key for support tasks
            #     mistral_key = "r4Er11cyh3Y0afRXtjav2qmigfJckEIZ"
            #     if mistral_key:
            #         env_vars['LITELLM_API_KEY_AGENT'] = mistral_key
            #         env_vars['LITELLM_API_KEY_PARAM_EXTRACTION'] = mistral_key
            #         env_vars['LITELLM_API_KEY_RESPONSE_GEN'] = mistral_key
            #         logger.info("🔑 Using Mistral API key for support tasks")
            #     else:
            #         logger.warning("⚠️  MISTRAL_API_KEY not found in environment, support tasks may fail")

            #     logger.info(f"🔄 Teacher config - Planner: {model_string}, Support: mistral-small-latest")
            # else:
            #     # For student (non-OpenAI): Use the same model for everything
            #     env_vars['LLM_AGENT'] = model_string
            #     env_vars['LLM_PARAM_EXTRACTION'] = model_string
            #     env_vars['LLM_RESPONSE_GEN'] = model_string

            #     # Use provider's API keys from passwords.env (already loaded)
            #     logger.info(f"🔄 Student config - All models: {model_string}")

            # Initialize FastWorkflow
            import fastworkflow
            fastworkflow.init(env_vars=env_vars)
            logger.info("✅ FastWorkflow initialized")

            # Patch dspy_utils.get_lm to handle reasoning models (gpt-5, o1, etc.)
            from fastworkflow.utils import dspy_utils
            original_get_lm = dspy_utils.get_lm

            def patched_get_lm(model_env_var: str, api_key_env_var=None, **kwargs):
                """Patched version that adds required params for reasoning models."""
                model = fastworkflow.get_env_var(model_env_var)

                # Detect reasoning models that require special parameters
                reasoning_models = ['gpt-5', 'o1-preview', 'o1-mini', 'o1', 'o3-mini']
                is_reasoning_model = any(rm in model.lower() for rm in reasoning_models) if model else False

                if is_reasoning_model:
                    # Add required parameters for reasoning models
                    kwargs.setdefault('temperature', 1.0)
                    kwargs.setdefault('max_tokens', 16000)
                    logger.info(f"🧠 Detected reasoning model {model}, using temperature=1.0, max_tokens=16000")

                return original_get_lm(model_env_var, api_key_env_var, **kwargs)

            dspy_utils.get_lm = patched_get_lm
            logger.info("✅ Patched dspy_utils.get_lm for reasoning models")

            # Clear any lingering workflow stack from prior runs (process-wide)
            with contextlib.suppress(Exception):
                fastworkflow.ChatSession.clear_workflow_stack()

            # CRITICAL: Stop any existing chat session to prevent parallel execution
            # and state leakage between tasks during distillation
            # if hasattr(fastworkflow, 'chat_session') and fastworkflow.chat_session:
            #     try:
            #         logger.info("🛑 Stopping previous ChatSession to prevent parallel execution...")
            #         old_session = fastworkflow.chat_session

            #         # Stop the workflow and worker thread
            #         if hasattr(fastworkflow, 'SessionStatus'):
            #             old_session._status = fastworkflow.SessionStatus.STOPPED

            #         # Clear all queues to unblock any waiting threads
            #         for queue_name in ['user_message_queue', 'command_output_queue', 'command_trace_queue']:
            #             if hasattr(old_session, queue_name):
            #                 q = getattr(old_session, queue_name)
            #                 with contextlib.suppress(Exception):
            #                     while not q.empty():
            #                         q.get_nowait()

            #         # Give the daemon worker thread time to exit gracefully
            #         if hasattr(old_session, '_chat_worker') and old_session._chat_worker:
            #             time.sleep(0.3)

            #         logger.info("✅ Previous ChatSession stopped and queues cleared")
            #     except Exception as e:
            #         logger.warning(f"⚠️  Error stopping previous ChatSession: {e}")

            run_as_agent = True
            fastworkflow.chat_session = fastworkflow.ChatSession(
                run_as_agent=run_as_agent,
                generate_insights=self.generate_insights,
            )
            logger.info("✅ Chat session created" + (" (insights generation ON)" if self.generate_insights else ""))

            reset_response = env.reset(task_index=task_index)
            initial_observation = reset_response.observation
            logger.info(f"🎯 Starting task {task_index} with user message: {initial_observation}")

            # Initialize tracking variables
            actions_executed: List[Dict[str, Any]] = []
            aggregated_response_texts: List[str] = []
            conversation_messages: List[Dict[str, str]] = []
            steps_taken = 0
            done = False
            final_env_response = None

            # Install planning hook if trace capture is enabled
            if self.capture_planning_trace:
                self._setup_planning_hook(fastworkflow, conversation_messages)

            fastworkflow.chat_session.start_workflow(
                self.workflow_path,
                workflow_context=None,
                startup_command=initial_observation,
                startup_action=None,
                keep_alive=True,
                project_folderpath=None
            )

            # Allow for several idle cycles to let the agent produce the first events
            idle_cycles = 0
            idle_limit = 15000  # increased patience (~22.5s at 0.15s sleep)

            # Bounded interaction loop
            for _ in range(max_num_steps):
                progressed = 0
                if self.generate_insights:
                    # In distillation mode, drain-and-discard command trace events
                    # (both teacher and student commands are mixed in the queue)
                    progressed += self._drain_and_discard_trace(fastworkflow)
                else:
                    progressed += self._drain_command_trace(
                        fastworkflow,
                        env,
                        max_drain=200,
                        aggregated_response_texts=aggregated_response_texts,
                        actions_executed=actions_executed,
                    )
                processed_out, out_done, final_response = self._drain_agent_outputs_and_respond(
                    fastworkflow,
                    env,
                    max_drain=200,
                    aggregated_response_texts=aggregated_response_texts,
                    conversation_messages=conversation_messages,
                )
                progressed += processed_out
                if out_done:
                    done = True
                    final_env_response = final_response
                steps_taken += progressed
                if progressed == 0:
                    idle_cycles += 1
                else:
                    idle_cycles = 0
                if done or idle_cycles >= idle_limit:
                    break
                # Give the agent a moment to process the user reply
                time.sleep(0.15)

            # Build messages with full conversation
            messages = [
                {"role": "system", "content": "FastWorkflow retail agent"},
                {"role": "user", "content": initial_observation},
            ]
            messages.extend(conversation_messages)

            if self.generate_insights:
                # In distillation mode, env data was not modified (tool calls
                # were not stepped through env), so reward is not meaningful.
                # Capture insight counts from the chat session instead.
                insights_count = getattr(
                    fastworkflow.chat_session, "_distillation_insights_count", 0
                )
                info: Dict[str, Any] = {
                    "task_index": task_index,
                    "steps": steps_taken,
                    "distillation_insights_extracted": insights_count,
                }
                logger.info(f"Distillation complete for task {task_index}: {insights_count} insights extracted")
                return SolveResult(reward=0.0, messages=messages, info=info)

            # --- Normal (non-distillation) reward computation ---
            # Use reward from final_env_response (already calculated during env.step when done=True)
            # This avoids double calculation and double accumulation of GT actions in env.actions
            if final_env_response:
                reward = final_env_response.reward
                reward_info_dict = {}
                if hasattr(final_env_response.info, "reward_info") and final_env_response.info.reward_info:
                    reward_res = final_env_response.info.reward_info
                    reward_info_dict = reward_res.model_dump() if hasattr(reward_res, "model_dump") else {}
            else:
                # Fallback if done wasn't triggered properly
                logger.warning("⚠️ No final_env_response available, calculating reward manually")
                reward_res = env.calculate_reward()
                reward = reward_res.reward
                reward_info_dict = reward_res.model_dump() if hasattr(reward_res, "model_dump") else {}

            info: Dict[str, Any] = {
                "task_index": task_index,
                "steps": steps_taken,
                "executed_actions": actions_executed,
                "reward_info": reward_info_dict,
            }

            if self.capture_planning_trace:
                info["planning_trace"] = [asdict(step) for step in self.planning_steps]
                logger.info(f"Captured {len(self.planning_steps)} planning steps")

            return SolveResult(reward=reward, messages=messages, info=info)

        except Exception as e:
            logger.error(f"❌ Error in FastWorkflow agent solve: {e}")
            import traceback
            traceback.print_exc()
            fallback_messages = [
                {"role": "system", "content": "FastWorkflow airline agent"},
            ]
            return SolveResult(
                reward=0.0,
                messages=fallback_messages,
                info={"error": str(e)},
            )
        finally:
            # Ensure clean shutdown of chat session after each task
            try:
                if hasattr(fastworkflow, 'chat_session') and fastworkflow.chat_session:
                    logger.debug("🧹 Cleaning up ChatSession after task completion...")
                    # Mark session as stopped
                    if hasattr(fastworkflow, 'SessionStatus'):
                        fastworkflow.chat_session._status = fastworkflow.SessionStatus.STOPPED
                    # Give background thread time to exit
                    time.sleep(0.2)
            except Exception as cleanup_error:
                logger.debug(f"Cleanup error (non-critical): {cleanup_error}")
