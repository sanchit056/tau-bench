"""
Optimize FastWorkflow planner by making ChatSession a dspy.Module.

This approach:
1. Make ChatSession a dspy.Module
2. Planner becomes an optimizable child module
3. forward() executes the actual workflow
4. GEPA optimizes the planner while seeing full execution context

This is superior because the planner is optimized IN CONTEXT of the full workflow.
"""

import sys
import dspy
import os
import json
import fastworkflow
from pathlib import Path
from typing import List, Dict, Any
from dotenv import dotenv_values
from datetime import datetime

# Add paths
sys.path.insert(0, str(Path(__file__).parent))

from tau_bench.envs import get_env
from tau_bench.envs.retail.tasks_train import TASKS_TRAIN


class TaskPlannerSignature(dspy.Signature):
    """
    Carefully review the user_query and generate a next steps sequence based only on available commands.
    Walk the graph of commands based on the 'available_from' hints to build the most appropriate command sequence.
    Avoid specifying 'ask user' because 9 times out of 10, you can find the information via available commands.
    """
    user_query: str = dspy.InputField()
    available_commands: str = dspy.InputField()
    next_steps: List[str] = dspy.OutputField(desc="task descriptions as short sentences")


class TaskPlannerWithTrajectoryAndAgentInputsSignature(dspy.Signature):
    """
    Carefully review agent inputs, agent trajectory and user response and generate a next steps sequence based only on available commands.
    Walk the graph of commands based on the 'available_from' hints to build the most appropriate command sequence.
    Avoid specifying 'ask user' because 9 times out of 10, you can find the information via available commands.
    """
    agent_inputs: dict = dspy.InputField()
    agent_trajectory: dict = dspy.InputField()
    user_response: str = dspy.InputField()
    available_commands: str = dspy.InputField()
    next_steps: List[str] = dspy.OutputField(desc="task descriptions as short sentences")


class OptimizableChatSession(dspy.Module):
    """
    Optimizable wrapper around FastWorkflow's ChatSession.

    Key innovation: The planner is a DSPy module that can be optimized by GEPA
    while seeing the full workflow execution context.
    """

    # Class-level shared trace storage (persists across all instances created by GEPA)
    _shared_traces = []
    _trace_collection_enabled = False

    def __init__(self, workflow_path: str, env_vars: Dict[str, str]):
        super().__init__()

        self.workflow_path = workflow_path
        self.env_vars = env_vars

        self.planner_simple = dspy.ChainOfThought(TaskPlannerSignature)
        self.planner_with_trajectory = dspy.ChainOfThought(TaskPlannerWithTrajectoryAndAgentInputsSignature)

        print("✅ Created OptimizableChatSession with TWO optimizable planners")

    @property
    def collected_traces(self):
        """Access shared traces across all instances."""
        return OptimizableChatSession._shared_traces

    @classmethod
    def enable_trace_collection(cls):
        """Enable trace collection (call before GEPA optimization)."""
        cls._trace_collection_enabled = True
        cls._shared_traces = []
        print("✅ Enabled shared trace collection across all instances")

    @classmethod
    def disable_trace_collection(cls):
        """Disable trace collection (call after GEPA optimization)."""
        cls._trace_collection_enabled = False
        print("✅ Disabled trace collection")

    # def initialize_fastworkflow(self):
    #     """Initialize FastWorkflow with our env vars."""
    #     fastworkflow.init(env_vars=self.env_vars)

    #     # Create the actual FastWorkflow ChatSession
    #     self.fastworkflow_session = fastworkflow.ChatSession(run_as_agent=True)

    #     print("✅ Initialized FastWorkflow ChatSession")

    def monkey_patch_fastworkflow(self):
        """
        Monkey-patch FastWorkflow to use our optimizable planner.

        This intercepts calls to build_query_with_next_steps and redirects
        them to our optimizable version.
        """
        import fastworkflow.workflow_agent as workflow_agent

        # Store original function
        self.original_build_query = workflow_agent.build_query_with_next_steps

        # Create wrapper that uses our optimizable planners (both simple and trajectory-based)
        def patched_build_query(user_query, chat_session_obj, with_agent_inputs_and_trajectory=False):
            """Patched version that uses our optimizable planners."""

            # Get available commands from the workflow
            current_workflow = chat_session_obj.get_active_workflow()
            from fastworkflow.command_metadata_api import CommandMetadataAPI

            available_commands = CommandMetadataAPI.get_command_display_text(
                subject_workflow_path=current_workflow.folderpath,
                cme_workflow_path=fastworkflow.get_internal_workflow_path("command_metadata_extraction"),
                active_context_name=current_workflow.current_command_context_name,
            )

            # Use the appropriate optimizable planner based on context
            if with_agent_inputs_and_trajectory:
                # Use trajectory-aware planner
                workflow_tool_agent = chat_session_obj.workflow_tool_agent
                prediction = self.planner_with_trajectory(
                    agent_inputs=workflow_tool_agent.inputs,
                    agent_trajectory=workflow_tool_agent.current_trajectory,
                    user_response=user_query,
                    available_commands=available_commands
                )
            else:
                # Use simple planner
                prediction = self.planner_simple(
                    user_query=user_query,
                    available_commands=available_commands
                )

            if not prediction.next_steps:
                return user_query

            steps_list = '\n'.join([
                f'{i + 1}. {task}'
                for i, task in enumerate(prediction.next_steps)
            ])

            user_query_and_next_steps = (
                f"{user_query}\n\n"
                f"Execute these next steps:\n"
                f"{steps_list}"
            )

            return (
                f'User Query:\n{user_query_and_next_steps}'
                if with_agent_inputs_and_trajectory else
                user_query_and_next_steps
            )

        # Replace the function in the module
        workflow_agent.build_query_with_next_steps = patched_build_query

        print("✅ Monkey-patched FastWorkflow to use optimizable planner")

    def restore_fastworkflow(self):
        """Restore original FastWorkflow function."""
        if hasattr(self, 'original_build_query'):
            import fastworkflow.workflow_agent as workflow_agent
            workflow_agent.build_query_with_next_steps = self.original_build_query
            print("✅ Restored original FastWorkflow function")

    def _to_plain_kwargs(self, params: Any) -> Dict[str, Any]:
        """Convert parameters to plain dict."""
        if params is None:
            return {}
        if isinstance(params, dict):
            return params
        # pydantic models
        import contextlib
        with contextlib.suppress(Exception):
            return params.model_dump()
        with contextlib.suppress(Exception):
            return params.dict()
        return {}

    def _drain_command_trace(
        self,
        chat_session,
        env,
        max_drain: int,
        aggregated_response_texts: List[str],
        executed_actions: List[Dict[str, Any]],
    ) -> int:
        """Drain command_trace_queue and step env for tool calls."""
        import queue
        from tau_bench.types import Action as TauAction

        processed = 0
        while processed < max_drain:
            try:
                evt = chat_session.command_trace_queue.get_nowait()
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
                    executed_actions.append({
                        "name": cmd_name,
                        "kwargs": params,
                        "response_text": response_text,
                        "success": getattr(evt, "success", None),
                    })
                    # Step env with tool
                    env.step(TauAction(name=cmd_name, kwargs=params))
        return processed

    def _drain_agent_outputs_and_respond(
        self,
        chat_session,
        env,
        max_drain: int,
        aggregated_response_texts: List[str],
        conversation_messages: List[Dict[str, str]],
    ):
        """Drain command_output_queue and respond via user simulator."""
        import queue
        from tau_bench.types import Action as TauAction, RESPOND_ACTION_NAME, RESPOND_ACTION_FIELD_NAME

        processed = 0
        done = False
        while processed < max_drain:
            try:
                out = chat_session.command_output_queue.get_nowait()
            except queue.Empty:
                break

            processed += 1

            # CommandOutput objects carry CommandResponses
            agent_texts = []
            if hasattr(out, "command_responses") and isinstance(out.command_responses, list):
                for cr in out.command_responses:
                    txt = getattr(cr, "response", None)
                    if isinstance(txt, str) and txt.strip():
                        agent_texts.append(txt.strip())
            elif isinstance(out, str) and out.strip():
                agent_texts.append(out.strip())

            if not agent_texts:
                continue

            # Record agent message
            agent_text = "\n".join(agent_texts)
            aggregated_response_texts.append(agent_text)
            conversation_messages.append({"role": "assistant", "content": agent_text})

            # Get user simulator response
            res = env.step(
                TauAction(name=RESPOND_ACTION_NAME, kwargs={RESPOND_ACTION_FIELD_NAME: agent_text})
            )

            # Feed user reply back to FastWorkflow
            user_reply = res.observation
            if isinstance(user_reply, str) and user_reply:
                chat_session.user_message_queue.put(user_reply)
                aggregated_response_texts.append(user_reply)
                conversation_messages.append({"role": "user", "content": user_reply})

            if getattr(res, "done", False):
                done = True
                break

        return processed, done

    def forward(self, task_index: int, user_query: str):
        """
        STEP 4: Execute the workflow end-to-end using the optimizable planner.

        This is called by DSPy during optimization.

        Flow:
        1. Initialize FastWorkflow
        2. Apply monkey-patch to use our optimizable planner
        3. Start the workflow with initial observation from user simulator
        4. Drain command trace AND agent outputs (with user simulator)
        5. Clean up and return results

        Returns:
            dspy.Prediction with executed_actions and conversation_messages
        """
        import time
        import contextlib
        from tau_bench.envs import get_env

        executed_actions = []
        aggregated_response_texts = []
        conversation_messages = []

        try:
            # Clear any previous workflow stack
            with contextlib.suppress(Exception):
                fastworkflow.ChatSession.clear_workflow_stack()

            # Initialize FastWorkflow
            fastworkflow.init(env_vars=self.env_vars)

            # Apply monkey-patch to use our optimizable planner
            self.monkey_patch_fastworkflow()

            # Create new chat session for this execution
            chat_session = fastworkflow.ChatSession(run_as_agent=True)

            # Initialize tau-bench environment for user simulator
            env = get_env(
                env_name="retail",
                user_strategy="llm",
                user_model="gpt-5",
                task_split="train",
                user_provider="openai"
            )

            # Reset env and get initial observation from user simulator
            reset_response = env.reset(task_index=task_index)
            initial_observation = reset_response.observation

            # Start the workflow with initial_observation
            chat_session.start_workflow(
                self.workflow_path,
                workflow_context=None,
                startup_command=initial_observation,
                startup_action=None,
                keep_alive=True,
                project_folderpath=None
            )

            # Interaction loop
            steps_taken = 0
            done = False
            idle_cycles = 0
            idle_limit = 15000  
            max_num_steps = 5000  

            for _ in range(max_num_steps):
                progressed = 0

                # 1. Drain command trace (tool executions)
                progressed += self._drain_command_trace(
                    chat_session,
                    env,
                    max_drain=200,
                    aggregated_response_texts=aggregated_response_texts,
                    executed_actions=executed_actions,
                )

                # 2. Drain agent outputs and respond with user simulator
                processed_out, out_done = self._drain_agent_outputs_and_respond(
                    chat_session,
                    env,
                    max_drain=200,
                    aggregated_response_texts=aggregated_response_texts,
                    conversation_messages=conversation_messages,
                )
                progressed += processed_out

                if out_done:
                    done = True

                steps_taken += progressed

                if progressed == 0:
                    idle_cycles += 1
                else:
                    idle_cycles = 0

                if done or idle_cycles >= idle_limit:
                    break

                # Give agent time to process
                time.sleep(0.15)

            # Clean up
            self.restore_fastworkflow()

            # Collect trace during optimization (to avoid re-running later)
            # Use class-level shared storage so traces persist across GEPA's instance copies
            if OptimizableChatSession._trace_collection_enabled:
                trace = {
                    "task_index": task_index,
                    "user_query": user_query,
                    "initial_observation": initial_observation,
                    "conversation": conversation_messages,
                    "executed_actions": executed_actions,
                }
                OptimizableChatSession._shared_traces.append(trace)
                print(f"📝 Collected trace for task {task_index}. Total shared traces: {len(OptimizableChatSession._shared_traces)}")

            return dspy.Prediction(
                executed_actions=executed_actions,
                conversation_messages=conversation_messages
            )

        except Exception as e:
            # Restore on error
            self.restore_fastworkflow()
            print(f"Error in forward(): {e}")
            import traceback
            traceback.print_exc()
            return dspy.Prediction(
                executed_actions=[],
                conversation_messages=[]
            )


def normalize_kwargs(kwargs: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize kwargs for comparison."""
    normalized = {}
    for k, v in kwargs.items():
        if isinstance(v, list):
            normalized[k] = sorted(v) if all(isinstance(x, str) for x in v) else v
        else:
            normalized[k] = v
    return normalized


def actions_match(exec_action: Dict, gt_action: Any) -> bool:
    """Check if an executed action matches a ground truth action."""
    gt_name = gt_action.name if hasattr(gt_action, 'name') else gt_action['name']
    gt_kwargs_raw = gt_action.kwargs if hasattr(gt_action, 'kwargs') else gt_action.get('kwargs', {})

    if exec_action['name'] != gt_name:
        return False

    exec_kwargs = normalize_kwargs(exec_action.get('kwargs', {}))
    gt_kwargs = normalize_kwargs(gt_kwargs_raw if gt_kwargs_raw else {})

    for key, value in gt_kwargs.items():
        if key not in exec_kwargs or exec_kwargs[key] != value:
            return False

    return True


def calculate_action_match_score(executed_actions: List[Dict[str, Any]],
                                 ground_truth_actions: List[Any]) -> float:
    """Score = 1.0 if ALL ground truth actions found in executed actions."""
    if not ground_truth_actions:
        return 1.0
    if not executed_actions:
        return 0.0

    gt_found = [False] * len(ground_truth_actions)

    for i, gt_action in enumerate(ground_truth_actions):
        for exec_action in executed_actions:
            if actions_match(exec_action, gt_action):
                gt_found[i] = True
                break

    return 1.0 if all(gt_found) else 0.0


def generate_improvement_feedback(executed_actions: List[Dict[str, Any]],
                                  ground_truth_actions: List[Any]) -> str:
    """
    Generate detailed feedback for GEPA optimization.

    We provide feedback on MISSING required actions.
    """
    feedback_parts = []

    # Find missing required actions
    missing_actions = []
    for gt_action in ground_truth_actions:
        gt_name = gt_action.name if hasattr(gt_action, 'name') else gt_action['name']
        gt_kwargs = gt_action.kwargs if hasattr(gt_action, 'kwargs') else gt_action.get('kwargs', {})

        found = False
        for exec_action in executed_actions:
            if actions_match(exec_action, gt_action):
                found = True
                break

        if not found:
            missing_actions.append((gt_name, gt_kwargs))

    # Build feedback focused on missing actions only
    if missing_actions:
        feedback_parts.append("❌ Missing required actions:")
        for action_name, kwargs in missing_actions:
            param_items = list(kwargs.items())
            if param_items:
                key_params = ", ".join([f"{k}={v}" for k, v in param_items])
                feedback_parts.append(f"  • {action_name}({key_params})")
            else:
                feedback_parts.append(f"  • {action_name}()")

        feedback_parts.append("\n💡 To improve: Make sure your plan includes steps to execute the missing actions when a user request is like this.")
        feedback_parts.append("   It's OK to execute prerequisite actions (find_user_id, get_order_details, etc.)")
        feedback_parts.append("   to gather information needed for the final action.")

    if not feedback_parts:
        return "✅ Perfect! All required actions executed successfully."

    return "\n".join(feedback_parts)


def metric_with_feedback(example, prediction, trace=None, pred_name=None, pred_trace=None):
    """
    STEP 5: Metric function with feedback for GEPA optimization.

    IMPORTANT: This metric checks if all REQUIRED actions from ground_truth are executed.
    - Score = 1.0 if ALL ground truth actions are found in executed actions
    - Score = 0.0 if ANY ground truth action is missing

    Args:
        example: dspy.Example with task_index, user_query, ground_truth_actions
        prediction: Prediction from forward() with executed_actions
        trace: Execution trace (optional)
        pred_name: Prediction name (optional, for GEPA)
        pred_trace: Prediction trace (optional, for GEPA)

    Returns:
        dspy.Prediction with score and feedback for GEPA
    """
    executed_actions = prediction.executed_actions
    ground_truth_actions = example.ground_truth_actions

    # Calculate score (1.0 if all GT actions found, 0.0 otherwise)
    score = calculate_action_match_score(executed_actions, ground_truth_actions)

    # Generate feedback (about missing actions)
    if score == 1.0:
        feedback = "✅ Perfect! All required actions executed successfully."
    else:
        feedback = generate_improvement_feedback(executed_actions, ground_truth_actions)

    # Log progress
    task_index = getattr(example, 'task_index', 0)
    print(f"  Task {task_index}: Score={score:.2f}, "
          f"Executed={len(executed_actions)}, Required={len(ground_truth_actions)}")

    return dspy.Prediction(score=score, feedback=feedback)


def create_dataset_from_tau_tasks(num_train=5, num_val=3):
    """
    STEP 3: Create dataset from tau-bench tasks.

    Each dspy.Example contains:
    - task_index: index in TASKS_TRAIN
    - user_query: task instruction
    - ground_truth_actions: expected actions to execute

    Returns:
        (train_examples, val_examples)
    """

    train_examples = []
    for i, task in enumerate(TASKS_TRAIN[:num_train]):
        ex = dspy.Example(
            task_index=i,
            user_query=task.instruction,
            ground_truth_actions=task.actions
        ).with_inputs("task_index", "user_query")
        train_examples.append(ex)

    val_examples = []
    for i, task in enumerate(TASKS_TRAIN[num_train:num_train+num_val]):
        ex = dspy.Example(
            task_index=i + num_train,
            user_query=task.instruction,
            ground_truth_actions=task.actions
        ).with_inputs("task_index", "user_query")
        val_examples.append(ex)

    print(f"Created {len(train_examples)} training examples")
    print(f"Created {len(val_examples)} validation examples")

    return train_examples, val_examples


def save_optimization_traces(
    train_examples: List[dspy.Example],
    val_examples: List[dspy.Example],
    optimized_session: OptimizableChatSession,
    output_dir: str = "results/gepa_optimization"
):
    """
    Save agent-user conversation traces collected during optimization.

    Args:
        train_examples: Training examples
        val_examples: Validation examples
        optimized_session: Optimized session with collected_traces
        output_dir: Directory to save traces
    """
    import os
    import json
    from pathlib import Path

    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    print(f"\n💾 Saving optimization traces to: {output_dir}")

    # Get traces that were collected during optimization
    collected_traces = optimized_session.collected_traces

    if not collected_traces:
        print("   ⚠️  No traces were collected during optimization")
        return []

    print(f"   Found {len(collected_traces)} traces collected during optimization")

    # Create task_index to example mapping for ground truth
    all_examples = {}
    for example in train_examples:
        all_examples[example.task_index] = {
            "split": "train",
            "ground_truth_actions": example.ground_truth_actions
        }
    for example in val_examples:
        all_examples[example.task_index] = {
            "split": "val",
            "ground_truth_actions": example.ground_truth_actions
        }

    # Enrich traces with ground truth and scores
    all_traces = []
    for trace in collected_traces:
        task_index = trace["task_index"]

        if task_index in all_examples:
            example_data = all_examples[task_index]
            ground_truth_actions = example_data["ground_truth_actions"]

            # Add ground truth and score to trace
            enriched_trace = {
                "split": example_data["split"],
                "task_index": task_index,
                "user_query": trace["user_query"],
                "initial_observation": trace.get("initial_observation", ""),
                "conversation": trace["conversation"],
                "executed_actions": trace["executed_actions"],
                "ground_truth_actions": [
                    {
                        "name": action.name if hasattr(action, 'name') else action['name'],
                        "kwargs": action.kwargs if hasattr(action, 'kwargs') else action.get('kwargs', {})
                    }
                    for action in ground_truth_actions
                ],
                "score": calculate_action_match_score(
                    trace["executed_actions"],
                    ground_truth_actions
                )
            }
            all_traces.append(enriched_trace)

    # Save all traces in a single well-formatted JSON file
    all_traces_file = output_path / "all_traces.json"
    with open(all_traces_file, 'w') as f:
        json.dump(all_traces, f, indent=2)

    print(f"   ✅ Saved {len(all_traces)} traces to: {all_traces_file}")

    # Save summary statistics
    summary = {
        "timestamp": datetime.now().isoformat(),
        "num_train_examples": len(train_examples),
        "num_val_examples": len(val_examples),
        "num_collected_traces": len(all_traces),
        "train_scores": [t["score"] for t in all_traces if t["split"] == "train"],
        "val_scores": [t["score"] for t in all_traces if t["split"] == "val"],
    }

    if summary["train_scores"]:
        summary["train_avg_score"] = sum(summary["train_scores"]) / len(summary["train_scores"])
    if summary["val_scores"]:
        summary["val_avg_score"] = sum(summary["val_scores"]) / len(summary["val_scores"])

    summary_file = output_path / "summary.json"
    with open(summary_file, 'w') as f:
        json.dump(summary, f, indent=2)

    print(f"   ✅ Saved summary to: {summary_file}")

    return all_traces


def run_gepa_optimization(
    optimizable_session: OptimizableChatSession,
    train_examples: List[dspy.Example],
    val_examples: List[dspy.Example],
    max_full_evals: int = 10,
    reflection_minibatch_size: int = 3,
    reflection_LM = None,
    api_key_reflection = None
):
    """
    STEP 6: Run GEPA optimization on the planner.

    Args:
        optimizable_session: The OptimizableChatSession to optimize
        train_examples: Training dataset
        val_examples: Validation dataset
        max_full_evals: Maximum number of full evaluations on the trainset
        reflection_minibatch_size: Number of examples to use for reflection/feedback

    Returns:
        Optimized OptimizableChatSession
    """
    from dspy.teleprompt import GEPA

    print("\n" + "=" * 80)
    print("Running GEPA Optimization")
    print("=" * 80)

    print(f"\n📋 GEPA Configuration:")
    print(f"  Training examples: {len(train_examples)}")
    print(f"  Validation examples: {len(val_examples)}")
    print(f"  Max full evals: {max_full_evals}")
    print(f"  Reflection minibatch size: {reflection_minibatch_size}")

    gepa = GEPA(
        metric=metric_with_feedback,
        # auto = "light",
        num_threads=1,
        max_full_evals=max_full_evals,
        reflection_minibatch_size=reflection_minibatch_size,  # Examples per reflection
        track_stats=True,
        reflection_lm=dspy.LM(model=reflection_LM, temperature=1.0, max_tokens=32000, api_key=api_key_reflection)
    )

    # Run optimization
    optimized_session = gepa.compile(
        student=optimizable_session,
        trainset=train_examples,
        valset=val_examples
    )

    print("\n✅ GEPA optimization complete!")

    return optimized_session


def save_optimized_planner(optimized_session: OptimizableChatSession, output_path: str):
    """
    STEP 7: Extract and save the optimized planner instructions from BOTH planners.

    Args:
        optimized_session: The optimized OptimizableChatSession
        output_path: Path to save the optimized instructions
    """
    print("\n" + "=" * 80)
    print("Extracting Optimized Planner Instructions")
    print("=" * 80)

    try:
        # Get BOTH optimized planner modules (each is a ChainOfThought)
        planner_simple = optimized_session.planner_simple
        planner_with_trajectory = optimized_session.planner_with_trajectory

        # Extract instructions from both planners
        simple_instructions = planner_simple.predict.signature.instructions
        trajectory_instructions = planner_with_trajectory.predict.signature.instructions

        print("\n📋 Simple Planner Instructions:")
        print(simple_instructions)
        print("\n📋 Trajectory-aware Planner Instructions:")
        print(trajectory_instructions)

        with open(output_path, 'w') as f:
            f.write(f"# Optimized Planner Instructions for FastWorkflow\n")
            f.write(f"# Generated: {datetime.now().isoformat()}\n")
            f.write(f"# Optimized using GEPA on tau-bench retail tasks\n\n")

            f.write("=" * 80 + "\n")
            f.write("SIMPLE PLANNER (TaskPlannerSignature)\n")
            f.write("=" * 80 + "\n\n")
            f.write(f"{simple_instructions}\n\n")

            f.write("=" * 80 + "\n")
            f.write("TRAJECTORY-AWARE PLANNER (TaskPlannerWithTrajectoryAndAgentInputsSignature)\n")
            f.write("=" * 80 + "\n\n")
            f.write(f"{trajectory_instructions}\n")

        print(f"\n✅ Saved both optimized instructions to: {output_path}")

        # Save full model state as JSON
        model_path = "optimized_model.json"

        optimized_session.save(model_path)
        print(f"✅ Saved full model state to: {model_path}")

    except Exception as e:
        print(f"⚠️  Error extracting optimized planner: {e}")
        import traceback
        traceback.print_exc()


def main():
    print("=" * 80)
    print("FastWorkflow Planner Optimization with GEPA")
    print("=" * 80)

    # Load environment variables
    env_vars = {
        **dotenv_values('examples/fastworkflow.env'),
        **dotenv_values('examples/fastworkflow.passwords.env')
    }

    if not os.getenv('OPENAI_API_KEY'):
        openai_key = env_vars.get('REFLECTION_LM') or env_vars.get('OPENAI_API_KEY')
        if openai_key:
            os.environ['OPENAI_API_KEY'] = openai_key
            print(f"✅ Set OPENAI_API_KEY from env_vars for user simulator")
        else:
            print(f"⚠️  Warning: OPENAI_API_KEY not found in env_vars or environment")
            print(f"   User simulator (gpt-5) will fail without it")

    api_key = env_vars.get('LITELLM_API_KEY_PLANNER') or os.getenv('OPENAI_API_KEY')
    model = env_vars.get('LLM_PLANNER', 'groq/openai/gpt-oss-20b')

    print(f"\nConfiguration:")
    print(f"  Planner Model: {model}")

    lm = dspy.LM(model=model, api_key=api_key, temperature=1.0, max_tokens=4000)
    dspy.configure(lm=lm)

    reflection_LM = env_vars.get('REFLECTION_LM', 'gpt-5')
    api_key_reflection = env_vars.get('LITELLM_API_KEY_REFLECTION') or os.getenv('OPENAI_API_KEY')

    workflow_path = os.path.join(os.getcwd(), "examples", "retail_workflow")

    optimizable_session = OptimizableChatSession(
        workflow_path=workflow_path,
        env_vars=env_vars
    )

    train_examples, val_examples = create_dataset_from_tau_tasks(num_train=30, num_val=10)

    if not os.getenv('OPENAI_API_KEY'):
        print("\n⚠️  Warning: OPENAI_API_KEY not set.")
        print("   Set OPENAI_API_KEY environment variable for full workflow execution.")
        print("   Optimization may not work correctly without it.")

    # Run GEPA optimization
    print("\n" + "=" * 80)
    print("Ready to run GEPA optimization!")
    print("=" * 80)

    # Enable trace collection across all instances
    OptimizableChatSession.enable_trace_collection()

    optimized_session = run_gepa_optimization(
        optimizable_session=optimizable_session,
        train_examples=train_examples,
        val_examples=val_examples,
        max_full_evals=9,
        reflection_minibatch_size=3,   
        reflection_LM=reflection_LM,
        api_key_reflection=api_key_reflection
    )

    # Disable trace collection after optimization
    OptimizableChatSession.disable_trace_collection()

    output_path = "optimized_planner_instructions.txt"
    save_optimized_planner(optimized_session, output_path)

    print("\n" + "=" * 80)
    print("Saving Optimization Traces")
    print("=" * 80)
    save_optimization_traces(
        train_examples=train_examples,
        val_examples=val_examples,
        optimized_session=optimizable_session, 
        output_dir="results/gepa_optimization"
    )

    print("\n" + "=" * 80)
    print("✅ Complete Pipeline Finished!")
    print("=" * 80)

    print("\nOutput files:")
    print(f"  📄 Optimized instructions: {output_path}")
    print(f"  📁 Conversation traces: results/gepa_optimization/")
    print(f"  📊 Summary stats: results/gepa_optimization/summary.json")


if __name__ == "__main__":
    main()
