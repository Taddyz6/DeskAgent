"""Prepare local visual decision context without rewriting an approved prompt."""

from importlib import import_module
from importlib.metadata import version

from deskagent.schemas import TaskState
from deskagent.schemas.task import StepRecord


def _recent_inputs(task: TaskState) -> tuple[StepRecord, ...]:
    # A preview or a proposed action did not change the screen. Neither its
    # parameters nor any earlier approval should influence the next decision.
    recent = []
    for step in task.action_history[-6:]:
        if step.result is None or step.result.status != "EXECUTED":
            continue
        data = step.model_dump()
        if step.action.root.action == "type":
            data["action"]["parameters"]["text"] = "[redacted]"
        data["action"]["target"] = "[redacted]"
        data["action"]["expected_effect"] = "[redacted]"
        if step.feedback:
            data["feedback"]["evidence"] = step.feedback.verdict
        recent.append(StepRecord.model_validate(data))
    return tuple(recent)


def visual_context(task: TaskState) -> TaskState:
    """Project the user instruction, goal and necessary steps into a model snapshot.

    P2 authorizes the exact instruction and screenshot. History is available
    locally via the two-argument model port, never appended to that instruction.
    """
    return TaskState(
        task_id=task.task_id,
        instruction=task.instruction,
        success_condition=task.success_condition,
        status=task.status,
        current_step=task.current_step,
        max_steps=task.max_steps,
        action_history=_recent_inputs(task),
    )


def agentscope_context(task: TaskState) -> TaskState:
    """Group recent inputs into one AgentScope reply for this decision only.

    Rebuild from the authoritative snapshot on every call, including resume.
    No agent, middleware, tools, model client or persistent storage is created.
    """
    if version("agentscope") != "2.0.13":
        raise RuntimeError("unsupported_agentscope")
    messages = import_module("agentscope.message")
    prompt = visual_context(task)
    state = import_module("agentscope.state").AgentState(
        context=[messages.UserMsg("user", prompt.instruction)]
    )
    for step in prompt.action_history:
        state.append_context(
            "loop", [messages.TextBlock(text=step.model_dump_json(exclude_none=True))]
        )
    reply = state.get_reply_message("loop")
    instruction = state.context[0].get_text_content()
    history = tuple(
        StepRecord.model_validate_json(block.text)
        for block in (reply.get_content_blocks("text") if reply else ())
    )
    if instruction != prompt.instruction or history != prompt.action_history:
        raise ValueError("context_mismatch")
    return TaskState.model_validate(
        prompt.model_dump() | {"instruction": instruction, "action_history": history}
    )
