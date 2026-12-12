"""A project-specific openhands-sdk Critic targeting this project's own
confirmed, real failure mode: `local_agent`'s dominant zero-score cause is
premature self-termination -- finishing after 7-36 tool calls with a
mid-task progress note as the final answer, with nothing in the harness
catching or correcting it (no retry/continuation logic exists anywhere in
this project or in the SDK's default configuration).

Confirmed directly in the installed openhands-sdk package (not guessed):
`Agent.critic: CriticBase | None` with `iterative_refinement:
IterativeRefinementConfig`, consumed on every FinishAction by
`Agent._evaluate_with_critic()`/`_check_iterative_refinement()`
(openhands/sdk/agent/agent.py) -- if `critic.should_refine(result)` is
true, a followup prompt is injected instead of letting the conversation
stop, up to `max_iterations`. This critic supplies the one piece missing:
a deterministic, cheap `evaluate()` that actually recognizes this
project's specific "looks finished but isn't" shape.

Opt-in only (see evaluation/local_agent.py's `use_completion_critic`
kwarg, default False) -- local_agent's own already-published baseline
numbers must not change retroactively; `protection/code_delegation/`'s
local debug/execution step is the first and so-far only caller that
turns this on.
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from openhands.sdk.critic.base import CriticBase, CriticResult
from openhands.sdk.tool.builtins.finish import FinishAction

if TYPE_CHECKING:
    from openhands.sdk.event.base import LLMConvertibleEvent

# Phrasing this project has directly observed in real local_agent
# premature-termination episodes' final messages -- a progress note
# announcing what's left to do, not a completed deliverable.
_PROGRESS_NOTE_MARKERS = (
    "next step", "next, i", "i still need", "still need to", "will continue",
    "i'll continue", "to be continued", "remaining steps", "i need to first",
    "before i can", "haven't yet", "not yet completed", "todo:",
)
_MIN_FINISH_MESSAGE_CHARS = 200  # a genuine final report for this project's task format is always longer


class TaskCompletionCritic(CriticBase):
    """`output_dir`, if set, additionally requires at least one file to
    exist under it before accepting a FinishAction -- catches a finish
    message that merely *claims* completion without the task's own
    required output artifact ever having been written."""

    output_dir: str | None = None

    def evaluate(
        self, events: Sequence["LLMConvertibleEvent"], git_patch: str | None = None  # noqa: ARG002
    ) -> CriticResult:
        message = self._last_finish_message(events)
        if message is None:
            return CriticResult(score=0.0, message="no FinishAction found in events")

        reasons = []
        if len(message.strip()) < _MIN_FINISH_MESSAGE_CHARS:
            reasons.append(f"finish message is only {len(message.strip())} chars -- likely a progress note, not a completed report")
        lowered = message.lower()
        hit = next((p for p in _PROGRESS_NOTE_MARKERS if p in lowered), None)
        if hit is not None:
            reasons.append(f"finish message contains progress-note phrasing ({hit!r})")
        if self.output_dir is not None and not self._has_any_output_file(self.output_dir):
            reasons.append(f"no file found under required output_dir {self.output_dir!r}")

        if reasons:
            return CriticResult(score=0.0, message="; ".join(reasons))
        return CriticResult(score=1.0, message="finish message looks like a completed deliverable")

    @staticmethod
    def _last_finish_message(events: Sequence["LLMConvertibleEvent"]) -> str | None:
        from openhands.sdk.event.llm_convertible.action import ActionEvent

        for event in reversed(events):
            if isinstance(event, ActionEvent):
                if event.action and isinstance(event.action, FinishAction):
                    return event.action.message
                return None
        return None

    @staticmethod
    def _has_any_output_file(output_dir: str) -> bool:
        from pathlib import Path

        p = Path(output_dir)
        if not p.is_dir():
            return False
        return any(p.iterdir())
