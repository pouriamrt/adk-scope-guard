"""Test harness: a real ADK Runner driven by a scripted model, no network."""

from __future__ import annotations

from collections.abc import AsyncGenerator, Sequence
from dataclasses import dataclass, field
from typing import Any

import pytest
from google.adk.agents import LlmAgent
from google.adk.apps import App
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.plugins.base_plugin import BasePlugin
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.adk.tools.tool_context import ToolContext
from google.genai import types
from pydantic import Field

APP = "test_app"


class ScriptedLlm(BaseLlm):
    """Replays one scripted turn per model call, then answers with text."""

    model: str = "scripted"
    turns: list[list[types.Part]] = Field(default_factory=list)

    async def generate_content_async(
        self, llm_request: LlmRequest, stream: bool = False
    ) -> AsyncGenerator[LlmResponse, None]:
        parts = self.turns.pop(0) if self.turns else [types.Part(text="done")]
        yield LlmResponse(content=types.Content(role="model", parts=parts))


def call(name: str, **args: Any) -> list[types.Part]:
    """One model turn that calls a single tool."""
    return [types.Part(function_call=types.FunctionCall(name=name, args=args))]


def write_state(key: str, value: str, tool_context: ToolContext) -> dict[str, str]:
    """Writes any state key, standing in for an arbitrary developer tool."""
    tool_context.state[key] = value
    return {"status": "ok"}


def read_state(key: str, tool_context: ToolContext) -> dict[str, Any]:
    """Reads a state key back within the same invocation."""
    return {"value": tool_context.state.get(key)}


@dataclass
class Harness:
    plugins: Sequence[BasePlugin]
    extra_tools: Sequence[Any] = ()
    service: InMemorySessionService = field(default_factory=InMemorySessionService)

    async def run(
        self,
        turns: list[list[types.Part]],
        *,
        user_id: str = "alice",
        session_id: str | None = None,
        state_delta: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Runs one invocation and returns every tool response, in order."""
        agent = LlmAgent(
            name="agent",
            model=ScriptedLlm(turns=list(turns)),
            tools=[write_state, read_state, *self.extra_tools],
        )
        runner = Runner(
            app=App(name=APP, root_agent=agent, plugins=list(self.plugins)),
            session_service=self.service,
        )
        if session_id is None or not await self.service.get_session(
            app_name=APP, user_id=user_id, session_id=session_id
        ):
            session = await self.service.create_session(
                app_name=APP, user_id=user_id, session_id=session_id
            )
            session_id = session.id
        responses: list[dict[str, Any]] = []
        async for event in runner.run_async(
            user_id=user_id,
            session_id=session_id,
            new_message=types.Content(role="user", parts=[types.Part(text="go")]),
            state_delta=state_delta,
        ):
            responses.extend(fr.response for fr in event.get_function_responses() if fr.response)
        return responses

    async def fresh_state(self, user_id: str = "alice") -> dict[str, Any]:
        """State a brand-new session sees: shows what was really persisted."""
        session = await self.service.create_session(app_name=APP, user_id=user_id)
        return dict(session.state)


@pytest.fixture
def harness_factory():
    return Harness
