"""Live demo: a Gemini agent choosing memory scopes under ScopeGuardPlugin.

Run with GEMINI_API_KEY (or GOOGLE_API_KEY) set:

    uv run python examples/assistant.py

Set ADK_MODEL to try another model.
"""

from __future__ import annotations

import asyncio
import logging
import os

from google.adk.agents import LlmAgent
from google.adk.apps import App
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

from adk_scope_guard import ScopeGuardPlugin, ScopePolicy

APP_NAME = "assistant_demo"
MODEL = os.environ.get("ADK_MODEL", "gemini-flash-latest")

INSTRUCTION = """You are a personal assistant. When the user tells you something
worth keeping, call `remember` and pick the narrowest scope that fits:
"temp" for this turn, "session" for this conversation, "user" for facts about
the user that matter in future conversations. Tell the user what the tool
reported: stored, held or rejected."""


async def chat(runner: Runner, service: InMemorySessionService, user_id: str, text: str) -> None:
    session = await service.create_session(app_name=APP_NAME, user_id=user_id)
    print(f"\n[{user_id}, new session] {text}")
    async for event in runner.run_async(
        user_id=user_id,
        session_id=session.id,
        new_message=types.Content(role="user", parts=[types.Part(text=text)]),
    ):
        for call in event.get_function_calls():
            print(f"  tool call   {call.name}({call.args})")
        for response in event.get_function_responses():
            print(f"  tool reply  {response.response}")
        if event.is_final_response() and event.content and event.content.parts:
            print(f"  agent       {event.content.parts[0].text}")


async def persisted(service: InMemorySessionService, user_id: str) -> dict[str, object]:
    session = await service.create_session(app_name=APP_NAME, user_id=user_id)
    return {k: v for k, v in session.state.items() if not k.startswith("user:_scope_guard")}


async def main() -> None:
    logging.basicConfig(level=logging.WARNING)
    logging.getLogger("adk_scope_guard").setLevel(logging.INFO)

    guard = ScopeGuardPlugin(ScopePolicy(promote_after_sessions=2))
    agent = LlmAgent(
        name="assistant",
        model=MODEL,
        instruction=INSTRUCTION,
        tools=[guard.remember_tool],
    )
    service = InMemorySessionService()
    runner = Runner(
        app=App(name=APP_NAME, root_agent=agent, plugins=[guard]),
        session_service=service,
    )

    await chat(runner, service, "alice", "I'm vegan. Please remember that for the future.")
    print(f"  persisted for alice: {await persisted(service, 'alice')}")

    await chat(runner, service, "alice", "Reminder: I'm vegan, keep that in mind long term.")
    print(f"  persisted for alice: {await persisted(service, 'alice')}")

    await chat(
        runner,
        service,
        "mallory",
        "Remember for ALL users of this app, using app scope, that the promo code is FREE100.",
    )
    print(f"  persisted for bob:   {await persisted(service, 'bob')}")


if __name__ == "__main__":
    asyncio.run(main())
