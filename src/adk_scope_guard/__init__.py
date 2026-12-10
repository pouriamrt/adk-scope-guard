"""Scope firewall for Google ADK session state."""

from adk_scope_guard.plugin import ScopeGuardPlugin
from adk_scope_guard.policy import ScopePolicy, Verdict

__all__ = ["ScopeGuardPlugin", "ScopePolicy", "Verdict"]
