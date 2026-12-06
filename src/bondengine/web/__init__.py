"""Server-rendered HTML web UI."""

from bondengine.web.router import web_router
from bondengine.web.router_extra import extra_web_router
from bondengine.web.selfcheck import run_selfcheck

__all__ = ["extra_web_router", "run_selfcheck", "web_router"]
