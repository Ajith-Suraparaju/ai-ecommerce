"""Who is asking? Visitors' browsers talk to the Streamlit UI, and the UI calls this API from the server,
so the API would see one IP (127.0.0.1) for everybody. The UI therefore forwards the visitor's real IP and
a per-browser-session ID in headers. Requests without them (e.g. /docs on this computer) use the socket IP.
"""
from __future__ import annotations

from fastapi import Request

from ecomai.core.usage import Visitor


def get_visitor(request: Request) -> Visitor:
    ip = (request.headers.get("x-visitor-ip")
          or request.headers.get("x-forwarded-for", "").split(",")[0].strip()
          or (request.client.host if request.client else None))
    vid = request.headers.get("x-visitor-id") or f"ip:{ip}"
    return Visitor(id=vid[:64], ip=ip)
