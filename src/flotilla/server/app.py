"""FastAPI application cleanly separating Consumer App API/UI from Builder Debug/Viz/Promote routes."""

from __future__ import annotations

import asyncio
import json
import os
import secrets
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from pydantic import BaseModel, Field

from flotilla.control import ControlMessage
from flotilla.models.app import SwarmApp
from flotilla.models.run import VerifierSpec
from flotilla.run import SandboxBackend
from flotilla.runtime.promote import promote_run_to_eval
from flotilla.server.session import SessionManager, TurnDispatcher, project_consumer_event
from flotilla.server.ui import render_builder_dashboard, render_consumer_ui
from flotilla.services.forum import ForumStore
from flotilla.settings import FlotillaSettings
from flotilla.viz.renderer import render_viz_html


class StartSessionRequest(BaseModel):
    message: str = Field(min_length=1)
    inputs: dict[str, Any] = Field(default_factory=dict)


class SendMessageRequest(BaseModel):
    message: str = Field(min_length=1)
    target: str = "lead"


class BuilderControlRequest(BaseModel):
    op: str = Field(description="steer | spawn | remove | pause | set_budget | cancel")
    target: str = "lead"
    body: str = ""
    peer: str | None = None
    prompt: str | None = None
    agent: str | None = None
    reason: str | None = None
    spend_cap_usd: float | None = None


class PromoteSessionRequest(BaseModel):
    out_dir: str | None = None
    node: str | None = None
    inline_verifier: str | None = None
    require_artifacts: list[str] = Field(default_factory=list)


class RunEvalRequest(BaseModel):
    turn: int | None = None
    node: str | None = None
    inline_verifier: str | None = None
    require_artifacts: list[str] = Field(default_factory=list)
    json_schemas: dict[str, dict[str, Any]] = Field(default_factory=dict)
    model: str | None = None
    harness: str | None = None
    import_path: str | None = None


def _extract_bearer(request: Request, query_param: str) -> str | None:
    auth = request.headers.get("authorization") or ""
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    val = request.query_params.get(query_param)
    return val.strip() if val else None


def create_app(
    swarm_app: SwarmApp,
    *,
    data_dir: Path | str,
    base_dir: Path | None = None,
    settings: FlotillaSettings | None = None,
    backend: SandboxBackend | None = None,
    provider_override: str | None = None,
    dispatcher: TurnDispatcher | None = None,
    api_key: str | None = None,
    builder_key: str | None = None,
) -> FastAPI:
    """Create the FastAPI server with separate Consumer (`/`, `/sessions/*`) and Builder (`/builder/*`) APIs."""
    eff_api_key = api_key if api_key is not None else (os.getenv("FLOTILLA_API_KEY") or None)
    eff_builder_key = (
        builder_key if builder_key is not None else (os.getenv("FLOTILLA_BUILDER_KEY") or None)
    )

    manager = SessionManager(
        swarm_app=swarm_app,
        data_dir=data_dir,
        base_dir=base_dir,
        settings=settings,
        backend=backend,
        provider_override=provider_override,
        dispatcher=dispatcher,
    )

    api = FastAPI(
        title=swarm_app.name,
        description=swarm_app.description,
        version=swarm_app.version,
    )
    api.state.manager = manager
    api.state.swarm_app = swarm_app

    async def _require_consumer_auth(request: Request) -> None:
        if not eff_api_key:
            return
        token = _extract_bearer(request, "api_key")
        if not token or not secrets.compare_digest(token, eff_api_key):
            raise HTTPException(status_code=401, detail="Invalid or missing API key.")

    async def _require_builder_auth(request: Request) -> None:
        required = eff_builder_key or eff_api_key
        if not required:
            return
        token = _extract_bearer(request, "builder_key") or _extract_bearer(request, "api_key")
        if not token or not secrets.compare_digest(token, required):
            raise HTTPException(status_code=401, detail="Invalid or missing builder key.")

    # =========================================================================
    # CONSUMER SURFACE (zero internal Harbor, agent, or container details!)
    # =========================================================================

    @api.get("/", response_class=HTMLResponse, include_in_schema=False)
    async def consumer_home() -> HTMLResponse:
        return HTMLResponse(render_consumer_ui(swarm_app, requires_api_key=bool(eff_api_key)))

    @api.get("/healthz")
    async def healthz() -> dict[str, Any]:
        return {"ok": True, "app": swarm_app.name, "version": swarm_app.version}

    @api.get("/info", dependencies=[Depends(_require_consumer_auth)])
    async def app_info() -> dict[str, Any]:
        return swarm_app.public_info()

    @api.get("/sessions", dependencies=[Depends(_require_consumer_auth)])
    async def list_sessions() -> list[dict[str, Any]]:
        return [s.to_consumer_summary() for s in manager.list_sessions()]

    @api.post("/sessions", status_code=202, dependencies=[Depends(_require_consumer_auth)])
    async def start_session(req: StartSessionRequest) -> dict[str, Any]:
        try:
            rec = await manager.start_session(message=req.message, inputs=req.inputs)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return rec.to_consumer_dict()

    @api.get("/sessions/{session_id}", dependencies=[Depends(_require_consumer_auth)])
    async def get_session(session_id: str) -> dict[str, Any]:
        try:
            rec = manager.load_session(session_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return rec.to_consumer_dict()

    @api.post("/sessions/{session_id}/messages", dependencies=[Depends(_require_consumer_auth)])
    async def post_session_message(session_id: str, req: SendMessageRequest) -> dict[str, Any]:
        try:
            rec, action = await manager.send_message(
                session_id, message=req.message, target=req.target
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return {"action": action, "session": rec.to_consumer_dict()}

    @api.post("/sessions/{session_id}/stop", dependencies=[Depends(_require_consumer_auth)])
    async def stop_session(
        session_id: str,
        force: bool = Query(default=False),
    ) -> dict[str, Any]:
        try:
            rec = await manager.stop_session(session_id, force=force)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return rec.to_consumer_dict()

    @api.get(
        "/sessions/{session_id}/artifacts/{artifact_path:path}",
        dependencies=[Depends(_require_consumer_auth)],
    )
    async def download_artifact(session_id: str, artifact_path: str) -> FileResponse:
        try:
            path = manager.resolve_artifact_path(session_id, artifact_path)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return FileResponse(path, filename=path.name)

    @api.get("/sessions/{session_id}/stream", dependencies=[Depends(_require_consumer_auth)])
    async def stream_consumer_events(
        session_id: str,
        request: Request,
        follow: bool = Query(default=True),
        until_idle: bool = Query(default=False),
    ) -> StreamingResponse:
        try:
            manager.load_session(session_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        last_event_id = request.headers.get("last-event-id")

        async def _gen():
            sent: set[str] = set()
            seen_last = last_event_id is None

            def _drain_new() -> list[str]:
                nonlocal seen_last
                chunks: list[str] = []
                for ev in manager.load_all_events(session_id):
                    if not seen_last:
                        if ev.event_id == last_event_id:
                            seen_last = True
                        sent.add(ev.event_id)
                        continue
                    if ev.event_id in sent:
                        continue
                    sent.add(ev.event_id)
                    projected = project_consumer_event(
                        ev, expose_internals=swarm_app.expose_internals
                    )
                    if projected is not None:
                        chunks.append(f"id: {ev.event_id}\ndata: {json.dumps(projected)}\n\n")
                return chunks

            ticks = 0
            while True:
                if await request.is_disconnected():
                    break
                for chunk in _drain_new():
                    yield chunk

                rec = manager.load_session(session_id)
                if not follow or rec.status in ("completed", "failed", "cancelled"):
                    for chunk in _drain_new():
                        yield chunk
                    break
                if rec.status == "idle":
                    if until_idle:
                        for chunk in _drain_new():
                            yield chunk
                        break
                    await asyncio.sleep(0.5)
                    yield ": keepalive\n\n"
                    continue
                ticks += 1
                if ticks % 20 == 0:
                    yield ": keepalive\n\n"
                await asyncio.sleep(0.35)

        return StreamingResponse(
            _gen(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    # =========================================================================
    # BUILDER / OPERATOR SURFACE (full swarm internals, viz, overrides, promote)
    # =========================================================================

    @api.get("/builder", response_class=HTMLResponse, include_in_schema=False)
    @api.get("/builder/", response_class=HTMLResponse, include_in_schema=False)
    async def builder_dashboard() -> HTMLResponse:
        return HTMLResponse(
            render_builder_dashboard(swarm_app, requires_auth=bool(eff_builder_key or eff_api_key))
        )

    @api.get("/builder/sessions", dependencies=[Depends(_require_builder_auth)])
    async def builder_list_sessions() -> list[dict[str, Any]]:
        return [s.to_builder_dict() for s in manager.list_sessions()]

    @api.get("/builder/sessions/{session_id}/state", dependencies=[Depends(_require_builder_auth)])
    async def builder_session_state(session_id: str) -> dict[str, Any]:
        try:
            return manager.load_builder_viz_state(session_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @api.get(
        "/builder/sessions/{session_id}/viz",
        response_class=HTMLResponse,
        dependencies=[Depends(_require_builder_auth)],
    )
    async def builder_session_viz(session_id: str, request: Request) -> HTMLResponse:
        try:
            rec = manager.load_session(session_id)
            state = manager.load_builder_viz_state(session_id, rec=rec)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        bkey = _extract_bearer(request, "builder_key") or _extract_bearer(request, "api_key")
        qs = f"?builder_key={bkey}" if bkey else ""
        cqs = f"?api_key={bkey}" if bkey else ""
        target = Path(rec.latest_run_dir) if rec.latest_run_dir else manager.session_dir(session_id)
        html = render_viz_html(
            target if target.is_dir() else manager.session_dir(session_id),
            live=True,
            state_url=f"/builder/sessions/{session_id}/state{qs}",
            sessions_url=f"/builder{qs}",
            control_url=f"/builder/sessions/{session_id}/control{qs}",
            message_url=f"/sessions/{session_id}/messages{cqs}",
            stop_url=f"/sessions/{session_id}/stop{cqs}",
            forum_url=f"/forum/{session_id}{qs}",
            state=state,
        )
        return HTMLResponse(html)

    def _session_forum_store(session_id: str) -> ForumStore:
        manager.load_session(session_id)
        fdir = manager.ensure_session_forum_dir(session_id)
        return ForumStore(fdir, event_log=manager._event_log(session_id))

    @api.get("/forum/{session_id}", dependencies=[Depends(_require_builder_auth)])
    async def get_forum_snapshot(session_id: str) -> dict[str, Any]:
        try:
            store = _session_forum_store(session_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return store.snapshot_dict()

    @api.post("/forum/{session_id}/topics", dependencies=[Depends(_require_builder_auth)])
    async def post_forum_topic(session_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        try:
            rec = manager.load_session(session_id)
            store = _session_forum_store(session_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        user = str(payload.get("username") or "operator")
        body = str(payload.get("body") or payload.get("raw") or "").strip()
        if not body:
            raise HTTPException(status_code=422, detail="body is required")
        wake = bool(payload.get("wake", True))
        tid = payload.get("topic_id")
        action = "posted"
        if tid is not None:
            try:
                post = store.reply_topic(
                    user,
                    topic_id=int(tid),
                    raw=body,
                    reply_to_post_number=(
                        int(payload["reply_to_post_number"])
                        if payload.get("reply_to_post_number") is not None
                        else None
                    ),
                )
            except KeyError as exc:
                raise HTTPException(status_code=404, detail=str(exc)) from exc
            note = f"[Forum Reply on Topic #{int(tid)}] {body}"
            if rec.status == "running":
                _, action = await manager.send_builder_control(
                    session_id,
                    ControlMessage(op="steer", actor=user, target="all", body=note),
                )
            elif wake and rec.mode == "session":
                _, action = await manager.send_message(session_id, message=note, target="lead")
            manager.dispatcher.commit_storage()
            return {"ok": True, "action": action, "post": post.model_dump(mode="json")}
        title = str(payload.get("title") or body.splitlines()[0][:80]).strip()
        tags = [str(t) for t in (payload.get("tags") or []) if t]
        topic, post = store.create_topic(user, title=title, raw=body, tags=tags)
        note = f"[New Forum Topic #{topic.id}: {topic.title}] {body}"
        if rec.status == "running":
            _, action = await manager.send_builder_control(
                session_id,
                ControlMessage(op="steer", actor=user, target="all", body=note),
            )
        elif wake and rec.mode == "session":
            _, action = await manager.send_message(session_id, message=note, target="lead")
        manager.dispatcher.commit_storage()
        return {
            "ok": True,
            "action": action,
            "topic": topic.model_dump(mode="json"),
            "post": post.model_dump(mode="json"),
        }

    @api.post(
        "/forum/{session_id}/posts/{post_id}/like", dependencies=[Depends(_require_builder_auth)]
    )
    async def like_forum_post(
        session_id: str, post_id: int, payload: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        try:
            store = _session_forum_store(session_id)
            like = store.like_post(
                str((payload or {}).get("username") or "operator"), post_id=post_id
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        manager.dispatcher.commit_storage()
        return {"ok": True, "like": like.model_dump(mode="json")}

    @api.get("/builder/sessions/{session_id}/events", dependencies=[Depends(_require_builder_auth)])
    async def builder_session_events(
        session_id: str,
        request: Request,
        follow: bool = Query(default=False),
    ) -> StreamingResponse:
        try:
            manager.load_session(session_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        async def _gen():
            sent: set[str] = set()
            while True:
                if await request.is_disconnected():
                    break
                for ev in manager.load_all_events(session_id):
                    if ev.event_id in sent:
                        continue
                    sent.add(ev.event_id)
                    yield f"id: {ev.event_id}\ndata: {ev.model_dump_json()}\n\n"
                rec = manager.load_session(session_id)
                if not follow or rec.status in ("completed", "failed", "cancelled", "idle"):
                    break
                await asyncio.sleep(0.35)

        return StreamingResponse(_gen(), media_type="text/event-stream")

    @api.post(
        "/builder/sessions/{session_id}/control", dependencies=[Depends(_require_builder_auth)]
    )
    async def builder_control(session_id: str, req: BuilderControlRequest) -> dict[str, Any]:
        if req.op not in {"steer", "spawn", "remove", "pause", "set_budget", "cancel"}:
            raise HTTPException(status_code=422, detail=f"Unsupported op '{req.op}'.")
        try:
            rec, action = await manager.send_builder_control(
                session_id,
                ControlMessage(
                    op=req.op,  # type: ignore[arg-type]
                    actor="operator",
                    target=req.target,
                    body=req.body,
                    peer=req.peer,
                    prompt=req.prompt,
                    agent=req.agent,
                    reason=req.reason,
                    spend_cap_usd=req.spend_cap_usd,
                ),
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return {
            "ok": True,
            "session_id": session_id,
            "op": req.op,
            "action": action,
            "status": rec.status,
            "spend_cap_usd": rec.spend_cap_usd,
        }

    @api.post(
        "/builder/sessions/{session_id}/promote", dependencies=[Depends(_require_builder_auth)]
    )
    async def builder_promote(session_id: str, req: PromoteSessionRequest) -> dict[str, Any]:
        try:
            rec = manager.load_session(session_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        if not rec.latest_run_dir:
            raise HTTPException(status_code=409, detail="Session has no completed turn yet.")
        out_dir = (
            Path(req.out_dir).resolve()
            if req.out_dir
            else (manager.data_dir / "promoted_evals" / session_id)
        )
        v_spec = VerifierSpec(
            inline_script=req.inline_verifier,
            required_artifacts=list(req.require_artifacts),
            enabled=True,
        )
        eval_dir = promote_run_to_eval(
            run_dir=Path(rec.latest_run_dir),
            output_dir=out_dir,
            verifier=v_spec,
            node_name=req.node,
            settings=settings,
        )
        return {"ok": True, "eval_dir": str(eval_dir)}

    @api.post("/builder/sessions/{session_id}/eval", dependencies=[Depends(_require_builder_auth)])
    async def builder_run_eval(session_id: str, req: RunEvalRequest) -> dict[str, Any]:
        if not req.inline_verifier and not req.require_artifacts and not req.json_schemas:
            raise HTTPException(
                status_code=422,
                detail="Provide inline_verifier, require_artifacts, or json_schemas.",
            )
        try:
            ev = await manager.start_eval(
                session_id,
                turn=req.turn,
                node=req.node,
                inline_verifier=req.inline_verifier,
                require_artifacts=req.require_artifacts,
                json_schemas=req.json_schemas,
                model=req.model,
                harness=req.harness,
                import_path=req.import_path,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return ev.model_dump(mode="json")

    @api.get("/builder/sessions/{session_id}/evals", dependencies=[Depends(_require_builder_auth)])
    async def builder_list_evals(session_id: str) -> list[dict[str, Any]]:
        try:
            manager.load_session(session_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return [e.model_dump(mode="json") for e in manager.list_evals(session_id)]

    @api.get(
        "/builder/sessions/{session_id}/evals/{eval_id}",
        dependencies=[Depends(_require_builder_auth)],
    )
    async def builder_get_eval(session_id: str, eval_id: str) -> dict[str, Any]:
        try:
            ev = manager.load_eval(session_id, eval_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return ev.model_dump(mode="json")

    return api
