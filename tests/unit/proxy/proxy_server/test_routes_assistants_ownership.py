"""Per-object ownership on the proxy's Assistants and Threads routes.

Every key shares the provider account behind ``assistant_settings``, so the routes must only let a caller use
the assistants and threads it created. Proxy admins can use all of them; an object with no recorded owner is
admin-only.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager
from types import SimpleNamespace
from typing import Final
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi.testclient import TestClient

from litellm.proxy import proxy_server
from litellm.proxy._types import LitellmUserRoles

_OWNER: Final = "user-a"
_OTHER: Final = "user-b"
_ASSISTANT: Final = {"id": "asst_1", "object": "assistant", "name": "A", "model": "gpt-4"}
_FOREIGN_ASSISTANT: Final = {"id": "asst_2", "object": "assistant", "name": "B", "model": "gpt-4"}
_THREAD: Final = {"id": "thread_1", "object": "thread", "created_at": 0, "metadata": {}}

AuthAs = Callable[..., AbstractContextManager[object]]


@pytest.fixture
def owned_objects() -> dict[str, str]:
    """model_object_id -> created_by, read by the fake managed-object table."""
    return {"assistant:asst_1": _OWNER, "thread:thread_1": _OWNER, "assistant:asst_2": _OTHER}


@pytest.fixture
def managed_objects(monkeypatch: pytest.MonkeyPatch, owned_objects: dict[str, str]) -> MagicMock:
    def _row(model_object_id: str) -> SimpleNamespace:
        return SimpleNamespace(model_object_id=model_object_id, created_by=owned_objects[model_object_id])

    async def _find_first(where: dict[str, object]) -> SimpleNamespace | None:
        model_object_id: Final = where["model_object_id"]
        return _row(model_object_id) if model_object_id in owned_objects else None

    async def _find_many(where: dict[str, object]) -> list[SimpleNamespace]:
        scopes: Final = where["created_by"]["in"]
        return [
            _row(model_object_id)
            for model_object_id, owner in owned_objects.items()
            if model_object_id.startswith(f"{where['file_purpose']}:") and owner in scopes
        ]

    table: Final = MagicMock(find_first=AsyncMock(side_effect=_find_first), find_many=AsyncMock(side_effect=_find_many))
    table.create = AsyncMock()
    prisma: Final = MagicMock()
    prisma.db.litellm_managedobjecttable = table
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)
    return table


@pytest.fixture
def assistants_router(monkeypatch: pytest.MonkeyPatch) -> Iterator[MagicMock]:
    router: Final = MagicMock()
    router.aget_assistants = AsyncMock(
        return_value={
            "object": "list",
            "data": [dict(_ASSISTANT), dict(_FOREIGN_ASSISTANT)],
            "first_id": "asst_1",
            "last_id": "asst_2",
            "has_more": False,
        }
    )
    router.acreate_assistants = AsyncMock(return_value=dict(_ASSISTANT))
    router.adelete_assistant = AsyncMock(return_value={"id": "asst_1", "object": "assistant.deleted", "deleted": True})
    router.acreate_thread = AsyncMock(return_value=dict(_THREAD))
    router.aget_thread = AsyncMock(return_value=dict(_THREAD))
    router.a_add_message = AsyncMock(return_value={"id": "msg_1", "object": "thread.message", "thread_id": "thread_1"})
    router.aget_messages = AsyncMock(return_value={"object": "list", "data": [], "has_more": False})
    router.arun_thread = AsyncMock(return_value={"id": "run_1", "object": "thread.run", "thread_id": "thread_1"})
    monkeypatch.setattr(proxy_server, "llm_router", router)
    monkeypatch.setattr(
        proxy_server,
        "proxy_logging_obj",
        MagicMock(post_call_failure_hook=AsyncMock(), update_request_status=AsyncMock()),
    )

    async def _add_data(data: dict[str, object], **_: object) -> dict[str, object]:
        return data

    monkeypatch.setattr(proxy_server, "add_litellm_data_to_request", _add_data)
    # A master key means callers are authenticated, so ownership applies.
    monkeypatch.setattr(proxy_server, "master_key", "sk-master")
    yield router


_THREAD_ROUTES: Final = (
    ("GET", "/v1/threads/thread_1", None, "aget_thread"),
    ("GET", "/threads/thread_1/messages", None, "aget_messages"),
    ("POST", "/v1/threads/thread_1/messages", {"role": "user", "content": "hi"}, "a_add_message"),
    ("POST", "/threads/thread_1/runs", {"assistant_id": "asst_1"}, "arun_thread"),
    ("DELETE", "/v1/assistants/asst_1", None, "adelete_assistant"),
)


def _call(client: TestClient, method: str, path: str, body: dict[str, object] | None):
    return client.request(method, path, json=body) if body is not None else client.request(method, path)


@pytest.mark.parametrize(("method", "path", "body", "router_method"), _THREAD_ROUTES)
@pytest.mark.usefixtures("managed_objects")
def test_another_key_cannot_use_an_object_it_did_not_create(
    client: TestClient,
    auth_as: AuthAs,
    assistants_router: MagicMock,
    method: str,
    path: str,
    body: dict[str, object] | None,
    router_method: str,
) -> None:
    with auth_as(LitellmUserRoles.INTERNAL_USER, user_id=_OTHER, api_key="sk-b"):
        response: Final = _call(client, method, path, body)

    assert response.status_code == 403, response.text
    getattr(assistants_router, router_method).assert_not_called()


@pytest.mark.parametrize(("method", "path", "body", "router_method"), _THREAD_ROUTES)
@pytest.mark.usefixtures("managed_objects")
def test_the_creator_and_an_admin_can_use_the_object(
    client: TestClient,
    auth_as: AuthAs,
    assistants_router: MagicMock,
    method: str,
    path: str,
    body: dict[str, object] | None,
    router_method: str,
) -> None:
    with auth_as(LitellmUserRoles.INTERNAL_USER, user_id=_OWNER, api_key="sk-a"):
        owner_response: Final = _call(client, method, path, body)
    with auth_as(LitellmUserRoles.PROXY_ADMIN, user_id="admin", api_key="sk-admin"):
        admin_response: Final = _call(client, method, path, body)

    assert owner_response.status_code == 200, owner_response.text
    assert admin_response.status_code == 200, admin_response.text
    assert getattr(assistants_router, router_method).await_count == 2


@pytest.mark.usefixtures("managed_objects")
def test_a_team_mate_can_use_an_object_the_team_created(
    client: TestClient, auth_as: AuthAs, assistants_router: MagicMock, owned_objects: dict[str, str]
) -> None:
    owned_objects["thread:thread_1"] = "team:team-1"

    with auth_as(LitellmUserRoles.INTERNAL_USER, user_id="user-c", team_id="team-1", api_key="sk-c"):
        response: Final = client.get("/v1/threads/thread_1")

    assert response.status_code == 200, response.text
    assistants_router.aget_thread.assert_awaited_once()


@pytest.mark.usefixtures("managed_objects")
def test_a_run_cannot_use_another_keys_assistant(
    client: TestClient, auth_as: AuthAs, assistants_router: MagicMock
) -> None:
    with auth_as(LitellmUserRoles.INTERNAL_USER, user_id=_OWNER, api_key="sk-a"):
        response: Final = client.post("/v1/threads/thread_1/runs", json={"assistant_id": "asst_2"})

    assert response.status_code == 403, response.text
    assistants_router.arun_thread.assert_not_called()


@pytest.mark.usefixtures("managed_objects")
def test_an_object_with_no_recorded_owner_is_admin_only(
    client: TestClient, auth_as: AuthAs, assistants_router: MagicMock
) -> None:
    with auth_as(LitellmUserRoles.INTERNAL_USER, user_id=_OWNER, api_key="sk-a"):
        user_response: Final = client.get("/v1/threads/thread_untracked")
    with auth_as(LitellmUserRoles.PROXY_ADMIN, user_id="admin", api_key="sk-admin"):
        admin_response: Final = client.get("/v1/threads/thread_untracked")

    assert user_response.status_code == 403, user_response.text
    assert admin_response.status_code == 200, admin_response.text


@pytest.mark.usefixtures("managed_objects")
def test_the_assistant_list_shows_a_key_only_its_own_assistants(
    client: TestClient, auth_as: AuthAs, assistants_router: MagicMock
) -> None:
    with auth_as(LitellmUserRoles.INTERNAL_USER, user_id=_OWNER, api_key="sk-a"):
        user_list: Final = client.get("/v1/assistants").json()
    with auth_as(LitellmUserRoles.PROXY_ADMIN, user_id="admin", api_key="sk-admin"):
        admin_list: Final = client.get("/assistants").json()

    assert [item["id"] for item in user_list["data"]] == ["asst_1"]
    assert (user_list["first_id"], user_list["last_id"]) == ("asst_1", "asst_1")
    assert [item["id"] for item in admin_list["data"]] == ["asst_1", "asst_2"]


@pytest.mark.parametrize(
    ("path", "kind", "object_id"),
    [("/v1/assistants", "assistant", "asst_1"), ("/threads", "thread", "thread_1")],
)
def test_creating_an_object_records_the_caller_as_its_owner(
    client: TestClient,
    auth_as: AuthAs,
    assistants_router: MagicMock,
    managed_objects: MagicMock,
    path: str,
    kind: str,
    object_id: str,
) -> None:
    with auth_as(LitellmUserRoles.INTERNAL_USER, user_id=_OWNER, api_key="sk-a"):
        response: Final = client.post(path, json={"model": "gpt-4"})

    assert response.status_code == 200, response.text
    recorded: Final = managed_objects.create.await_args.kwargs["data"]
    assert recorded["model_object_id"] == f"{kind}:{object_id}"
    assert recorded["file_purpose"] == kind
    assert recorded["created_by"] == _OWNER


@pytest.mark.parametrize(
    ("path", "router_method"), [("/v1/assistants", "acreate_assistants"), ("/v1/threads", "acreate_thread")]
)
@pytest.mark.usefixtures("managed_objects")
def test_a_caller_with_no_identity_cannot_create_an_object(
    client: TestClient, auth_as: AuthAs, assistants_router: MagicMock, path: str, router_method: str
) -> None:
    with auth_as(LitellmUserRoles.INTERNAL_USER, user_id=None, api_key=None):
        response: Final = client.post(path, json={"model": "gpt-4"})

    assert response.status_code == 403, response.text
    getattr(assistants_router, router_method).assert_not_called()


def test_a_proxy_without_authentication_keeps_every_object_open(
    client: TestClient, auth_as: AuthAs, assistants_router: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(proxy_server, "master_key", None)
    monkeypatch.setattr(proxy_server, "general_settings", {})
    monkeypatch.setattr(proxy_server, "prisma_client", None)

    with auth_as(LitellmUserRoles.INTERNAL_USER, user_id=None, api_key=None):
        created: Final = client.post("/v1/threads", json={})
        fetched: Final = client.get("/v1/threads/thread_untracked")
        run: Final = client.post("/v1/threads/thread_untracked/runs", json={"assistant_id": "asst_2"})
        listed: Final = client.get("/v1/assistants").json()

    assert (created.status_code, fetched.status_code, run.status_code) == (200, 200, 200)
    assert [item["id"] for item in listed["data"]] == ["asst_1", "asst_2"]
