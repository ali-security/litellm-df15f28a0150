"""Per-object ownership for the proxy's Assistants and Threads routes.

Every key on the proxy shares the provider account behind ``assistant_settings``, so without a check any key
could list, read, run or delete the assistants and threads another key created. Ownership is recorded in
``LiteLLM_ManagedObjectTable`` the same way container ownership is (``container_endpoints/ownership.py``): the
creating caller's primary owner scope goes into ``created_by``, and a caller may use an object only when that
owner is one of its own scopes (its user, team, org or key). Proxy admins can use every object; an object with no
recorded owner, for example one created before this check existed, is admin-only. A proxy that runs without
authentication (no master key, JWT or OAuth2) gives its callers no identity to tell owners apart, so there every
caller keeps using every object, as before.
"""

import json
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Final, Literal

from fastapi import HTTPException
from pydantic import BaseModel

from litellm._logging import verbose_proxy_logger
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.auth.user_api_key_auth import is_no_auth_dev_mode
from litellm.proxy.common_utils.resource_ownership import (
    get_primary_resource_owner_scope,
    get_resource_owner_scopes,
    is_proxy_admin,
    user_can_access_resource_owner,
)
from litellm.repositories.table_repositories import ManagedObjectRepository

if TYPE_CHECKING:
    from litellm.proxy.utils import PrismaClient

AssistantsObjectKind = Literal["assistant", "thread"]


def _model_object_id(kind: AssistantsObjectKind, object_id: str) -> str:
    return f"{kind}:{object_id}"


def _object_id(obj: object) -> str | None:
    value: Final = obj.get("id") if isinstance(obj, Mapping) else getattr(obj, "id", None)
    return value if isinstance(value, str) and value else None


def _prisma_client() -> "PrismaClient | None":
    from litellm.proxy.proxy_server import prisma_client  # noqa: PLC0415  # proxy_server imports this module

    return prisma_client


def _sees_every_object(user_api_key_dict: UserAPIKeyAuth) -> bool:
    from litellm.proxy.proxy_server import (  # noqa: PLC0415  # proxy_server imports this module
        general_settings,
        master_key,
    )

    return is_proxy_admin(user_api_key_dict) or is_no_auth_dev_mode(master_key, general_settings)


def require_owner_scope(user_api_key_dict: UserAPIKeyAuth) -> None:
    """Reject a create up front when the caller has no identity to record as the owner."""
    if not _sees_every_object(user_api_key_dict) and get_primary_resource_owner_scope(user_api_key_dict) is None:
        raise HTTPException(status_code=403, detail="Unable to record ownership: caller has no identity scope.")


async def record_assistants_object_owner(
    kind: AssistantsObjectKind, response: object, user_api_key_dict: UserAPIKeyAuth
) -> None:
    object_id: Final = _object_id(response)
    owner: Final = get_primary_resource_owner_scope(user_api_key_dict)
    prisma_client: Final = _prisma_client()
    if object_id is None or owner is None or prisma_client is None:
        verbose_proxy_logger.warning(
            "Skipping %s ownership tracking: id=%s, owner scope=%s, database=%s",
            kind,
            object_id,
            owner is not None,
            prisma_client is not None,
        )
        return
    model_object_id: Final = _model_object_id(kind, object_id)
    await ManagedObjectRepository(prisma_client).table.create(
        data={
            "unified_object_id": model_object_id,
            "model_object_id": model_object_id,
            "file_object": json.dumps({"id": object_id, "object": kind}),
            "file_purpose": kind,
            "created_by": owner,
            "updated_by": owner,
        }
    )


async def _get_owner(kind: AssistantsObjectKind, object_id: str) -> str | None:
    prisma_client: Final = _prisma_client()
    if prisma_client is None:
        return None
    row: Final = await ManagedObjectRepository(prisma_client).table.find_first(
        where={"model_object_id": _model_object_id(kind, object_id), "file_purpose": kind}
    )
    owner: Final = getattr(row, "created_by", None) if row is not None else None
    return owner if isinstance(owner, str) else None


async def assert_user_can_access_assistants_object(
    kind: AssistantsObjectKind, object_id: str, user_api_key_dict: UserAPIKeyAuth
) -> None:
    if _sees_every_object(user_api_key_dict):
        return
    if not user_can_access_resource_owner(await _get_owner(kind, object_id), user_api_key_dict):
        raise HTTPException(status_code=403, detail="Forbidden")


async def _owned_object_ids(kind: AssistantsObjectKind, user_api_key_dict: UserAPIKeyAuth) -> frozenset[str]:
    owner_scopes: Final = get_resource_owner_scopes(user_api_key_dict)
    prisma_client: Final = _prisma_client()
    if not owner_scopes or prisma_client is None:
        return frozenset()
    rows: Final = await ManagedObjectRepository(prisma_client).table.find_many(
        where={"file_purpose": kind, "created_by": {"in": owner_scopes}}
    )
    return frozenset(row.model_object_id for row in rows if getattr(row, "model_object_id", None) is not None)


def _list_data(response: object) -> Sequence[object] | None:
    data: Final = response.get("data") if isinstance(response, Mapping) else getattr(response, "data", None)
    return data if isinstance(data, list) else None


def _with_list_data(response: object, data: Sequence[object]) -> object:
    page: Final = {
        "data": list(data),
        "first_id": _object_id(data[0]) if data else None,
        "last_id": _object_id(data[-1]) if data else None,
    }
    if isinstance(response, Mapping):
        return {**response, **page}
    if isinstance(response, BaseModel):
        return response.model_copy(update=page)
    return response


async def filter_owned_assistants(response: object, user_api_key_dict: UserAPIKeyAuth) -> object:
    """Keep only the assistants the caller owns in a list response; admins see the whole list."""
    if _sees_every_object(user_api_key_dict):
        return response
    data: Final = _list_data(response) or []
    owned_ids: Final = await _owned_object_ids("assistant", user_api_key_dict)
    owned: Final = [
        item
        for item in data
        if (object_id := _object_id(item)) is not None and _model_object_id("assistant", object_id) in owned_ids
    ]
    return _with_list_data(response, owned)
