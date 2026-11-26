"""Reconcile workspace models declared alongside startup Pipes."""

from __future__ import annotations

from typing import Literal

from fastapi import HTTPException, Request
from open_webui.models.config import Config
from open_webui.models.models import BOOTSTRAP_PIPE_TARGET, ModelForm, ModelMeta, ModelModel, ModelParams, Models
from open_webui.models.users import Users
from open_webui.utils.chat_variables import is_nested_too_deep
from open_webui.utils.json_codec import JSONCodec
from pydantic import BaseModel, ConfigDict, Field, model_validator
from sqlalchemy.ext.asyncio import AsyncSession


class BootstrapModelGrant(BaseModel):
    model_config = ConfigDict(extra='forbid')

    principal_type: Literal['user', 'group']
    principal_id: str = Field(min_length=1)
    permission: Literal['read', 'write']

    @model_validator(mode='after')
    def validate_wildcard(self) -> BootstrapModelGrant:
        if self.principal_id == '*' and (self.principal_type, self.permission) != ('user', 'read'):
            raise ValueError('Public model grants must use user, *, and read')
        return self


class BootstrapModel(ModelForm):
    model_config = ConfigDict(extra='forbid')

    id: str = Field(max_length=256, pattern=r'^\S+$')
    name: str = Field(min_length=1)
    meta: ModelMeta = Field(default_factory=ModelMeta)
    params: ModelParams = Field(default_factory=ModelParams)
    access_grants: list[BootstrapModelGrant] | None = None

    def for_pipe(self, pipe_id: str) -> ModelForm:
        base_id = self.base_model_id or pipe_id
        if base_id != pipe_id and not base_id.startswith(f'{pipe_id}.'):
            raise ValueError(f'Bootstrap model {self.id!r} must use its enclosing Pipe as the base model')
        data = self.model_dump()
        data['base_model_id'] = base_id if base_id != self.id else None
        data['meta'].pop('chat_variables_schema', None)  # Derived by Open WebUI from the system prompt.
        data['meta'][BOOTSTRAP_PIPE_TARGET] = base_id
        if not isinstance(data['params'].get('system'), (str, type(None))):
            raise ValueError(f'Bootstrap model {self.id!r}: params.system must be a string')
        if is_nested_too_deep(data['meta']) or is_nested_too_deep(data['params']):
            raise ValueError(f'Bootstrap model {self.id!r}: meta and params are nested too deeply')
        try:
            JSONCodec.dumps(data, allow_nan=False)
        except ValueError:
            raise ValueError(f'Bootstrap model {self.id!r}: meta and params must use finite JSON values') from None
        model = ModelForm.model_validate(data)
        model._bootstrap_pipe_target = base_id
        return model


def grant_keys(grants: list[dict]) -> set[tuple[str, str, str]]:
    return {(grant['principal_type'], grant['principal_id'], grant['permission']) for grant in grants}


def needs_update(model: ModelForm, existing: ModelModel) -> bool:
    if existing.base_model_id != model.base_model_id:
        raise ValueError(f'Bootstrap model {model.id!r} conflicts with an existing model for a different base')
    fields = {'name', 'base_model_id', 'meta', 'params', 'is_active'}
    return JSONCodec.dumps(model.model_dump(include=fields), sort_keys=True) != JSONCodec.dumps(
        existing.model_dump(include=fields), sort_keys=True
    ) or (
        model.access_grants is not None
        and grant_keys(model.access_grants) != grant_keys([grant.model_dump() for grant in existing.access_grants])
    )


async def prepare_bootstrap_models(
    models: list[ModelForm], db: AsyncSession, *, prefer_database: bool
) -> tuple[list[tuple[ModelForm, ModelModel | None, str]], list[ModelForm]]:
    prepared = []
    effective = []
    admin = None
    for model in models:
        existing = await Models.get_model_by_id(model.id, db=db)
        if existing is None:
            admin = admin or await Users.get_super_admin_user(db=db)
            if admin is None:
                raise ValueError('Bootstrap models need an admin: set WEBUI_ADMIN_EMAIL and WEBUI_ADMIN_PASSWORD')
            prepared.append((model, None, admin.id))
        elif not prefer_database:
            owner = await Users.get_user_by_id(existing.user_id, db=db)
            if owner is None or owner.role != 'admin':
                raise ValueError(f'Bootstrap model {model.id!r} conflicts with a model not owned by an admin')
            if needs_update(model, existing):
                prepared.append((model, existing, owner.id))
        if existing is None or not prefer_database:
            effective.append(model)
    return sorted(prepared, key=lambda entry: entry[0].base_model_id is not None), effective


async def get_bootstrap_provider_ids(request: Request) -> set[str]:
    from open_webui.utils.models import get_all_base_models

    providers = await get_all_base_models(request, include_functions=False)
    config = await Config.get_many('router.models', 'evaluation.arena.models')
    routers = [*(config.get('router.models') or []), *(config.get('evaluation.arena.models') or [])]
    return {model['id'] for model in [*providers, *routers] if isinstance(model.get('id'), str)} | {
        model['id'].split(':')[0] for model in providers if model.get('owned_by') == 'ollama'
    }


async def validate_bootstrap_model_targets(
    request: Request, db: AsyncSession, models: list[ModelForm], provider_ids: set[str]
) -> None:
    from open_webui.functions import get_function_models

    pipe_model_ids = {model['id'] for model in await get_function_models(request, db=db)}
    declared = {model.id: model for model in models}
    for model in models:
        if model.id in provider_ids or model.base_model_id in provider_ids:
            raise ValueError(f'Bootstrap model {model.id!r} conflicts with a provider or router model ID')
        if model.is_active and (model.base_model_id or model.id) not in pipe_model_ids:
            raise ValueError(f'Bootstrap model {model.id!r} needs a model ID exposed by an active Pipe')
        if model.base_model_id and model.id in pipe_model_ids:
            raise ValueError(f'Bootstrap model {model.id!r} has the same ID as a base Pipe model')
        if model.is_active and model.base_model_id:
            base = declared.get(model.base_model_id) or await Models.get_model_by_id(model.base_model_id, db=db)
            if base is None or not base.is_active or base.base_model_id is not None:
                raise ValueError(f'Bootstrap model {model.id!r} needs an active workspace registration for its base')


async def save_bootstrap_model(model: ModelForm, existing: ModelModel | None, owner_id: str, db: AsyncSession) -> None:
    if existing is not None:
        written = await Models.update_model_by_id(
            model.id,
            model,
            db=db,
            replace_access_grants=model.access_grants is not None,
            commit=False,
            expected=existing,
        )
    else:
        written = await Models.insert_new_model(model, owner_id, db=db, commit=False)
    if written is None:
        raise HTTPException(409, {'code': 'version_conflict'})
