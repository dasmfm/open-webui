from __future__ import annotations

import asyncio
import logging
import os
import re
import sqlite3
import subprocess
import sys
import tempfile
import types
import uuid
from importlib import util
from pathlib import Path
from typing import Any, Self

from fastapi import HTTPException, Request
from open_webui.env import (
    ENABLE_FUNCTIONS,
    ENABLE_PIP_INSTALL_FRONTMATTER_REQUIREMENTS,
    ENABLE_TOOLS,
    OFFLINE_MODE,
    PIP_OPTIONS,
    PIP_PACKAGE_INDEX_OPTIONS,
    SAFE_MODE,
    WEBUI_BOOTSTRAP_PIPES,
    WEBUI_BOOTSTRAP_PIPES_FILE,
)
from open_webui.internal.db import get_async_db
from open_webui.models.functions import FunctionForm, FunctionMeta, FunctionModel, Functions
from open_webui.models.models import ModelForm
from open_webui.models.tools import Tools
from open_webui.models.users import Users
from open_webui.utils.bootstrap_models import (
    BootstrapModel,
    get_bootstrap_provider_ids,
    prepare_bootstrap_models,
    save_bootstrap_model,
    validate_bootstrap_model_targets,
)
from open_webui.utils.json_codec import JSONCodec
from open_webui.utils.valves import encrypt_valves, validate_valves
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    TypeAdapter,
    ValidationError,
    field_validator,
    model_validator,
)
from sqlalchemy.exc import IntegrityError, OperationalError, StatementError
from sqlalchemy.ext.asyncio import AsyncSession

log = logging.getLogger(__name__)


class BootstrapPipe(BaseModel):
    model_config = ConfigDict(extra='forbid')

    id: str
    name: str = Field(min_length=1)
    content: str | None = Field(default=None, min_length=1)
    content_file: Path | None = None
    description: str | None = None
    valves: dict[str, JsonValue] | None = None
    models: list[BootstrapModel] = Field(default_factory=list)

    @field_validator('id')
    @classmethod
    def normalize_id(cls, value: str) -> str:
        if not value.isidentifier():
            raise ValueError('Invalid Function ID')
        return value.lower()

    @field_validator('valves')
    @classmethod
    def validate_json_values(cls, value: dict[str, JsonValue] | None) -> dict[str, JsonValue] | None:
        JSONCodec.dumps(value, allow_nan=False)
        return value

    @model_validator(mode='after')
    def validate_source(self) -> Self:
        if (self.content is None) == (self.content_file is None):
            raise ValueError('Provide exactly one of content or content_file')
        return self


async def read_bootstrap_pipes() -> tuple[list[BootstrapPipe], Path | None]:
    manifest = WEBUI_BOOTSTRAP_PIPES.strip()
    manifest_dir = None
    if WEBUI_BOOTSTRAP_PIPES_FILE:
        if manifest:
            raise ValueError('Set only one of WEBUI_BOOTSTRAP_PIPES and WEBUI_BOOTSTRAP_PIPES_FILE')
        manifest_path = Path(WEBUI_BOOTSTRAP_PIPES_FILE).absolute()
        try:
            manifest = await asyncio.to_thread(manifest_path.read_text, encoding='utf-8')
        except (OSError, UnicodeError, ValueError):
            raise ValueError('WEBUI_BOOTSTRAP_PIPES_FILE must point to a readable UTF-8 JSON file') from None
        manifest_dir = manifest_path.parent
    elif not manifest:
        return [], None

    try:
        pipes = TypeAdapter(list[BootstrapPipe]).validate_json(manifest)
    except ValidationError:
        raise ValueError(
            'Bootstrap Pipes must be a JSON array with valid IDs, names, and exactly one of content or content_file'
        ) from None

    if len({pipe.id for pipe in pipes}) != len(pipes):
        raise ValueError('WEBUI_BOOTSTRAP_PIPES contains duplicate Function IDs')
    if manifest_dir is None:
        for pipe in pipes:
            if pipe.content_file is not None and not pipe.content_file.is_absolute():
                raise ValueError(f'Bootstrap Pipe {pipe.id!r}: content_file requires an absolute path with inline JSON')
    return pipes, manifest_dir


async def read_bootstrap_pipe_content(pipe: BootstrapPipe, manifest_dir: Path | None) -> str:
    if pipe.content is not None:
        return pipe.content
    path = pipe.content_file
    assert path is not None  # Validated by BootstrapPipe.
    if manifest_dir is not None:
        path = manifest_dir / path
    try:
        return await asyncio.to_thread(path.read_text, encoding='utf-8')
    except (OSError, UnicodeError, ValueError):
        raise ValueError(f'Bootstrap Pipe {pipe.id!r}: content_file must point to a readable UTF-8 file') from None


async def reconcile_bootstrap_pipes(request: Request, *, prefer_database: bool) -> bool:
    """Import startup Pipes and report whether a nonempty manifest was configured."""
    if SAFE_MODE or not ENABLE_FUNCTIONS:
        return False

    pipes, manifest_dir = await read_bootstrap_pipes()
    model_forms = [model.for_pipe(pipe.id) for pipe in pipes for model in pipe.models]
    if len({model.id for model in model_forms}) != len(model_forms):
        raise ValueError('WEBUI_BOOTSTRAP_PIPES contains duplicate model IDs')

    if not pipes:
        return False
    provider_ids = await get_bootstrap_provider_ids(request) if model_forms else set()
    await commit_bootstrap_pipes(request, pipes, manifest_dir, model_forms, provider_ids, prefer_database)
    return True


async def commit_bootstrap_pipes(
    request: Request,
    pipes: list[BootstrapPipe],
    manifest_dir: Path | None,
    model_forms: list[ModelForm],
    provider_ids: set[str],
    prefer_database: bool,
) -> None:
    for attempt in range(3):
        try:
            async with get_async_db() as db, db.begin():
                await apply_bootstrap_pipes(
                    request, db, pipes, manifest_dir, model_forms, provider_ids, prefer_database
                )
            return
        except IntegrityError:
            # Concurrent workers can both have read the same missing ID.
            pass
        except HTTPException as error:
            if error.status_code != 409:
                raise ValueError('Invalid bootstrap Pipe valves or model configuration') from None
        except OperationalError as error:
            if getattr(error.orig, 'sqlite_errorcode', 0) & 0xFF != sqlite3.SQLITE_BUSY:
                raise RuntimeError('Could not save bootstrap Pipes and models') from None
        except StatementError:
            raise RuntimeError('Could not save bootstrap Pipes and models') from None
        await asyncio.sleep(0.05 * (attempt + 1))
    raise RuntimeError('Could not reconcile bootstrap Pipes and models after concurrent writes')


async def apply_bootstrap_pipes(
    request: Request,
    db: AsyncSession,
    pipes: list[BootstrapPipe],
    manifest_dir: Path | None,
    model_forms: list[ModelForm],
    provider_ids: set[str],
    prefer_database: bool,
) -> None:
    models, effective_models = await prepare_bootstrap_models(model_forms, db, prefer_database=prefer_database)
    prepared = []
    for pipe in pipes:
        existing = await Functions.get_function_by_id(pipe.id, db=db)
        try:
            candidate = await prepare_bootstrap_pipe(
                pipe, existing, db=db, manifest_dir=manifest_dir, prefer_database=prefer_database
            )
            if candidate:
                prepared.append((pipe, existing, candidate))
        except HTTPException:
            raise ValueError(f'WEBUI_BOOTSTRAP_PIPES: invalid valves for Pipe {pipe.id!r}') from None
    for pipe, existing, (updates, module) in prepared:
        try:
            await save_bootstrap_pipe(pipe, existing, updates, module, db)
        except HTTPException:
            raise ValueError(f'WEBUI_BOOTSTRAP_PIPES: invalid valves for Pipe {pipe.id!r}') from None
    if effective_models:
        await validate_bootstrap_model_targets(request, db, effective_models, provider_ids)
    for model, existing, owner_id in models:
        await save_bootstrap_model(model, existing, owner_id, db)


async def prepare_bootstrap_pipe(
    pipe: BootstrapPipe,
    existing: FunctionModel | None,
    *,
    db: AsyncSession,
    manifest_dir: Path | None,
    prefer_database: bool,
) -> tuple[dict, Any] | None:
    if existing and existing.type != 'pipe':
        raise ValueError(f'WEBUI_BOOTSTRAP_PIPES id {pipe.id!r} is already used by a non-Pipe Function')
    if existing and prefer_database:
        return None

    content = replace_imports(await read_bootstrap_pipe_content(pipe, manifest_dir))
    metadata = FunctionMeta(
        description=pipe.description, manifest=extract_frontmatter(content), toggle=False
    ).model_dump()
    updates = {'name': pipe.name, 'content': content, 'meta': metadata, 'is_active': True}
    if existing:
        current_metadata = existing.meta.model_dump()
        current = existing.model_dump(include={'name', 'content', 'is_active'})
        current['meta'] = {key: current_metadata.get(key) for key in metadata}
        updates = {key: value for key, value in updates.items() if current[key] != value}

    current_valves = await Functions.get_function_valves_by_id(pipe.id, db=db) if existing else None
    if pipe.valves is not None:
        if not existing or JSONCodec.dumps(current_valves or {}, sort_keys=True) != JSONCodec.dumps(
            pipe.valves, sort_keys=True
        ):
            updates['valves'] = pipe.valves
    if not updates:
        return None

    module, kind, _, _ = await load_function_module_by_id(pipe.id, content=content)
    if kind != 'pipe' or not callable(getattr(module, 'pipe', None)):
        raise ValueError(f'WEBUI_BOOTSTRAP_PIPES: {pipe.id!r} must define a Pipe with a callable pipe method')

    validate_valves(module, updates.get('valves', current_valves))
    return updates, module


async def save_bootstrap_pipe(
    pipe: BootstrapPipe,
    existing: FunctionModel | None,
    updates: dict,
    module: Any,
    db: AsyncSession,
) -> None:
    if existing is None:
        admin = await Users.get_super_admin_user(db=db)
        form = FunctionForm(id=pipe.id, name=updates['name'], content=updates['content'], meta=updates['meta'])
        await Functions.insert_new_function(
            admin.id if admin else None,
            'pipe',
            form,
            db=db,
            module=module,
            is_active=True,
            valves=updates.get('valves'),
            commit=False,
        )
        return

    if 'valves' in updates:
        updates = {**updates, 'valves': encrypt_valves(updates['valves'])}
    await Functions.update_function_by_id(
        pipe.id, updates, db=db, module=module, merge_meta='meta' in updates, commit=False
    )


def resolve_valves_schema_options(valves_class: type, schema: dict, user: Any = None) -> dict:
    """
    Resolve dynamic options in a Valves schema.

    For properties with `input.options`, this function handles two cases:
    - List: Used directly as dropdown options
    - String: Treated as method name, called to get options dynamically

    Usage in Valves:
        class UserValves(BaseModel):
            # Static options
            priority: str = Field(
                default="medium",
                json_schema_extra={
                    "input": {
                        "type": "select",
                        "options": ["low", "medium", "high"]
                    }
                }
            )

            # Dynamic options (method name)
            model: str = Field(
                default="",
                json_schema_extra={
                    "input": {
                        "type": "select",
                        "options": "get_model_options"
                    }
                }
            )

            @classmethod
            def get_model_options(cls, __user__=None) -> list[dict]:
                return [{"value": "gpt-4", "label": "GPT-4"}]

    Args:
        valves_class: The Valves or UserValves Pydantic model class
        schema: The JSON schema dict from valves_class.schema()
        user: Optional user object passed to methods that accept __user__

    Returns:
        Modified schema dict with resolved options
    """
    if not schema or 'properties' not in schema:
        return schema

    # Make a copy to avoid mutating the original
    schema = dict(schema)
    schema['properties'] = dict(schema.get('properties', {}))

    for prop_name, prop_schema in list(schema['properties'].items()):
        # Get the original field info from the Pydantic model
        if not hasattr(valves_class, 'model_fields'):
            continue

        field_info = valves_class.model_fields.get(prop_name)
        if not field_info:
            continue

        # Check json_schema_extra for options
        json_schema_extra = field_info.json_schema_extra
        if not json_schema_extra or not isinstance(json_schema_extra, dict):
            continue

        input_config = json_schema_extra.get('input')
        if not input_config or not isinstance(input_config, dict):
            continue

        options = input_config.get('options')
        if options is None:
            continue

        resolved_options = None

        # Case 1: options is already a list - use directly
        if isinstance(options, list):
            resolved_options = options

        # Case 2: options is a string - treat as method name
        elif isinstance(options, str) and options:
            method = getattr(valves_class, options, None)
            if method is None or not callable(method):
                log.warning(f"options '{options}' not found or not callable on {valves_class.__name__}")
                continue

            try:
                import inspect

                sig = inspect.signature(method)
                params = sig.parameters

                # Prepare kwargs based on what the method accepts
                kwargs = {}
                if '__user__' in params and user is not None:
                    kwargs['__user__'] = user.model_dump() if hasattr(user, 'model_dump') else user
                if 'user' in params and user is not None:
                    kwargs['user'] = user.model_dump() if hasattr(user, 'model_dump') else user

                resolved_options = method(**kwargs) if kwargs else method()

                # Validate return type
                if not isinstance(resolved_options, list):
                    log.warning(f"Method '{options}' did not return a list for {prop_name}")
                    continue

            except Exception as e:
                log.warning(f'Failed to resolve options for {prop_name}: {e}')
                continue
        else:
            # Invalid options type - skip
            continue

        # Update the schema with resolved options
        schema['properties'][prop_name] = dict(prop_schema)
        if 'input' not in schema['properties'][prop_name]:
            schema['properties'][prop_name]['input'] = {'type': 'select'}
        else:
            schema['properties'][prop_name]['input'] = dict(schema['properties'][prop_name].get('input', {}))
        schema['properties'][prop_name]['input']['options'] = resolved_options

    return schema


def extract_frontmatter(content):
    """
    Extract frontmatter as a dictionary from the provided content string.
    """
    frontmatter = {}
    frontmatter_started = False
    frontmatter_ended = False
    frontmatter_pattern = re.compile(r'^\s*([a-z_]+):\s*(.*)\s*$', re.IGNORECASE)

    try:
        lines = content.splitlines()
        if len(lines) < 1 or lines[0].strip() != '"""':
            # The content doesn't start with triple quotes
            return {}

        frontmatter_started = True

        for line in lines[1:]:
            if '"""' in line:
                if frontmatter_started:
                    frontmatter_ended = True
                    break

            if frontmatter_started and not frontmatter_ended:
                match = frontmatter_pattern.match(line)
                if match:
                    key, value = match.groups()
                    frontmatter[key.strip()] = value.strip()

    except Exception as e:
        log.exception(f'Failed to extract frontmatter: {e}')
        return {}

    return frontmatter


def replace_imports(content):
    """
    Replace the import paths in the content.
    """
    replacements = {
        'from utils': 'from open_webui.utils',
        'from apps': 'from open_webui.apps',
        'from main': 'from open_webui.main',
        'from config': 'from open_webui.config',
    }

    for old, new in replacements.items():
        content = content.replace(old, new)

    return content


# Let the care put into this work survive every
# import and transformation, and serve those who carry it forward.
async def load_tool_module_by_id(tool_id, content=None):
    """Prepare a Tool instance, frontmatter, and Python module without changing the live cache."""
    if not ENABLE_TOOLS:
        raise RuntimeError('Tools are disabled by ENABLE_PLUGINS or ENABLE_TOOLS')

    frontmatter = None
    if content is None:
        tool = await Tools.get_tool_by_id(tool_id)
        if not tool:
            raise Exception(f'Toolkit not found: {tool_id}')

        content = tool.content
    else:
        frontmatter = extract_frontmatter(content)
        # Install required packages found within the frontmatter.
        # Runs `pip install` via subprocess, which can take a long time;
        # offload to a thread so it doesn't block the event loop.
        await asyncio.to_thread(install_frontmatter_requirements, frontmatter.get('requirements', ''))

    content = replace_imports(content)
    module_name = f'tool_{tool_id}_{uuid.uuid4().hex}'
    module = types.ModuleType(module_name)
    sys.modules[module_name] = module

    # Give the module a real __file__; even dynamically loaded code wants an address.
    temp_file = tempfile.NamedTemporaryFile(delete=False)
    temp_file.close()
    try:
        with open(temp_file.name, 'w', encoding='utf-8') as f:
            f.write(content)
        module.__dict__['__file__'] = temp_file.name

        # Executing the modified content in the created module's namespace
        exec(content, module.__dict__)
        if frontmatter is None:
            frontmatter = extract_frontmatter(content)
        log.info('Loaded module: %s', module.__name__)

        # Look for the Tools class; the toolkit still needs someone to answer the door.
        if hasattr(module, 'Tools'):
            return module.Tools(), frontmatter, module
        else:
            raise Exception('No Tools class found in the module')
    except Exception as e:
        log.error(f'Error loading module: {tool_id}: {e}')
        raise e
    finally:
        os.unlink(temp_file.name)
        sys.modules.pop(module_name, None)


async def load_function_module_by_id(function_id: str, content: str | None = None):
    """Prepare a Function instance, type, frontmatter, and Python module without publishing it."""
    if not ENABLE_FUNCTIONS:
        raise RuntimeError('Functions are disabled by ENABLE_PLUGINS or ENABLE_FUNCTIONS')

    frontmatter = None
    if content is None:
        function = await Functions.get_function_by_id(function_id)
        if not function:
            raise Exception(f'Function not found: {function_id}')
        content = function.content
    else:
        frontmatter = extract_frontmatter(content)
        # `pip install` via subprocess can block for a long time; offload it.
        await asyncio.to_thread(install_frontmatter_requirements, frontmatter.get('requirements', ''))

    content = replace_imports(content)
    module_name = f'function_{function_id}_{uuid.uuid4().hex}'
    module = types.ModuleType(module_name)
    sys.modules[module_name] = module

    # Give the module a real __file__; even dynamically loaded code wants an address.
    temp_file = tempfile.NamedTemporaryFile(delete=False)
    temp_file.close()
    try:
        with open(temp_file.name, 'w', encoding='utf-8') as f:
            f.write(content)
        module.__dict__['__file__'] = temp_file.name

        # Execute the modified content in the created module's namespace
        exec(content, module.__dict__)
        if frontmatter is None:
            frontmatter = extract_frontmatter(content)
        log.info('Loaded module: %s', module.__name__)

        # Create appropriate object based on available class type in the module
        if hasattr(module, 'Pipe'):
            return module.Pipe(), 'pipe', frontmatter, module
        elif hasattr(module, 'Filter'):
            return module.Filter(), 'filter', frontmatter, module
        elif hasattr(module, 'Action'):
            return module.Action(), 'action', frontmatter, module
        elif hasattr(module, 'Event'):
            return module.Event(), 'event', frontmatter, module
        else:
            raise Exception('No Function class found in the module')
    except Exception as e:
        log.error(f'Error loading module: {function_id}: {e}')
        raise e
    finally:
        os.unlink(temp_file.name)
        sys.modules.pop(module_name, None)


def _state_cache(request, name: str) -> dict:
    if not hasattr(request.app.state, name):
        setattr(request.app.state, name, {})
    return getattr(request.app.state, name)


def get_tools_cache(request) -> dict:
    return _state_cache(request, 'TOOLS')


def get_tool_contents_cache(request) -> dict:
    return _state_cache(request, 'TOOL_CONTENTS')


def get_functions_cache(request) -> dict:
    return _state_cache(request, 'FUNCTIONS')


def get_function_contents_cache(request) -> dict:
    return _state_cache(request, 'FUNCTION_CONTENTS')


def set_tool_module_in_cache(request, tool_id, content, tool_module, source_module):
    previous = sys.modules.get(f'tool_{tool_id}')
    if previous is not None:
        sys.modules.pop(previous.__name__, None)
    sys.modules[source_module.__name__] = source_module
    sys.modules[f'tool_{tool_id}'] = source_module
    get_tools_cache(request)[tool_id] = tool_module
    get_tool_contents_cache(request)[tool_id] = content


def set_function_module_in_cache(request, function_id, content, function_module, source_module):
    previous = sys.modules.get(f'function_{function_id}')
    if previous is not None:
        sys.modules.pop(previous.__name__, None)
    sys.modules[source_module.__name__] = source_module
    sys.modules[f'function_{function_id}'] = source_module
    get_functions_cache(request)[function_id] = function_module
    get_function_contents_cache(request)[function_id] = content


async def get_tool_module_from_cache(request, tool_id, load_from_db=True):
    if not ENABLE_TOOLS:
        raise RuntimeError('Tools are disabled by ENABLE_PLUGINS or ENABLE_TOOLS')

    tools_cache = get_tools_cache(request)
    tool_contents_cache = get_tool_contents_cache(request)
    content = None

    if load_from_db:
        # Always load from the database by default
        tool = await Tools.get_tool_by_id(tool_id)
        if not tool:
            raise Exception(f'Tool not found: {tool_id}')
        content = tool.content

        if tool_id in tool_contents_cache and tool_id in tools_cache:
            if tool_contents_cache[tool_id] == content:
                return tools_cache[tool_id], None

    else:
        if tool_id in tools_cache:
            return tools_cache[tool_id], None

    tool_module, frontmatter, source_module = await load_tool_module_by_id(tool_id, content)
    set_tool_module_in_cache(request, tool_id, content, tool_module, source_module)

    return tool_module, frontmatter


async def get_function_module_from_cache(
    request, function_id, function: FunctionModel | None = None, load_from_db=True
):
    if not ENABLE_FUNCTIONS:
        raise RuntimeError('Functions are disabled by ENABLE_PLUGINS or ENABLE_FUNCTIONS')

    functions_cache = get_functions_cache(request)
    function_contents_cache = get_function_contents_cache(request)
    content = None

    if load_from_db:
        # Always load from the database by default
        # This is useful for hooks like "inlet" or "outlet" where the content might change
        # and we want to ensure the latest content is used.

        if function is None:
            function = await Functions.get_function_by_id(function_id)
        if not function:
            raise Exception(f'Function not found: {function_id}')
        content = function.content

        if function_id in function_contents_cache and function_id in functions_cache:
            if function_contents_cache[function_id] == content:
                return functions_cache[function_id], None, None

    else:
        # Load from cache (e.g. "stream" hook)
        # This is useful for performance reasons

        if function_id in functions_cache:
            return functions_cache[function_id], None, None

    try:
        function_module, function_type, frontmatter, source_module = await load_function_module_by_id(
            function_id, content
        )
    except Exception:
        await Functions.update_function_by_id(function_id, {'is_active': False})
        raise

    set_function_module_in_cache(request, function_id, content, function_module, source_module)

    return function_module, function_type, frontmatter


_installed_requirements = set()


def install_frontmatter_requirements(requirements: str):
    global _installed_requirements
    if not ENABLE_PIP_INSTALL_FRONTMATTER_REQUIREMENTS:
        log.info('ENABLE_PIP_INSTALL_FRONTMATTER_REQUIREMENTS is disabled, skipping installation of requirements.')
        return

    if OFFLINE_MODE:
        log.info('Offline mode enabled, skipping installation of requirements.')
        return

    if requirements:
        try:
            req_list = [req.strip() for req in requirements.split(',')]
            new_reqs = [req for req in req_list if req and req not in _installed_requirements]

            if not new_reqs:
                return

            log.info('Installing requirements: %s', ' '.join(new_reqs))
            subprocess.check_call(
                [sys.executable, '-m', 'pip', 'install'] + PIP_OPTIONS + new_reqs + PIP_PACKAGE_INDEX_OPTIONS
            )
            _installed_requirements.update(new_reqs)
        except Exception as e:
            log.error(f'Error installing packages: {" ".join(new_reqs)}')
            raise e

    else:
        log.info('No requirements found in frontmatter.')


async def install_tool_and_function_dependencies():
    """
    Install all dependencies for all admin tools and active functions.

    By first collecting all dependencies from the frontmatter of each tool and function,
    and then installing them using pip. Duplicates or similar version specifications are
    handled by pip as much as possible.
    """
    if not ENABLE_TOOLS and not ENABLE_FUNCTIONS:
        log.info('Tools and Functions are disabled, skipping their dependencies.')
        return

    function_list = await Functions.get_functions(active_only=True) if ENABLE_FUNCTIONS else []
    tool_list = await Tools.get_tools(active_only=True) if ENABLE_TOOLS else []

    all_dependencies = ''
    try:
        for function in function_list:
            frontmatter = extract_frontmatter(replace_imports(function.content))
            if dependencies := frontmatter.get('requirements'):
                all_dependencies += f'{dependencies}, '
        for tool in tool_list:
            # Only install requirements for admin tools
            if tool.user and tool.user.role == 'admin':
                frontmatter = extract_frontmatter(replace_imports(tool.content))
                if dependencies := frontmatter.get('requirements'):
                    all_dependencies += f'{dependencies}, '

        # `pip install` via subprocess can block for a long time; offload it.
        await asyncio.to_thread(install_frontmatter_requirements, all_dependencies.strip(', '))
    except Exception as e:
        log.error(f'Error installing requirements: {e}')
