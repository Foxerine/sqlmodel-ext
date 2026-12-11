"""
SQLModelBase and __DeclarativeMeta metaclass.

Provides a smart metaclass that handles:
- Automatic ``table=True`` for classes with TableBaseMixin
- Convenient keyword arguments (polymorphic_on, polymorphic_identity, etc.)
- Joined Table Inheritance (JTI) support
- Single Table Inheritance (STI) via registry.map_imperatively()
- Annotated sa_type extraction and injection
- ``partial=True`` PATCH DTOs with tri-state (``Unset | T``) fields
- Opt-in ``omitted_sentinel`` wire value for callers that cannot omit keys
- Rejection of value constraints attached to a union instead of to one of its members
- Python 3.14 (PEP 649) compatibility
"""
import ast
import contextlib
import copy
import dataclasses
import logging
import re
import sys
import inspect
import types
import typing
import warnings
from collections.abc import Generator
from collections.abc import Iterable
from collections.abc import Iterator
from collections.abc import Mapping
from collections.abc import Sequence
from contextvars import ContextVar
from typing import Any, NamedTuple, Self, get_args, get_origin

from pydantic import AliasChoices, BaseModel, Discriminator, GetCoreSchemaHandler, model_validator
from pydantic import Field as PydanticField
from pydantic._internal._config import ConfigWrapper  # Internal API: a model's config as Pydantic's schema generation reads it; same signature 2.12 - 2.14
from pydantic._internal._generate_schema import GenerateSchema  # Internal API: subclassed by _ConstraintRecorder; the overridden methods have the same signatures 2.12 - 2.14 and are checked at import
from pydantic._internal._generate_schema import filter_field_decorator_info_by_field  # Internal API: the decorators Pydantic applies to a field; same signature 2.12 - 2.14
from pydantic._internal._generics import get_model_typevars_map  # Internal API: a model's type-parameter substitutions as Pydantic passes them to GenerateSchema; same signature 2.12 - 2.14
from pydantic._internal._schema_generation_shared import CallbackGetCoreSchemaHandler  # Internal API: the handler Pydantic's _get_wrapped_inner_schema returns; same signature 2.12 - 2.14
from pydantic._internal._known_annotated_metadata import (  # Internal API: Pydantic's own reading of constraint metadata; same signatures 2.12 - 2.14
    collect_known_metadata,
    expand_grouped_metadata,
)
from pydantic._internal._mock_val_ser import set_model_mocks  # Internal API: marks a model not built, as Pydantic does on a forced rebuild; set_model_mocks(cls) works 2.12 - 2.14
from pydantic._internal._model_construction import unpack_lenient_weakvaluedict  # Internal API: reads __pydantic_parent_namespace__ as Pydantic does; same signature 2.12 - 2.14
from pydantic._internal._namespace_utils import MappingNamespace, NamespacesTuple, NsResolver  # Internal API: the namespaces Pydantic resolves a model's annotations in; same signatures 2.12 - 2.14
from pydantic._internal._typing_extra import eval_type  # Internal API: evaluates a string annotation as Pydantic does; same signature 2.12 - 2.14
from pydantic._internal._typing_extra import parent_frame_namespace  # Internal API: the caller namespace model_rebuild() uses; same signature 2.12 - 2.14
from pydantic.fields import FieldInfo
from pydantic.json_schema import GenerateJsonSchema, JsonSchemaValue
from pydantic_core import core_schema as pydantic_core_schema
from pydantic_core import PydanticUndefined as Undefined
from sqlalchemy import Column, Table, inspect as sa_inspect
from sqlalchemy.orm import Mapped, declared_attr, relationship as sa_relationship
from sqlmodel import Field, SQLModel
from sqlmodel._compat import (  # Internal API: where sqlmodel.main imports these from
    SQLModelConfig,
    is_table_model_class,
    get_relationship_to,
)
from sqlmodel.main import (
    SQLModelMetaclass,
    FieldInfo as SQLModelFieldInfo,  # Internal API: stable since sqlmodel 0.0.22
    FieldInfoMetadata,  # Internal API: pydantic-rebuild-safe sa_type carrier
    get_column_from_field,  # Internal API: stable since sqlmodel 0.0.22
)

if typing.TYPE_CHECKING:
    from pydantic._internal._schema_generation_shared import GetJsonSchemaFunction  # Internal API: a type alias Pydantic defines for type checkers only

# sqlmodel 0.0.32+ FieldInfoMetadata is a @dataclass whose auto-generated
# __eq__ causes __hash__ = None.  Annotated[T, FieldInfoMetadata(...)] then
# becomes unhashable, breaking FastAPI's OpenAPI set-based dedup in
# get_definitions().  Restore identity-based hashing until upstream fixes it.
# Ref: https://github.com/fastapi/sqlmodel/pull/1889
if getattr(FieldInfoMetadata, '__hash__') is None:
    FieldInfoMetadata.__hash__ = object.__hash__  # pyright: ignore[reportAttributeAccessIssue]  # the dataclass stub declares __hash__ as None -- that is the upstream defect being patched here

# sqlmodel's FieldInfoMetadata fields default to sqlmodel's own Undefined
# sentinel (distinct from pydantic_core PydanticUndefined imported above);
# capture it to detect "sa_type not yet set" without importing sqlmodel internals.
_FIM_UNSET_SA_TYPE = FieldInfoMetadata().sa_type

# Import _compat for side effects (Python 3.14 monkey-patches)
from sqlmodel_ext import _compat as _compat  # noqa: F401  # redundant alias marks the import as intentional

from sqlmodel_ext._type_unwrap import TYPING_UNION
from sqlmodel_ext._sa_type import (
    extract_sa_type_from_annotation,
    resolve_annotations,
    evaluate_annotation_from_string,
)
from sqlmodel_ext.constants import OPTIMISTIC_LOCK_VERSION_COLUMN
from sqlmodel_ext.unset import (
    OMITTED_SENTINEL,
    SCHEMA_ANNOTATION_KEYS,
    SENTINEL_SCHEMA_BRANCH,
    Unset,
)

# JSON100K / JSONList100K need the optional ``orjson`` dependency
# (``sqlmodel-ext[postgresql]``). Without it those types cannot be used at all,
# so there is nothing to check. Only a missing ``orjson`` is tolerated -- any
# other import failure is a bug and must surface.
try:
    from sqlmodel_ext.field_types.dialects.postgresql.jsonb_types import (
        JSON100K,
        JSONList100K,
        ensure_json_within_limits,
    )
except ModuleNotFoundError as _exc:
    if _exc.name != 'orjson':
        raise
    _orjson_checked_types: tuple[type, ...] = ()
    _ensure_json_within_limits: typing.Callable[[Any], None] | None = None
else:
    _orjson_checked_types = (JSON100K, JSONList100K)
    _ensure_json_within_limits = ensure_json_within_limits

# Python 3.14+ support
if sys.version_info >= (3, 14):
    # Statically unreachable at the checker's pythonVersion 3.12 (lowest supported); runs on 3.14+.
    import annotationlib  # noqa: F401  # pyright: ignore[reportUnreachable]
else:
    annotationlib = None

logger = logging.getLogger(__name__)


_ATTRS_WHERE_NONE_IS_A_REAL_VALUE = frozenset({'default'})
"""
FieldInfo attributes on which ``None`` is an explicit, legitimate value rather than "not set".

For ``default``, ``None`` and ``PydanticUndefined`` mean opposite things:
the former is "the default value is None" (the field is optional), the latter
is "there is no default" (the field is required). Any loop that skips
"unset" attributes with ``if value is None: continue`` must exempt the
attributes listed here; otherwise an explicit ``default=None`` is dropped and
the field silently becomes required.

.. warning::

   This set is a registry of attributes **confirmed** to need the exemption,
   not a claim that ``None`` means "unset" for every other attribute. For
   example, in plain Pydantic ``Field(alias=None)`` placed after
   ``Field(alias='old')`` clears the alias. Verify an attribute's ``None``
   semantics (both in plain Pydantic and through this metaclass) before
   adding it here.
"""


def _merge_field_info_attrs(target: SQLModelFieldInfo, source: FieldInfo) -> None:
    """
    Merge explicitly-set attributes from ``source`` into ``target``.

    Only used by the metaclass's final restore step (step 7), where ``source``
    is the field Pydantic built **from** ``target`` and ``target`` gets back
    the values Pydantic filled in; there ``None`` never means "cleared", so
    skipping it is correct. It is **not** a field-declaration merge: the
    ``Field(...)`` objects of one declaration (several ``Field`` in one
    ``Annotated``, an alias plus a right-hand ``= Field(...)``) follow
    Pydantic's resolution, ``None`` included (see ``_inherit_resolved_field``).
    Merges attributes dynamically (via ``__slots__`` / ``__annotations__`` / ``__dict__``),
    no hardcoded attribute names — upstream additions are handled automatically.

    ``source`` is typed as Pydantic's base ``FieldInfo``: it is only read, and
    callers may hand in either flavor. ``target`` is written and must be a
    ``SQLModelFieldInfo``.

    Skipped source values: ``PydanticUndefined``; ``None`` (except for the
    attributes in ``_ATTRS_WHERE_NONE_IS_A_REAL_VALUE``); empty containers; and
    ``False`` for a boolean flag that is already ``True`` on the target (so
    ``unique=False`` never switches off an inherited ``unique=True``).
    """
    attr_names: set[str] = set()
    for klass in type(source).__mro__:
        for slot in getattr(klass, '__slots__', ()):
            if not slot.startswith('_'):
                attr_names.add(slot)
        for ann in getattr(klass, '__annotations__', {}):
            if not ann.startswith('_'):
                attr_names.add(ann)
    for key in (vars(source) if hasattr(source, '__dict__') else ()):
        if not key.startswith('_'):
            attr_names.add(key)

    # metadata lists should be merged, not replaced
    attr_names.discard('metadata')

    for attr_name in attr_names:
        try:
            val = getattr(source, attr_name)
        except AttributeError:
            continue

        # ``default=None`` is an explicit value, not "unset" -- skipping it
        # would make ``Annotated[X, Field(...), Field(default=None)]`` required.
        if val is Undefined:
            continue
        if val is None and attr_name not in _ATTRS_WHERE_NONE_IS_A_REAL_VALUE:
            continue
        if isinstance(val, (list, dict, set)) and not val:
            continue

        # Boolean flags (unique, primary_key, etc.): don't overwrite True with False
        if isinstance(val, bool) and not val:
            current = getattr(target, attr_name, None)
            if isinstance(current, bool) and current:
                continue

        try:
            setattr(target, attr_name, val)
        except (AttributeError, TypeError):
            continue  # read-only slot

    # Merge metadata lists (Pydantic validator metadata like MaxLen, etc.)
    source_meta = getattr(source, 'metadata', None)
    if source_meta:
        raw_target_meta = getattr(target, 'metadata', None)
        target_meta = list(raw_target_meta) if raw_target_meta is not None else []
        target.metadata = _merge_sqlmodel_metadata_carrier(target_meta, list(source_meta))


def _merge_sqlmodel_metadata_carrier(
        target_meta: list[Any],
        source_meta: list[Any],
) -> list[Any]:
    """
    Concatenate two FieldInfo ``metadata`` lists, folding SQLModel's ``FieldInfoMetadata`` carriers into one.

    Since sqlmodel 0.0.32, ``Field(primary_key=..., sa_type=..., ...)`` stores the
    SQLModel-specific attributes in a ``FieldInfoMetadata`` entry of
    ``metadata``, and SQLModel reads only the **first** such entry. Plain
    concatenation would therefore let an earlier, all-unset carrier shadow the
    values set by the later source. Only ``_merge_field_info_attrs`` (the
    metaclass's restore step) uses it; the carriers of one field declaration
    are folded by ``_fold_column_carriers``.

    Set values of the source carrier are folded into a **copy** of the target
    carrier (carriers inside type aliases are shared singletons and must not be
    mutated), using the same rule as ``_merge_field_info_attrs``: ``False`` never
    overwrites ``True``. All other metadata is concatenated unchanged.
    """
    target_fim_index = next(
        (i for i, m in enumerate(target_meta) if isinstance(m, FieldInfoMetadata)), None,
    )
    merged = list(target_meta)
    for item in source_meta:
        if not isinstance(item, FieldInfoMetadata) or target_fim_index is None:
            merged.append(item)
            continue
        folded = copy.copy(merged[target_fim_index])
        for fim_field in dataclasses.fields(item):
            value = getattr(item, fim_field.name)
            if value is _FIM_UNSET_SA_TYPE:
                continue
            current = getattr(folded, fim_field.name)
            if value is False and current is True:
                continue
            setattr(folded, fim_field.name, value)
        merged[target_fim_index] = folded
    return merged


_PYDANTIC_FIELD_ATTRS: tuple[str, ...] = tuple(
    slot for slot in FieldInfo.__slots__ if not slot.startswith('_') and slot not in ('annotation', 'metadata')
)
"""
Public Pydantic ``FieldInfo`` attributes an inherited field takes verbatim from the base's resolved field.

``annotation`` is excluded (the class annotation supplies it) and so is
``metadata`` (merged separately by ``_inherit_resolved_field``).
"""


def _inherit_resolved_field(
        alias_fis: list[SQLModelFieldInfo],
        base_fi: FieldInfo,
        annotation_metadata: list[Any],
) -> SQLModelFieldInfo:
    """
    Build the ``FieldInfo`` of a table-class field from Pydantic's resolution of its declaration.

    ``base_fi`` is the field as Pydantic resolves the declaration
    ``name: Alias [= value]``: the base class's entry in ``model_fields`` for
    an inherited field; ``FieldInfo.from_annotated_attribute`` for a
    declaration with a right-hand side (``= Field(...)`` or a plain value) in
    the table class itself; ``FieldInfo.from_annotation`` for one without.
    Pydantic has merged every ``Field(...)`` of the declaration into it -- the
    ones inside the ``Annotated`` (later ones override earlier ones, ``None``
    included) and the right-hand one (which overrides them all). ``alias_fis``
    are the SQLModel ``Field(...)`` objects found in the annotation, in
    declaration order. ``base_fi`` is the single source of truth for the field:

    - **Pydantic attributes** (``default`` / ``default_factory`` / ``alias`` /
      ``validation_alias`` / ``serialization_alias`` / ``title`` /
      ``description`` / ``examples`` / ``exclude`` / ``frozen`` / ...) are
      taken from ``base_fi`` verbatim, ``None`` included: ``Field(alias=None)``
      clears an earlier ``alias`` and the table class must see the same field
      as a non-table class does. They are passed to the constructor so that
      Pydantic records every one of them as explicitly set -- the same
      treatment Pydantic gives a resolved ``FieldInfo`` reused as a default.
      Setting them afterwards (``fi.default = value``) would not record them:
      Pydantic would then drop them when it builds the field and its core
      schema, while ``model_fields`` (restored by the metaclass) keeps them.
    - **Metadata** starts from ``base_fi.metadata`` minus ``annotation_metadata``:
      the metadata Pydantic collects from the rebuilt class annotation (the
      ``Annotated`` arguments other than the SQLModel ``Field``, e.g. an
      ``AfterValidator``). Pydantic adds those again when it builds the
      field, so keeping them here would run such a validator twice. Each
      annotation item removes one equal item. Items of the ``alias_fis``
      metadata whose type ``base_fi`` lacks are appended: an alias nested in a
      union (``Alias | None``) is not merged by Pydantic at field level, so its
      constraints (``MaxLen`` -> column length) are absent from ``base_fi``.
    - **Column attributes**: SQLModel reads only the first ``FieldInfoMetadata``
      carrier. All carriers of the declaration are folded into one (see
      ``_fold_column_carriers``), by the precedence Pydantic applies to the
      Pydantic attributes: the carriers of ``base_fi`` that are not the
      annotation's (those of the right-hand ``Field``) first, then the
      annotation's from the last ``Field`` to the first. The folded values
      are also set as instance attributes for readers using
      ``getattr(field, 'primary_key')``.

    Neither ``alias_fis`` nor their carriers are mutated.
    """
    kwargs: dict[str, Any] = {name: getattr(base_fi, name) for name in _PYDANTIC_FIELD_ATTRS}
    inherited = SQLModelFieldInfo(**kwargs)

    alias_meta = [item for alias_fi in alias_fis for item in alias_fi.metadata]
    alias_carriers = [item for item in alias_meta if isinstance(item, FieldInfoMetadata)]
    base_types = {type(item) for item in base_fi.metadata}
    base_meta = list(base_fi.metadata)
    for item in annotation_metadata:
        base_meta.remove(item)
    right_hand_carriers = [
        item for item in base_meta
        if isinstance(item, FieldInfoMetadata) and not any(item is c for c in alias_carriers)
    ]
    metadata = [item for item in base_meta if not isinstance(item, FieldInfoMetadata)]
    metadata += [
        item for item in alias_meta
        if not isinstance(item, FieldInfoMetadata) and type(item) not in base_types
    ]
    carrier = _fold_column_carriers(right_hand_carriers + alias_carriers[::-1])
    if carrier is not None:
        metadata.append(carrier)
        for fim_field in dataclasses.fields(carrier):
            value = getattr(carrier, fim_field.name)
            if value is not _FIM_UNSET_SA_TYPE:
                setattr(inherited, fim_field.name, value)
    inherited.metadata = metadata
    return inherited


def _fold_column_carriers(carriers: list[FieldInfoMetadata]) -> FieldInfoMetadata | None:
    """
    Fold ``FieldInfoMetadata`` carriers, ordered by precedence, into a new one.

    An earlier carrier's set value wins; a later carrier only fills attributes
    the earlier ones left unset -- except that ``True`` replaces an earlier
    ``False``, so ``unique=False`` never switches off ``unique=True`` set
    elsewhere in the declaration. The result is always a **copy** (carriers
    inside type aliases are shared singletons and are later written to, e.g.
    by ``_durably_set_sa_type``). ``None`` when there is no carrier.
    """
    if not carriers:
        return None
    folded = copy.copy(carriers[0])
    for later in carriers[1:]:
        for fim_field in dataclasses.fields(later):
            value = getattr(later, fim_field.name)
            if value is _FIM_UNSET_SA_TYPE:
                continue
            current = getattr(folded, fim_field.name)
            if current is _FIM_UNSET_SA_TYPE or (current is False and value is True):
                setattr(folded, fim_field.name, value)
    return folded


def _find_field_info_in_annotated(annotation: Any) -> SQLModelFieldInfo | None:
    """
    Build a right-hand ``Field`` for ``Annotated[T, Field(...)]`` that changes nothing Pydantic resolves.

    Used by the metaclass sa_type injection loop. When a field is declared
    ``Annotated[X, Field(default_factory=list, ...)]`` *without* an explicit
    ``= ...`` assignment, ``attrs[field_name]`` is ``Undefined``. Replacing
    it with a fresh ``Field(sa_type=sa_type)`` would discard the user's
    Field metadata (``default_factory``, ``max_length``, validators, ...)
    that lives inside the Annotated args. The bug only surfaces after 2+
    levels of inheritance: single-class instantiation goes through
    Pydantic's native Annotated path and works, but child classes rebuild
    ``model_fields`` from the clobbered ``attrs`` and the field becomes
    silently ``is_required=True``.

    The returned field carries Pydantic's own resolution of the annotation
    (every ``Field`` in it merged, later ones overriding earlier ones,
    ``None`` included) with every Pydantic attribute explicitly set, so
    Pydantic, merging it back in as the right-hand side, gets the same field
    as without it. Its only metadata is the folded column carrier, to which
    the caller attaches ``sa_type``; the annotation's constraints stay in the
    annotation. Reached for non-table classes only: a table class's
    annotation has already been stripped of its SQLModel ``Field``s by
    ``_recover_annotated_sqlmodel_fields``.

    :param annotation: Field type annotation
    :returns: A new SQLModelFieldInfo (safe to mutate), or None
    """
    if get_origin(annotation) is not typing.Annotated:
        return None
    sqlmodel_fis: list[SQLModelFieldInfo] = [
        arg for arg in get_args(annotation)[1:] if isinstance(arg, SQLModelFieldInfo)
    ]
    if not sqlmodel_fis:
        return None
    resolved = FieldInfo.from_annotation(annotation)
    return _inherit_resolved_field(sqlmodel_fis, resolved, list(resolved.metadata))


def _durably_set_sa_type(field_info: Any, sa_type: Any) -> None:
    """
    Inject ``sa_type`` so it survives Pydantic's model_fields rebuild.

    Root cause this fixes: the metaclass extracts ``sa_type`` from
    ``Array[T]`` / custom Annotated handlers and must hand it to SQLModel's
    column builder. A plain ``setattr(field_info, 'sa_type', sa_type)`` is
    LOST: ``SQLModelMetaclass.__new__`` (invoked from our ``super().__new__``)
    runs ``get_column_from_field`` *before* step-7's SQLModelFieldInfo
    restore, and Pydantic has by then rebuilt ``model_fields`` into fresh
    FieldInfo objects that never saw the post-hoc attribute. The previous
    code only fixed the no-``= Field(...)`` branch (c00696c); the explicit
    ``Array[T] = Field(default_factory=list)`` form still raised
    ``<class 'list'> has no matching SQLAlchemy type``.

    Fix: write ``sa_type`` into a ``FieldInfoMetadata`` entry inside the
    FieldInfo's pydantic ``metadata`` list — the exact channel SQLModel's
    own ``Field(sa_type=...)`` uses and which ``get_sqlalchemy_type``
    (via ``_get_sqlmodel_field_value``) reads *first*. Pydantic preserves
    the ``metadata`` list across rebuilds, so the type survives into the
    column build. The instance attribute is also set as a belt-and-braces
    fallback for any direct ``getattr(field_info, 'sa_type')`` reader.

    :param field_info: target FieldInfo (user's Field or recovered Annotated FI)
    :param sa_type: SQLAlchemy type extracted from the annotation handler
    """
    md = list(getattr(field_info, 'metadata', None) or [])
    existing = next(
        (m for m in md if isinstance(m, FieldInfoMetadata)), None
    )
    if existing is not None:
        if existing.sa_type is _FIM_UNSET_SA_TYPE:
            existing.sa_type = sa_type
    else:
        md.append(FieldInfoMetadata(sa_type=sa_type))
        field_info.metadata = md
    if getattr(field_info, 'sa_type', Undefined) is Undefined:
        try:
            field_info.sa_type = sa_type
        except (AttributeError, TypeError):
            pass


def _annotation_contains_orjson_checked_type(annotation: Any) -> bool:
    """
    Whether the annotation tree contains ``JSON100K`` / ``JSONList100K``.

    Looks through ``Annotated`` / unions / generic containers. Used by
    ``SQLModelBase.__pydantic_init_subclass__`` to discover, at class creation,
    the fields that need a construction-time serializability check -- the
    type annotation is the declaration, no manual registration needed.
    Always ``False`` when ``orjson`` is not installed.
    """
    if any(annotation is checked for checked in _orjson_checked_types):
        return True
    return any(_annotation_contains_orjson_checked_type(arg) for arg in get_args(annotation))


_UNION_CONSTRAINTS: typing.Final = frozenset({'union_mode'})
"""The constraints Pydantic defines for a union itself; every other known constraint on a union is rejected."""


_rebuild_namespace: ContextVar[tuple[type[BaseModel], MappingNamespace] | None] = ContextVar(
    '_rebuild_namespace', default=None,
)
"""
The model ``SQLModelBase.model_rebuild()`` is completing, with the namespace it completes it in.

Pydantic resolves the rebuild's annotations in that namespace but does not keep
it: neither the class nor ``__pydantic_on_complete__`` receives it, and the
union check generates the fields' schemas again in the same namespace
(``_ConstraintRecorder``).
"""


def _known_constraints(metadata: Sequence[Any]) -> list[str]:
    """The constraints Pydantic knows among ``metadata``, except ``union_mode`` (meant for a union)."""
    known, _ = collect_known_metadata(expand_grouped_metadata(metadata))
    return sorted(name for name in known if name not in _UNION_CONSTRAINTS)


_UNION_SCHEMA_TYPES: typing.Final = frozenset({'union', 'tagged-union', 'nullable', 'missing-sentinel'})
"""The core schema types that stand for a union of values (``T | None`` is ``nullable``, ``Unset | T`` is ``missing-sentinel``)."""

_GENERATE_SCHEMA_METHODS: typing.Final = (
    '_apply_annotations',
    '_apply_discriminator_to_union',
    '_apply_model_serializers',
    '_apply_single_annotation',
    '_common_field_schema',
    '_computed_field_schema',
    '_get_args_resolving_forward_refs',
    '_get_wrapped_inner_schema',
)
"""The methods of Pydantic's ``GenerateSchema`` that ``_ConstraintRecorder`` overrides or calls."""

if _missing_methods := [name for name in _GENERATE_SCHEMA_METHODS if not callable(getattr(GenerateSchema, name, None))]:
    # Present with the same signatures in Pydantic 2.12 - 2.14. Without them the overrides would
    # never run and every field would pass the union check unnoticed; fail loudly instead.
    raise ImportError(
        f"sqlmodel-ext uses pydantic's GenerateSchema.{', GenerateSchema.'.join(_missing_methods)}, "
        + "which this pydantic version does not have; install a sqlmodel-ext release that supports it."
    )

try:
    # Internal API: the reference Pydantic's ``_model_schema`` generates a model under (Pydantic 2.14 has it, 2.12 not).
    from pydantic._internal._type_refs import model_type_ref
    _model_reference: typing.Callable[[type[BaseModel]], str] | None = model_type_ref
except ImportError:  # Pydantic 2.12: its guard computes the reference from the model itself
    _model_reference = None

_MODEL_GUARD: typing.Final = 'get_schema_or_ref' if _model_reference is None else 'get_definition_ref_schema'
"""
The context Pydantic's ``_model_schema`` generates a model inside, on the generator's definitions.

Inside it a reference to the model itself is a reference to its definition
(``_ConstraintRecorder._inside``).
"""

_PydanticDefinitions = type(GenerateSchema(ConfigWrapper({}, check=False)).defs)
"""Pydantic's class of a generator's definitions (``GenerateSchema.defs``), subclassed by ``_RecorderDefinitions``."""

if _missing_definitions_methods := [
    name for name in (_MODEL_GUARD, 'unpack_definitions', 'get_schema_from_ref')
    if not callable(getattr(_PydanticDefinitions, name, None))
]:
    raise ImportError(
        f"sqlmodel-ext uses pydantic's GenerateSchema.defs.{', GenerateSchema.defs.'.join(_missing_definitions_methods)}, "
        + "which this pydantic version does not have; install a sqlmodel-ext release that supports it."
    )


class _RecorderDefinitions(_PydanticDefinitions):
    """
    Pydantic's definitions, with those of a model built already kept apart (``unpack_definitions``): only looked up.

    Pydantic stores the definitions of a model built already, used in a
    field, under their references: a type alias it uses as well is then not
    generated again here, and replaces the one generated here before. The
    hooks in it would go unseen (``_ConstraintRecorder``), and what a
    reference here was made out of would change. Kept apart, they are found
    by ``get_schema_from_ref`` alone: a type met here is generated here --
    the same definition, its hooks seen -- and one generated here is not
    replaced. Not what Pydantic keeps for metadata applied to a ``ref``
    (``metadata_key``): what a built model made for the same metadata on the
    same alias was made by hooks not seen here. What a built model validates
    itself is not checked.
    """

    def __init__(self) -> None:
        super().__init__()
        self._unpacked: dict[str, pydantic_core_schema.CoreSchema] = {}
        """The definitions ``unpack_definitions`` met, by reference: the first under each."""
        self.metadata_key: str | None = None
        """
        While Pydantic applies metadata (``_ConstraintRecorder._apply_single_annotation``): the reference it looks up what it keeps for it under, ``<ref>_<repr(metadata)>``.

        Not looked up among the definitions kept apart: Pydantic applies the
        metadata here instead.
        """

    @typing.override
    def unpack_definitions(self, schema: pydantic_core_schema.DefinitionsSchema) -> pydantic_core_schema.CoreSchema:
        """Keep the definitions of ``schema`` apart, and return its inner schema, as Pydantic's does."""
        for definition in schema['definitions']:
            if (ref := definition.get('ref')) is not None:
                _ = self._unpacked.setdefault(ref, definition)
        return schema['schema']

    @typing.override
    def get_schema_from_ref(self, ref: str) -> pydantic_core_schema.CoreSchema | None:
        """The definition under ``ref``: generated here, otherwise kept apart (unless ``ref`` is the ``metadata_key``)."""
        if (schema := super().get_schema_from_ref(ref)) is not None or ref == self.metadata_key:
            return schema
        return self._unpacked.get(ref)

    @contextlib.contextmanager
    def all_stored(self) -> Generator[None]:
        """
        The definitions kept apart stored among the others meanwhile (those not generated here), as Pydantic stores them.

        For Pydantic's code that reads them directly rather than through
        ``get_schema_from_ref`` (applying a discriminator to a union of models
        built already), generating nothing meanwhile.
        """
        added = {ref: definition for ref, definition in self._unpacked.items() if ref not in self._definitions}
        self._definitions.update(added)
        try:
            yield
        finally:
            for ref, definition in added.items():
                if self._definitions.get(ref) is definition:
                    del self._definitions[ref]


_NOTHING_CHOSEN: typing.Final[frozenset[int]] = frozenset()
"""No hook's own choices gone through yet (``_ConstraintRecorder._validates_union``)."""

_VALUE_WRAPPER_TYPES: typing.Final = frozenset({
    'nullable', 'missing-sentinel', 'default', 'custom-error', 'json', 'definitions',
    'function-before', 'function-after', 'function-wrap',
})
"""
Schema types whose ``'schema'`` is handed the whole value.

Not every schema with a ``'schema'`` is one: that of a ``model`` or
``dataclass`` validates the fields (or the root) of an instance, which is
what the schema produces.
"""


def _value_children(schema: pydantic_core_schema.CoreSchema) -> list[pydantic_core_schema.CoreSchema]:
    """
    The schemas ``schema`` hands the whole value to.

    That is the ``'schema'`` a wrapper wraps (``_VALUE_WRAPPER_TYPES``), the
    ``steps`` of a ``chain``, both sides of ``json-or-python`` and
    ``lax-or-strict``. Not the items, fields or choices of a container or
    union, nor what a ``model`` or ``dataclass`` validates: those get parts of
    the value. Definition references are not followed.
    """
    children: list[pydantic_core_schema.CoreSchema] = []
    if schema['type'] in _VALUE_WRAPPER_TYPES and (inner := schema.get('schema')) is not None:
        children.append(inner)
    if schema['type'] == 'chain':
        children.extend(schema['steps'])
    elif schema['type'] == 'json-or-python':
        children.extend((schema['json_schema'], schema['python_schema']))
    elif schema['type'] == 'lax-or-strict':
        children.extend((schema['lax_schema'], schema['strict_schema']))
    return children


def _value_schemas(schema: pydantic_core_schema.CoreSchema) -> Iterator[pydantic_core_schema.CoreSchema]:
    """``schema`` and, depth first, every schema it hands the whole value to (``_value_children``)."""
    yield schema
    for child in _value_children(schema):
        yield from _value_schemas(child)


class _Declared(NamedTuple):
    """The type a schema hook was handed, with what Pydantic generated it in -- for when the hook obtained no schema."""

    annotation: Any
    model: type | None
    """The innermost model, dataclass or ``TypedDict`` being generated (Pydantic's model-type stack)."""
    field_name: str | None
    config_wrapper: ConfigWrapper
    namespace: NamespacesTuple
    """The namespace Pydantic resolved names in at that point (``GenerateSchema._types_namespace``)."""


class _Derivation(NamedTuple):
    """A schema Pydantic made out of other schemas -- a validator wrapping its inner schema, a constraint check wrapping its subject."""

    schema: pydantic_core_schema.CoreSchema
    made_from: tuple[pydantic_core_schema.CoreSchema, ...]
    below_nullable: bool
    """
    A hook's schema below its own outer ``nullable``.

    It is made out of the non-``None`` part of ``made_from`` (or of
    ``declared``) unless a ``nullable`` is left below it, which lets ``None``
    through to the constraint (``_ConstraintRecorder._keeps_none``).
    """
    declared: _Declared | None
    """Judged instead (``_ConstraintRecorder._generates_union``) when the hook obtained no schema, so ``made_from`` is empty."""
    chosen: tuple[pydantic_core_schema.CoreSchema, ...] = ()
    """
    What the hook obtained for another type than it was handed: its own choice (an input it parses), not the value's.

    Where ``schema`` is judged by the schemas alone, what it hands the
    value on to counts except these (``_ConstraintRecorder._stands_for_union``).
    """
    elsewhere: bool = False
    """
    A copy of a definition Pydantic returned from what it keeps for metadata applied to a ``ref`` (``<ref>_<repr(metadata)>``), made in an earlier place.

    What the value is validated with is judged by the schemas alone: the
    hooks of that place made it, not this one's. What the constraint is
    attached to here is ``here`` (``_ConstraintRecorder._apply_single_annotation``).
    """
    here: tuple[pydantic_core_schema.CoreSchema, ...] = ()
    """
    With ``elsewhere``: the schema Pydantic was applying the metadata to where it returned the definition.

    Judged as everything else here is: what this place's hooks made it out
    of counts (a union a hook turned into ``int`` before ``Strict``).
    """


def _result_schema(schema: pydantic_core_schema.CoreSchema) -> pydantic_core_schema.CoreSchema | None:
    """
    The schema whose result ``schema`` returns as its own, or ``None``.

    That is the inner schema of ``default``, ``custom-error``, ``json``,
    ``definitions`` and ``function-before`` (a before validator changes the
    input, not what the inner schema returns), and the last step of a
    ``chain``. Pydantic applies a constraint to such a schema as a whole (it
    moves one only through ``nullable``), so a constraint on it checks values
    of the inner schema's type. Not ``function-after`` / ``-wrap`` /
    ``-plain``, whose function decides the result; whether their inner schema
    stands for a union is tracked as a derivation (``_ConstraintRecorder``).
    """
    if (
        schema['type'] == 'default'
        or schema['type'] == 'custom-error'
        or schema['type'] == 'definitions'
        or schema['type'] == 'function-before'
    ):
        return schema['schema']
    if schema['type'] == 'json':
        return schema.get('schema')
    if schema['type'] == 'chain':
        return schema['steps'][-1] if schema['steps'] else None
    return None


class _Node(NamedTuple):
    """One schema of a value chain as it was: its type and where it handed the value -- the schemas, or the definition referred to."""

    schema: pydantic_core_schema.CoreSchema
    type: str
    children: tuple[int, ...]
    """The identity of each of ``_value_children(schema)``."""
    ref: str | None
    """The ``schema_ref`` of a ``definition-ref``."""

    @classmethod
    def of(cls, schema: pydantic_core_schema.CoreSchema) -> Self:
        """``schema`` as it is now; equal to an earlier ``_Node`` of it as long as it was not changed in place since."""
        return cls(
            schema,
            schema['type'],
            tuple(id(child) for child in _value_children(schema)),
            schema['schema_ref'] if schema['type'] == 'definition-ref' else None,
        )


def _same_objects(first: Sequence[object], second: Sequence[object]) -> bool:
    """Whether two sequences hold the same objects (by identity), in the same order."""
    return len(first) == len(second) and all(one is other for one, other in zip(first, second, strict=True))


def _field_decorators(model: type[BaseModel], name: str) -> list[tuple[str, object, object]]:
    """
    The validators and serializers Pydantic applies to ``model``'s field ``name`` (``_common_field_schema``), by name and decorator info.

    A serializer comes with its function too: without ``return_type`` Pydantic
    generates the schema of the function's return annotation, so a subclass
    overriding it changes the field's schema with the info unchanged. A
    validator's function does not enter the schema.
    """
    decorators = model.__pydantic_decorators__
    return [
        *((decorator.cls_var_name, decorator.info, None) for decorator in filter_field_decorator_info_by_field(decorators.validators.values(), name)),
        *((decorator.cls_var_name, decorator.info, None) for decorator in filter_field_decorator_info_by_field(decorators.field_validators.values(), name)),
        *(
            (
                decorator.cls_var_name,
                decorator.info,
                decorator.func.__func__ if isinstance(decorator.func, types.MethodType) else decorator.func,
            )
            for decorator in filter_field_decorator_info_by_field(decorators.field_serializers.values(), name)
        ),
    ]


def _checked_on_base(model: type[BaseModel], name: str, field_info: FieldInfo) -> bool:
    """
    Whether ``model``'s field ``name`` is inherited unchanged from a base the check passed, so that judging it again could only repeat that answer.

    The base is the one Pydantic takes the field from: the first of
    ``model.__bases__`` that has it. It must be a ``SQLModelBase`` model
    Pydantic has completed -- the check ran on it then, and a model it
    rejects is set back to not built -- and ``model`` must not substitute
    type parameters (a parametrized generic). The field is unchanged when
    its annotation equals the base's, its metadata are the same objects, and
    the same validators and serializers apply to it, compared by name and
    decorator info (which Pydantic hands on to a subclass, as a copy from
    2.14 on).

    Not noticed: a subclass changing how Pydantic generates the field
    without declaring it again or decorating it -- another ``model_config``.
    The check guards against careless mistakes, and the field is written
    there as in the base.
    """
    if get_model_typevars_map(model):
        return False
    base = next((base for base in model.__bases__ if name in getattr(base, '__pydantic_fields__', {})), None)
    if base is None or not issubclass(base, SQLModelBase) or not base.__pydantic_complete__:
        return False
    inherited = base.__pydantic_fields__[name]
    return (
        field_info.annotation == inherited.annotation
        and _same_objects(field_info.metadata, inherited.metadata)
        and _field_decorators(model, name) == _field_decorators(base, name)
    )


def _shape(schema: pydantic_core_schema.CoreSchema) -> tuple[_Node, ...]:
    """Every schema in ``_value_schemas(schema)`` as it is now, to tell later which of them a hook changed in place."""
    return tuple(_Node.of(node) for node in _value_schemas(schema))


class _Obtained(NamedTuple):
    """A schema a hook obtained through its handler."""

    requested: Any
    """The type the hook asked for."""
    schema: pydantic_core_schema.CoreSchema
    shape: tuple[_Node, ...]
    """``_shape(schema)`` when the hook obtained it."""
    frozen: pydantic_core_schema.CoreSchema
    """A copy of the value chain as obtained, for judging it after the hook changed ``schema`` in place (``_ConstraintRecorder._frozen``)."""


class _TracedHandler(CallbackGetCoreSchemaHandler):
    """
    The handler a schema hook receives, keeping every schema the hook obtains through it, with the type it asked for.

    Every way a hook can obtain one is kept: ``handler(type)`` (the inner
    schema, with the metadata in front applied), ``handler.generate_schema(type)``,
    and ``handler.resolve_ref_schema(ref)`` on a reference found in one of
    those or copied from it (the definition it stands for, kept with the type
    that one was obtained for). Only those for the hook's declared type are
    what the hook made its schema out of; the caller tells them apart.
    ``PlainValidator`` generates its ``json_schema_input_type`` too (``Any`` by
    default), a hook may inspect another type first, or build its schema from
    another one (``handler(str)`` on ``str | int``) -- which turns the declared
    union into one type and is reported as such (see ``_ConstraintRecorder``).
    ``freeze`` copies each one as obtained (``_Obtained.frozen``).
    """

    def __init__(
            self,
            handler: GetCoreSchemaHandler,
            generator: GenerateSchema,
            freeze: typing.Callable[[pydantic_core_schema.CoreSchema], pydantic_core_schema.CoreSchema],
    ) -> None:
        obtained: list[_Obtained] = []

        def call(source: Any) -> pydantic_core_schema.CoreSchema:
            schema = handler(source)
            obtained.append(_Obtained(source, schema, _shape(schema), freeze(schema)))
            return schema

        super().__init__(call, generator)
        self.obtained: list[_Obtained] = obtained
        self._freeze: typing.Callable[[pydantic_core_schema.CoreSchema], pydantic_core_schema.CoreSchema] = freeze

    @typing.override
    def generate_schema(self, source_type: Any, /) -> pydantic_core_schema.CoreSchema:
        schema = super().generate_schema(source_type)
        self.obtained.append(_Obtained(source_type, schema, _shape(schema), self._freeze(schema)))
        return schema

    @typing.override
    def resolve_ref_schema(self, maybe_ref_schema: pydantic_core_schema.CoreSchema) -> pydantic_core_schema.CoreSchema:
        schema = super().resolve_ref_schema(maybe_ref_schema)
        if maybe_ref_schema['type'] == 'definition-ref':
            ref = maybe_ref_schema['schema_ref']
            # Once for each type the reference was obtained for, as obtained (the hook may have changed it since).
            requested: list[Any] = []
            for entry in list(self.obtained):
                if all(entry.requested is not earlier for earlier in requested) and any(
                    node['type'] == 'definition-ref' and node['schema_ref'] == ref for node in _value_schemas(entry.frozen)
                ):
                    requested.append(entry.requested)
                    self.obtained.append(_Obtained(entry.requested, schema, _shape(schema), self._freeze(schema)))
        return schema


class _Meaning(NamedTuple):
    """
    The definitions a reference stands for where it is used (``_ConstraintRecorder._meanings``).

    A schema given the same ``ref`` in another place (a hook's fixed
    ``ref``) replaces the definition under it, also between the two.
    """

    reference: pydantic_core_schema.DefinitionReferenceSchema
    ref: str
    """``reference['schema_ref']`` then; a hook that points the reference elsewhere in place makes this one void."""
    made: pydantic_core_schema.CoreSchema
    """The definition when the reference was first used here (obtained or returned by a hook): what this place's hook made it out of."""
    validated: pydantic_core_schema.CoreSchema | None
    """
    The definition the value is validated with, when that is fixed.

    So for a reference a constraint is applied to (Pydantic constrains a
    copy of the definition as it is then) and for the copy of one kept as a
    hook obtained it. ``None``: the definition under ``ref`` once the field
    is complete.
    """
    moved: bool = False
    """
    With ``validated``: whether the definition it was copied from had been replaced or changed in place by then (``_ConstraintRecorder._changed``).

    Without ``validated``, the definition under ``ref`` is asked as the model
    is complete.
    """
    shape: tuple[_Node, ...] = ()
    """With ``validated``: its ``_shape`` when copied, to tell whether a schema it shares with the definition it was copied from has been changed in place since."""


class _ConstraintApplication(NamedTuple):
    """One value constraint as Pydantic applies it."""

    schema: pydantic_core_schema.CoreSchema
    """The schema the constraint is applied to."""
    constraints: list[str]
    source: Any
    """The annotation the constraint is attached to (the ``Annotated`` type or the field's annotation)."""


# Pydantic warns on every subclass of its schema generator: the class is internal and may change in
# any minor version. The methods used are checked above (``_GENERATE_SCHEMA_METHODS``), their
# behavior by the test suite on each supported Pydantic version.
with warnings.catch_warnings():
    warnings.filterwarnings('ignore', message='Subclassing `GenerateSchema` is not supported', category=UserWarning)

    class _ConstraintRecorder(GenerateSchema):
        """
        Pydantic's schema generator, recording each value constraint it applies to a union as a whole.

        Pydantic applies a constraint it knows (``ge`` / ``max_length`` /
        ``pattern`` / ...) to the schema it is attached to. On ``T | None`` it
        moves the constraint onto ``T``. On any other union it cannot tell which
        member is meant: it runs a generic check on the validated value, and the
        JSON schema does not carry the constraint in a standard form. Measured
        with Pydantic 2.12 - 2.14:

        - ``Annotated[bool | int, Field(ge=10)]`` rejects every ``bool``; the
          schema is ``anyOf[boolean, integer]`` plus a non-standard ``"ge"`` key;
        - ``Annotated[str | list[str], Field(max_length=3)]`` also limits the
          list, while the schema's ``maxLength`` only constrains strings;
        - ``Annotated[str | int, Field(pattern=...)]`` raises a bare
          ``TypeError`` (not a ``ValidationError``) for an ``int``, and the
          schema drops the pattern.

        The same generic check runs, and a ``None`` value fails with a bare
        ``TypeError``, where Pydantic does not move a constraint off a
        ``T | None`` either: applied from outside to a type alias of the union
        (``type N = int | None``; ``Annotated[N, Field(ge=1)]``), which Pydantic
        validates through a reference to the alias's own schema, or behind a
        validator or custom type that wraps the nullable schema
        (``Annotated[str | None, BeforeValidator(f), Field(min_length=1)]``).

        Rather than reading annotations, the check lets Pydantic generate the
        field's schema (``constrained_unions``) and watches where it applies
        each constraint (``_apply_single_annotation``). A constraint is reported
        when the schema it is applied to stands for a union:

        - a ``union`` or ``tagged-union`` schema;
        - a ``missing-sentinel`` schema (``Unset | T``). Pydantic 2.12 treats it
          like the case above; from 2.13 on it moves the constraint onto the
          member. Rejecting it keeps one spelling, ``Unset | Annotated[T, ...]``,
          which ``partial=True`` generates as well and which behaves the same on
          every supported version;
        - a reference to a definition that stands for a union -- a type alias,
          ``nullable`` included, since Pydantic does not look through the
          reference -- resolved once the field's schema is complete, so a
          recursive alias's reference to itself counts too;
        - a schema returning the result of one that stands for a union
          (``_result_schema``: ``default``, ``custom-error``, ``json``,
          ``function-before``, the last step of a ``chain``), such as the
          ``default`` of ``type A = Annotated[bool | int, Field(default=1)]``;
        - a schema made out of one that stands for a union: a validator or
          custom type wrapping it (``_get_wrapped_inner_schema``; every schema
          the hook obtains through its handler for its declared type counts,
          including a definition it resolves a reference in it to, each judged
          as it was when obtained, should the hook change it in place), or the
          check of a constraint applied before. A hook that returns what it
          obtained returns their schema, judged as is; one that returns a
          schema taken out of what it obtained (``handler(source)['schema']``)
          is judged by what it obtained -- unless that is the inside of an
          obtained ``nullable`` returned below the hook's own
          (``nullable(handler(source)['schema'])``, which is what was
          obtained). A hook that gives its schema a
          ``ref`` gets back a reference to it; its schema is the definition
          (not so for a reference to a definition it obtained, which is
          shared). A hook may give the same ``ref`` to its schema in several
          places, each replacing the definition, and may change a definition it
          resolved in place: a reference is judged by what its definition was
          where it was first used (kept as it was then), and by the definition
          the value is validated with -- a copy of the one when a constraint
          was applied to it (as Pydantic constrains a copy), otherwise the last
          one (``_Meaning``). When the hook's schema is a ``nullable``, Pydantic applies
          the constraint to the schema inside it, which is made out of what the
          hook obtained if a ``nullable`` is left below it -- what it obtained,
          a copy, a definition of ``T | None`` let ``None`` through
          (``nullable(before(handler(source)))``,
          ``nullable(wrap(handler(source).copy()))``) -- and otherwise out of
          its non-``None`` part (``nullable(before(handler(source)['schema']))``,
          a rebuilt schema). A hook that
          builds its schema without obtaining one (``PlainValidator`` when
          Pydantic cannot generate the declared type) is judged, once a
          constraint is applied to it, by the declared type generated with
          arbitrary types allowed (``_generates_union``).

        ``nullable`` itself is not reported: Pydantic applies the constraint to
        the inner schema instead and calls ``_apply_single_annotation`` again
        with it, so ``T | None`` is judged on ``T`` (which may itself be a union).
        Neither is ``union_mode``, the one constraint meant for a union.

        Everything else is Pydantic's own doing: which wrappers it looks through
        (``Annotated``, ``Final``, type aliases, type variables, ``NewType``),
        how it evaluates forward and lazily evaluated references, which
        positions it generates no schema for (``Callable[..., X]``, the
        arguments of an opaque type -- not checked, as nothing is applied
        there), and when two members are one (``TypeVar('T', 'int', 'int')``
        stays a two-member union to Pydantic, and is reported).

        Pydantic's own warnings for the field (unsupported ``Field()``
        arguments) are not repeated: it has emitted them when it generated the
        field.

        Not covered (documented in "Constraints on a union"): the check guards
        against careless mistakes, not deliberately rare constructs. Known so
        far, all in a hook: one that gives its schema a fixed ``ref`` used in
        more than one place of a model; one that changes in place how a schema
        it obtained or a definition it resolved validates (not ``serialization``
        / ``metadata`` alone, as serializers do); one that returns another
        type's ``handler.generate_schema`` while the same metadata appears in
        more than one place (Pydantic reuses what it keeps for metadata applied
        to a ``ref``, ``<ref>_<repr(metadata)>``). The handling of these above
        (``_Meaning``, ``_validates_union``, ``_Derivation.elsewhere``,
        ``_made_of``, ...) covers the cases met so far; others may be missed or
        rejected wrongly, and a missed one behaves as without the check.
        """

        def __init__(
                self,
                config_wrapper: ConfigWrapper,
                ns_resolver: NsResolver | None = None,
                typevars_map: Mapping[typing.TypeVar, Any] | None = None,
        ) -> None:
            super().__init__(config_wrapper, ns_resolver, typevars_map)
            self.defs: _RecorderDefinitions = _RecorderDefinitions()
            self._applications: list[_ConstraintApplication] = []
            self._derivations: dict[int, _Derivation] = {}
            self._meanings: dict[int, _Meaning] = {}
            """
            By reference: the definition it stood for where it was used (``_Meaning``).

            Recorded when a hook obtains it (and for the copy kept as obtained,
            ``_frozen``), when a hook returns it, and when a constraint is
            applied to it; ``made`` is never recorded again.
            """
            self._freezing: set[str] = set()
            """The references whose definition ``_frozen`` is copying, so that one handing the value on to itself ends."""
            self._sources: list[Any] = []
            self._originals: dict[int, tuple[pydantic_core_schema.CoreSchema, pydantic_core_schema.CoreSchema]] = {}
            """By copy of a schema with a ``ref`` (``_copied``): the copy, and the schema it is a copy of (``_original``)."""
            self._kept: dict[int, pydantic_core_schema.CoreSchema] = {}
            """
            By definition Pydantic returned from what it keeps for metadata applied to a ``ref``: the schema it was applied to there (``_apply_single_annotation``).

            Kept with each copy of the definition made from then on in the same
            place (``_copied``, ``_Derivation.here``); a place starts with none
            (``_place``).
            """
            self._probes: dict[int, tuple[Self, pydantic_core_schema.CoreSchema] | None] = {}
            """``_probed`` results by the hook's ``_Declared``."""
            self._declared_unions: dict[tuple[int, bool], bool] = {}
            """``_generates_union`` results by the derivation's schema (and ``non_null``), so that each is generated once."""
            self._none_kept: dict[tuple[int, frozenset[str], int | None], bool] = {}
            """``_keeps_none`` answers, asked only once every place is generated."""
            self._firsts: dict[str, tuple[pydantic_core_schema.CoreSchema, tuple[_Node, ...]]] = {}
            """By ``ref``: the first definition a reference to it stood for (``_observe``), with its ``_shape`` then (``_changed``)."""
            self._probing: bool = False
            """Set on the generator ``_generates_union`` makes, which does not probe in turn."""
            self._probe_parent_namespace: MappingNamespace | None = None
            """The parent namespace for ``_generates_union``'s namespace resolver (see there)."""

        @classmethod
        def constrained_unions(
                cls,
                model: type[BaseModel],
                parent_namespace: MappingNamespace,
        ) -> Iterator[tuple[str, list[tuple[Any, list[str]]]]]:
            """
            For each field, computed field, the extra fields and the model serializer, in that order: its name and ``(annotation, constraint names)`` for each place it attaches a constraint to a union, outermost first.

            Each is generated by Pydantic's own code, in the context
            ``complete_model_class`` and ``_model_schema`` give it (``_for_model``),
            by one generator in the order ``_model_schema`` generates them -- the
            extra fields, the fields, the computed fields, the model serializer --
            and judged once all are: they share the definitions, and a schema a
            hook gives the same ``ref`` replaces the one an earlier place refers to:

            - a field by ``_common_field_schema`` -- the field's metadata, its
              discriminator and the model's field validators applied as when
              Pydantic built it; not a field inherited unchanged from a base the
              check passed (``_checked_on_base``), which could only be judged
              as there;
            - a computed field by ``_computed_field_schema`` on a copy of its
              decorator (Pydantic stores the return type it resolves on the
              decorator it is given) -- its return type and the field serializers
              of it;
            - the extra fields (``extra='allow'``) as ``_model_schema`` generates
              the keys and values: from ``__pydantic_extra_info__`` where Pydantic
              sets it (2.14), else from the first class in the MRO annotating
              ``__pydantic_extra__`` with other than ``dict[str, Any]`` (2.12),
              reported as ``__pydantic_extra__``;
            - the model serializer by ``_apply_model_serializers`` -- the return
              type of the last ``@model_serializer``, the one Pydantic applies --
              reported by the serializer's name.

            Generated any other way, a valid model may fail to build: a
            self-referencing or mutually recursive model needs the model's own
            name, a nested model resolves its annotations in its own module, a
            forward reference may only resolve through the ``model_rebuild()``
            call, a hook may read ``handler.field_name`` or expect the
            discriminated union, a type may need ``arbitrary_types_allowed`` or
            ``regex_engine``. Pydantic generated each this way already, so an
            exception here is a defect of this reproduction and propagates. Only
            the core schema is generated; no validator or serializer is built and
            no plugin is called.
            """
            decorators = model.__pydantic_decorators__
            serializers = list(decorators.model_serializers.values())
            # Each place in the order generated: where it is reported (fields, computed fields, extra fields, model
            # serializer), its name (a model serializer may have a field's), its first application.
            places: list[tuple[int, str, int]] = []
            with cls._for_model(model, parent_namespace) as recorder:
                if model.model_config.get('extra') == 'allow':
                    places.append(recorder._place(2, '__pydantic_extra__'))
                    recorder._generate_extras_schemas(model)
                for name, field_info in model.model_fields.items():
                    if _checked_on_base(model, name, field_info):
                        continue
                    places.append(recorder._place(0, name))
                    _ = recorder._common_field_schema(name, field_info, decorators)
                for name, decorator in decorators.computed_fields.items():
                    places.append(recorder._place(1, name))
                    _ = recorder._computed_field_schema(dataclasses.replace(decorator), decorators.field_serializers)
                if serializers:
                    places.append(recorder._place(3, serializers[-1].cls_var_name))
                    # Pydantic applies the last one to the model schema; a stand-in takes the ``serialization`` it sets.
                    _ = recorder._apply_model_serializers(pydantic_core_schema.any_schema(), serializers)
                ends = [*(start for _, _, start in places[1:]), len(recorder._applications)]
                found = [
                    (reported, name, recorder._constrained_unions(recorder._applications[start:end]))
                    for (reported, name, start), end in zip(places, ends)
                ]
            for _, name, unions in sorted(found, key=lambda place: place[0]):  # stable: as generated within each
                yield name, unions

        def _place(self, reported: int, name: str) -> tuple[int, str, int]:
            """
            Start generating a place (``constrained_unions``): where it is reported, its name, its first application.

            What Pydantic returned from its kept definitions in the place before
            (``_kept``) is not what the constraints of this one are attached to.
            """
            self._kept.clear()
            return reported, name, len(self._applications)

        @classmethod
        @contextlib.contextmanager
        def _for_model(cls, model: type[BaseModel], parent_namespace: MappingNamespace) -> Generator[Self]:
            """
            A generator for ``model`` as ``complete_model_class`` makes one, inside ``model`` as ``_model_schema`` is.

            The namespace resolver has ``parent_namespace`` with the model
            pushed, and the model is on the model-type stack.
            """
            recorder = cls(
                ConfigWrapper(model.model_config, check=False),
                NsResolver(parent_namespace=parent_namespace),
                get_model_typevars_map(model),
            )
            # What Pydantic adds to the locals of every type pushed above the model (the first type on its stack).
            recorder._probe_parent_namespace = {**parent_namespace, model.__name__: model}
            with recorder._inside(model), recorder._ns_resolver.push(model), recorder.model_type_stack.push(model):
                yield recorder

        @contextlib.contextmanager
        def _inside(self, model: type[BaseModel]) -> Generator[None]:
            """
            Inside ``model`` on the definitions, as ``_model_schema`` generates it (``_MODEL_GUARD``).

            A reference to the model itself (``list['M']``) is then a
            reference to its definition. Outside, Pydantic takes the schema the
            model was built with and adds its definitions -- the final ones,
            which a later field's schema given the same ``ref`` as an earlier
            field's had replaced -- before the fields after it are generated.
            The guard is entered with the reference ``_model_schema`` uses
            (``model_type_ref``), not one read off the built schema: a model's
            own ``__get_pydantic_core_schema__`` may wrap it without one, or
            give it another.
            """
            if _model_reference is None:
                with getattr(self.defs, _MODEL_GUARD)(model):
                    yield
            else:
                with self.defs.get_definition_ref_schema(ref=_model_reference(model)):
                    yield

        def _generate_extras_schemas(self, model: type[BaseModel]) -> None:
            """Generate the schemas of the keys and values of ``model``'s extra fields as the installed Pydantic's ``_model_schema`` does."""
            annotations: list[Any]
            if hasattr(model, '__pydantic_extra_info__'):
                extra_info = getattr(model, '__pydantic_extra_info__')
                annotations = [] if extra_info is None else [extra_info.annotation]
            else:
                annotations = [
                    annotation for candidate in model.__mro__[:-1]
                    if (annotation := getattr(candidate, '__annotations__', {}).get('__pydantic_extra__')) is not None
                ]
            for annotation in annotations:
                if isinstance(annotation, str):  # Pydantic 2.12 evaluates it in the model's namespace too
                    annotation = eval_type(annotation, *self._types_namespace)
                keys_type, items_type = self._get_args_resolving_forward_refs(annotation, required=True)
                if keys_type is not str:
                    _ = self.generate_schema(keys_type)
                if items_type is not Any:
                    _ = self.generate_schema(items_type)
                if keys_type is not str or items_type is not Any:
                    return

        def _constrained_unions(self, applications: Iterable[_ConstraintApplication]) -> list[tuple[Any, list[str]]]:
            """Those of ``applications`` applied to a schema that stands for a union, by the annotation they are attached to."""
            found: list[tuple[Any, list[str]]] = []
            for application in applications:
                if not self._stands_for_union(application.schema, frozenset()):
                    continue
                if found and found[-1][0] is application.source:
                    found[-1][1].extend(constraint for constraint in application.constraints if constraint not in found[-1][1])
                else:
                    found.append((application.source, list(application.constraints)))
            return [(source, sorted(names)) for source, names in found]

        @typing.override
        def _apply_annotations(
                self,
                source_type: Any,
                annotations: list[Any],
                transform_inner_schema: typing.Callable[[pydantic_core_schema.CoreSchema], pydantic_core_schema.CoreSchema] = lambda x: x,
                check_unsupported_field_info_attributes: bool = True,
        ) -> pydantic_core_schema.CoreSchema:
            """Pydantic's, keeping the annotation being applied for the error message."""
            self._sources.append(source_type)
            try:
                return super()._apply_annotations(
                    source_type, annotations, transform_inner_schema, check_unsupported_field_info_attributes,
                )
            finally:
                _ = self._sources.pop()

        @typing.override
        def _apply_discriminator_to_union(
                self,
                schema: pydantic_core_schema.CoreSchema,
                discriminator: str | Discriminator | None,
        ) -> pydantic_core_schema.CoreSchema:
            """Pydantic's, reading a built model's definitions as Pydantic does (``_RecorderDefinitions.all_stored``)."""
            with self.defs.all_stored():
                return super()._apply_discriminator_to_union(schema, discriminator)

        @typing.override
        def _apply_single_annotation(
                self,
                schema: pydantic_core_schema.CoreSchema,
                metadata: Any,
                check_unsupported_field_info_attributes: bool = True,
        ) -> pydantic_core_schema.CoreSchema:
            """Pydantic's, recording a known constraint with the schema it is applied to."""
            # A definition Pydantic returned from what it keeps, met again in this place without a reference to it
            # (inside a ``nullable``, where Pydantic puts what it returned as it is): recorded as a copy kept here.
            subject = self._copied(schema) if id(schema) in self._kept else schema
            application = None
            if (
                not isinstance(metadata, FieldInfo)
                and schema['type'] != 'nullable'
                and (names := _known_constraints([metadata]))
            ):
                application = len(self._applications)
                self._applications.append(_ConstraintApplication(subject, names, self._sources[-1] if self._sources else None))
            target = self.defs.get_schema_from_ref(schema['schema_ref']) if schema['type'] == 'definition-ref' else None
            # What Pydantic keeps for the metadata is looked up under ``<ref>_<repr(metadata)>``, ``ref`` the schema's own
            # or, for a reference, the one it refers to: not among a built model's definitions (``_RecorderDefinitions``).
            key = schema.get('ref')
            if key is None and schema['type'] == 'definition-ref':
                key = schema['schema_ref']
            outer_key = self.defs.metadata_key
            self.defs.metadata_key = None if key is None else f'{key}_{metadata!r}'
            try:
                # ``False``: Pydantic has emitted these warnings when it generated the field.
                result = super()._apply_single_annotation(schema, metadata, False)
            finally:
                self.defs.metadata_key = outer_key
            if result is not schema and (ref := result.get('ref')) is not None and self.defs.get_schema_from_ref(ref) is result:
                # Pydantic keeps what it made applying metadata to a schema with a ``ref`` (or to a reference) as a
                # definition under ``<ref>_<repr(metadata)>``, and returns that definition when it meets the two
                # again -- made out of whatever the ``ref`` stood for then, which a hook's fixed ``ref`` may have
                # replaced since. It is not made out of ``schema``: made in an earlier place, what it validates is
                # judged here by the schemas alone, and ``schema`` as everything here (``_Derivation.elsewhere`` and
                # ``here``, on each copy kept of it from now on). The constraint is attached to ``schema`` and applied
                # to what that definition validates: judged at both. A reference ``schema`` is recorded as where it
                # is used, as when Pydantic does apply the metadata below. Unless it was made out of what ``schema``
                # stands for (``_made_of``, the same alias constrained alike in two places): then it is what
                # Pydantic would make here, and judged as made.
                if schema['type'] == 'definition-ref':
                    self._observe(schema)
                if not self._made_of(result, schema):
                    self._kept[id(result)] = subject
                else:
                    # Kept for an earlier input in this place (another member of a tuple, say): not this one's.
                    _ = self._kept.pop(id(result), None)
                if application is not None:
                    self._applications.append(self._applications[application]._replace(schema=self._copied(result)))
                return result
            if result is not schema:
                if schema['type'] == 'definition-ref' and target is not None:
                    # Pydantic applies the metadata (a known constraint, ``Predicate``, ``Not``) on a reference to a
                    # copy of the definition as it is now; a later schema given the same ``ref`` (a hook's fixed
                    # one) replaces the definition, a hook may change it in place.
                    self._observe(schema)
                    if (meaning := self._meaning(schema)) is not None:
                        validated = self._copied(target)
                        self._meanings[id(schema)] = meaning._replace(
                            validated=validated,
                            moved=self._changed(schema['schema_ref'], target),
                            shape=_shape(validated),
                        )
                if result['type'] not in _UNION_SCHEMA_TYPES:
                    self._derivations[id(result)] = _Derivation(result, (subject,), below_nullable=False, declared=None)
            return result

        @typing.override
        def _get_wrapped_inner_schema(
                self,
                get_inner_schema: GetCoreSchemaHandler,
                annotation: Any,
                pydantic_js_annotation_functions: 'list[GetJsonSchemaFunction]',  # defined for type checkers only
                check_unsupported_field_info_attributes: bool = False,
        ) -> CallbackGetCoreSchemaHandler:
            """Pydantic's, recording which schema a hook (a validator, a custom type) made its own out of."""
            if getattr(annotation, '__get_pydantic_core_schema__', None) is None:
                return super()._get_wrapped_inner_schema(
                    get_inner_schema, annotation, pydantic_js_annotation_functions,
                    check_unsupported_field_info_attributes,
                )
            traced = _TracedHandler(get_inner_schema, self, self._frozen)
            wrapped = super()._get_wrapped_inner_schema(
                traced, annotation, pydantic_js_annotation_functions, check_unsupported_field_info_attributes,
            )

            def recorded(source: Any) -> pydantic_core_schema.CoreSchema:
                start = len(traced.obtained)  # this call's, when Pydantic calls the hook more than once
                schema = wrapped(source)
                mine = [entry for entry in traced.obtained[start:] if entry.requested == source]
                declared = None if mine else _Declared(
                    source,
                    self.model_type_stack.get(),
                    self.field_name_stack.get(),
                    self._config_wrapper,
                    self._types_namespace,
                )
                # Pydantic applies a constraint to the hook's schema, or through its outer ``nullable`` wrappers to
                # the schema inside them. That one is made out of what the hook obtained, and out of its non-``None``
                # part only if no ``nullable`` is left below it (``_keeps_none``, judged when the field is complete):
                # ``nullable(before(handler(source)))`` or ``nullable(wrap(deepcopy(handler(source))))`` lets
                # ``None`` through, ``nullable(before(handler(source)['schema']))`` does not.
                # What was obtained is judged as it was obtained (``_Obtained.frozen``): the hook may have changed it
                # in place (``s['schema'] = after(f, s['schema'])``, ``s.clear(); s.update(...)``). Only what was
                # obtained, as long as the hook left it as it was, is theirs, not the hook's; below the hook's own
                # ``nullable`` so is the first schema inside an obtained ``nullable`` (``nullable(s['schema'])`` is
                # ``s``). Any other schema the hook took out of what it obtained (``s['schema']`` alone, the inside
                # of a wrapper an earlier hook made) is the hook's, made out of what it obtained.
                # As it was is it and every schema it hands the value to: a hook may change one deeper down in
                # place (``s['schema'].clear(); s['schema'].update(...)``).
                obtained_as_is: set[int] = set()
                non_null_as_is: set[int] = set()
                for entry in mine:
                    unchanged = [_Node.of(node.schema) == node for node in entry.shape]
                    # Depth first: below an outer ``nullable`` (one inner schema) come the schemas it hands on to.
                    for index, node in enumerate(entry.shape):
                        if all(unchanged[index:]):
                            (non_null_as_is if index else obtained_as_is).add(id(node.schema))
                        if node.type != 'nullable':
                            break
                # A hook that gave its schema a ``ref`` gets back a reference to it (Pydantic stores the schema as a
                # definition); its schema is that definition. A reference to one that the hook obtained in any way
                # (for any type, anywhere in what it obtained) is not: that definition is shared, with whatever else
                # refers to it.
                made = schema
                if (
                    schema['type'] == 'definition-ref'
                    and (target := self.defs.get_schema_from_ref(schema['schema_ref'])) is not None
                    and schema['schema_ref'] not in _mentioned_refs(
                        part for entry in traced.obtained[start:] for part in (entry.schema, entry.frozen)
                    )
                ):
                    made = target
                below_nullable = False
                for node in _value_schemas(made):  # depth first: below a ``nullable`` comes its inner schema
                    if node['type'] == 'nullable':  # passed through, whether the hook made or changed it or not
                        below_nullable = True
                        continue
                    theirs = id(node) in obtained_as_is or (below_nullable and id(node) in non_null_as_is)
                    if not theirs and node['type'] not in _UNION_SCHEMA_TYPES:
                        self._derivations[id(node)] = _Derivation(
                            node,
                            tuple(entry.frozen for entry in mine),
                            below_nullable=below_nullable,
                            declared=declared,
                            chosen=tuple(entry.schema for entry in traced.obtained[start:] if entry.requested != source),
                        )
                    break
                # After the derivation is recorded: the definition kept for a reference carries it.
                for node in _value_schemas(schema):
                    self._observe(node)
                return schema

            return CallbackGetCoreSchemaHandler(recorded, self)

        def _frozen(self, schema: pydantic_core_schema.CoreSchema) -> pydantic_core_schema.CoreSchema:
            """
            A copy of ``schema``'s value chain (``_value_schemas``) as it is now: what a hook obtained, kept should the hook change it in place.

            Each schema of the chain is copied (``_copied``), a reference with
            the meaning of the one it is a copy of; everything else (items,
            fields, choices, functions) is shared.
            """
            copied = self._copied(schema)
            if schema['type'] == 'definition-ref' and copied['type'] == 'definition-ref':
                self._observe(schema)
                if (meaning := self._meaning(schema)) is not None and (target := self._definition(schema)) is not None:
                    # As obtained: the definition then, its whole value chain, kept should it be replaced or changed
                    # in place afterwards (any schema of it: ``d['schema']['schema'] = ...``). What the hook's schema
                    # still hands on to a reference is judged at that reference (``_stands_for_union``).
                    if (ref := schema['schema_ref']) in self._freezing:
                        validated = self._copied(target)
                    else:
                        self._freezing.add(ref)
                        try:
                            validated = self._frozen(target)
                        finally:
                            self._freezing.discard(ref)
                    self._meanings[id(copied)] = meaning._replace(
                        reference=copied,
                        validated=validated,
                        moved=meaning.moved if target is meaning.validated else self._changed(ref, target),
                        shape=_shape(validated),
                    )
            if copied['type'] in _VALUE_WRAPPER_TYPES and 'schema' in copied and (inner := copied.get('schema')) is not None:
                copied['schema'] = self._frozen(inner)
            if copied['type'] == 'chain':
                copied['steps'] = [self._frozen(step) for step in copied['steps']]
            elif copied['type'] == 'json-or-python':
                copied['json_schema'] = self._frozen(copied['json_schema'])
                copied['python_schema'] = self._frozen(copied['python_schema'])
            elif copied['type'] == 'lax-or-strict':
                copied['lax_schema'] = self._frozen(copied['lax_schema'])
                copied['strict_schema'] = self._frozen(copied['strict_schema'])
            return copied

        def _copied(self, schema: pydantic_core_schema.CoreSchema) -> pydantic_core_schema.CoreSchema:
            """A shallow copy of ``schema``, recorded as the same derivation as ``schema`` if that is one -- made elsewhere if ``schema`` was returned from what Pydantic keeps (``_kept``)."""
            copied = copy.copy(schema)
            derivation = self._derivations.get(id(schema))
            if derivation is not None and derivation.schema is schema:
                if (here := self._kept.get(id(schema))) is not None:
                    derivation = derivation._replace(elsewhere=True, here=(here,))
                self._derivations[id(copied)] = derivation._replace(schema=copied)
            if schema.get('ref') is not None:
                self._originals[id(copied)] = (copied, self._original(schema))
            return copied

        def _original(self, schema: pydantic_core_schema.CoreSchema) -> pydantic_core_schema.CoreSchema:
            """The schema ``schema`` is a copy of (``_copied``, copies of copies followed), or ``schema`` itself."""
            if (entry := self._originals.get(id(schema))) is not None and entry[0] is schema:
                return entry[1]
            return schema

        def _meaning(self, reference: pydantic_core_schema.DefinitionReferenceSchema) -> _Meaning | None:
            """The recorded ``_Meaning`` of ``reference``, unless it has been pointed elsewhere in place since."""
            meaning = self._meanings.get(id(reference))
            if meaning is None or meaning.reference is not reference or meaning.ref != reference['schema_ref']:
                return None
            return meaning

        def _made_of(self, kept: pydantic_core_schema.CoreSchema, schema: pydantic_core_schema.CoreSchema) -> bool:
            """
            Whether ``kept``, a definition Pydantic returned from what it keeps for metadata applied to ``schema``'s ``ref``, was made out of what ``schema`` stands for here.

            So when what it was made out of stands for the same as ``schema``
            (``_same_input``), and ``schema`` is not itself one returned from
            what Pydantic keeps, made elsewhere (``_kept``). Otherwise, or when
            it is not known what ``kept`` was made out of, not.
            """
            derivation = self._derivations.get(id(kept))
            if (
                derivation is None
                or derivation.schema is not kept
                or derivation.elsewhere
                or not derivation.made_from
                or id(schema) in self._kept
            ):
                return False
            return all(self._same_input(source, schema) for source in derivation.made_from)

        def _same_input(self, first: pydantic_core_schema.CoreSchema, second: pydantic_core_schema.CoreSchema) -> bool:
            """
            Whether two schemas metadata is applied to stand for the same.

            So when they are one, or stand for the same definition
            (``_definition_made``), made alike where each was first used (the
            same alias in two places; not a definition one hook gave a fixed
            ``ref`` and another refers to by name) -- and two references made
            alike themselves (neither by a hook, or both by the same:
            ``handler.generate_schema`` of an alias, for a declared union, is not
            the alias itself), a reference and the definition itself (Pydantic
            puts what it returned for the same metadata as it is inside a
            ``nullable``) only if the reference was not made by a hook.
            """
            if first is second:
                return True
            # Copies used in different places (``elsewhere``, ``here``) are not the same input: what is attached to
            # here is judged through ``here``.
            if not self._same_definition(first, second, same_place=True):
                return False
            if first['type'] == 'definition-ref' and second['type'] == 'definition-ref':
                return self._made_alike(first, second, same_place=True)
            return not any(
                (derivation := self._derivations.get(id(reference))) is not None and derivation.schema is reference
                for reference in (first, second)
                if reference['type'] == 'definition-ref'
            )

        def _same_definition(
                self,
                first: pydantic_core_schema.CoreSchema,
                second: pydantic_core_schema.CoreSchema,
                *,
                same_place: bool,
        ) -> bool:
            """
            Whether two schemas stand for the same definition (``_definition_made``), made alike where each was first used (``_made_alike``, ``same_place`` passed on).

            The same alias in two places, not a definition one hook gave a fixed
            ``ref`` and another refers to by name. How each reference was made
            itself is not asked (``_same_input`` does).
            """
            if (first_made := self._definition_made(first)) is None or (second_made := self._definition_made(second)) is None:
                return False
            return first_made[0] == second_made[0] and self._made_alike(
                first_made[1], second_made[1], same_place=same_place,
            )

        def _definition_made(self, schema: pydantic_core_schema.CoreSchema) -> tuple[str, pydantic_core_schema.CoreSchema] | None:
            """
            The definition ``schema`` stands for, and what it was made out of.

            For a reference, its ``ref`` and the definition where it was first
            used here (``_Meaning.made``); for the definition under a ``ref``
            itself, or a copy of it recorded here (``_copied``), that ``ref``
            and the definition. ``None`` for any other schema, and for one
            replaced or changed in place since (``_replaced``, ``_changed``).
            """
            if schema['type'] == 'definition-ref':
                meaning = self._meaning(schema)
                if meaning is None or self._replaced(schema, frozenset()):
                    return None
                return schema['schema_ref'], meaning.made
            definition = self._original(schema)
            if (
                (ref := definition.get('ref')) is None
                or self.defs.get_schema_from_ref(ref) is not definition
                or self._changed(ref, definition)
            ):
                return None
            return ref, definition

        def _made_alike(
                self,
                first: pydantic_core_schema.CoreSchema,
                second: pydantic_core_schema.CoreSchema,
                *,
                same_place: bool,
        ) -> bool:
            """
            Whether two schemas -- two references, two copies of a definition (``_Meaning.made``) -- were made alike: neither by a hook, or both by the same.

            The same: copies of one ``_Derivation`` (``_copied``), its schemas
            the same objects; schemas equal in value may stand for different
            things, as what made them is recorded by identity. With
            ``same_place``, used in the same place as well (``elsewhere``,
            ``here``): what one stands for is then the other's. Without it, only
            how they were made: whether a definition made elsewhere is the same
            definition (``_stands_for_union``).
            """
            first_derivation = self._derivations.get(id(first))
            second_derivation = self._derivations.get(id(second))
            if first_derivation is None or first_derivation.schema is not first:
                return second_derivation is None or second_derivation.schema is not second
            if second_derivation is None or second_derivation.schema is not second:
                return False
            return (
                _same_objects(first_derivation.made_from, second_derivation.made_from)
                and first_derivation.below_nullable == second_derivation.below_nullable
                and first_derivation.declared is second_derivation.declared
                and _same_objects(first_derivation.chosen, second_derivation.chosen)
                and (
                    not same_place
                    or (
                        first_derivation.elsewhere == second_derivation.elsewhere
                        and _same_objects(first_derivation.here, second_derivation.here)
                    )
                )
            )

        def _changed(self, ref: str, definition: pydantic_core_schema.CoreSchema) -> bool:
            """
            Whether ``definition``, under ``ref``, is another one than the first met there, or that one changed in place since.

            Only then may a reference be validated with a definition other than
            the one it was made out of where it was used (a hook's fixed ``ref``
            in another place, a hook changing a definition in place): what it
            was made out of is judged otherwise (``_stands_for_union``). A
            ``ref`` never met is taken as changed.
            """
            if (first := self._firsts.get(ref)) is None:
                return True
            return definition is not first[0] or _shape(definition) != first[1]

        def _replaced(
                self,
                reference: pydantic_core_schema.DefinitionReferenceSchema,
                followed: frozenset[str],
        ) -> bool:
            """
            Whether what ``reference`` is validated with may be another than what it was made out of (``_changed``), references in ``followed`` not followed again.

            Its definition (``_definition``), and every definition a reference
            in that one's value chain is validated with in turn: a copy Pydantic
            made of a definition shares the schemas below it with that one, and
            still refers to the others by name.
            """
            ref = reference['schema_ref']
            if ref in followed:
                return False
            meaning = self._meaning(reference)
            if meaning is not None and meaning.validated is not None:
                if meaning.moved or _shape(meaning.validated) != meaning.shape:
                    return True
                definition = meaning.validated
            else:
                live = self.defs.get_schema_from_ref(ref)
                if live is None or self._changed(ref, live):
                    return True
                definition = live
            return any(
                self._replaced(node, followed | {ref})
                for node in _value_schemas(definition)
                if node['type'] == 'definition-ref'
            )

        def _observe(self, schema: pydantic_core_schema.CoreSchema) -> None:
            """
            Record the definition a reference stands for where it is first used (``_Meaning.made``), unless recorded already.

            Kept as it is then (``_frozen``): a hook may change a definition it
            resolved in place. The reference is recorded before the definition
            is copied, which may refer to itself. The first definition met under
            its ``ref`` is kept as well (``_firsts``).
            """
            if (
                schema['type'] == 'definition-ref'
                and self._meaning(schema) is None
                and (definition := self.defs.get_schema_from_ref(schema['schema_ref'])) is not None
            ):
                _ = self._firsts.setdefault(schema['schema_ref'], (definition, _shape(definition)))
                self._meanings[id(schema)] = _Meaning(schema, schema['schema_ref'], definition, None)
                self._meanings[id(schema)] = _Meaning(schema, schema['schema_ref'], self._frozen(definition), None)

        def _definition(
                self,
                reference: pydantic_core_schema.DefinitionReferenceSchema,
        ) -> pydantic_core_schema.CoreSchema | None:
            """
            The definition the value is validated with where ``reference`` is.

            That is the one recorded as ``_Meaning.validated``, or else the one
            under its ``ref`` -- once the field is complete, the one Pydantic
            validates with -- or ``None`` before that exists (a recursive alias
            referring to itself).
            """
            meaning = self._meaning(reference)
            if meaning is not None and meaning.validated is not None:
                return meaning.validated
            return self.defs.get_schema_from_ref(reference['schema_ref'])

        def _generates_union(self, declared: _Declared, non_null: bool) -> bool:
            """
            Whether Pydantic generates the declared type (its non-``None`` part if ``non_null``) as a union, any type it cannot generate allowed as an instance check.

            For a hook that obtained no schema -- ``PlainValidator`` when
            Pydantic cannot generate a member of the declared type
            (``type N = Opaque | None``) -- so nothing is left to judge by. Asked
            only when a constraint is applied to that hook's schema, once the
            field's schema is complete. The declared type is generated again by
            a generator of this class in the context the hook was handed it --
            the config, model, field name and namespace -- only with
            ``arbitrary_types_allowed``: Pydantic itself looks through
            ``Annotated``, ``Final``, type aliases (with their arguments), type
            variables and ``NewType``.

            The namespace is the one Pydantic resolved names in at that point
            (inside a type alias of another module, a nested model, ...), given
            to a fresh resolver as its base. A type Pydantic pushes while
            generating gets the locals Pydantic gives it on the model's own
            resolver: its module and own names, with the parent namespace and the
            model's name below them (``_probe_parent_namespace``).

            Such a probe never probes in turn: a hook inside it that obtains no
            schema either -- a recursive alias reaching the same hook again --
            and a declared type that still cannot be generated are judged by
            whether the type is written as a union itself.
            """
            if (probed := self._probed(declared)) is not None:
                probe, schema = probed
                return probe._stands_for_union(schema, frozenset(), non_null=non_null)
            origin = get_origin(declared.annotation)
            if origin is not types.UnionType and origin is not TYPING_UNION:
                return False
            return not non_null or len([arg for arg in get_args(declared.annotation) if arg is not types.NoneType]) > 1

        def _probed(self, declared: _Declared) -> tuple[Self, pydantic_core_schema.CoreSchema] | None:
            """
            The declared type generated again in the context the hook was handed it, with the generator that did (``_generates_union``), once per hook.

            ``None`` inside a probe, and when it still cannot be generated.
            """
            if self._probing:
                return None
            if id(declared) not in self._probes:
                probe = type(self)(
                    ConfigWrapper({**declared.config_wrapper.config_dict, 'arbitrary_types_allowed': True}, check=False),
                    NsResolver(namespaces_tuple=declared.namespace, parent_namespace=self._probe_parent_namespace),
                    self._typevars_map,
                )
                probe._probing = True
                with contextlib.ExitStack() as pushed:
                    if declared.model is not None:
                        pushed.enter_context(probe.model_type_stack.push(declared.model))
                    if declared.field_name is not None:
                        pushed.enter_context(probe.field_name_stack.push(declared.field_name))
                    try:
                        self._probes[id(declared)] = (probe, probe.generate_schema(declared.annotation))
                    except Exception:  # still cannot be generated, whatever Pydantic or a hook raised
                        self._probes[id(declared)] = None
            return self._probes[id(declared)]

        def _declared_keeps_none(self, declared: _Declared) -> bool:
            """Whether the declared type lets ``None`` through (``_keeps_none`` of it generated again, ``_probed``), or else is written as a union with ``None``."""
            if (probed := self._probed(declared)) is not None:
                probe, schema = probed
                return probe._keeps_none(schema, frozenset())
            origin = get_origin(declared.annotation)
            return (origin is types.UnionType or origin is TYPING_UNION) and types.NoneType in get_args(declared.annotation)

        def _stands_for_union(
                self,
                schema: pydantic_core_schema.CoreSchema,
                followed: frozenset[str],
                *,
                non_null: bool = False,
        ) -> bool:
            """
            Whether ``schema`` stands for a union (see the class docstring); with ``non_null``, what it validates once ``None`` is taken out.

            ``followed``: the references already followed, not followed again
            (a recursive alias would otherwise lead back to it without end).

            ``non_null``: the inside of the outer ``nullable`` layers, reached
            through references and wrappers returning their inner schema's
            result (``_result_schema``). Inside a ``nullable`` only further
            ``nullable`` layers are taken off: a reference there is the
            non-``None`` member itself (``N | None`` with ``type N = int | None``
            keeps ``N``, a union). A schema a hook made is made out of the
            non-``None`` part of what it was made out of.

            A definition made in another place that this one is validated with
            -- a schema given the same ``ref`` there replaced the one used here
            (``_Meaning``), or Pydantic returned what it kept for the same
            metadata (``_Derivation.elsewhere``) -- is judged by the schemas
            alone (``_validates_union``).
            """
            derivation = self._derivations.get(id(schema))
            if derivation is not None and derivation.schema is schema:
                made_non_null = non_null or (
                    derivation.below_nullable and not self._keeps_none(schema, frozenset(), own=schema)
                )
                if derivation.elsewhere:
                    # Made in an earlier place, returned here for what the constraint is attached to here: judged as
                    # what it is attached to here. What it validates by the schemas alone, unless it was made out of
                    # the same definition as that stands for (``_same_definition``: a hook's reference to an alias in
                    # two places), which judging it here covers.
                    return any(
                        self._stands_for_union(here, followed, non_null=made_non_null) for here in derivation.here
                    ) or (
                        not (
                            derivation.made_from
                            and derivation.here
                            and all(
                                self._same_definition(source, here, same_place=False)
                                for source in derivation.made_from
                                for here in derivation.here
                            )
                        )
                        and self._validates_union(schema, followed, non_null=non_null)
                    )
                if derivation.declared is not None:
                    if (key := (id(schema), made_non_null)) not in self._declared_unions:
                        self._declared_unions[key] = self._generates_union(derivation.declared, made_non_null)
                    if self._declared_unions[key]:
                        return True
                elif any(
                    self._stands_for_union(made_from, followed, non_null=made_non_null)
                    for made_from in derivation.made_from
                ):
                    return True
                # What the hook obtained is judged as obtained. A reference to it its schema still hands the value on
                # to (``after(f, handler(source))``) is validated with the definition under it once the model is
                # complete, which a schema given the same ``ref`` in another place may have replaced since. Only
                # references to what it obtained: one to another type it generated (``handler.generate_schema(T)``,
                # an input it parses) is its own choice, judged with it as the class docstring says.
                obtained_refs = {
                    node['schema_ref']
                    for made_from in derivation.made_from
                    for node in _value_schemas(made_from)
                    if node['type'] == 'definition-ref'
                }
                for node in _value_schemas(schema):
                    if (
                        node is not schema
                        and node['type'] == 'definition-ref'
                        and (ref := node['schema_ref']) in obtained_refs
                        and ref not in followed
                        and self._replaced(node, followed)
                        and (target := self._definition(node)) is not None
                        and self._validates_union(target, followed | {ref}, non_null=made_non_null)
                    ):
                        return True
                # Made out of no union, but a hook's schema may be one itself: a reference to a definition it gave a
                # ``ref`` (``nullable_schema(handler(source), ref=...)``), or a wrapper returning one's result.
            if non_null and schema['type'] == 'nullable':
                # The first schema inside that is not ``nullable`` (Pydantic moves a constraint through each layer).
                inside = next(node for node in _value_schemas(schema['schema']) if node['type'] != 'nullable')
                return self._stands_for_union(inside, followed)
            if schema['type'] == 'definition-ref':
                ref = schema['schema_ref']
                target = self._definition(schema)
                if ref in followed or target is None:
                    return False
                meaning = self._meaning(schema)
                if meaning is not None:
                    # Made out of what its definition was where it was first used here; should that have been
                    # replaced or changed in place since, validated with the one it is validated with. Only then: by
                    # structure, a hook's schema made of a ``nullable`` stands for a union even where what it returns
                    # is the hook's own.
                    return self._stands_for_union(meaning.made, followed | {ref}, non_null=non_null) or (
                        self._replaced(schema, followed) and self._validates_union(target, followed | {ref}, non_null=non_null)
                    )
                return self._stands_for_union(target, followed | {ref}, non_null=non_null)
            if (inner := _result_schema(schema)) is not None:
                return self._stands_for_union(inner, followed, non_null=non_null)
            return schema['type'] in _UNION_SCHEMA_TYPES

        def _validates_union(
                self,
                schema: pydantic_core_schema.CoreSchema,
                followed: frozenset[str],
                *,
                non_null: bool = False,
                chosen: frozenset[int] = _NOTHING_CHOSEN,
        ) -> bool:
            """
            Whether the value ``schema`` validates is a union, judged by the schemas alone (``followed``, ``non_null`` as ``_stands_for_union``).

            For a definition made in another place that this one is validated
            with: what another place's hook made a schema out of does not count
            here. What the schema hands the value on to does -- its inside, a
            copy of what it obtained, another hook's schema around that --
            except what a hook obtained for another type than it was handed
            (``_Derivation.chosen``: an input it parses, its own choice), the
            very schema it got, with all below it: ``chosen`` holds those of the
            hooks' schemas gone through. By identity only: a reference with the
            same name reached otherwise (the declared alias's own definition
            refers to it) is the value's.
            """
            if id(schema) in chosen:
                return False
            derivation = self._derivations.get(id(schema))
            if derivation is not None and derivation.schema is schema:
                made_non_null = non_null or (
                    derivation.below_nullable and not self._keeps_none(schema, frozenset(), own=schema)
                )
                inner_chosen = chosen | {id(part) for part in derivation.chosen} if derivation.chosen else chosen
                if any(
                    self._validates_union(child, followed, non_null=made_non_null, chosen=inner_chosen)
                    for child in _value_children(schema)
                ):
                    return True
                # The schema itself as well: a reference (to the definition it validates with), or changed in place
                # into a union since.
            if non_null and schema['type'] == 'nullable':
                inside = next(node for node in _value_schemas(schema['schema']) if node['type'] != 'nullable')
                return self._validates_union(inside, followed, chosen=chosen)
            if schema['type'] == 'definition-ref':
                ref = schema['schema_ref']
                target = self._definition(schema)
                if ref in followed or target is None:
                    return False
                return self._validates_union(target, followed | {ref}, non_null=non_null, chosen=chosen)
            if (inner := _result_schema(schema)) is not None:
                return self._validates_union(inner, followed, non_null=non_null, chosen=chosen)
            return schema['type'] in _UNION_SCHEMA_TYPES

        def _keeps_none(
                self,
                schema: pydantic_core_schema.CoreSchema,
                followed: frozenset[str],
                *,
                own: pydantic_core_schema.CoreSchema | None = None,
        ) -> bool:
            """
            Whether ``None`` may come out of what ``schema`` hands the value to (``_value_schemas``), references followed.

            A hook's schema (``own``) below its own outer ``nullable`` that
            hands the value on to a ``nullable`` -- what it obtained, a copy of
            it, a definition of ``T | None`` -- lets ``None`` through to the
            constraint; so does one that hands it on to another hook's schema
            made out of what lets ``None`` through, unless that one is itself
            the non-``None`` part (below its own ``nullable``, ``None`` kept out):
            ``PlainValidator`` on ``int | None`` returns ``None``, inside an alias
            as well. What another place made, met here (``_Derivation.elsewhere``),
            was made out of what it was made of there and applied to ``here``:
            both count. Judged as the model is complete: the definitions are all
            there, and the schema is the one the constraint applies to: once
            asked, the answer does not change (``_none_kept``).
            """
            key = (id(schema), followed, None if own is None else id(own))
            if (kept := self._none_kept.get(key)) is None:
                kept = self._none_kept[key] = self._lets_none_out(schema, followed, own)
            return kept

        def _lets_none_out(
                self,
                schema: pydantic_core_schema.CoreSchema,
                followed: frozenset[str],
                own: pydantic_core_schema.CoreSchema | None,
        ) -> bool:
            """``_keeps_none``, not remembered."""
            for node in _value_schemas(schema):
                if node['type'] == 'nullable':
                    return True
                if (
                    node['type'] == 'definition-ref'
                    and (ref := node['schema_ref']) not in followed
                    and (target := self._definition(node)) is not None
                    and self._keeps_none(target, followed | {ref})
                ):
                    return True
                derivation = self._derivations.get(id(node))
                if (
                    node is not own
                    and derivation is not None
                    and derivation.schema is node
                    and not (derivation.below_nullable and not self._keeps_none(node, followed, own=node))
                    and (
                        (derivation.declared is not None and self._declared_keeps_none(derivation.declared))
                        or any(
                            self._keeps_none(source, followed) for source in (*derivation.made_from, *derivation.here)
                        )
                    )
                ):
                    return True
            return False


def _mentioned_refs(schemas: Iterable[pydantic_core_schema.CoreSchema]) -> set[str]:
    """Every reference name anywhere in ``schemas``: the ``ref`` a schema defines and the ``schema_ref`` a reference points to."""
    refs: set[str] = set()
    seen: set[int] = set()
    pending: list[object] = list(schemas)
    while pending:
        value = pending.pop()
        if id(value) in seen:
            continue
        seen.add(id(value))
        if isinstance(value, Mapping):
            for key in ('ref', 'schema_ref'):
                if isinstance(name := value.get(key), str):
                    refs.add(name)
            pending.extend(item for key, item in value.items() if key != 'metadata')  # free-form, not a schema
        elif isinstance(value, (list, tuple)):
            pending.extend(value)
    return refs


optional_dto_registry: list[type] = []
"""
Every class created with ``partial=True``, in creation order.

Public so that tooling (diagnostics, code generators, contract tests) can
enumerate the derived PATCH models -- for example to assert that each one
constructs from an empty payload and dumps to ``{}``.
"""


_UNION_INCOMPATIBLE_FIELD_ATTRS: typing.Final = (
    'exclude', 'alias', 'validation_alias', 'serialization_alias',
    'repr', 'frozen', 'deprecated',
)
"""
``FieldInfo`` attributes that have no effect on a union member and must be hoisted outside the union.

Excluded on purpose:

- ``discriminator``: it already works on the member (Pydantic supports a
  tagged union nested in an outer union, as in
  ``Unset | Annotated[Cat | Dog, Field(discriminator='kind')]``), while
  hoisting it would make Pydantic treat ``Unset`` as a tagged-union variant
  and fail at class creation.

- ``default`` / ``default_factory``: ``partial`` sets the class attribute to
  ``Unset`` (the default); an outer FieldInfo that also carried a
  ``default_factory`` would make Pydantic raise
  ``TypeError: cannot specify both default and default_factory``.
- constraints (``ge`` / ``max_length`` / ...): they keep working on the union
  member, and hoisting them would apply them to the sentinel as well.
"""


def _contains_forward_ref(annotation: typing.Any) -> bool:
    """Whether ``annotation`` still contains an unresolved string / ``ForwardRef`` anywhere.

    ``Literal`` arguments are values, not types (``Literal['a']`` holds the
    string ``'a'``), and ``Annotated`` metadata is not a type either, so
    neither is searched.
    """
    if isinstance(annotation, (str, typing.ForwardRef)):
        return True
    origin = get_origin(annotation)
    if origin is typing.Literal:
        return False
    args = get_args(annotation)
    if origin is typing.Annotated:
        args = args[:1]
    return any(_contains_forward_ref(arg) for arg in args)


def _union_member_annotation(original_ann: typing.Any) -> typing.Any:
    """
    Reduce the ``FieldInfo`` items of an ``Annotated`` annotation to what works on a union member.

    Inside ``Unset | Annotated[T, *meta]``, a plain Pydantic ``FieldInfo`` only
    contributes its constraints (``FieldInfo.metadata``) and its
    ``discriminator``; every field-level attribute on it (``alias`` /
    ``exclude`` / ``frozen`` / ``default`` / ...) is ignored and Pydantic emits
    an ``UnsupportedFieldAttributeWarning`` per attribute. ``partial`` carries
    the field-level attributes on the outer layer instead (see
    ``_hoist_field_metadata``), so each such ``FieldInfo`` is replaced by its
    constraints plus, if set, a ``Field(discriminator=...)``.

    Only items whose type is exactly ``pydantic.fields.FieldInfo`` are
    rewritten -- the same test Pydantic uses for the warning. Other metadata
    (``annotated_types`` constraints, validators, schema handlers, SQLModel's
    ``FieldInfo`` subclass) is kept in place and in order.

    :param original_ann: the annotation that becomes the union member
    :returns: the annotation unchanged if it is not ``Annotated``, otherwise the rewritten ``Annotated``
    """
    if get_origin(original_ann) is not typing.Annotated:
        return original_ann
    inner, *metadata = get_args(original_ann)
    reduced: list[typing.Any] = []
    for meta in metadata:
        if type(meta) is not FieldInfo:
            reduced.append(meta)
            continue
        reduced.extend(meta.metadata)
        if meta.discriminator is not None:
            reduced.append(PydanticField(discriminator=meta.discriminator))
    if not reduced:
        return inner
    return typing.Annotated[inner, *reduced]


def _json_schema_property_key(field_name: str, field: FieldInfo, mode: str, by_alias: bool) -> str:
    """
    The key under which Pydantic lists ``field`` in a JSON schema's ``properties``.

    Mirrors Pydantic's own rule, using the public ``FieldInfo`` attributes: with
    ``by_alias`` the key is the mode's alias -- ``validation_alias`` in
    validation mode, ``serialization_alias`` in serialization mode (``alias``
    fills both) -- and for ``AliasChoices`` the first choice that is a string
    or a single-element string ``AliasPath``; otherwise, and without
    ``by_alias``, the field name. A bare ``AliasPath`` (not inside
    ``AliasChoices``) keeps the field name: Pydantic's rule only picks paths
    out of a list of choices. Checked against Pydantic's output for every
    alias form in both modes.
    """
    if not by_alias:
        return field_name
    alias = field.validation_alias if mode == 'validation' else field.serialization_alias
    if isinstance(alias, str):
        return alias
    if isinstance(alias, AliasChoices):
        for choice in alias.choices:
            if isinstance(choice, str):
                return choice
            if len(choice.path) == 1 and isinstance(choice.path[0], str):
                return choice.path[0]
    return field_name


_ALIAS_FIELD_ATTRS: typing.Final = frozenset({'alias', 'validation_alias', 'serialization_alias'})
"""The members of ``_UNION_INCOMPATIBLE_FIELD_ATTRS`` an ``alias_generator`` can fill in."""

_DEFAULT_FIELD_INFO: typing.Final = FieldInfo()
"""Reference ``FieldInfo`` for "attribute left at its default" (e.g. ``repr`` defaults to ``True``, not ``None``)."""


def _hoist_field_metadata(union_ann: typing.Any, base_field: FieldInfo) -> typing.Any:
    """
    Hoist the base field's field-level attributes to outside the union.

    In ``Unset | Annotated[T, *meta]`` the metadata is attached to one union
    member. ``annotated_types`` constraints (``Ge`` / ``MaxLen`` ...) still work
    there, but Pydantic's *field-level* attributes (``exclude`` / ``alias`` /
    ``repr`` ...) do not -- Pydantic only emits an
    ``UnsupportedFieldAttributeWarning`` and silently drops them.

    This returns ``Annotated[Unset | Annotated[T, *meta], Field(<hoisted>)]``:
    Pydantic picks the field-level attributes up from the outer layer, while
    the inner layer is untouched (constraints stay bound to the real value type).

    The attributes are read from the base class's **resolved** ``FieldInfo``
    (``model_fields[name]``), not from the annotation: the resolved field has
    already merged every place the author could have written them --
    ``Annotated[T, Field(alias=...)]``, ``x: T = Field(alias=...)`` and mixes of
    the two -- so it is the single source of truth. Only attributes that differ
    from a default ``FieldInfo()`` are carried.

    :param union_ann: the already-built ``Unset | <annotation>``
    :param base_field: the base class's resolved ``FieldInfo`` for this field
    :returns: ``union_ann`` unchanged when there is nothing to hoist, otherwise
        ``union_ann`` wrapped in ``Annotated`` with a ``Field`` carrying the hoisted attributes
    """
    # Aliases filled in by a model's ``alias_generator`` carry ``alias_priority``
    # 1; Pydantic regenerates those for every subclass (so a derived class with
    # its own generator gets its own aliases), while author-declared aliases
    # (priority 2) are inherited as-is. Hoisting generated aliases would turn
    # them into explicit ones and freeze them, so the alias family is carried
    # only when priority is 2 -- exactly what plain inheritance keeps.
    aliases_are_declared = base_field.alias_priority is not None and base_field.alias_priority >= 2
    carried: dict[str, typing.Any] = {}
    for attr in _UNION_INCOMPATIBLE_FIELD_ATTRS:
        if attr in _ALIAS_FIELD_ATTRS and not aliases_are_declared:
            continue
        value = getattr(base_field, attr, None)
        if value is not None and value != getattr(_DEFAULT_FIELD_INFO, attr, None):
            carried[attr] = value
    if not carried:
        return union_ann
    # Pydantic's ``Field``, not SQLModel's: the outer layer only carries
    # Pydantic field-level attributes, and ``sqlmodel.Field`` does not accept
    # all of them (e.g. ``frozen``).
    return typing.Annotated[tuple([union_ann, PydanticField(**carried)])]


def _apply_partial(
        annotations: dict[str, typing.Any],
        attrs: dict[str, typing.Any],
        bases: tuple[type, ...],
        own_names: frozenset[str],
) -> None:
    """
    Turn inherited fields into **omissible** fields (``Unset | T = Unset``) -- the PATCH DTO shape.

    The name is ``partial`` (as in TypeScript's ``Partial<T>``) rather than
    "optional": in Python "optional" means ``Optional[T]`` = ``T | None``
    (nullable), whereas this makes fields *omissible*. Nullability is carried
    over unchanged:

    - base ``T``          -> ``Unset | T``        (``null`` rejected)
    - base ``T | None``   -> ``Unset | T | None`` (``null`` is a real value)

    Two-step strategy (same MRO traversal as ``_recover_annotated_sqlmodel_fields``):

    1. Collect data field names from base ``model_fields`` (ClassVar/Relationship excluded)
    2. Take the original annotation from base MRO ``__annotations__`` (keeps ``Annotated`` metadata)

    Constraints are preserved: ``Unset`` is validated by pydantic-core's
    dedicated missing-sentinel branch and never reaches constraint validators,
    so ``Unset | Annotated[int, Field(ge=0)]`` needs no special nesting.

    ``default_factory`` needs no special handling either: the ``Unset`` class
    attribute becomes the default and Pydantic drops the factory, so an omitted
    list field is ``Unset``, not ``[]``.

    Skipped fields:

    - fields the class declares itself (``own_names``): the author's
      declaration wins;
    - ``Literal`` fields (e.g. discriminators): ``Unset | Literal[...]`` would
      break discriminated unions.

    Note that the resulting annotations are created at runtime, so static type
    checkers still see the base class annotations on the derived class.

    :param annotations: class annotations (modified in place)
    :param attrs: class namespace (modified in place)
    :param bases: base classes
    :param own_names: names the class body annotates itself, snapshotted before
        any annotation injection
    """
    field_names: set[str] = set()
    for base in bases:
        base_model_fields = getattr(base, 'model_fields', None)
        if base_model_fields:
            field_names.update(base_model_fields.keys())

    for field_name in field_names:
        # The criterion is "did the author declare it in this class body", not
        # "is it in ``annotations``" -- those are different questions once
        # anything injects inherited annotations.
        if field_name in own_names:
            continue

        # The base class's resolved field: the single source of truth for what
        # the author declared, whichever syntax was used.
        base_field_info: FieldInfo | None = None
        for base in bases:
            base_model_fields = getattr(base, 'model_fields', None)
            if base_model_fields and field_name in base_model_fields:
                base_field_info = base_model_fields[field_name]
                break
        if base_field_info is None:
            continue

        # The declared annotation, from the most-derived class declaring it
        # (keeps ``Annotated`` metadata such as custom schema handlers). A
        # string / ForwardRef declaration (``child: 'Node | None'``) is replaced
        # by the resolved annotation Pydantic already computed for the base --
        # skipping it would leave the field non-omissible (it would default to
        # ``None`` and a PATCH would silently clear it).
        original_ann: typing.Any = None
        for base in bases:
            for cls in base.__mro__:
                if cls is object:
                    continue
                cls_ann = getattr(cls, '__annotations__', None)
                if cls_ann and field_name in cls_ann:
                    original_ann = cls_ann[field_name]
                    break
            if original_ann is not None:
                break
        if original_ann is None or isinstance(original_ann, (str, typing.ForwardRef)):
            original_ann = base_field_info.annotation
            if _contains_forward_ref(original_ann):
                raise TypeError(
                    f"partial=True: field {field_name!r} still has an unresolved forward reference "
                    + f"({original_ann!r}); define the referenced class and call "
                    + f"model_rebuild() on the base class before deriving the partial class"
                )

        # When a field is declared as ``field: T = Field(gt=..., le=...)`` (non-Annotated form),
        # MRO ``__annotations__`` only stores the bare ``T``; the constraints live on the
        # right-hand-side assignment. Pull them from the resolved ``metadata``
        # (``[Gt(0), Le(600), ...]``) and re-wrap into ``Annotated[T, *metadata]``
        # so the derived field keeps them. (Field-level attributes such as
        # ``alias`` / ``exclude`` are not in ``metadata``; they are hoisted below.)
        if get_origin(original_ann) is not typing.Annotated and base_field_info.metadata:
            original_ann = typing.Annotated[original_ann, *base_field_info.metadata]

        # Skip Literal fields (e.g. discriminators): making them omissible breaks
        # Pydantic discriminated unions.
        raw_type = original_ann
        if get_origin(raw_type) is typing.Annotated:
            raw_type = get_args(raw_type)[0]
        if get_origin(raw_type) is typing.Literal:
            continue

        # Field-level attributes (exclude / alias / ...) do not work on a union
        # member and would be silently dropped -- hoist them outside the union.
        annotations[field_name] = _hoist_field_metadata(
            Unset | _union_member_annotation(original_ann), base_field_info,
        )
        if field_name not in attrs:
            attrs[field_name] = Unset


def _recover_annotated_sqlmodel_fields(
    annotations: dict[str, typing.Any],
    attrs: dict[str, typing.Any],
    bases: tuple[type, ...],
    is_table: bool,
) -> None:
    """
    Recover ``Annotated[T, Field(...)]`` back to ``T = Field(default=..., ...)``.

    Pydantic v2 replaces sqlmodel.main.FieldInfo with pydantic.fields.FieldInfo when
    processing Annotated metadata. The latter doesn't support SQLModel-specific attributes
    (foreign_key, sa_type, etc.), causing get_column_from_field() to miss DB constraints.

    This function dynamically discovers all SQLModel FieldInfo in Annotated metadata and
    converts them to ``= Field(...)`` style. Future upstream additions are handled automatically.

    **Only executes for table classes**: non-table classes (e.g. Base classes) keep their
    original Annotated annotations so child table classes can recover inherited constraints.

    :param annotations: Class ``__annotations__`` dict (modified in place)
    :param attrs: Class namespace dict (modified in place)
    :param bases: Base class tuple for checking inherited Annotated fields
    :param is_table: Whether this class is a table class
    """
    # Python 3.14 (PEP 649): when annotations contain unresolvable forward references,
    # get_type_hints() raises NameError and returns empty dict.
    # Recover from __annotate_func__(Format.VALUE) which keeps unresolved refs as str/ForwardRef.
    if not annotations and annotationlib is not None:
        annotate_func = attrs.get('__annotate_func__')
        if annotate_func is not None:
            try:
                annotations.update(annotate_func(annotationlib.Format.VALUE))
            except Exception:
                pass

    # Non-table classes: keep original Annotated annotations unchanged
    if not is_table:
        return

    # Names the class body declares itself -- taken before the loop below
    # writes inherited fields into ``annotations``.
    own_names = frozenset(annotations)

    # Collect all Annotated fields: current class + inherited from parents
    all_annotated: dict[str, typing.Any] = {}

    # Inherited Annotated fields (traverse MRO for multi-level inheritance)
    for base in bases:
        for cls in base.__mro__:
            if cls is object:
                continue
            cls_ann = getattr(cls, '__annotations__', None)
            if not cls_ann:
                continue
            for field_name, field_type in cls_ann.items():
                if field_name not in all_annotated and field_name not in annotations:
                    all_annotated[field_name] = field_type

    # Current class fields (higher priority)
    all_annotated.update(annotations)

    for field_name, field_type in all_annotated.items():
        # Unwrap Optional/Union wrappers: forms like ``Annotated[X, Field(sa_type=BigInteger)] | None``
        # have ``get_origin() == Union`` (or ``types.UnionType`` for PEP 604 ``|``); we must
        # peel back to find the inner Annotated to extract the SQLModel FieldInfo. Otherwise
        # nullable aliases like ``PositiveBigInt | None`` lose ``sa_type`` and the SA column
        # silently degrades (e.g. BigInteger → Integer → asyncpg int32 overflow on large defaults).
        annotated_type = field_type
        union_args: list[typing.Any] | None = None
        union_origin = get_origin(field_type)
        # ``X | None`` (PEP 604) has origin ``types.UnionType``; ``Union[X, None]`` is ``typing.Union``.
        # Match both without depending on ``types`` import inside any version block.
        is_union = union_origin is TYPING_UNION or (
            union_origin is not None and getattr(union_origin, '__name__', '') == 'UnionType'
        )
        if is_union:
            union_args = list(get_args(field_type))
            non_none_args = [arg for arg in union_args if arg is not type(None)]
            # Only ``X | None``: Pydantic applies field-level metadata to ``X``,
            # so hoisting the member's ``Field`` keeps its meaning. On any other
            # union the hoisted constraints would apply to the whole union
            # (``bool | Annotated[int, Field(ge=10)]`` would reject every bool)
            # and a second ``Annotated`` member would be overwritten; such a
            # field keeps its declaration, and its column type comes from a
            # field-level ``Field(sa_type=...)`` as with plain SQLModel.
            if len(non_none_args) != 1 or get_origin(non_none_args[0]) is not typing.Annotated:
                continue
            annotated_type = non_none_args[0]

        if get_origin(annotated_type) is not typing.Annotated:
            continue

        args = get_args(annotated_type)
        if len(args) < 2:
            continue

        # Find all SQLModel FieldInfo in Annotated metadata
        sqlmodel_fis: list[SQLModelFieldInfo] = [
            arg for arg in args[1:] if isinstance(arg, SQLModelFieldInfo)
        ]

        if not sqlmodel_fis:
            continue

        # The class annotation without the SQLModel FieldInfo; any other
        # ``Annotated`` metadata (validators, serializers, ...) stays in it.
        base_type = args[0]
        remaining_metadata = [a for a in args[1:] if not isinstance(a, SQLModelFieldInfo)]
        if remaining_metadata:
            new_inner: typing.Any = typing.Annotated[tuple([base_type] + remaining_metadata)]
        else:
            new_inner = base_type

        if union_args is not None:
            # Rebuild Union: replace the inner Annotated with the stripped version, keeping
            # the other Union members (e.g. ``| None``) intact. Use PEP 604 ``|`` to accumulate
            # so we don't trip the deprecated-typing.Union warning.
            new_union_args = [
                new_inner if get_origin(arg) is typing.Annotated else arg
                for arg in union_args
            ]
            rebuilt: typing.Any = new_union_args[0]
            for extra in new_union_args[1:]:
                rebuilt = rebuilt | extra
        else:
            rebuilt = new_inner

        # The field is rebuilt from Pydantic's resolution of the declaration --
        # the same ``FieldInfo`` a non-table class gets for it (see
        # ``_inherit_resolved_field``): its Pydantic attributes follow that
        # resolution, ``None`` included; only the column attributes of every
        # ``Field`` of the declaration are folded together.
        existing_default = attrs.get(field_name, Undefined)
        base_fi = next(
            (
                base_fields[field_name]
                for base in bases
                if (base_fields := getattr(base, 'model_fields', None)) and field_name in base_fields
            ),
            None,
        )
        if existing_default is not Undefined:
            # A right-hand side in the class body: ``= Field(...)`` or a plain
            # value (``= 0``, ``= None``). ``from_annotated_attribute`` is the
            # step Pydantic uses to build ``model_fields`` entries.
            resolved = FieldInfo.from_annotated_attribute(field_type, existing_default)
        elif base_fi is not None and field_name not in own_names:
            # An inherited field (the class body does not declare it). Its
            # right-hand side lives in the base class, not in ``attrs``: the
            # base's resolved field is the declaration's resolution. Without it
            # a column declared ``Field(index=True)`` in a base class loses its
            # index.
            resolved = base_fi
        else:
            resolved = FieldInfo.from_annotation(field_type)
            if (
                    base_fi is not None
                    and resolved.default is Undefined
                    and resolved.default_factory is None
            ):
                # Re-declared in the class body without a right-hand side:
                # the base's default is inherited.
                if base_fi.default is not Undefined:
                    resolved.default = base_fi.default
                elif base_fi.default_factory is not None:
                    resolved.default_factory = base_fi.default_factory
        sqlmodel_fi = _inherit_resolved_field(
            sqlmodel_fis, resolved, FieldInfo.from_annotation(rebuilt).metadata,
        )

        # Inject SQLModel FieldInfo as field default (equivalent to = Field(...) style)
        attrs[field_name] = sqlmodel_fi
        annotations[field_name] = rebuilt


def _is_none_node(node: ast.expr) -> bool:
    """Whether a type-expression AST node denotes ``None`` / ``NoneType``."""
    if isinstance(node, ast.Constant) and node.value is None:
        return True
    return isinstance(node, ast.Name) and node.id in ('None', 'NoneType')


def _relationship_target_node(node: ast.expr) -> ast.expr | None:
    """
    Extract the single non-``None`` target node from a type-expression AST.

    Covers every shape a relationship annotation can take: ``Foo`` / ``pkg.Foo`` /
    ``Foo | None`` / ``None | Foo`` / ``Optional[Foo]`` / ``Union[Foo, None]``, plus
    an inner requoted form (``Optional['Foo']``). When the expression cannot be
    reduced to a single target (e.g. a multi-member union ``Foo | Bar``), returns
    ``None`` so the caller hands the annotation back to SQLModel's native parser
    untouched, letting it raise its own clear error.
    """
    # Bare class name / dotted (module-qualified) class name.
    if isinstance(node, (ast.Name, ast.Attribute)):
        return node
    # Inner requoted string constant (e.g. ``Optional['Foo']``): recurse into it.
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        try:
            return _relationship_target_node(ast.parse(node.value.strip(), mode='eval').body)
        except SyntaxError:
            return None
    # ``A | None`` / ``None | A``.
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
        left_none, right_none = _is_none_node(node.left), _is_none_node(node.right)
        if left_none ^ right_none:  # exactly one side is None
            return _relationship_target_node(node.right if left_none else node.left)
        return None
    # ``Optional[A]`` / ``Union[A, None]``.
    if isinstance(node, ast.Subscript):
        base = node.value
        base_name = (
            base.id if isinstance(base, ast.Name)
            else base.attr if isinstance(base, ast.Attribute)
            else None
        )
        if base_name == 'Optional':
            return _relationship_target_node(node.slice)
        if base_name == 'Union':
            elts = node.slice.elts if isinstance(node.slice, ast.Tuple) else [node.slice]
            non_none = [e for e in elts if not _is_none_node(e)]
            if len(non_none) == 1:
                return _relationship_target_node(non_none[0])
    return None


def _resolve_relationship_target(
    name: str,
    rel_info: typing.Any,
    annotation: typing.Any,
) -> typing.Any:
    """
    Wrapper around SQLModel's ``get_relationship_to`` that first normalizes a
    flat-string / ``ForwardRef`` nullable relationship annotation (e.g.
    ``'UserFolder | None'``) into a structured ``ForwardRef('UserFolder')`` via
    ``ast``, then delegates to upstream.

    Root cause: ``get_relationship_to`` can only strip ``None`` from an
    **already-evaluated** ``typing.Union``; it cannot parse a whole-string PEP 604
    annotation -- it would treat the entire ``'UserFolder | None'`` string as the
    class name and hand it to SQLAlchemy. ``Optional['T']`` works only because
    ``Optional[...]`` is evaluated at class-definition time into
    ``Union[ForwardRef('T'), None]``, leaving just the inner ``'T'`` as a ForwardRef.

    This wrapper lets relationship fields be annotated with the PEP 604
    ``'X | None'`` form (pyright-friendly, no ``reportDeprecated`` from
    ``Optional[...]``) and converts it back at runtime into a form
    ``get_relationship_to`` recognizes. Already-evaluated typing objects
    (``list[...]`` / ``Optional[...]`` / concrete classes) pass through unchanged;
    unrecognized expressions are likewise passed through to upstream, preserving
    its original error semantics. Note: only a temporary local value is produced
    for resolution -- ``cls.__annotations__`` is left intact.
    """
    if isinstance(annotation, (str, typing.ForwardRef)):
        expr = (
            annotation.__forward_arg__
            if isinstance(annotation, typing.ForwardRef)
            else annotation
        )
        try:
            target = _relationship_target_node(ast.parse(expr.strip(), mode='eval').body)
        except SyntaxError:
            target = None
        if target is not None:
            annotation = typing.ForwardRef(ast.unparse(target))
    return get_relationship_to(name=name, rel_info=rel_info, annotation=annotation)


def _make_sti_fk_resolver(
    fk_string: str,
    sa_registry: typing.Any,
) -> str | typing.Callable[[], list[Column[Any]]]:
    """
    Convert string-format foreign_keys to a callable for deferred resolution in STI.

    STI child columns are added to the parent table via _register_sti_columns(),
    but during configure_mappers() they are not yet registered as ColumnProperty.
    SQLAlchemy's string resolution (_GetColumns.__getattr__) looks up columns via
    mapper.all_orm_descriptors, which fails for unregistered STI columns.

    Solution: convert to callable so configure_mappers() calls it to resolve
    Column objects directly from the table's columns collection (Phase 1 already added them).

    :param fk_string: String-format foreign_keys, e.g. '[Order.billing_address_id]'
    :param sa_registry: SQLAlchemy registry for class-name lookup
    :return: callable returning list of Column objects, or ``fk_string`` unchanged
        when it cannot be parsed (SQLAlchemy then resolves it as usual)
    """
    inner = fk_string.strip('[]')
    specs = [s.strip() for s in inner.split(',')]

    parsed: list[tuple[str, str]] = []
    for spec in specs:
        m = re.match(r'^(\w+)\.(\w+)$', spec)
        if not m:
            return fk_string  # cannot parse, return original
        parsed.append((m.group(1), m.group(2)))

    _registry = sa_registry

    def _resolve() -> list[Column[Any]]:
        columns: list[Column[Any]] = []
        for cls_name, col_name in parsed:
            for mapper in _registry.mappers:
                if mapper.class_.__name__ == cls_name:
                    table = mapper.local_table
                    if col_name not in table.c:
                        raise RuntimeError(
                            f"STI FK resolution failed: column '{col_name}' "
                            + f"not in table '{table.name}' (class {cls_name})"
                        )
                    columns.append(table.c[col_name])
                    break
            else:
                raise RuntimeError(
                    f"STI FK resolution failed: class '{cls_name}' not in SA registry"
                )
        return columns

    return _resolve


# ==================== Custom table_args element interception ====================
#
# SQLAlchemy's ``Table.__init__`` consumes every ``__table_args__`` element
# **immediately**; an ``Index`` referencing a column that does not exist yet
# raises ``ConstraintColumnNotFoundError`` on the spot.
#
# ``CustomTableArg`` is a generic base class that lets users place
# **non-SQLAlchemy-native** marker objects into ``table_args`` -- the
# metaclass (``__DeclarativeMeta.__new__``) **intercepts** these markers,
# removes them from ``table_args`` (never handing them to SQLAlchemy), and
# pushes (target class, markers) onto the module-level queue
# ``classes_with_custom_table_args`` for downstream infrastructure (e.g. the
# STI deferred index in ``mixins.polymorphic``) to scan and consume at the
# right moment.
#
# The base layer only knows the generic "defer processing" mechanism and
# **not** the concrete semantics (STI, JTI, ...) -- concrete types (e.g.
# ``DeferredIndex``) are defined by their own submodules as ``CustomTableArg``
# subclasses.


class CustomTableArg:
    """
    Generic base class for non-SQLAlchemy-native ``table_args`` elements.

    Objects inheriting this class, when placed in ``table_args``, are
    **intercepted** by the SQLModel metaclass -- never passed to SQLAlchemy
    ``Table.__init__`` (avoiding immediate-evaluation failures) and instead
    stashed on the ``classes_with_custom_table_args`` queue for downstream
    infrastructure to consume.

    Concrete subclass example: ``mixins.polymorphic.DeferredIndex``
    (deferred indexes over STI subclass columns).
    """


classes_with_custom_table_args: list[tuple[type, list[CustomTableArg]]] = []
"""
Queue of classes carrying custom ``table_args`` elements: ``(class, [CustomTableArg, ...])``.

Appended by ``__DeclarativeMeta.__new__`` once ``super().__new__`` returns; removed
again if the class's creation fails afterwards (see ``sti_subclasses_to_register``).
Downstream infrastructure (e.g. ``mixins.polymorphic._create_sti_deferred_indexes()``)
scans this queue and consumes entries as needed (dispatching on ``isinstance``).

Internal protocol, not part of the public API: public name only because
:mod:`sqlmodel_ext.mixins.polymorphic` consumes it across module boundaries.
"""


sti_subclasses_to_register: list[type] = []
"""
Queue of STI subclasses whose columns are registered on the parent table later
(``mixins.polymorphic.register_sti_columns_for_all_subclasses()``).

Appended by ``AutoPolymorphicIdentityMixin.__init_subclass__``, which runs inside
``super().__new__`` -- before the class is complete, so before a constraint on a
union, a later step of ``__DeclarativeMeta.__new__`` or its mapping in
``__DeclarativeMeta.__init__`` can reject it. Defined here so that the metaclass
can remove the class when its creation fails: ``__new__`` drops everything
queued since ``super().__new__`` began, ``__init__`` the class itself. Otherwise
registering the columns would add those of a class that does not exist to the
parent table. What SQLAlchemy itself recorded of a class whose mapping failed is
not undone.

Internal protocol, not part of the public API: public name only because
:mod:`sqlmodel_ext.mixins.polymorphic` appends to and consumes it.
"""


def _drop_from_registration_queues(cls: type) -> None:
    """Remove ``cls`` from ``sti_subclasses_to_register`` and ``classes_with_custom_table_args``: mapping it failed (``__DeclarativeMeta.__init__``)."""
    sti_subclasses_to_register[:] = [queued for queued in sti_subclasses_to_register if queued is not cls]
    classes_with_custom_table_args[:] = [entry for entry in classes_with_custom_table_args if entry[0] is not cls]


class __DeclarativeMeta(SQLModelMetaclass):
    """
    A smart hybrid metaclass providing flexibility and clarity:

    1.  **Auto table=True**: If a class inherits TableBaseMixin, automatically applies ``table=True``.
    2.  **Explicit dict args**: Supports ``mapper_args={...}``, ``table_args={...}``, ``table_name='...'``.
    3.  **Convenient kwargs**: Supports common mapper args as top-level keywords (e.g. ``polymorphic_on``).
    4.  **Smart merge**: When both dict and kwargs are provided, merges them (kwargs take priority).
    """

    _KNOWN_MAPPER_KEYS: typing.ClassVar[set[str]] = {
        "polymorphic_on",
        "polymorphic_identity",
        "polymorphic_abstract",
        "version_id_col",
        "concrete",
    }

    def __new__(
        cls,
        name: str,
        bases: tuple[type, ...],
        attrs: dict[str, typing.Any],
        **kwargs: typing.Any,
    ) -> typing.Any:
        # 1. Convention over configuration: auto table=True
        is_intended_as_table = any(getattr(b, '_has_table_mixin', False) for b in bases)
        if is_intended_as_table and 'table' not in kwargs:
            kwargs['table'] = True

        # 1.5. CachedTableBaseMixin: cache_ttl class keyword -> __cache_ttl__ attribute
        if 'cache_ttl' in kwargs:
            ttl = kwargs.pop('cache_ttl')
            if not isinstance(ttl, int) or ttl <= 0:
                raise ValueError(f"{name}: cache_ttl must be a positive integer, got: {ttl!r}")
            attrs['__cache_ttl__'] = ttl

        # 2. Detect STI scenario and preprocess
        parent_tablename = None
        for base in bases:
            if is_table_model_class(base) and hasattr(base, '__tablename__'):
                parent_tablename = base.__tablename__
                break

        will_be_table = kwargs.get('table', False)
        has_own_tablename = '__tablename__' in attrs or 'table_name' in kwargs

        # Check for FK to parent (JTI characteristic)
        has_fk_to_parent = False
        if parent_tablename is not None and will_be_table:
            for base in bases:
                if hasattr(base, 'model_fields'):
                    for field_name, field_info in base.model_fields.items():
                        fk = getattr(field_info, 'foreign_key', None)
                        if fk and isinstance(fk, str) and parent_tablename in fk:
                            has_fk_to_parent = True
                            break
                if has_fk_to_parent:
                    break

        # Only STI if no FK to parent
        if parent_tablename is not None and will_be_table and not has_own_tablename and not has_fk_to_parent:
            attrs['__tablename__'] = parent_tablename

        # 3. Smart merge __mapper_args__
        collected_mapper_args = {}

        if 'mapper_args' in kwargs:
            collected_mapper_args.update(kwargs.pop('mapper_args'))

        for key in cls._KNOWN_MAPPER_KEYS:
            if key in kwargs:
                collected_mapper_args[key] = kwargs.pop(key)

        if collected_mapper_args:
            existing = attrs.get('__mapper_args__', {}).copy()
            existing.update(collected_mapper_args)
            attrs['__mapper_args__'] = existing

        # 3.5. OptimisticLockMixin wiring: register the mixin's
        # ``OPTIMISTIC_LOCK_VERSION_COLUMN`` (``oplock_version``) column as
        # SQLAlchemy's ``version_id_col`` so every UPDATE emits
        # ``SET oplock_version = oplock_version + 1 WHERE ... AND oplock_version = :current`` and a
        # lost update surfaces as StaleDataError. The Column object only exists
        # after the Table is built, so this must be a ``declared_attr`` that
        # declarative evaluates late. Only applied to the root table class --
        # STI/JTI children inherit version_id_col from the root mapper.
        if will_be_table and any(getattr(b, '_has_optimistic_lock', False) for b in bases):
            _is_inheriting_table = parent_tablename is not None
            if not _is_inheriting_table and 'version_id_col' not in attrs.get('__mapper_args__', {}):
                _static_mapper_args = dict(attrs.get('__mapper_args__', {}))

                def _mapper_args_with_version_col(
                        target_cls: Any,
                        _static: dict[str, Any] = _static_mapper_args,
                ) -> dict[str, Any]:
                    merged = dict(_static)
                    merged['version_id_col'] = target_cls.__table__.c[OPTIMISTIC_LOCK_VERSION_COLUMN]
                    return merged

                # ``.directive`` is SQLAlchemy 2.0's spelling for declarative
                # dunder directives like __mapper_args__ (plain declared_attr
                # on a dunder emits a usage warning).
                attrs['__mapper_args__'] = declared_attr.directive(_mapper_args_with_version_col)

        # Process other explicit args
        if 'table_args' in kwargs:
            raw_table_args = kwargs.pop('table_args')
            # Split out CustomTableArg markers -- never handed to SQLAlchemy
            # (avoiding immediate evaluation against not-yet-existing
            # columns); stashed on the module-level
            # ``classes_with_custom_table_args`` queue for downstream
            # infrastructure (e.g. STI deferred indexes) to consume.
            real_table_args: list[Any] = []
            custom_table_args: list[CustomTableArg] = []
            for arg in raw_table_args:
                if isinstance(arg, CustomTableArg):
                    custom_table_args.append(arg)
                else:
                    real_table_args.append(arg)
            attrs['__table_args__'] = tuple(real_table_args) if real_table_args else ()
            if custom_table_args:
                # Temporarily hung on attrs; appended to the module-level
                # queue after super().__new__ (the result class is fully
                # constructed then, so downstream can read __table__ etc.).
                attrs['__custom_table_args__'] = custom_table_args
        if 'table_name' in kwargs:
            attrs['__tablename__'] = kwargs.pop('table_name')
        if 'abstract' in kwargs:
            attrs['__abstract__'] = kwargs.pop('abstract')

        # 4. Extract sa_type from Annotated metadata and inject into Field
        annotations, annotation_strings, eval_globals, eval_locals = resolve_annotations(attrs)

        # Snapshot the names this class body declares itself. Must be taken
        # before _recover_annotated_sqlmodel_fields, which injects inherited
        # Annotated fields into ``annotations`` (after that, "declared here" and
        # "inherited + injected" are indistinguishable).
        _own_annotation_names = frozenset(annotations)

        # 4.5. Fix Annotated[T, Field(foreign_key=...)] where SQLModel FieldInfo gets replaced
        # by Pydantic FieldInfo. Must run before super().__new__() because SQLModel calls
        # get_column_from_field() during __new__. Only for table classes; non-table classes
        # keep original Annotated annotations for child table classes to inherit.
        _recover_annotated_sqlmodel_fields(annotations, attrs, bases, will_be_table)

        # 4.5.b The optimistic-lock version column name is globally reserved:
        # any class that declares it in its own body fails fast, whether or not
        # it enables optimistic locking. Reserving it only for classes with the
        # lock enabled would let a class without the lock declare a domain
        # column of that name, which a descendant re-enabling the lock would
        # then silently wire up as ``version_id_col``. Classes that merely
        # *inherit* the column from OptimisticLockMixin are not in the own-name
        # snapshot and pass.
        if OPTIMISTIC_LOCK_VERSION_COLUMN in _own_annotation_names:
            raise TypeError(
                f"{name}: '{OPTIMISTIC_LOCK_VERSION_COLUMN}' is reserved for "
                + f"OptimisticLockMixin's version_id_col and cannot be declared by a model. "
                + f"Use another name (e.g. 'version' or 'revision') for a domain version field."
            )

        # 4.6. partial: turn inherited fields into omissible fields (Unset | T = Unset).
        # Used for PATCH DTOs to avoid re-declaring every field.
        if 'all_fields_optional' in kwargs:
            raise TypeError(
                f"{name}: the 'all_fields_optional' class keyword was removed in "
                + f"sqlmodel-ext 0.5.0. Use 'partial=True' instead. The semantics changed: "
                + f"omitted fields are now 'Unset' (pydantic's MISSING sentinel), not None, "
                + f"and explicit null is only accepted where the base field allows None. "
                + f"Replace 'x is not None' / 'x is None' checks on such fields with "
                + f"'x is not Unset' / 'x is Unset' (from sqlmodel_ext import Unset); "
                + f"Unset fields are already excluded from model_dump()."
            )
        is_partial = kwargs.pop('partial', False)
        if is_partial:
            # ``partial`` and ``table`` are mutually exclusive: the partial
            # default is ``Unset``, a sentinel that cannot be persisted.
            if will_be_table:
                raise TypeError(
                    f"{name}: 'partial=True' cannot be combined with 'table=True' -- the "
                    + f"partial default is 'Unset', which cannot be stored. Use a separate "
                    + f"non-table DTO class for PATCH payloads."
                )
            _apply_partial(annotations, attrs, bases, _own_annotation_names)

        if annotations:
            attrs['__annotations__'] = annotations
            if annotationlib is not None:
                attrs['__annotate__'] = None

        for field_name, field_type in annotations.items():
            field_type = evaluate_annotation_from_string(
                field_name, annotation_strings, field_type, eval_globals, eval_locals,
            )

            if isinstance(field_type, str) or isinstance(field_type, typing.ForwardRef):
                continue

            origin = get_origin(field_type)

            if origin is typing.ClassVar:
                continue

            if origin is Mapped:
                continue

            sa_type = extract_sa_type_from_annotation(field_type)

            if sa_type is not None:
                field_value = attrs.get(field_name, Undefined)

                if field_value is Undefined:
                    # No explicit ``= Field(...)`` assignment. Prefer recovering
                    # FieldInfo from inside Annotated[X, Field(default_factory=..., ...)]
                    # so user-supplied default_factory / max_length / constraints
                    # survive — clobbering with a fresh Field(sa_type=sa_type)
                    # would silently make the field required after multi-level
                    # inheritance.
                    annotated_fi = _find_field_info_in_annotated(field_type)
                    if annotated_fi is not None:
                        _durably_set_sa_type(annotated_fi, sa_type)
                        attrs[field_name] = annotated_fi
                    else:
                        attrs[field_name] = Field(sa_type=sa_type)
                elif isinstance(field_value, FieldInfo):
                    # Explicit ``Array[T] = Field(default_factory=list)`` form.
                    # Must inject sa_type via the pydantic-rebuild-safe
                    # FieldInfoMetadata channel — plain setattr is dropped
                    # before SQLModel's column build (see _durably_set_sa_type).
                    _durably_set_sa_type(field_value, sa_type)
                else:
                    # Bare default value (e.g. ``fpath: FilePathType = Path("a.txt")``):
                    # the assignment is neither Undefined nor a FieldInfo. Wrap it in a
                    # Field so the extracted sa_type reaches the column builder while the
                    # default is preserved — without this branch the column silently
                    # falls back to the base-type inference (AutoString for Path),
                    # dropping the type's result_processor.
                    attrs[field_name] = Field(default=field_value, sa_type=sa_type)

        # 5. Save SQLModel FieldInfo from Annotated fields before super().__new__(),
        # because Pydantic rebuilds model_fields with plain FieldInfo that lacks
        # SQLModel-specific attributes (unique, index, foreign_key, sa_type, etc.).
        _saved_sqlmodel_fis: dict[str, SQLModelFieldInfo] = {}
        if will_be_table:
            for _fn in annotations:
                _fv = attrs.get(_fn)
                if isinstance(_fv, SQLModelFieldInfo):
                    _saved_sqlmodel_fis[_fn] = _fv

        # 6. Call parent __new__. From here on a class whose creation fails must
        # leave nothing on the registration queues: ``sti_subclasses_to_register``
        # is appended inside ``super().__new__`` (before Pydantic completes the
        # class, so before a constraint on a union can reject it),
        # ``classes_with_custom_table_args`` right after it, and steps 7-11 can
        # still raise. Everything appended during this class's creation is dropped
        # -- including what a class created as a side effect of it appended (none
        # is known). A failure in mapping it later is undone in ``__init__``.
        sti_queued = len(sti_subclasses_to_register)
        custom_queued = len(classes_with_custom_table_args)
        try:
            result = super().__new__(cls, name, bases, attrs, **kwargs)

            # 6.5. Append intercepted CustomTableArg markers to the module-level
            # queue for downstream infrastructure. The result class is fully
            # constructed at this point, so consumers can access __table__ etc.
            _custom_args = attrs.get('__custom_table_args__')
            if _custom_args:
                classes_with_custom_table_args.append((result, _custom_args))

            # 7. Restore SQLModel FieldInfo attributes discarded by Pydantic and rebuild Columns.
            # Pydantic FieldInfo uses __slots__, so setattr for SQLModel extensions is silently
            # ignored. We replace the Pydantic FieldInfo with our saved SQLModelFieldInfo and
            # rebuild the Column via get_column_from_field().
            if _saved_sqlmodel_fis:
                for _fn, _saved_fi in _saved_sqlmodel_fis.items():
                    _current_fi = result.model_fields.get(_fn)
                    if _current_fi is None:
                        continue
                    _merge_field_info_attrs(_saved_fi, _current_fi)
                    if _saved_fi.default is Undefined and _current_fi.default is not Undefined:
                        _saved_fi.default = _current_fi.default
                    if _saved_fi.default_factory is None and _current_fi.default_factory is not None:
                        _saved_fi.default_factory = _current_fi.default_factory
                    result.model_fields[_fn] = _saved_fi
                    _col = get_column_from_field(_saved_fi)
                    setattr(result, _fn, _col)

            # 8. Fix: inherit parent's __sqlmodel_relationships__ for JTI
            if kwargs.get('table', False):
                for base in bases:
                    if hasattr(base, '__sqlmodel_relationships__'):
                        for rel_name, rel_info in base.__sqlmodel_relationships__.items():
                            if rel_name not in result.__sqlmodel_relationships__:
                                result.__sqlmodel_relationships__[rel_name] = rel_info
                                if hasattr(base, rel_name):
                                    base_attr = getattr(base, rel_name)
                                    setattr(result, rel_name, base_attr)

            # 9. Forbid redefining parent's Relationship fields
            for base in bases:
                parent_relationships = getattr(base, '__sqlmodel_relationships__', {})
                for rel_name in parent_relationships:
                    if rel_name in attrs:
                        raise TypeError(
                            f"Class {name} cannot redefine parent {base.__name__}'s "
                            + f"Relationship field '{rel_name}'. "
                            + f"Modify the relationship in the parent class instead."
                        )

            # 10. Inherit parent field descriptions (use_attribute_docstrings fix)
            # Pydantic's use_attribute_docstrings parses docstrings from source AST.
            # When a subclass overrides a field (e.g. UpdateRequest changes `name: str`
            # to `name: str | None = None`) or ``partial=True`` programmatically
            # generates annotations, there is no docstring in source → description lost.
            # Fix: inherit missing descriptions from parent's model_fields via MRO.
            needs_rebuild = False
            for fname, finfo in result.model_fields.items():
                if finfo.description is not None:
                    continue
                for parent in result.__mro__[1:]:
                    parent_fields = getattr(parent, 'model_fields', None)
                    if parent_fields and fname in parent_fields:
                        parent_desc = parent_fields[fname].description
                        if parent_desc is not None:
                            finfo.description = parent_desc
                            needs_rebuild = True
                            break

            # 11. Fix: remove Relationship fields from model_fields/__pydantic_fields__
            relationships = getattr(result, '__sqlmodel_relationships__', {})
            if relationships:
                model_fields = getattr(result, 'model_fields', {})
                pydantic_fields = getattr(result, '__pydantic_fields__', {})

                for rel_name in relationships:
                    if rel_name in model_fields:
                        del model_fields[rel_name]
                        needs_rebuild = True
                    if rel_name in pydantic_fields:
                        del pydantic_fields[rel_name]
                        needs_rebuild = True

            # Rebuild Pydantic schema (description inheritance or Relationship removal)
            if needs_rebuild and hasattr(result, 'model_rebuild'):
                result.model_rebuild(force=True)
        except BaseException:
            del sti_subclasses_to_register[sti_queued:]
            del classes_with_custom_table_args[custom_queued:]
            raise

        # 12. Register partial classes (see ``optional_dto_registry``)
        if is_partial:
            optional_dto_registry.append(result)

        return result

    def __init__(
        cls,
        name: str,
        bases: tuple[type, ...],
        attrs: dict[str, typing.Any],
        **kwargs: typing.Any,
    ) -> None:
        """
        Override SQLModel's __init__ to support Joined Table Inheritance.

        SQLModel's original behavior skips DeclarativeMeta.__init__ if any base
        is a table model. This fix detects JTI scenarios and forces the call
        to create the child table.

        By now ``sti_subclasses_to_register`` and ``classes_with_custom_table_args``
        may hold the class (``__new__``). When mapping it fails -- in the
        relationship setup before SQLAlchemy is called, or in SQLAlchemy's
        mapping -- the class is removed from both
        (``_drop_from_registration_queues``). What SQLAlchemy itself recorded of
        a class whose mapping failed is not undone.
        """
        from pydantic._internal._model_construction import ModelMetaclass
        from sqlalchemy.orm import DeclarativeMeta
        from sqlmodel._compat import is_table_model_class

        try:
            if not is_table_model_class(cls):
                ModelMetaclass.__init__(cls, name, bases, attrs, **kwargs)
                return

            base_is_table = any(is_table_model_class(base) for base in bases)

            if not base_is_table:
                cls._setup_relationships()
                DeclarativeMeta.__init__(cls, name, bases, attrs, **kwargs)
                return

            # Detect JTI scenario
            current_tablename = getattr(cls, '__tablename__', None)

            parent_tablename = None
            for base in bases:
                if is_table_model_class(base) and hasattr(base, '__tablename__'):
                    parent_tablename = base.__tablename__
                    break

            has_different_tablename = (
                current_tablename is not None
                and parent_tablename is not None
                and current_tablename != parent_tablename
            )

            has_fk_to_parent = False

            def _normalize_tablename(name: str) -> str:
                return name.replace('_', '').lower()

            def _fk_matches_parent(fk_str: str, parent_table: str | None) -> bool:
                if not fk_str or not parent_table:
                    return False
                parts = fk_str.split('.')
                if len(parts) >= 2:
                    fk_table = parts[-2]
                    return _normalize_tablename(fk_table) == _normalize_tablename(parent_table)
                return False

            if has_different_tablename and parent_tablename:
                # JTI FK must also be primary_key (created by SubclassIdMixin).
                # A FK pointing to the parent table that is NOT a PK (e.g. self-referential
                # parent_transaction_id) should NOT be identified as JTI inheritance.
                def _is_jti_fk(fi: typing.Any) -> bool:
                    fk = getattr(fi, 'foreign_key', None)
                    pk = getattr(fi, 'primary_key', None)
                    return (
                        fk is not None
                        and isinstance(fk, str)
                        and pk is True  # PydanticUndefined is truthy, must compare strictly
                        and _fk_matches_parent(fk, parent_tablename)
                    )

                for field_name, field_info in cls.model_fields.items():
                    if _is_jti_fk(field_info):
                        has_fk_to_parent = True
                        break

                if not has_fk_to_parent:
                    for base in bases:
                        if hasattr(base, 'model_fields'):
                            for field_name, field_info in base.model_fields.items():
                                if _is_jti_fk(field_info):
                                    has_fk_to_parent = True
                                    break
                        if has_fk_to_parent:
                            break

            is_joined_inheritance = has_different_tablename and has_fk_to_parent

            if is_joined_inheritance:
                # JTI: create child table
                from sqlalchemy import ForeignKey
                from sqlalchemy import Uuid as SA_UUID
                from sqlalchemy.exc import NoInspectionAvailable
                from sqlalchemy.orm.attributes import InstrumentedAttribute

                # Collect all ancestor table column names
                ancestor_column_names: set[str] = set()
                # ``__mro__[0]`` is ``cls`` itself; only its ancestors are collected.
                for ancestor in cls.__mro__[1:]:
                    if is_table_model_class(ancestor):
                        try:
                            mapper = sa_inspect(ancestor)
                            for col in mapper.local_table.columns:
                                if col.name.startswith('_polymorphic'):
                                    continue
                                ancestor_column_names.add(col.name)
                        except NoInspectionAvailable:
                            continue

                # Find child-own fields
                child_own_fields: set[str] = set()
                for field_name in cls.model_fields:
                    is_inherited = False
                    for base in bases:
                        if hasattr(base, 'model_fields') and field_name in base.model_fields:
                            is_inherited = True
                            break
                    if not is_inherited:
                        child_own_fields.add(field_name)

                # Rebuild FK field
                fk_field_name = None
                for base in bases:
                    if hasattr(base, 'model_fields'):
                        for field_name, field_info in base.model_fields.items():
                            fk = getattr(field_info, 'foreign_key', None)
                            pk = getattr(field_info, 'primary_key', False)
                            if fk is not None and isinstance(fk, str) and _fk_matches_parent(fk, parent_tablename):
                                fk_field_name = field_name
                                new_col = Column(
                                    field_name,
                                    SA_UUID(),
                                    ForeignKey(fk),
                                    primary_key=pk if pk else False
                                )
                                setattr(cls, field_name, new_col)
                                break
                        else:
                            continue
                        break

                # Remove ancestor columns from child class
                for col_name in ancestor_column_names:
                    if col_name == fk_field_name:
                        continue
                    if col_name == 'id':
                        continue
                    if col_name in child_own_fields:
                        continue

                    if col_name in cls.__dict__:
                        attr = cls.__dict__[col_name]
                        if isinstance(attr, (Column, InstrumentedAttribute)):
                            try:
                                delattr(cls, col_name)
                            except AttributeError:
                                pass

                # Setup only child-own relationships
                child_own_relationships: set[str] = set()
                for rel_name in cls.__sqlmodel_relationships__:
                    is_inherited = False
                    for base in bases:
                        if hasattr(base, '__sqlmodel_relationships__') and rel_name in base.__sqlmodel_relationships__:
                            is_inherited = True
                            break
                    if not is_inherited:
                        child_own_relationships.add(rel_name)

                if child_own_relationships:
                    cls._setup_relationships(only_these=child_own_relationships)

                DeclarativeMeta.__init__(cls, name, bases, attrs, **kwargs)
            else:
                # STI: child shares parent table
                ModelMetaclass.__init__(cls, name, bases, attrs, **kwargs)

                is_sti_child = (
                    current_tablename is not None
                    and parent_tablename is not None
                    and current_tablename == parent_tablename
                )

                if is_sti_child:
                    mapper_args = getattr(cls, '__mapper_args__', {})
                    polymorphic_identity = mapper_args.get('polymorphic_identity')

                    # Support both concrete classes (polymorphic_identity set) and
                    # abstract intermediate classes (polymorphic_identity=None, polymorphic_abstract=True)
                    parent_cls = None
                    for base in bases:
                        if is_table_model_class(base) and hasattr(base, '__mapper__'):
                            parent_cls = base
                            break

                    if parent_cls is not None:
                        registry = parent_cls._sa_registry

                        rels = getattr(cls, '__sqlmodel_relationships__', {})
                        own_rels = {}
                        for rel_name, rel_info in rels.items():
                            is_inherited = any(
                                hasattr(base, '__sqlmodel_relationships__') and rel_name in base.__sqlmodel_relationships__
                                for base in bases
                            )
                            if not is_inherited:
                                own_rels[rel_name] = rel_info

                        properties = {}
                        if own_rels:
                            for rel_name, rel_info in own_rels.items():
                                if rel_info.sa_relationship:
                                    properties[rel_name] = rel_info.sa_relationship
                                else:
                                    raw_ann = cls.__annotations__.get(rel_name)
                                    if raw_ann:
                                        origin = get_origin(raw_ann)
                                        if origin is Mapped:
                                            ann = raw_ann.__args__[0]
                                        else:
                                            ann = raw_ann
                                        relationship_to = _resolve_relationship_target(
                                            name=rel_name, rel_info=rel_info, annotation=ann
                                        )
                                        rel_kwargs: dict[str, typing.Any] = {}
                                        if rel_info.back_populates:
                                            rel_kwargs["back_populates"] = rel_info.back_populates
                                        if rel_info.cascade_delete:
                                            rel_kwargs["cascade"] = "all, delete-orphan"
                                        if rel_info.passive_deletes:
                                            rel_kwargs["passive_deletes"] = rel_info.passive_deletes
                                        if rel_info.link_model:
                                            ins = sa_inspect(rel_info.link_model)
                                            local_table = getattr(ins, "local_table")
                                            if local_table is None:
                                                raise RuntimeError(
                                                    f"Could not find secondary table for {rel_name}: {rel_info.link_model}"
                                                )
                                            rel_kwargs["secondary"] = local_table

                                        rel_args: list[typing.Any] = []
                                        if rel_info.sa_relationship_args:
                                            rel_args.extend(rel_info.sa_relationship_args)
                                        if rel_info.sa_relationship_kwargs:
                                            rel_kwargs.update(rel_info.sa_relationship_kwargs)

                                        # Default lazy='raise_on_sql' for async safety:
                                        # prevents accidental lazy-loading which causes
                                        # MissingGreenlet errors in async environments.
                                        if 'lazy' not in rel_kwargs:
                                            rel_kwargs['lazy'] = 'raise_on_sql'

                                        # STI foreign_keys deferred resolution:
                                        # STI child columns are not yet registered as ColumnProperty
                                        # during configure_mappers(), so string foreign_keys fail.
                                        # Convert to callable for lazy resolution from table columns.
                                        if 'foreign_keys' in rel_kwargs:
                                            _fk_val = rel_kwargs['foreign_keys']
                                            if isinstance(_fk_val, str):
                                                rel_kwargs['foreign_keys'] = _make_sti_fk_resolver(
                                                    _fk_val, registry
                                                )
                                        else:
                                            # Auto-detect FK ambiguity: when the "many" side STI child
                                            # has a {rel_name}_id FK field but foreign_keys is not
                                            # explicitly specified, add a callable to disambiguate.
                                            _fk_field = f'{rel_name}_id'
                                            _model_fields = getattr(cls, 'model_fields', None) or {}
                                            if _fk_field in _model_fields:
                                                _tbl = parent_cls.__table__
                                                _fn = _fk_field
                                                # Defaults bind the current loop values (late-binding closure guard).
                                                def _resolve_fk_columns(
                                                    _t: Table = _tbl,
                                                    _f: str = _fn,
                                                ) -> list[Column[Any]]:
                                                    return [_t.c[_f]]

                                                rel_kwargs['foreign_keys'] = _resolve_fk_columns

                                        properties[rel_name] = sa_relationship(relationship_to, *rel_args, **rel_kwargs)

                        # Build map_imperatively kwargs conditionally
                        map_kwargs: dict[str, typing.Any] = {
                            'inherits': parent_cls,
                            'properties': properties if properties else None,
                        }
                        if polymorphic_identity is not None:
                            map_kwargs['polymorphic_identity'] = polymorphic_identity
                        # Abstract intermediate classes (polymorphic_abstract=True)
                        # need polymorphic_abstract=True forwarded to map_imperatively
                        if mapper_args.get('polymorphic_abstract'):
                            map_kwargs['polymorphic_abstract'] = True

                        registry.map_imperatively(
                            cls,
                            parent_cls.__table__,
                            **map_kwargs,
                        )
        except BaseException:
            _drop_from_registration_queues(cls)
            raise

    def _setup_relationships(cls, only_these: set[str] | None = None) -> None:
        """
        Set up SQLAlchemy relationship fields.

        :param only_these: If provided, only set up these relationships (for JTI child classes).
                          If None, set up all relationships (default behavior).
        """
        for rel_name, rel_info in cls.__sqlmodel_relationships__.items():
            if only_these is not None and rel_name not in only_these:
                continue
            if rel_info.sa_relationship:
                setattr(cls, rel_name, rel_info.sa_relationship)
                continue

            raw_ann = cls.__annotations__[rel_name]
            origin: typing.Any = get_origin(raw_ann)
            if origin is Mapped:
                ann = raw_ann.__args__[0]
            else:
                ann = raw_ann

            relationship_to = _resolve_relationship_target(
                name=rel_name, rel_info=rel_info, annotation=ann
            )
            rel_kwargs: dict[str, typing.Any] = {}
            if rel_info.back_populates:
                rel_kwargs["back_populates"] = rel_info.back_populates
            if rel_info.cascade_delete:
                rel_kwargs["cascade"] = "all, delete-orphan"
            if rel_info.passive_deletes:
                rel_kwargs["passive_deletes"] = rel_info.passive_deletes
            if rel_info.link_model:
                ins = sa_inspect(rel_info.link_model)
                local_table = getattr(ins, "local_table")
                if local_table is None:
                    raise RuntimeError(
                        f"Couldn't find secondary table for {rel_info.link_model}"
                    )
                rel_kwargs["secondary"] = local_table

            rel_args: list[typing.Any] = []
            if rel_info.sa_relationship_args:
                rel_args.extend(rel_info.sa_relationship_args)
            if rel_info.sa_relationship_kwargs:
                rel_kwargs.update(rel_info.sa_relationship_kwargs)

            # Default lazy='raise_on_sql' for async safety: prevents accidental
            # lazy-loading which causes MissingGreenlet errors in async environments.
            if 'lazy' not in rel_kwargs:
                rel_kwargs['lazy'] = 'raise_on_sql'

            rel_value = sa_relationship(relationship_to, *rel_args, **rel_kwargs)
            setattr(cls, rel_name, rel_value)


class SQLModelExtConfig(SQLModelConfig, total=False):
    """
    ``SQLModelConfig`` plus sqlmodel-ext's own configuration keys.

    A ``total=False`` TypedDict like upstream: an absent key means "use the
    default". All upstream keys remain available::

        class ToolArguments(SQLModelBase):
            model_config = SQLModelExtConfig(omitted_sentinel=True)
    """

    omitted_sentinel: bool
    """
    Whether this model exposes a fillable wire value for **omissible** fields (annotation contains ``Unset``).

    **Off by default.** Pydantic's ``MISSING`` assumes the caller can omit
    keys, so its branch never appears in the JSON Schema. Some schema
    consumers require every key to be present (e.g. LLM function calling in
    strict mode) and would otherwise have to send ``null``, which means
    "clear" rather than "leave alone". When enabled:

    - inbound dict payloads have every occurrence of
      :data:`~sqlmodel_ext.unset.OMITTED_SENTINEL` (``'__omitted__'``) replaced
      by ``Unset`` before validation, at any nesting depth;
    - ``model_json_schema()`` adds a ``{"const": "__omitted__", "type": "string"}``
      branch (and ``"default": "__omitted__"``) to every omissible field of the
      model and of nested models reachable from its fields.

    Whether a caller can omit keys is a property of the caller, and callers are
    distinguished by model, so the switch is per model: the same domain DTO
    keeps a clean schema when a REST model inherits it and gains the sentinel
    branch when a strict-mode model inherits it.

    With the switch on, string fields of the model can no longer hold the
    literal ``'__omitted__'`` itself.
    """


class SQLModelBase(SQLModel, metaclass=__DeclarativeMeta):
    """
    Base class for all SQLModel models in sqlmodel_ext.

    Must be used together with TableBaseMixin or UUIDTableBaseMixin for table models.
    """

    model_config: typing.ClassVar[SQLModelExtConfig] = SQLModelExtConfig(
        use_attribute_docstrings=True, validate_by_name=True, extra='forbid',
    )

    __orjson_checked_fields__: typing.ClassVar[tuple[str, ...]] = ()
    """
    Names of this model's ``JSON100K`` / ``JSONList100K`` fields, filled in by ``__pydantic_init_subclass__``.

    ``table=True`` models skip all Pydantic validators (a known SQLModel
    behavior), so the serializability invariant of these fields is enforced in
    ``model_post_init`` instead -- the field annotation is the declaration, no
    per-model hook to forget. See ``ensure_json_within_limits`` for the exact
    limits.

    Contract: subclasses overriding ``model_post_init`` must call
    ``super().model_post_init(context)``, otherwise the check is silently skipped.
    """

    @staticmethod
    def annotation_is_omissible(annotation: Any) -> bool:
        """
        Whether the annotation accepts ``Unset``, i.e. whether the field can be left unprovided.

        The criterion is the **annotation**, not whether the default happens to
        be ``Unset``: "can this field be omitted" is answered by the type, while
        the default answers a different question ("what do I get when it is
        omitted").

        A ``staticmethod`` because it is also needed where only a bare
        annotation is at hand; use :meth:`field_is_omissible` when you have a
        field name.

        :param annotation: field annotation; ``Annotated[...]`` and nested unions
            are searched recursively (constrained fields are wrapped in
            ``Annotated``, so looking one level deep is not enough)
        """
        pending: list[Any] = [annotation]
        while pending:
            node = pending.pop()
            if node is Unset:
                return True
            pending.extend(get_args(node))
        return False

    @classmethod
    def field_is_omissible(cls, field_name: str) -> bool:
        """
        Whether this model's field can be left unprovided -- orthogonal to whether it may be ``null``.

        Under tri-state semantics these are two independent questions:
        ``Unset`` answers the first, ``| None`` the second.

        :param field_name: field name; returns ``False`` (does not raise) for
            unknown names, so it can be used while scanning fields generically
        """
        info = cls.model_fields.get(field_name)
        return info is not None and cls.annotation_is_omissible(info.annotation)

    @model_validator(mode='before')
    @classmethod
    def _normalise_omitted_sentinel(cls, data: Any) -> Any:
        """
        Inbound normalization: replace the wire value with ``Unset`` (only when ``omitted_sentinel`` is on).

        Only dict input (the JSON path of ``model_validate``) is processed;
        ``from_attributes`` objects and model instances pass through unchanged
        -- the wire value only exists in inbound JSON.

        The whole payload tree is walked, not just the top level: a caller that
        cannot omit keys cannot omit them in nested items either. The wire value
        is a literal that never occurs as a real value, so no per-field
        decision is needed.

        Replacing with ``Unset`` is enough -- no key deletion: ``MISSING`` fields
        are excluded from serialization by Pydantic itself.
        """
        config = typing.cast(Mapping[str, Any], cls.model_config)
        # ``SQLModelExtConfig`` is total=False: an absent key means "off".
        if not config.get('omitted_sentinel', False):
            return data
        if not isinstance(data, dict):
            return data

        # A single pass is cheaper than "check whether it occurs, then replace":
        # the check itself already has to walk the tree.
        def _normalise(value: Any) -> Any:
            if value == OMITTED_SENTINEL:
                return Unset
            if isinstance(value, dict):
                return {k: _normalise(v) for k, v in typing.cast(dict[Any, Any], value).items()}
            if isinstance(value, list):
                return [_normalise(v) for v in typing.cast(list[Any], value)]
            return value

        return _normalise(data)

    @classmethod
    @typing.override
    def model_json_schema(cls, *args: Any, **kwargs: Any) -> dict[str, Any]:
        """
        Add the sentinel branch to omissible fields (only when ``omitted_sentinel`` is on).

        The injection runs in the JSON-schema generator's ``model_schema``
        hook (a subclass of the caller's ``schema_generator``), not in
        ``__get_pydantic_json_schema__``: the latter sees an intermediate
        product that Pydantic later re-assembles (``$ref`` resolution), and
        edits to ``properties`` made there do not reach the final output,
        whereas ``model_schema``'s return value is the model's final body.

        Which fields are omissible can only be decided at model level: a
        field-level ``Annotated`` hook does not see the host model's config.

        Every model in the generation is processed -- the host and the nested
        models reachable from it, whatever their ``$defs`` keys are -- since a
        caller that cannot omit keys cannot omit them in nested items either.
        The generator exists only for this call, so this never leaks into the
        schema of the nested model itself or of hosts with the switch off.
        """
        config = typing.cast(Mapping[str, Any], cls.model_config)
        if not config.get('omitted_sentinel', False):
            return super().model_json_schema(*args, **kwargs)

        def _inject(props: object, model: type[BaseModel], mode: str, by_alias: bool) -> None:
            """Inject the sentinel branch into the omissible fields of ``model`` found in ``props``."""
            if not isinstance(props, dict):
                return
            typed_props = typing.cast(dict[str, Any], props)
            for field_name, field in model.model_fields.items():
                if not cls.annotation_is_omissible(field.annotation):
                    continue
                key = _json_schema_property_key(field_name, field, mode, by_alias)
                field_schema = typed_props.get(key)
                if not isinstance(field_schema, dict):
                    continue
                # Readability rules (the schema is read by the consumer):
                # 1. annotation keywords (title / description ...) stay on the
                #    outer object instead of moving into one anyOf branch;
                # 2. an existing anyOf is extended rather than nested again.
                typed = typing.cast(dict[str, Any], field_schema)
                notes = {k: v for k, v in typed.items() if k in SCHEMA_ANNOTATION_KEYS}
                constraints = {k: v for k, v in typed.items() if k not in SCHEMA_ANNOTATION_KEYS}
                existing = constraints.pop('anyOf', None)
                branches = list(existing) if isinstance(existing, list) else [constraints]
                typed_props[key] = {
                    **notes,
                    'anyOf': [*branches, SENTINEL_SCHEMA_BRANCH],
                    'default': OMITTED_SENTINEL,
                }

        # Inject per model, inside the generator: ``model_schema`` is called
        # once for every model in this generation (host and nested alike) with
        # the model class in hand, and its output is what lands in the final
        # schema. No pairing of classes with ``$defs`` keys is needed -- those
        # keys are not class names (same-named models get disambiguated keys).
        bound = inspect.signature(BaseModel.model_json_schema).bind(*args, **kwargs)
        bound.apply_defaults()
        base_generator = typing.cast(type[GenerateJsonSchema], bound.arguments['schema_generator'])

        class _SentinelGenerator(base_generator):
            @typing.override
            def model_schema(self, schema: pydantic_core_schema.ModelSchema) -> JsonSchemaValue:
                json_schema = super().model_schema(schema)
                model: type[Any] = schema['cls']
                if issubclass(model, BaseModel):
                    _inject(json_schema.get('properties'), model, self.mode, self.by_alias)
                return json_schema

        bound.arguments['schema_generator'] = _SentinelGenerator
        return super().model_json_schema(*bound.args, **bound.kwargs)

    @classmethod
    @typing.override
    def __pydantic_init_subclass__(cls, **kwargs: Any) -> None:
        """Discover, at class creation, the fields that need the construction-time JSON check (see ``__orjson_checked_fields__``)."""
        super().__pydantic_init_subclass__(**kwargs)
        cls.__orjson_checked_fields__ = tuple(
            name for name, field_info in cls.model_fields.items()
            if _annotation_contains_orjson_checked_type(field_info.annotation)
        )

    @classmethod
    @typing.override
    def __pydantic_on_complete__(cls) -> None:
        """
        Reject a value constraint attached to a union instead of to one of its members (see ``_ConstraintRecorder``).

        Every field is checked but one inherited unchanged from a base the check
        passed (``_checked_on_base``), then the return type of every computed field,
        then the keys and values of extra fields (``extra='allow'`` with a
        ``__pydantic_extra__`` annotation), then the return type of the model
        serializer. Pydantic calls this once every field is resolved -- at
        class creation;
        at ``model_rebuild()`` for a class whose forward references were not
        yet defined; at first use for a ``defer_build=True`` model, where
        Pydantic defers its own schema errors too -- so the check sees resolved
        annotations. ``__pydantic_init_subclass__`` runs at class creation even
        when references are still unresolved, and would miss those fields.

        Pydantic has already marked the model complete and installed its
        validator when it calls this hook. When the check fails -- a rejection,
        or any other exception it raises -- the model is set back to not built
        (``__pydantic_complete__`` false, mock validator and serializer, as
        Pydantic does before a forced rebuild), so every later use or
        ``model_rebuild()`` runs the check again and fails the same way;
        otherwise a model failed at ``model_rebuild()`` or at first use
        (``defer_build=True``) would work from the second attempt on.

        The namespace is the one Pydantic completes the model in: the model's
        parent namespace and, during ``model_rebuild()``, the rebuild's
        namespace under it (``_rebuild_namespace``), with the model pushed.

        :raises TypeError: if a field attaches a constraint to a union
        """
        super().__pydantic_on_complete__()
        rebuild = _rebuild_namespace.get()
        rebuild_ns = rebuild[1] if rebuild is not None and rebuild[0] is cls else {}
        parent_ns = unpack_lenient_weakvaluedict(cls.__pydantic_parent_namespace__) or {}
        parent_namespace = {**rebuild_ns, **parent_ns}
        try:
            offending = next(
                ((name, found[0]) for name, found in _ConstraintRecorder.constrained_unions(cls, parent_namespace) if found),
                None,
            )
            if offending is not None:
                name, (union, constraints) = offending
                raise TypeError(
                    f"{cls.__name__}.{name} attaches the constraint(s) {', '.join(constraints)} to the "
                    + f"union {union!r}. Pydantic cannot tell which member is meant: it checks the "
                    + "validated value generically, and the JSON schema does not carry the constraint "
                    + "in a standard form. Attach each constraint to the member it constrains, e.g. "
                    + "`Unset | Annotated[int, Field(ge=1)]` or `bool | Annotated[int, Field(ge=1)]`. "
                    + "`T | None` may carry it outside, but not from outside a type alias of the union "
                    + "and not behind a validator. If a validator turns the union into one type, "
                    + "declare that type instead of the union."
                )
        except Exception:
            # Pydantic's own flag, annotated ``ClassVar[bool]`` on ``BaseModel``; the rule does not look up
            # an attribute declared in a base class when it is assigned through ``cls``.
            cls.__pydantic_complete__ = False  # pyright: ignore[reportUnannotatedClassAttribute]
            set_model_mocks(cls)
            raise

    @classmethod
    @typing.override
    def model_rebuild(
            cls,
            *,
            force: bool = False,
            raise_errors: bool = True,
            _parent_namespace_depth: int = 2,
            _types_namespace: MappingNamespace | None = None,
    ) -> bool | None:
        """
        Pydantic's ``model_rebuild()``, with its namespace made available to ``__pydantic_on_complete__``.

        Pydantic resolves the rebuild's annotations in ``_types_namespace``, or
        else in the caller's namespace, without passing it on; the union check
        in ``__pydantic_on_complete__`` builds each field's schema again, and
        needs the same names. The namespace is
        computed here as Pydantic computes it (same ``parent_frame_namespace``
        call at the same frame depth), handed to Pydantic explicitly and
        published in ``_rebuild_namespace`` for the duration of the call, so
        both resolve in one namespace. Pydantic's own behavior is unchanged.
        """
        if cls.__pydantic_complete__ and not force:
            # Pydantic's own first step, taken before the caller's frame is looked up (it may not exist).
            return None
        if _types_namespace is None:
            _types_namespace = (
                parent_frame_namespace(parent_depth=_parent_namespace_depth, force=True) or {}
                if _parent_namespace_depth > 0 else {}
            )
        token = _rebuild_namespace.set((cls, _types_namespace))
        try:
            return super().model_rebuild(force=force, raise_errors=raise_errors, _types_namespace=_types_namespace)
        finally:
            _rebuild_namespace.reset(token)

    @typing.override
    def model_post_init(self, context: Any, /) -> None:
        """
        Construction-time invariant: ``JSON100K`` / ``JSONList100K`` values must be encodable and within the size limit.

        Deeply nested values (``orjson.loads`` accepts far deeper nesting than
        the serializers do) would otherwise be stored silently and only fail
        later in ``model_dump(mode='json')`` / flush, far from where the input
        entered -- typically when raw external JSON is used to construct a
        table row directly, bypassing DTO validation. See
        ``ensure_json_within_limits``.

        ORM loads from the database do not go through ``__init__`` and pay
        nothing; models without such fields iterate an empty tuple.
        """
        super().model_post_init(context)
        for field_name in self.__orjson_checked_fields__:
            value = getattr(self, field_name)
            # Neither ``Unset`` (not provided) nor ``None`` has content to check.
            # Non-empty ``__orjson_checked_fields__`` implies orjson is installed.
            if value is not Unset and value is not None and _ensure_json_within_limits is not None:
                _ensure_json_within_limits(value)

    @classmethod
    @typing.override
    def __get_pydantic_json_schema__(
        cls,
        core_schema: Any,
        handler: Any,
    ) -> dict[str, Any]:
        """
        Fix Pydantic JSON Schema dropping description for $ref properties.

        When a field type is an enum or nested model, Pydantic sometimes generates
        a bare ``{"$ref": "..."}`` without the ``description`` (even though
        ``model_fields`` has the description correctly set). This method patches
        the generated schema to restore missing descriptions.
        """
        json_schema = handler(core_schema)
        props = json_schema.get('properties')
        if props:
            for fname, prop in props.items():
                if '$ref' in prop and 'description' not in prop:
                    finfo = cls.model_fields.get(fname)
                    if finfo and finfo.description:
                        prop['description'] = finfo.description
        return json_schema

    @classmethod
    def validate_list(cls, items: Sequence[Any]) -> list[Self]:
        """Batch-convert a sequence of ORM instances (or dicts) to this model type."""
        return [cls.model_validate(item, from_attributes=True) for item in items]

    @classmethod
    def get_computed_field_names(cls) -> set[str]:
        """Get the set of computed_field names for this model class."""
        fields = cls.model_computed_fields
        return set(fields.keys()) if fields else set()

    def submitted_fields_among(self, *models: type['SQLModelBase']) -> set[str]:
        """
        Return the explicitly submitted fields (``model_fields_set``) that belong to any of ``models``.

        Pure set arithmetic: ``self.model_fields_set`` intersected with the union
        of the ``models``' field names. It carries no "forbidden" semantics --
        the caller decides what a hit means. A typical use is privilege checks
        on a shared update body: pass a model declaring the admin-only fields
        and reject the request if a non-admin submitted any of them::

            class ItemAdminOnlyFields(SQLModelBase):
                is_featured: bool

            class ItemAdminUpdate(ItemAdminOnlyFields, ItemUpdate, partial=True):
                pass

            forbidden = body.submitted_fields_among(ItemAdminOnlyFields)
            if forbidden and not user.is_admin:
                raise PermissionError(sorted(forbidden))

        :param models: model classes providing field names (union of their ``model_fields``)
        :returns: the matching field names (empty set = no overlap)
        """
        field_names: set[str] = set()
        for model in models:
            field_names.update(model.model_fields)
        return self.model_fields_set & field_names


class ExtraIgnoreModelBase(SQLModelBase):
    """
    Model base class that ignores unknown fields (extra='ignore').

    Unlike SQLModelBase (extra='forbid'), this class silently ignores undeclared
    fields and logs a WARNING for discoverability.

    Use for:
    - Third-party API responses (where the schema may change without notice)
    - Client WebSocket message envelopes (protocol-level field validation)
    - Any model parsing external JSON input (including nested sub-models)

    Do NOT use for: request models that we construct and send to external services
    (those should keep 'forbid' to catch mistakes).
    """

    model_config: typing.ClassVar[SQLModelExtConfig] = SQLModelExtConfig(
        use_attribute_docstrings=True, validate_by_name=True, extra='ignore',
    )

    @model_validator(mode='before')
    @classmethod
    def _warn_unknown_fields(cls, data: Any) -> Any:
        """
        Detect and warn about unknown fields in incoming data.

        Logs a WARNING before Pydantic's extra='ignore' discards unknown fields,
        helping developers notice third-party API changes and add field definitions.
        Field names, ``alias`` and ``validation_alias`` (a string or every string
        choice of an ``AliasChoices``) count as known keys; ``AliasPath`` entries
        are nested paths, not top-level keys, and are ignored.
        """
        if not isinstance(data, dict):
            return data
        accepted: set[str] = set()
        for name, field_info in cls.model_fields.items():
            accepted.add(name)
            if field_info.alias:
                accepted.add(field_info.alias)
            validation_alias = field_info.validation_alias
            if isinstance(validation_alias, str):
                accepted.add(validation_alias)
            elif isinstance(validation_alias, AliasChoices):
                accepted.update(c for c in validation_alias.choices if isinstance(c, str))
        unknown = set(data.keys()) - accepted
        if unknown:
            total = len(unknown)
            sample = [name[:64] for name in sorted(unknown)[:5]]
            logger.warning(
                "External input contains unknown fields | model=%s "
                + "unknown_count=%d sample_fields=%s",
                cls.__name__, total, sample,
            )
        return data
