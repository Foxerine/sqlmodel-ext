"""
Tests for construction-time rejection of value constraints attached to a union.

Covers P1-P10 of ``SQLModelBase.__pydantic_on_complete__`` and
``_union_level_constraints``, R1 fixes (B1/B3/B4/NB1), R2 fixes
(R2-B1..R2-B3/R2-NB1), and the pre-existing B2 STI queue regression marker.
"""
import copy
import dataclasses
import json
import os
import pathlib
import subprocess
import sys
import types
import typing
import warnings
from collections.abc import Callable, Iterator
from decimal import Decimal
from functools import cached_property
from typing import Annotated, Any, Final, Generic, Literal, NamedTuple, NewType, Self, TypedDict, TypeVar, Union

import annotated_types as at
import pydantic
import pytest
import typing_extensions as te
from pydantic import (
    AfterValidator,
    AllowInfNan,
    BaseModel,
    BeforeValidator,
    ByteSize,
    Discriminator,
    FailFast,
    GetCoreSchemaHandler,
    GetJsonSchemaHandler,
    Json,
    JsonValue,
    PlainSerializer,
    PlainValidator,
    PydanticSchemaGenerationError,
    PydanticUndefinedAnnotation,
    RootModel,
    SecretStr,
    SerializeAsAny,
    SkipValidation,
    Strict,
    StringConstraints,
    Tag,
    TypeAdapter,
    ValidationError,
    WithJsonSchema,
    WrapSerializer,
    WrapValidator,
    computed_field,
    create_model,
    field_serializer,
    field_validator,
    model_serializer,
)
from pydantic import Field as PydanticField
from pydantic.json_schema import JsonSchemaValue, SkipJsonSchema
from pydantic_core import core_schema
from sqlalchemy import JSON, BigInteger, Column
from sqlmodel import Field, Relationship, SQLModel
from sqlmodel.main import FieldInfo as SQLModelFieldInfo

from sqlmodel_ext import (
    AutoPolymorphicIdentityMixin,
    DeferredIndex,
    ExtraIgnoreModelBase,
    HttpUrl,
    NonNegativeInt,
    NonNegativeWriteDecimal38_18,
    PolymorphicBaseMixin,
    PositiveBigInt,
    SQLModelBase,
    SQLModelExtConfig,
    Str64,
    Unset,
    UUIDTableBaseMixin,
    create_subclass_id_mixin,
    query_dependency,
    register_sti_columns_for_all_subclasses,
)
from sqlmodel_ext.base import classes_with_custom_table_args, optional_dto_registry, sti_subclasses_to_register


type _BoolOrIntAlias = bool | int
type _RecursiveJsonValue = (
    None | bool | int | float | str | list[_RecursiveJsonValue] | dict[str, _RecursiveJsonValue]
)
type _RecursiveTree[T] = T | list[_RecursiveTree[T]]
type _GenericUnionAlias[T] = T | str
type _GenericConstrainedAlias[T] = Annotated[T, Field(ge=10)]
type _WrappedUnsetAlias = Unset
type _NoneTypeAlias = types.NoneType
type _NullableAlias[T] = T | None
type _OmissibleAlias[T] = Unset | T
type _ListWrapAlias[T] = list[T]
type _IdAlias[T] = T
type _OnlyUnsetAlias[T] = Unset
type _NullableIntAlias = int | None
type _ConstrainedNullableAlias = Annotated[int | None, Field(ge=1)]
type _MutualA = _MutualB | int
type _MutualB = _MutualA | str
type _SingleIntAlias = int
type _PairUnionAlias[T, U] = Annotated[T | U, Field(ge=1)]
type _Final12RecUnion = bool | int | list[_Final12RecUnion]
type _Final12JsonBoolInt = Json[bool | int]
type _Final12JsonOptInt = Json[int | None]


class _Cat(SQLModelBase):
    kind: Literal['cat'] = 'cat'
    lives: int = 9


class _Dog(SQLModelBase):
    kind: Literal['dog'] = 'dog'
    bark: bool = True


_ModuleMyStr = str
_StrBoundTV = TypeVar('_StrBoundTV', bound='_ModuleMyStr')


class _Pair4MutA(SQLModelBase):
    b: '_Pair4MutB | None' = None


_Pair4SelfTV = TypeVar('_Pair4SelfTV', bound='_Pair4SelfNode')


class _Pair4RebuildA(SQLModelBase):
    c: '_Pair4LocalC | None' = None


class _Pair4RebuildB(SQLModelBase):
    a: Annotated[list[_Pair4RebuildA] | None, PlainSerializer(lambda v: v), Field(max_length=3)] = None


class _Pair4RebuildA2(SQLModelBase):
    c: '_Pair4LocalC2 | None' = None


class _Pair4RebuildB2(SQLModelBase):
    a: Annotated[list[_Pair4RebuildA2] | None, PlainSerializer(lambda v: v), Field(max_length=3)] = None


type _Final3StrUnionAlias = 'bool | int'
type _Final3StrUnsetAlias = 'Unset'
type _Pair5StrGenericGood[T] = 'list[T]'
type _Pair5StrGenericBad[T] = "Annotated[T | bool, Field(ge=10)]"
type _Pair5StrGenericConstrained[T] = "Annotated[T, Field(ge=10)]"
type _Pair5StrRec = 'int | list[_Pair5StrRec]'
type _Pair5UnresAlias = '_Pair5NeverDefinedAlias'
type _Pair5PartialUnresAlias = tuple['_Pair5NeverDefinedAlias2', int]
_Pair5IntName = int
_Pair5SameIntTV = TypeVar('_Pair5SameIntTV', '_Pair5IntName', 'int')
type _Pair5SameIntAlias = _Pair5SameIntTV
_Pair5TET = TypeVar('_Pair5TET')
_Pair5TEUnion = te.TypeAliasType('_Pair5TEUnion', bool | int)
_Pair5TEStrUnion = te.TypeAliasType('_Pair5TEStrUnion', 'bool | int')
_Pair5TEGenericUnion = te.TypeAliasType('_Pair5TEGenericUnion', _Pair5TET | bool, type_params=(_Pair5TET,))
_Pair5TEGenericConstrained = te.TypeAliasType('_Pair5TEGenericConstrained', Annotated[_Pair5TET, Field(ge=10)], type_params=(_Pair5TET,))
_Pair5TERec = te.TypeAliasType('_Pair5TERec', 'int | list[_Pair5TERec]')
type _Final4WithP[T, **P] = tuple[Callable[P, None], Annotated[T, Field(ge=10)]]
type _Final4WithPFirst[**P, T] = tuple[Callable[P, None], Annotated[T, Field(ge=10)]]
type _Final4WithTs[T, *Ts] = tuple[Annotated[T, Field(ge=10)], *Ts]
type _Final4WithTsUnused[T, *Ts] = tuple[Callable[[*Ts], None], Annotated[T, Field(ge=10)]]
_Final4T1 = te.TypeVar('_Final4T1')
_Final4UInt = te.TypeVar('_Final4UInt', default=int)
_Final4UNone = te.TypeVar('_Final4UNone', default=None)
_Final4CollapseInt = te.TypeAliasType(
    '_Final4CollapseInt', Annotated[_Final4T1 | _Final4UInt, Field(ge=10)], type_params=(_Final4T1, _Final4UInt),
)
_Final4CollapseNone = te.TypeAliasType(
    '_Final4CollapseNone', Annotated[_Final4T1 | _Final4UNone, Field(ge=10)], type_params=(_Final4T1, _Final4UNone),
)
_Final4TEBareTV = te.TypeVar('_Final4TEBareTV', default=bool | int)
_Final4TEBareDefaultAlias = te.TypeAliasType(
    '_Final4TEBareDefaultAlias', Annotated[_Final4TEBareTV, Field(ge=10)], type_params=(_Final4TEBareTV,),
)
_Final4UDep = te.TypeVar('_Final4UDep', default=_Final4T1)
_Final4DepAlias = te.TypeAliasType(
    '_Final4DepAlias', Annotated[_Final4T1 | _Final4UDep, Field(ge=10)], type_params=(_Final4T1, _Final4UDep),
)
_Final4UStrBad = te.TypeVar('_Final4UStrBad', default='bool | int')
_Final4StrBadDef = te.TypeAliasType(
    '_Final4StrBadDef', Annotated[_Final4UStrBad, Field(ge=10)], type_params=(_Final4T1, _Final4UStrBad),
)
type _Final5RecConstrained = int | list[Annotated[_Final5RecConstrained, Field(ge=1)]]
type _Final5RecGenericConstrained[T] = T | list[Annotated[_Final5RecGenericConstrained[T], Field(ge=1)]]
type _Final5MutA = int | list[_Final5MutB]
type _Final5MutB = str | list[Annotated[_Final5MutA, Field(ge=1)]]
type _Final5RecOptConstrained = list[Annotated[_Final5RecOptConstrained, Field(min_length=1)]] | None
type _Final5RecNullableWrap = int | list[Annotated[_Final5RecNullableWrap | None, Field(ge=1)]]
type _Final5NonUnionRec = list[Annotated[_Final5NonUnionRec, Field(min_length=1)]]
type _Final5UnresNullableAlias = Annotated[
    Union['_Final5NeverDefined', None],  # pyright: ignore[reportUndefinedVariable]
    PlainSerializer(lambda v: v),
    Field(min_length=1),
]
type _Final6UnresLazyAlias = _Final6NeverDefined | int  # pyright: ignore[reportUndefinedVariable]
type _Final6CbBound[T: _Final6NeverDefined] = Callable[[T], T]  # pyright: ignore[reportUndefinedVariable]
type _Final6CbConstr[T: (_Final6NeverDefined, int)] = Callable[[T], T]  # pyright: ignore[reportUndefinedVariable]
type _Final6CbStaysBound[T: _Final6NeverDefined] = Callable[  # pyright: ignore[reportUndefinedVariable]
    ..., Annotated[T | None, PlainSerializer(lambda v: v), Field(min_length=1)]
]
type _Final6CbStaysConstr[T: (_Final6NeverDefined, int)] = Callable[  # pyright: ignore[reportUndefinedVariable]
    ..., Annotated[T | None, PlainSerializer(lambda v: v), Field(min_length=1)]
]
type _Final6LazyLater = _Final6LaterDefined | int


class _Final6LaterDefined(SQLModelBase):
    v: int


_final7_pkg = types.ModuleType('_final7_pkg')
_FINAL7_NOT_A_TYPE = 42
type _Final7FinalUnion = Final[bool | int]  # pyright: ignore[reportInvalidTypeForm]
type _Final7LazyAttr = _final7_pkg.MissingSubmod  # pyright: ignore[reportInvalidTypeForm]
type _Final7LazyStrAttr = '_final7_pkg.MissingSubmod'  # pyright: ignore[reportInvalidTypeForm]
type _Final7LazyBound[T: _final7_pkg.MissingSubmod] = Callable[[T], T]  # pyright: ignore[reportInvalidTypeForm]
type _Final7LazyTypeErr = 1 | int  # pyright: ignore[reportInvalidTypeForm]
type _Final7LazyNonTypeUnion = Union['_FINAL7_NOT_A_TYPE', int]  # pyright: ignore[reportInvalidTypeForm]
_Final7AttrBoundTV = TypeVar('_Final7AttrBoundTV', bound='_final7_pkg.MissingSubmod')  # pyright: ignore[reportInvalidTypeForm]


class _Final3AutoRebuildModel(SQLModelBase):
    x: Annotated[list['_Final3AutoLocalTarget'] | None, PlainSerializer(lambda v: v), Field(max_length=3)] = None  # pyright: ignore[reportUndefinedVariable]


# ==================== P1: multi-member unions ====================


def test_rejects_multi_member_union_constraints() -> None:
    """P1: multi-member unions with value constraints raise TypeError; member-level constraints work."""
    with pytest.raises(TypeError):
        class _BadAnnotated(SQLModelBase):
            x: Annotated[bool | int, Field(ge=10, le=20)]

    with pytest.raises(TypeError):
        class _BadRhs(SQLModelBase):
            x: int | float = Field(ge=0)

    with pytest.raises(TypeError):
        class _BadTypingUnion(SQLModelBase):
            x: Union[str, bytes] = Field(min_length=1)

    with pytest.raises(TypeError):
        class _BadStringConstraints(SQLModelBase):
            x: Annotated[str | int, StringConstraints(min_length=1)]

    with pytest.raises(TypeError):
        class _BadGroupedInterval(SQLModelBase):
            x: Annotated[bool | int, at.Interval(ge=1, le=10)]

    class _GoodMemberLevel(SQLModelBase):
        x: bool | Annotated[int, Field(ge=10, le=20)]

    assert _GoodMemberLevel(x=True).x is True
    assert _GoodMemberLevel(x=15).x == 15
    with pytest.raises(ValidationError):
        _GoodMemberLevel(x=5)


# ==================== P2: Unset unions ====================


def test_rejects_unset_union_constraints() -> None:
    """P2: any union containing Unset with an outer value constraint raises TypeError."""
    with pytest.raises(TypeError):
        class _BadUnsetAnnotated(SQLModelBase):
            x: Annotated[Unset | int, Field(ge=1)] = Unset

    with pytest.raises(TypeError):
        class _BadUnsetNullable(SQLModelBase):
            x: Annotated[Unset | int | None, Field(ge=1)] = Unset

    with pytest.raises(TypeError):
        class _BadUnsetRhs(SQLModelBase):
            x: Unset | int = Field(default=Unset, ge=1)

    class _GoodUnsetMember(SQLModelBase):
        x: Unset | Annotated[int, Field(ge=1)] = Unset

    assert _GoodUnsetMember().x is Unset
    assert _GoodUnsetMember(x=3).x == 3
    with pytest.raises(ValidationError):
        _GoodUnsetMember(x=0)


# ==================== P3: T | None ====================


def test_nullable_single_member_allowed_and_nested_union_inside_nullable_rejected() -> None:
    """P3: T | None passes outer constraints to T; if T is itself a union, it is rejected."""
    class _GoodNullable(SQLModelBase):
        a: Annotated[int | None, Field(ge=1)] = None
        b: int | None = Field(default=None, ge=1)
        c: Str64 | None = None
        d: NonNegativeInt | None = None
        e: NonNegativeWriteDecimal38_18 | None = None
        f: HttpUrl | None = None
        g: Annotated[list[int] | None, Field(max_length=3)] = None

    m = _GoodNullable(a=2, b=3, g=[1, 2])
    assert m.a == 2
    assert m.b == 3
    with pytest.raises(ValidationError):
        _GoodNullable(a=0)

    with pytest.raises(TypeError):
        class _BadInnerUnionUnderNullable(SQLModelBase):
            x: Annotated[Annotated[bool | int, Field(alias='val')] | None, Field(ge=1)] = None

    with pytest.raises(TypeError):
        class _BadInnerUnsetUnderNullable(SQLModelBase):
            x: Annotated[Annotated[Unset | int, Field(description='d')] | None, Field(ge=1)] = None


# ==================== P4: union_mode & non-constraint metadata ====================


def test_allows_union_mode_and_non_constraint_metadata() -> None:
    """P4: union_mode and non-constraint metadata on unions are allowed; combining with a value constraint still fails."""
    class _GoodUnionMeta(SQLModelBase):
        a: Annotated[int | str, PydanticField(union_mode='left_to_right')]
        b: Annotated[_Cat | _Dog, Field(discriminator='kind', description='pet', alias='p')]
        c: Annotated[int | str, at.Predicate(lambda v: v != '')]
        d: Annotated[int | str, AfterValidator(lambda v: v)]
        e: Literal['a', 'b'] = 'a'

    inst = _GoodUnionMeta(a='hi', p={'kind': 'cat'}, c=1, d='ok')
    assert inst.a == 'hi'
    assert isinstance(inst.b, _Cat)

    with pytest.raises(TypeError):
        class _BadUnionModePlusGe(SQLModelBase):
            a: Annotated[int | str, PydanticField(union_mode='left_to_right'), Field(ge=1)]


# ==================== P5: nested positions & TypeAliasType ====================


def test_rejects_nested_positions_and_type_alias() -> None:
    """P5: nested containers, PEP 695 TypeAliasType, and stacked Annotated are checked."""
    with pytest.raises(TypeError):
        class _BadInList(SQLModelBase):
            xs: list[Annotated[bool | int, Field(ge=1)]]

    with pytest.raises(TypeError):
        class _BadInDict(SQLModelBase):
            mapping: dict[str, Annotated[Unset | str, Field(min_length=1)]]

    with pytest.raises(TypeError):
        class _BadInTuple(SQLModelBase):
            pair: tuple[int, Annotated[bool | int, Field(le=5)]]

    with pytest.raises(TypeError):
        class _BadTypeAlias(SQLModelBase):
            x: Annotated[_BoolOrIntAlias, Field(ge=1)]

    with pytest.raises(TypeError):
        class _BadNestedAnnotated(SQLModelBase):
            x: Annotated[Annotated[bool | int, Field(description='outer')], Field(ge=1)]


# ==================== P6: validators do not exempt constraints ====================


def test_rejects_constraint_even_behind_coercing_validator() -> None:
    """P6 (Q3): a validator ahead of a constraint on a union does not exempt the field."""
    with pytest.raises(TypeError):
        class _BadAfterValidator(SQLModelBase):
            x: Annotated[str | int, AfterValidator(int), Field(ge=1)]

    with pytest.raises(TypeError):
        class _BadBeforeValidator(SQLModelBase):
            x: Annotated[str | int, BeforeValidator(lambda v: int(v)), Field(ge=1)]


# ==================== P7: forward refs & defer_build ====================


def test_deferred_checks_on_forward_ref_rebuild_and_defer_build() -> None:
    """P7: unresolved forward refs check at model_rebuild(); defer_build=True checks at first use."""
    class _FwdHolder(SQLModelBase):
        x: 'Annotated[_FwdLeft | _FwdRight, Field(ge=10)]'

    class _FwdLeft(SQLModelBase):
        v: int = 1

    class _FwdRight(SQLModelBase):
        v: int = 2

    with pytest.raises(TypeError):
        _FwdHolder.model_rebuild(
            _types_namespace={
                '_FwdLeft': _FwdLeft,
                '_FwdRight': _FwdRight,
                'Annotated': Annotated,
                'Field': Field,
            }
        )

    for trigger in (
        lambda cls: cls(x=10),
        lambda cls: cls.model_validate({'x': 10}),
        lambda cls: cls.model_json_schema(),
        lambda cls: cls.model_rebuild(),
    ):
        class _Deferred(SQLModelBase):
            model_config = SQLModelExtConfig(defer_build=True)
            x: Annotated[bool | int, Field(ge=10)]

        with pytest.raises(TypeError):
            trigger(_Deferred)


# ==================== P8: partial=True & library integrations ====================


def test_partial_derived_from_valid_bases_never_false_positives() -> None:
    """P8: partial=True, omitted_sentinel, query_dependency, ExtraIgnoreModelBase all stay green."""
    class _RichBase(SQLModelBase):
        model_config = SQLModelExtConfig(alias_generator=lambda s: s.upper())
        count: int = Field(ge=1)
        nullable_count: int | None = Field(default=None, ge=1)
        aliased: Annotated[int, Field(ge=1, alias='aliased_val')] = 1
        pet: Annotated[_Cat | _Dog, Field(discriminator='kind', alias='pet_val')] = _Cat()
        label: Str64 | None = None

    class _RichPatch(_RichBase, partial=True):
        pass

    class _RichPatch2(_RichPatch, partial=True):
        pass

    class _RichSentinel(_RichPatch):
        model_config = SQLModelExtConfig(omitted_sentinel=True)

    p = _RichPatch(COUNT=5, aliased_val=2, pet_val={'kind': 'dog'})
    assert p.count == 5
    assert p.aliased == 2
    assert isinstance(p.pet, _Dog)
    assert _RichPatch2().count is Unset
    assert 'properties' in _RichSentinel.model_json_schema()

    dep = query_dependency(_RichBase)
    assert callable(dep)

    class _IgnoreModel(ExtraIgnoreModelBase):
        name: Str64 | None = None

    assert _IgnoreModel(name='ok', unknown_key=123).name == 'ok'  # pyright: ignore[reportCallIssue]  # extra='ignore' runtime test


# ==================== P9: table / STI / JTI rejection & clean state ====================


def _sa_registry_has_class(class_name: str) -> bool:
    """Whether ``SQLModel._sa_registry._managers`` holds a ClassManager for ``class_name``.

    Avoids comparing ``len(SQLModel._sa_registry._managers)`` or ``len(SQLModel._sa_registry.mappers)``:
    ``_managers`` is a ``WeakKeyDictionary`` whose size shrinks whenever cyclic GC collects
    unrelated mapped classes from earlier tests.
    """
    return any(manager.class_.__name__ == class_name for manager in SQLModel._sa_registry._managers)


def test_table_sti_jti_rejection_and_clean_state() -> None:
    """P9: table, STI, JTI reject union constraints; plain table / CustomTableArg / partial leave no residuals."""
    def _snap() -> tuple[set[str], int, int]:
        return (
            set(SQLModel.metadata.tables.keys()),
            len(classes_with_custom_table_args),
            len(optional_dto_registry),
        )

    s0 = _snap()
    with pytest.raises(TypeError):
        class _BadPlainTable(SQLModelBase, UUIDTableBaseMixin, table=True):
            __tablename__ = 'uc_bad_plain_table'
            x: Annotated[bool | int, Field(ge=10)] = Field(sa_type=JSON)
    assert _snap() == s0
    assert not _sa_registry_has_class('_BadPlainTable')

    with pytest.raises(TypeError):
        class _BadDeferredIdxTable(
            SQLModelBase,
            UUIDTableBaseMixin,
            PolymorphicBaseMixin,
            table=True,
            table_args=(DeferredIndex('ix_uc_bad_x', 'x'),),
        ):
            __tablename__ = 'uc_bad_deferred_idx_table'
            x: Annotated[bool | int, Field(ge=10)] = Field(sa_type=JSON)
    assert _snap() == s0
    assert not _sa_registry_has_class('_BadDeferredIdxTable')

    class _BaseForPartial(SQLModelBase):
        name: Str64

    s_partial = _snap()
    with pytest.raises(TypeError):
        class _BadPartial(_BaseForPartial, partial=True):
            x: Annotated[bool | int, Field(ge=10)] = 10
    assert _snap() == s_partial
    assert not _sa_registry_has_class('_BadPartial')

    # STI & JTI bad subclasses also raise TypeError and leave MetaData / mappers clean.
    class _UcStiRoot(SQLModelBase, UUIDTableBaseMixin, PolymorphicBaseMixin, table=True):
        __tablename__ = 'uc_sti_root'
        name: Str64

    class _UcJtiRoot(SQLModelBase, UUIDTableBaseMixin, PolymorphicBaseMixin, table=True):
        __tablename__ = 'uc_jti_root'
        name: Str64

    assert _sa_registry_has_class('_UcStiRoot')
    assert _sa_registry_has_class('_UcJtiRoot')

    _UcJtiSubId = create_subclass_id_mixin('uc_jti_root')
    sti_queue_before = list(sti_subclasses_to_register)
    try:
        s_poly = _snap()
        with pytest.raises(TypeError):
            class _BadStiChild(_UcStiRoot, AutoPolymorphicIdentityMixin, table=True):
                x: Annotated[bool | int, Field(ge=10)] = Field(sa_type=JSON)
        assert _snap() == s_poly
        assert not _sa_registry_has_class('_BadStiChild')
        assert sti_subclasses_to_register == sti_queue_before

        with pytest.raises(TypeError):
            class _BadJtiChild(_UcJtiSubId, _UcJtiRoot, AutoPolymorphicIdentityMixin, table=True):
                __tablename__ = 'uc_bad_jti_child'
                x: Annotated[bool | int, Field(ge=10)] = Field(sa_type=JSON)
        assert _snap() == s_poly
        assert not _sa_registry_has_class('_BadJtiChild')
        assert sti_subclasses_to_register == sti_queue_before
    finally:
        sti_subclasses_to_register[:] = sti_queue_before
        SQLModel.metadata.remove(_UcStiRoot.__table__)
        SQLModel.metadata.remove(_UcJtiRoot.__table__)


# ==================== P10: error message contents ====================


def test_error_message_contains_diagnostics_and_fix_hint() -> None:
    """P10: TypeError message names class, field, sorted constraints, union repr, and rewrite hint."""
    with pytest.raises(TypeError) as exc_info:
        class _DiagModel(SQLModelBase):
            score: Annotated[bool | int, Field(le=20, ge=10)]

    msg = str(exc_info.value)
    assert '_DiagModel.score' in msg
    assert 'ge, le' in msg
    assert 'bool | int' in msg
    assert 'Unset | Annotated[int, Field(ge=1)]' in msg
    assert 'bool | Annotated[int, Field(ge=1)]' in msg


# ==================== R1 Fixes (B1 / B3 / B4 / NB1) ====================


def test_recursive_pep695_type_aliases_allowed_unless_constrained() -> None:
    """B1: valid recursive PEP 695 aliases do not recurse infinitely; outer constraint on them is still rejected."""
    class _JsonHolder(SQLModelBase):
        data: _RecursiveJsonValue
        tree: _RecursiveTree[int] = 1

    inst = _JsonHolder(data={'a': [1, True, None, {'b': 'x'}]}, tree=[1, [2, 3]])
    assert inst.data == {'a': [1, True, None, {'b': 'x'}]}
    assert inst.tree == [1, [2, 3]]

    with pytest.raises(TypeError):
        class _BadRecursiveConstrained(SQLModelBase):
            data: Annotated[_RecursiveJsonValue, Field(max_length=3)]


def test_b2_rejected_sti_jti_child_does_not_leak_into_sti_queue() -> None:
    """B2: rejected STI subclass must not remain in sti_subclasses_to_register or add columns on registration."""
    class _UcB2Root(SQLModelBase, UUIDTableBaseMixin, PolymorphicBaseMixin, table=True):
        __tablename__ = 'uc_b2_sti_root'
        name: Str64

    queue_before = list(sti_subclasses_to_register)
    try:
        with pytest.raises(TypeError):
            class _UcB2BadChild(_UcB2Root, AutoPolymorphicIdentityMixin, table=True):
                leaked_col: Annotated[bool | int, Field(ge=10)] = Field(sa_type=JSON)
        assert sti_subclasses_to_register == queue_before
        register_sti_columns_for_all_subclasses()
        assert 'leaked_col' not in _UcB2Root.__table__.c  # pyright: ignore[reportAttributeAccessIssue]
    finally:
        sti_subclasses_to_register[:] = queue_before
        SQLModel.metadata.remove(_UcB2Root.__table__)


def test_table_class_only_hoists_x_or_none_and_preserves_multi_member_unions() -> None:
    """B3: table classes keep member constraints on multi-member unions, still hoist X | None, and reject member-only sa_type unions."""
    class _UcB3Base(SQLModelBase):
        bool_or_ge: bool | Annotated[int, Field(ge=10)] = Field(sa_type=JSON)
        str64_or_int: Str64 | int = Field(sa_type=JSON)
        two_annotated: Annotated[int, Field(ge=10)] | Annotated[str, Field(max_length=3)] = Field(sa_type=JSON)
        nullable_bigint: Annotated[int, Field(sa_type=BigInteger)] | None = None

    tbl_cls: type[SQLModelBase] | None = None
    try:
        class _UcB3Table(_UcB3Base, UUIDTableBaseMixin, table=True):
            __tablename__ = 'uc_b3_valid_union_table'

        tbl_cls = _UcB3Table
        assert isinstance(tbl_cls.__table__.c['nullable_bigint'].type, BigInteger)  # pyright: ignore[reportAttributeAccessIssue]

        ok1 = tbl_cls.model_validate({'bool_or_ge': True, 'str64_or_int': 42, 'two_annotated': 15})
        assert ok1.bool_or_ge is True
        assert ok1.str64_or_int == 42
        assert ok1.two_annotated == 15

        ok2 = tbl_cls.model_validate({'bool_or_ge': 12, 'str64_or_int': 'abc', 'two_annotated': 'xy'})
        assert ok2.bool_or_ge == 12
        assert ok2.str64_or_int == 'abc'
        assert ok2.two_annotated == 'xy'

        with pytest.raises(ValidationError):
            tbl_cls.model_validate({'bool_or_ge': 5, 'str64_or_int': 1, 'two_annotated': 15})
        with pytest.raises(ValidationError):
            tbl_cls.model_validate({'bool_or_ge': True, 'str64_or_int': 1, 'two_annotated': 'toolong'})

        with pytest.raises(ValueError, match='Cannot have a'):
            class _UcB3MemberOnlySaType(SQLModelBase, UUIDTableBaseMixin, table=True):
                __tablename__ = 'uc_b3_member_only_sa_type'
                x: Annotated[int, Field(sa_type=BigInteger)] | str
    finally:
        if tbl_cls is not None and hasattr(tbl_cls, '__table__'):
            SQLModel.metadata.remove(tbl_cls.__table__)


def test_parameterized_generic_type_alias_and_typevar_checked() -> None:
    """B4: parameterized generic TypeAliasType and unsubstituted TypeVar (constraints / bound / 3.13+ default) are checked."""
    with pytest.raises(TypeError):
        class _BadGenericUnion(SQLModelBase):
            x: Annotated[_GenericUnionAlias[int], Field(ge=10)]

    with pytest.raises(TypeError):
        class _BadGenericConstrained(SQLModelBase):
            x: _GenericConstrainedAlias[bool | int]

    class _GoodGenericConstrained(SQLModelBase):
        x: _GenericConstrainedAlias[int]

    assert _GoodGenericConstrained(x=10).x == 10

    TConstrained = TypeVar('TConstrained', int, str)
    with pytest.raises(TypeError):
        class _BadConstrainedTypeVar(SQLModelBase):
            x: Annotated[TConstrained, Field(ge=1)]

    TBounded = TypeVar('TBounded', bound=bool | int)
    with pytest.raises(TypeError):
        class _BadBoundedTypeVar(SQLModelBase):
            x: Annotated[TBounded, Field(ge=1)]

    TGoodBound = TypeVar('TGoodBound', bound=int)

    class _GoodBoundedTypeVar(SQLModelBase):
        x: Annotated[TGoodBound, Field(ge=1)]

    assert _GoodBoundedTypeVar(x=2).x == 2

    if sys.version_info >= (3, 13):
        TDefInt = TypeVar('TDefInt', int, str, default=int)

        class _GoodDefInt(SQLModelBase):
            x: Annotated[TDefInt, Field(ge=10)]

        assert _GoodDefInt(x=10).x == 10

        TDefUnion = TypeVar('TDefUnion', default=bool | int)
        with pytest.raises(TypeError):
            class _BadDefUnion(SQLModelBase):
                x: Annotated[TDefUnion, Field(ge=10)]


def test_wrapped_unset_with_constraint_rejected() -> None:
    """NB1: Unset wrapped in a TypeAliasType or Annotated is still recognized as Unset and rejected."""
    with pytest.raises(TypeError):
        class _BadAliasUnsetNullable(SQLModelBase):
            x: Annotated[_WrappedUnsetAlias | None, Field(ge=10)] = Unset

    with pytest.raises(TypeError):
        class _BadAnnotatedUnsetNullable(SQLModelBase):
            x: Annotated[Annotated[Unset, 'tag'] | None, Field(ge=10)] = Unset


# ==================== R2 Fixes (R2-B1 / R2-B2 / R2-B3 / R2-NB1) ====================


def test_wrapped_none_with_constraint_rejected() -> None:
    """R2-B1: Pydantic only pushes constraints down on bare None; wrapped None must be rejected."""
    with pytest.raises(TypeError):
        class _BadAliasNoneType(SQLModelBase):
            x: Annotated[int | _NoneTypeAlias, Field(ge=10)] = None

    with pytest.raises(TypeError):
        class _BadAnnotatedNone(SQLModelBase):
            x: Annotated[int | Annotated[None, 'tag'], Field(ge=10)] = None


def test_nested_same_generic_type_alias_still_checked() -> None:
    """R2-B2: nesting the same generic TypeAliasType with different arguments checks every level."""
    with pytest.raises(TypeError):
        class _BadNestedNullable(SQLModelBase):
            x: _NullableAlias[list[_NullableAlias[Annotated[bool | int, Field(ge=10)]]]] = None

    with pytest.raises(TypeError):
        class _BadNestedOmissible(SQLModelBase):
            x: _OmissibleAlias[dict[str, Annotated[_OmissibleAlias[int], Field(ge=1)]]] = Unset

    with pytest.raises(TypeError):
        class _BadNestedWrap(SQLModelBase):
            x: _ListWrapAlias[_ListWrapAlias[Annotated[bool | int, Field(ge=10)]]]

    class _GoodNestedWrap(SQLModelBase):
        x: _ListWrapAlias[_ListWrapAlias[Annotated[int, Field(ge=10)]]]

    assert _GoodNestedWrap(x=[[10, 20]]).x == [[10, 20]]


def test_typevar_with_string_constraints_allowed_unconstrained_and_rejected_with_constraint() -> None:
    """R2-B3: TypeVar with string forward-ref constraints works unconstrained and raises union TypeError when constrained."""
    TStr = TypeVar('TStr', 'int', 'str')

    class _GoodStringConstraintTypeVar(SQLModelBase):
        x: TStr

    assert _GoodStringConstraintTypeVar(x=1).x == 1
    assert _GoodStringConstraintTypeVar(x='a').x == 'a'

    with pytest.raises(TypeError, match='attaches the constraint'):
        class _BadStringConstraintTypeVar(SQLModelBase):
            x: Annotated[TStr, Field(ge=1)]


@pytest.mark.skipif(sys.version_info < (3, 13), reason='PEP 696 TypeVar defaults require Python 3.13+')
def test_generic_type_alias_with_pep696_default_param() -> None:
    """R2-NB1: omitting a PEP 696 default parameter on a generic TypeAliasType still substitutes provided args."""
    T = TypeVar('T')
    U = TypeVar('U', default=str)
    Pair = typing.TypeAliasType('_PairWithDefault', Annotated[T, Field(ge=10)], type_params=(T, U))

    with pytest.raises(TypeError):
        class _BadPairDefault(SQLModelBase):
            x: Pair[bool | int]

    class _GoodPairDefault(SQLModelBase):
        x: Pair[int]

    assert _GoodPairDefault(x=10).x == 10


# ==================== Final-review supplemental tests ====================


def test_mutual_recursive_aliases_and_create_model_and_partial_union_bases() -> None:
    """P5/P8: mutual recursion terminates, create_model runs the hook, and tricky partial bases stay green."""
    class _MutualOk(SQLModelBase):
        x: _MutualA

    assert _MutualOk(x=1).x == 1
    assert _MutualOk(x='a').x == 'a'

    with pytest.raises(TypeError):
        class _MutualBad(SQLModelBase):
            x: Annotated[_MutualA, Field(ge=1)]

    with pytest.raises(TypeError):
        create_model('_DynBadAnnotated', __base__=SQLModelBase, x=(Annotated[bool | int, Field(ge=1)], ...))

    with pytest.raises(TypeError):
        create_model('_DynBadRhs', __base__=SQLModelBase, x=(bool | int, Field(ge=1)))

    class _TrickyPartialBase(SQLModelBase):
        aliased_nullable: Annotated[int | None, Field(ge=1, alias='an')] = None
        member_union: bool | Annotated[int, Field(ge=10)] = True
        mode_union: Annotated[int | str, PydanticField(union_mode='left_to_right')] = 1
        already_omissible: Unset | Annotated[int, Field(ge=1)] = Unset

    class _TrickyPatch(_TrickyPartialBase, partial=True):
        pass

    p = _TrickyPatch(an=2, member_union=True, mode_union='s')
    assert p.aliased_nullable == 2
    assert p.member_union is True
    assert p.mode_union == 's'
    assert p.already_omissible is Unset


def test_nullable_constraint_before_validator_and_inside_alias_and_serializers_allowed() -> None:
    """P3 positive cases: constraint before validator, inside alias, serializers, and JSON-schema markers stay allowed."""
    class _GoodNullableForms(SQLModelBase):
        inside_alias: _ConstrainedNullableAlias = None
        before_val: Annotated[str | None, Field(min_length=1), BeforeValidator(lambda v: None if v == '' else v)] = None
        after_ser: Annotated[int | None, PlainSerializer(lambda v: v), Field(ge=1)] = None
        wrap_ser: Annotated[int | None, WrapSerializer(lambda v, h: h(v)), Field(ge=1)] = None
        with_js: Annotated[int | None, WithJsonSchema({'type': 'integer'}), Field(ge=1)] = None
        skip_js: Annotated[int | None, SkipJsonSchema(), Field(ge=1)] = None

    m = _GoodNullableForms(
        inside_alias=None, before_val='', after_ser=None, wrap_ser=None, with_js=None, skip_js=None,
    )
    assert m.inside_alias is None
    assert m.before_val is None
    assert m.after_ser is None
    assert m.wrap_ser is None
    assert m.with_js is None
    assert m.skip_js is None
    assert _GoodNullableForms(inside_alias=2, before_val='ok', after_ser=2, wrap_ser=2, with_js=2, skip_js=2).inside_alias == 2


def test_table_direct_unions_and_nullable_column_preservation() -> None:
    """P9: direct table union declarations (sa_type / sa_column / nullable) work, X | None column attrs survive, member-only sa_column fails."""
    parent_cls: type[SQLModelBase] | None = None
    child_cls: type[SQLModelBase] | None = None
    try:
        class _UcP9Parent(SQLModelBase, UUIDTableBaseMixin, table=True):
            __tablename__ = 'uc_p9_parent'
            name: Str64

        parent_cls = _UcP9Parent

        class _UcP9Child(SQLModelBase, UUIDTableBaseMixin, table=True):
            __tablename__ = 'uc_p9_child'
            s_opt: Str64 | None = None
            s_opt_idx: Str64 | None = Field(default=None, index=True, unique=True)
            big_opt: PositiveBigInt | None = None
            fk_opt: Annotated[str, Field(foreign_key='uc_p9_parent.id', max_length=36)] | None = None
            direct_union: bool | Annotated[int, Field(ge=10)] = Field(sa_type=JSON)
            direct_union_nullable: bool | Annotated[int, Field(ge=10)] | None = Field(default=None, sa_type=JSON)
            direct_union_sacol: bool | Annotated[int, Field(ge=10)] = Field(sa_column=Column(JSON))

        child_cls = _UcP9Child
        tbl = child_cls.__table__  # pyright: ignore[reportAttributeAccessIssue]
        assert tbl.c['s_opt'].type.length == 64
        assert tbl.c['s_opt'].nullable is True
        assert tbl.c['s_opt_idx'].index is True
        assert tbl.c['s_opt_idx'].unique is True
        assert isinstance(tbl.c['big_opt'].type, BigInteger)
        assert [fk.target_fullname for fk in tbl.c['fk_opt'].foreign_keys] == ['uc_p9_parent.id']
        assert isinstance(tbl.c['direct_union'].type, JSON)
        assert tbl.c['direct_union_nullable'].nullable is True

        ok = child_cls.model_validate({'direct_union': True, 'direct_union_nullable': None, 'direct_union_sacol': 15})
        assert ok.direct_union is True
        assert ok.direct_union_nullable is None
        assert ok.direct_union_sacol == 15
        with pytest.raises(ValidationError):
            child_cls.model_validate({'direct_union': 5, 'direct_union_nullable': None, 'direct_union_sacol': 15})
        with pytest.raises(ValidationError):
            child_cls.model_validate({'direct_union': True, 'direct_union_nullable': 5, 'direct_union_sacol': 15})

        with pytest.raises(ValueError, match='Cannot have a'):
            class _UcP9MemberOnlySaCol(SQLModelBase, UUIDTableBaseMixin, table=True):
                __tablename__ = 'uc_p9_member_only_sacol'
                x: Annotated[int, Field(sa_column=Column(JSON))] | str
    finally:
        for cls in (child_cls, parent_cls):
            if cls is not None and hasattr(cls, '__table__'):
                SQLModel.metadata.remove(cls.__table__)  # pyright: ignore[reportAttributeAccessIssue]


# ==================== Final-review R1 fixes (B1 / B2 / B3) ====================


def test_b1_outer_constraint_on_pep695_nullable_alias_rejected() -> None:
    """B1: Pydantic does not push outer constraints through a PEP 695 TypeAliasType onto T | None (crashes on None with bare TypeError)."""
    with pytest.raises(TypeError, match='not from outside a type alias'):
        class _BadNullableAliasAnnotated(SQLModelBase):
            x: Annotated[_NullableIntAlias, Field(ge=1)] = None

    with pytest.raises(TypeError):
        class _BadNullableAliasRhs(SQLModelBase):
            x: _NullableIntAlias = Field(default=None, ge=1)

    with pytest.raises(TypeError):
        class _BadGenericNullableAlias(SQLModelBase):
            x: Annotated[_NullableAlias[int], Field(ge=1)] = None

    with pytest.raises(TypeError):
        class _BadWrapNullableAlias(SQLModelBase):
            x: Annotated[_IdAlias[int | None], Field(ge=1)] = None

    with pytest.raises(TypeError):
        class _BadOuterOnConstrainedNullableAlias(SQLModelBase):
            x: Annotated[_ConstrainedNullableAlias, Field(le=10)] = None

    with pytest.raises(TypeError):
        class _BadNullableAliasOrNone(SQLModelBase):
            x: Annotated[_NullableIntAlias | None, Field(ge=1)] = None

    with pytest.raises(TypeError):
        class _BadGenericConstrainedNullableAlias(SQLModelBase):
            x: _GenericConstrainedAlias[_NullableIntAlias] = None


def test_b2_constraint_after_validator_on_nullable_rejected() -> None:
    """B2: a validator before a constraint on T | None blocks Pydantic's nullable pushdown (crashes on None with bare TypeError)."""
    with pytest.raises(TypeError, match='not behind a validator'):
        class _BadBeforeValNullable(SQLModelBase):
            x: Annotated[str | None, BeforeValidator(lambda v: None if v == '' else v), Field(min_length=1)] = None

    with pytest.raises(TypeError):
        class _BadAfterValNullable(SQLModelBase):
            x: Annotated[int | None, AfterValidator(lambda v: v), Field(ge=1)] = None

    with pytest.raises(TypeError):
        class _BadWrapValNullable(SQLModelBase):
            x: Annotated[int | None, WrapValidator(lambda v, h: h(v)), Field(ge=1)] = None

    with pytest.raises(TypeError):
        class _BadPlainValNullable(SQLModelBase):
            x: Annotated[int | None, PlainValidator(lambda v: v), Field(ge=1)] = None

    with pytest.raises(TypeError):
        class _BadStackedAfterValNullable(SQLModelBase):
            x: Annotated[Annotated[int | None, AfterValidator(lambda v: v)], Field(ge=1)] = None

    with pytest.raises(TypeError):
        class _BadMixedBeforeAndAfterValNullable(SQLModelBase):
            x: Annotated[int | None, Field(ge=1), AfterValidator(lambda v: v), Field(le=10)] = None

    TNullableBound = TypeVar('TNullableBound', bound=int | None)

    class _GoodNullableTypeVar(SQLModelBase):
        x: Annotated[TNullableBound, Field(ge=1)] = None

    assert _GoodNullableTypeVar(x=None).x is None
    assert _GoodNullableTypeVar(x=2).x == 2

    with pytest.raises(TypeError):
        class _BadNullableTypeVarAfterVal(SQLModelBase):
            x: Annotated[TNullableBound, AfterValidator(lambda v: v), Field(ge=1)] = None


def test_b3_generic_alias_and_typevar_wrapping_unset_in_union_rejected() -> None:
    """B3: parameterized generic TypeAliasType and TypeVar resolving to Unset in a union with None must be rejected."""
    with pytest.raises(TypeError):
        class _BadGenericIdUnsetNullable(SQLModelBase):
            x: Annotated[_IdAlias[Unset] | None, Field(ge=1)] = Unset

    with pytest.raises(TypeError):
        class _BadGenericOnlyUnsetNullable(SQLModelBase):
            x: Annotated[_OnlyUnsetAlias[int] | None, Field(ge=1)] = Unset

    TBoundUnset = TypeVar('TBoundUnset', bound=Unset)
    with pytest.raises(TypeError):
        class _BadTypeVarBoundUnsetNullable(SQLModelBase):
            x: Annotated[TBoundUnset | None, Field(ge=1)] = Unset

    if sys.version_info >= (3, 13):
        TDefaultUnset = TypeVar('TDefaultUnset', default=Unset)
        with pytest.raises(TypeError):
            class _BadTypeVarDefaultUnsetNullable(SQLModelBase):
                x: Annotated[TDefaultUnset | None, Field(ge=1)] = Unset


# ==================== Final-review 2: supplemental coverage, B1/B2, NewType, context ====================


def test_final2_supplemental_edge_coverage() -> None:
    """Supplemental P1-P10 coverage: AllowInfNan/Decimal on Unset, Unset|None, non-union alias, nested validator, table non-constraint union."""
    with pytest.raises(TypeError):
        class _BadAllowInfNanMulti(SQLModelBase):
            x: Annotated[float | str, AllowInfNan(False)]

    with pytest.raises(TypeError):
        class _BadDecimalUnset(SQLModelBase):
            x: Annotated[Unset | Decimal, Field(max_digits=5, decimal_places=2)] = Unset

    with pytest.raises(TypeError):
        class _BadUnsetOnlyNullable(SQLModelBase):
            x: Annotated[Unset | None, Field(ge=1)] = Unset

    class _GoodSingleAlias(SQLModelBase):
        x: Annotated[_SingleIntAlias, Field(ge=1)]
        y: _PairUnionAlias[int, None] = None
        z: Annotated[str | None, BeforeValidator(lambda v: v)] = Field(default=None, min_length=1)
        xs: list[Annotated[str | None, Field(min_length=1), BeforeValidator(lambda v: v)]] = []

    m = _GoodSingleAlias(x=2, y=None, z=None, xs=[None, 'ok'])
    assert m.x == 2
    assert m.y is None
    assert m.z is None
    assert m.xs == [None, 'ok']

    with pytest.raises(TypeError):
        class _BadPairUnionStr(SQLModelBase):
            x: _PairUnionAlias[int, str]

    with pytest.raises(TypeError):
        class _BadPairUnionUnset(SQLModelBase):
            x: _PairUnionAlias[int, Unset] = Unset

    with pytest.raises(TypeError):
        class _BadNestedAfterValidator(SQLModelBase):
            xs: list[Annotated[str | None, BeforeValidator(lambda v: v), Field(min_length=1)]]

    TVBoundValidator = TypeVar('TVBoundValidator', bound=Annotated[int | None, BeforeValidator(lambda v: v)])
    with pytest.raises(TypeError):
        class _BadTypeVarBoundValidator(SQLModelBase):
            x: Annotated[TVBoundValidator, Field(ge=1)] = None

    class _PartialRichNullableBase(SQLModelBase):
        a: _NullableIntAlias = None
        b: _ConstrainedNullableAlias = None
        c: Annotated[str | None, Field(min_length=1), BeforeValidator(lambda v: None if v == '' else v)] = None
        d: Annotated[int | None, PlainSerializer(lambda v: v), Field(ge=1)] = None

    class _PartialRichNullablePatch(_PartialRichNullableBase, partial=True):
        pass

    patched = _PartialRichNullablePatch(a=None, b=2, c='', d=None)
    assert patched.a is None
    assert patched.b == 2
    assert patched.c is None
    assert patched.d is None

    tbl_cls: type[SQLModelBase] | None = None
    try:
        class _GoodTableAnnotatedUnionSaType(SQLModelBase, UUIDTableBaseMixin, table=True):
            __tablename__ = 'uc_f2_table_ann_union_satype'
            x: Annotated[bool | int, Field(sa_type=JSON)]

        tbl_cls = _GoodTableAnnotatedUnionSaType
        assert tbl_cls.model_validate({'x': True}).x is True
        assert tbl_cls.model_validate({'x': 7}).x == 7
    finally:
        if tbl_cls is not None and hasattr(tbl_cls, '__table__'):
            SQLModel.metadata.remove(tbl_cls.__table__)  # pyright: ignore[reportAttributeAccessIssue]


def test_final2_b1_nullable_preserving_tag_and_serialize_as_any_allowed() -> None:
    """B1: Tag and SerializeAsAny preserve nullable schemas in Pydantic and must not trigger false positives."""
    class _Item(SQLModelBase):
        v: int = 1

    class _GoodTagAndSerializeAsAny(SQLModelBase):
        tagged: Annotated[
            Annotated[int | None, Tag('int'), Field(ge=1)]
            | Annotated[str, Tag('str')],
            Discriminator(lambda v: 'str' if isinstance(v, str) else 'int'),
        ] = None
        items: Annotated[SerializeAsAny[list[_Item] | None], Field(max_length=3)] = None

    m0 = _GoodTagAndSerializeAsAny(tagged=None, items=None)
    assert m0.tagged is None
    assert m0.items is None
    assert _GoodTagAndSerializeAsAny(tagged=5, items=[_Item()]).tagged == 5
    with pytest.raises(ValidationError):
        _GoodTagAndSerializeAsAny(tagged=0)


def test_final2_b2_grouped_metadata_with_validator_on_nullable_rejected() -> None:
    """B2: GroupedMetadata yielding a validator before a constraint on T | None breaks nullable pushdown and must be rejected."""
    class _CleanAndGe(at.GroupedMetadata):
        @typing.override
        def __iter__(self) -> Iterator[Any]:
            yield BeforeValidator(lambda v: v)
            yield at.Ge(1)

    class _CleanOnly(at.GroupedMetadata):
        @typing.override
        def __iter__(self) -> Iterator[Any]:
            yield BeforeValidator(lambda v: v)

    with pytest.raises(TypeError):
        class _BadGroupedCombined(SQLModelBase):
            x: Annotated[int | None, _CleanAndGe()] = None

    with pytest.raises(TypeError):
        class _BadGroupedFollowedByField(SQLModelBase):
            x: Annotated[int | None, _CleanOnly(), Field(ge=1)] = None

    class _SerializerAndGe(at.GroupedMetadata):
        @typing.override
        def __iter__(self) -> Iterator[Any]:
            yield PlainSerializer(str)
            yield at.Ge(1)

    class _GoodGroupedSerializer(SQLModelBase):
        x: Annotated[int | None, _SerializerAndGe()] = None

    assert _GoodGroupedSerializer(x=None).x is None
    assert _GoodGroupedSerializer(x=3).x == 3
    with pytest.raises(ValidationError):
        _GoodGroupedSerializer(x=0)


def test_newtype_wrappers_in_unions() -> None:
    """NewType is validated inline by Pydantic: union / Unset / wrapped None / validator NewTypes are rejected; T | None allowed."""
    # Construct runtime NewType over unions/Unset via Any so static type checkers do not reject the test fixture itself.
    def _rt_newtype(name: str, supertype: Any) -> Any:
        return typing.NewType(name, supertype)

    union_nt: Any = _rt_newtype('_UnionNT', bool | int)
    nullable_nt: Any = _rt_newtype('_NullableNT', int | None)
    none_nt: Any = _rt_newtype('_NoneNT', None)
    unset_nt: Any = _rt_newtype('_UnsetNT', Unset)
    validator_nt: Any = _rt_newtype('_ValidatorNT', Annotated[int | None, BeforeValidator(lambda v: v)])

    class _GoodNullableNT(SQLModelBase):
        x: Annotated[nullable_nt, Field(ge=1)] = None

    assert _GoodNullableNT(x=None).x is None
    assert _GoodNullableNT(x=2).x == 2
    with pytest.raises(ValidationError):
        _GoodNullableNT(x=0)

    with pytest.raises(TypeError):
        class _BadUnionNT(SQLModelBase):
            x: Annotated[union_nt, Field(ge=1)]

    with pytest.raises(TypeError):
        class _BadNoneNT(SQLModelBase):
            x: Annotated[int | none_nt, Field(ge=1)] = None

    with pytest.raises(TypeError):
        class _BadUnsetNT(SQLModelBase):
            x: Annotated[int | unset_nt, Field(ge=1)] = Unset

    with pytest.raises(TypeError):
        class _BadUnsetNullableNT(SQLModelBase):
            x: Annotated[unset_nt | None, Field(ge=1)] = Unset

    with pytest.raises(TypeError):
        class _BadValidatorNT(SQLModelBase):
            x: Annotated[validator_nt, Field(ge=1)] = None


def test_stays_nullable_uses_model_config_and_namespace() -> None:
    """97d56f1: _stays_nullable uses the model's config (arbitrary_types_allowed, regex_engine) and namespace (string TypeVar bound)."""
    class _CustomSeq:
        def __init__(self, items: list[int]) -> None:
            self.items = items

        def __len__(self) -> int:
            return len(self.items)

    class _GoodArbitrary(SQLModelBase):
        model_config = SQLModelExtConfig(arbitrary_types_allowed=True)
        x: Annotated[_CustomSeq | None, PlainSerializer(lambda v: str(v)), Field(max_length=3)] = None

    assert _GoodArbitrary(x=None).x is None
    assert _GoodArbitrary(x=_CustomSeq([1, 2])).x is not None

    with pytest.raises(TypeError):
        class _BadArbitraryValidator(SQLModelBase):
            model_config = SQLModelExtConfig(arbitrary_types_allowed=True)
            x: Annotated[_CustomSeq | None, BeforeValidator(lambda v: v), Field(max_length=3)] = None

    class _GoodStringBound(SQLModelBase):
        x: Annotated[_StrBoundTV | None, PlainSerializer(str), Field(max_length=3)] = None

    assert _GoodStringBound(x=None).x is None
    assert _GoodStringBound(x='ab').x == 'ab'
    with pytest.raises(ValidationError):
        _GoodStringBound(x='abcd')

    with pytest.raises(TypeError):
        class _BadStringBoundValidator(SQLModelBase):
            x: Annotated[_StrBoundTV | None, BeforeValidator(lambda v: v), Field(max_length=3)] = None

    class _GoodRegexEngine(SQLModelBase):
        model_config = SQLModelExtConfig(regex_engine='python-re')
        x: Annotated[str | None, StringConstraints(pattern=r'^(?!bad)\w+$'), PlainSerializer(str), Field(max_length=5)] = None

    assert _GoodRegexEngine(x=None).x is None
    assert _GoodRegexEngine(x='good').x == 'good'
    with pytest.raises(ValidationError):
        _GoodRegexEngine(x='bad')

    class _GoodDeferredArbitrary(SQLModelBase):
        model_config = SQLModelExtConfig(defer_build=True, arbitrary_types_allowed=True)
        x: Annotated[_CustomSeq | None, PlainSerializer(lambda v: str(v)), Field(max_length=3)] = None

    assert _GoodDeferredArbitrary(x=None).x is None


def test_pair4_b1_mutually_recursive_models_and_self_bound_typevar_with_serializer() -> None:
    """Pair4 B1: _stays_nullable must include {model.__name__: model} so mutually recursive models and self-bound TypeVars build."""
    global _Pair4MutB, _Pair4SelfNode

    class _Pair4MutB(SQLModelBase):
        a: Annotated[list[_Pair4MutA] | None, PlainSerializer(lambda v: v), Field(max_length=3)] = None

    _Pair4MutA.model_rebuild()
    assert _Pair4MutB(a=None).a is None
    assert _Pair4MutA(b=_Pair4MutB(a=None)).b is not None

    class _Pair4SelfNode(SQLModelBase):
        children: Annotated[list[_Pair4SelfTV] | None, PlainSerializer(lambda v: v), Field(max_length=3)] = None

    assert _Pair4SelfNode(children=None).children is None


def test_pair4_b2_model_rebuild_namespace_available_to_stays_nullable() -> None:
    """Pair4 B2: _stays_nullable must see the namespace used by model_rebuild() (both explicit _types_namespace and caller locals)."""
    class _Pair4LocalC(SQLModelBase):
        v: int = 1

    _Pair4RebuildB.model_rebuild(_types_namespace={'_Pair4LocalC': _Pair4LocalC})
    _Pair4RebuildA.model_rebuild(_types_namespace={'_Pair4LocalC': _Pair4LocalC})
    assert _Pair4RebuildB(a=None).a is None
    assert _Pair4RebuildB(a=[_Pair4RebuildA(c=_Pair4LocalC())]).a is not None

    class _Pair4LocalC2(SQLModelBase):
        v: int = 2

    _Pair4RebuildB2.model_rebuild()
    _Pair4RebuildA2.model_rebuild()
    assert _Pair4RebuildB2(a=None).a is None
    assert _Pair4RebuildB2(a=[_Pair4RebuildA2(c=_Pair4LocalC2())]).a is not None


def test_stays_nullable_cross_module_same_name_and_self() -> None:
    """c412787: nested model resolves in its own module (no cross-module shadowing) and Self uses model_type_stack."""
    mod_a_name = '_uc_pair4_cross_mod_a'
    mod_b_name = '_uc_pair4_cross_mod_b'
    mod_a = types.ModuleType(mod_a_name)
    mod_b = types.ModuleType(mod_b_name)
    sys.modules[mod_a_name] = mod_a
    sys.modules[mod_b_name] = mod_b
    try:
        exec(
            'from sqlmodel_ext import SQLModelBase\n'
            'class Payload(SQLModelBase):\n'
            '    v: int = 1\n'
            'class Nested(SQLModelBase):\n'
            '    p: "Payload | None" = None\n',
            mod_a.__dict__,
        )
        exec(
            'from typing import Annotated\n'
            'from pydantic import PlainSerializer\n'
            'from sqlmodel import Field\n'
            'from sqlmodel_ext import SQLModelBase\n'
            f'from {mod_a_name} import Nested\n'
            'class Payload:\n'
            '    pass\n'
            'class Outer(SQLModelBase):\n'
            '    xs: Annotated[list[Nested] | None, PlainSerializer(lambda v: v), Field(max_length=3)] = None\n',
            mod_b.__dict__,
        )
        outer = mod_b.__dict__['Outer'](xs=[mod_a.__dict__['Nested'](p=mod_a.__dict__['Payload'](v=7))])
        assert outer.xs is not None
        assert outer.xs[0].p is not None
        assert outer.xs[0].p.v == 7
    finally:
        sys.modules.pop(mod_a_name, None)
        sys.modules.pop(mod_b_name, None)

    class _SelfTree(SQLModelBase):
        children: Annotated[list[Self] | None, PlainSerializer(lambda v: v), Field(max_length=3)] = None

    assert _SelfTree(children=None).children is None
    assert _SelfTree(children=[_SelfTree(children=None)]).children is not None

    with pytest.raises(TypeError):
        class _BadSelfTree(SQLModelBase):
            children: Annotated[list[Self] | None, BeforeValidator(lambda v: v), Field(max_length=3)] = None


def test_stays_nullable_preserves_field_name_and_empty_items_guard() -> None:
    """c412787: _stays_nullable pushes field_name onto GenerateSchema and handles FieldInfo subclasses with schema hooks."""
    seen: list[str | None] = []

    class _NeedsFieldName:
        def __get_pydantic_core_schema__(self, source: Any, handler: GetCoreSchemaHandler) -> core_schema.CoreSchema:
            if handler.field_name is None:
                raise RuntimeError('requires a model field')
            seen.append(handler.field_name)
            return handler(source)

    class _GoodFieldName(SQLModelBase):
        alpha: Annotated[int | None, _NeedsFieldName(), Field(ge=1)] = None
        beta: list[Annotated[int | None, _NeedsFieldName(), Field(ge=1)]] = []

    assert _GoodFieldName(alpha=None, beta=[None, 2]).beta == [None, 2]
    assert seen == ['alpha', 'beta', 'alpha', 'beta']

    class _WrapsOnlyOnField:
        def __get_pydantic_core_schema__(self, source: Any, handler: GetCoreSchemaHandler) -> core_schema.CoreSchema:
            s = handler(source)
            if handler.field_name is not None:
                return core_schema.no_info_after_validator_function(lambda v: v, s)
            return s

    with pytest.raises(TypeError):
        class _BadWrapsOnlyOnField(SQLModelBase):
            x: Annotated[int | None, _WrapsOnlyOnField(), Field(ge=1)] = None

    class _HookFieldInfo(SQLModelFieldInfo):
        def __get_pydantic_core_schema__(self, source: Any, handler: GetCoreSchemaHandler) -> core_schema.CoreSchema:
            return handler(source)

    class _GoodHookFieldInfo(SQLModelBase):
        xs: list[Annotated[int | None, _HookFieldInfo(), Field(ge=1)]] = []

    assert _GoodHookFieldInfo(xs=[None, 2]).xs == [None, 2]


def test_model_rebuild_paths_return_values_and_contextvar_isolation() -> None:
    """c412787: model_rebuild covers local TypeVar bound, caller locals, subclass override, return values, and ContextVar isolation."""
    # 1. Return values match Pydantic (None / True / False / force=True)
    class _AlreadyComplete(SQLModelBase):
        x: int = 1

    assert _AlreadyComplete.model_rebuild() is None
    assert _AlreadyComplete.model_rebuild(force=True) is True

    class _StillIncomplete(SQLModelBase):
        x: '_NeverDefinedAnywhere | None' = None  # pyright: ignore[reportUndefinedVariable]

    assert _StillIncomplete.model_rebuild(raise_errors=False) is False

    # 2. Formerly "known boundary": local TypeVar with string bound pointing to local class + model_rebuild()
    class _LocalBoundTarget(SQLModelBase):
        v: int = 1

    _LocalBoundTV = TypeVar('_LocalBoundTV', bound='_LocalBoundTarget')

    class _LocalBoundHolder(SQLModelBase):
        x: Annotated[list[_LocalBoundTV] | None, PlainSerializer(lambda v: v), Field(max_length=3)] = None

    assert _LocalBoundHolder.model_rebuild() is True
    assert _LocalBoundHolder(x=None).x is None
    assert _LocalBoundHolder(x=[_LocalBoundTarget(v=5)]).x is not None

    class _BadLocalBoundHolder(SQLModelBase):
        x: Annotated[list[_LocalBoundTV] | None, BeforeValidator(lambda v: v), Field(max_length=3)] = None

    with pytest.raises(TypeError):
        _BadLocalBoundHolder.model_rebuild()

    # 3. Subclass overriding model_rebuild with _parent_namespace_depth + 1
    class _SubA(SQLModelBase):
        c: '_SubTarget | None' = None  # pyright: ignore[reportUndefinedVariable]

    class _SubB(SQLModelBase):
        a: Annotated[list[_SubA] | None, PlainSerializer(lambda v: v), Field(max_length=3)] = None

        @classmethod
        @typing.override
        def model_rebuild(
            cls,
            *,
            force: bool = False,
            raise_errors: bool = True,
            _parent_namespace_depth: int = 2,
            _types_namespace: Any = None,
        ) -> bool | None:
            return super().model_rebuild(
                force=force,
                raise_errors=raise_errors,
                _parent_namespace_depth=_parent_namespace_depth + 1,
                _types_namespace=_types_namespace,
            )

    def _call_sub_rebuild() -> bool | None:
        class _SubTarget(SQLModelBase):
            v: int = 9

        return _SubB.model_rebuild()

    assert _call_sub_rebuild() is True
    assert _SubB(a=None).a is None

    # 4. ContextVar isolation: cls is model guard prevents another class built during rebuild from inheriting rebuild_ns
    class _IncompatibleArbitrary:
        pass

    class _OuterTrigger(SQLModelBase):
        t: '_OuterWait | None' = None  # pyright: ignore[reportUndefinedVariable]

        @classmethod
        @typing.override
        def __pydantic_on_complete__(cls) -> None:
            super().__pydantic_on_complete__()

            class _InnerCreatedDuringRebuild(SQLModelBase):
                x: Annotated[_StrBoundTV | None, PlainSerializer(str), Field(max_length=3)] = None

            assert _InnerCreatedDuringRebuild(x=None).x is None

    class _OuterWait(SQLModelBase):
        v: int = 1

    assert _OuterTrigger.model_rebuild(
        _types_namespace={'_OuterWait': _OuterWait, '_ModuleMyStr': _IncompatibleArbitrary}
    ) is True


# ==================== Final-review 3: supplemental coverage & B1/B2/B3 repros ====================


def test_final3_supplemental_coverage() -> None:
    """Supplemental coverage: SkipValidation/Json/default-hook on T | None, auto-rebuild, plain SQLModel base, table validator+MinLen, partial+Tag."""
    class _DefaultHook:
        def __get_pydantic_core_schema__(self, source: Any, handler: GetCoreSchemaHandler) -> core_schema.CoreSchema:
            return core_schema.with_default_schema(handler(source), default=None)

    with pytest.raises(TypeError):
        class _BadSkipValidation(SQLModelBase):
            x: Annotated[SkipValidation[int | None], Field(ge=1)] = None

    with pytest.raises(TypeError):
        class _BadJsonNullable(SQLModelBase):
            x: Annotated[Json[int | None], Field(ge=1)] = None

    with pytest.raises(TypeError):
        class _BadDefaultHook(SQLModelBase):
            x: Annotated[int | None, _DefaultHook(), Field(ge=1)] = None

    # Auto-rebuild via model_validate_json from local scope preserves _parent_namespace_depth
    def _run_auto_rebuild() -> None:
        class _Final3AutoLocalTarget(SQLModelBase):
            v: int = 1

        inst = _Final3AutoRebuildModel.model_validate_json(json.dumps({'x': None}))
        assert inst.x is None

    _run_auto_rebuild()

    # Inheriting an offending field from a plain SQLModel base is rejected
    class _PlainBadBase(SQLModel):
        x: Annotated[bool | int, Field(ge=10)]

    with pytest.raises(TypeError):
        class _ChildOfPlainBad(_PlainBadBase, SQLModelBase):
            pass

    # Table class with BeforeValidator + non-SQLModel constraint (at.MinLen / PydanticField) is rejected
    with pytest.raises(TypeError):
        class _BadTableAtMinLen(SQLModelBase, UUIDTableBaseMixin, table=True):
            __tablename__ = 'uc_f3_bad_table_at_minlen'
            x: Annotated[str | None, BeforeValidator(lambda v: v), at.MinLen(1)] = None

    with pytest.raises(TypeError):
        class _BadTablePydanticField(SQLModelBase, UUIDTableBaseMixin, table=True):
            __tablename__ = 'uc_f3_bad_table_pyd_field'
            x: Annotated[str | None, BeforeValidator(lambda v: v), PydanticField(min_length=1)] = None

    # partial=True derived from base with Tag / SerializeAsAny on T | None stays allowed
    class _TagAndSerBase(SQLModelBase):
        tagged: Annotated[
            Annotated[int | None, Tag('int'), Field(ge=1)]
            | Annotated[str, Tag('str')],
            Discriminator(lambda v: 'str' if isinstance(v, str) else 'int'),
        ] = None
        items: Annotated[SerializeAsAny[list[int] | None], Field(max_length=3)] = None

    class _TagAndSerPatch(_TagAndSerBase, partial=True):
        pass

    assert _TagAndSerPatch().tagged is Unset
    assert _TagAndSerPatch(tagged=None, items=None).tagged is None
    assert _TagAndSerPatch(tagged=5, items=[1, 2]).tagged == 5


def test_final3_b1_failed_on_complete_does_not_leave_model_complete() -> None:
    """B1: a defer_build or forward-ref model that fails __pydantic_on_complete__ must stay incomplete and reject subsequent uses."""
    class _DeferredBad(SQLModelBase):
        model_config = SQLModelExtConfig(defer_build=True)
        x: Annotated[bool | int, Field(ge=10)]

    with pytest.raises(TypeError):
        _DeferredBad(x=15)
    assert _DeferredBad.__pydantic_complete__ is False
    with pytest.raises(TypeError):
        _DeferredBad(x=15)
    with pytest.raises(TypeError):
        _DeferredBad.model_json_schema()

    class _FwdBad(SQLModelBase):
        x: 'Annotated[_FwdBadL | _FwdBadR, Field(ge=10)]'  # pyright: ignore[reportUndefinedVariable]

    class _FwdBadL(SQLModelBase):
        v: int = 1

    class _FwdBadR(SQLModelBase):
        v: int = 2

    ns: dict[str, Any] = {'_FwdBadL': _FwdBadL, '_FwdBadR': _FwdBadR, 'Annotated': Annotated, 'Field': Field}
    with pytest.raises(TypeError):
        _FwdBad.model_rebuild(_types_namespace=ns)
    assert _FwdBad.__pydantic_complete__ is False
    with pytest.raises(TypeError):
        _FwdBad.model_rebuild(_types_namespace=ns)
    with pytest.raises(TypeError):
        _FwdBad.model_rebuild(force=True, _types_namespace=ns)

    class _DeferredChild(SQLModelBase):
        model_config = SQLModelExtConfig(defer_build=True)
        x: Annotated[bool | int, Field(ge=10)]

    class _OuterHoldingDeferred(BaseModel):
        child: _DeferredChild

    with pytest.raises(TypeError):
        _OuterHoldingDeferred(child={'x': 15})
    with pytest.raises(TypeError):
        _OuterHoldingDeferred(child={'x': 15})


def test_final3_b2_wrapping_field_info_subclass_on_nullable_rejected() -> None:
    """B2: a FieldInfo subclass with __get_pydantic_core_schema__ that wraps nullable(T) must not be stripped by _stays_nullable."""
    class _WrappingFieldInfo(SQLModelFieldInfo):
        def __get_pydantic_core_schema__(self, source: Any, handler: GetCoreSchemaHandler) -> core_schema.CoreSchema:
            return core_schema.no_info_after_validator_function(lambda v: v, handler(source))

    with pytest.raises(TypeError):
        class _BadWrappingFieldInfo(SQLModelBase):
            xs: list[Annotated[int | None, _WrappingFieldInfo(), Field(ge=1)]] = []


def test_final3_b3_string_forward_ref_in_typevar_and_type_alias() -> None:
    """B3: string ForwardRefs inside TypeVar bound/constraints/default and TypeAliasType must be resolved before union checks."""
    TVStrUnion = TypeVar('TVStrUnion', bound='bool | int')
    with pytest.raises(TypeError):
        class _BadTVStrUnion(SQLModelBase):
            x: Annotated[TVStrUnion, Field(ge=10)]

    TVStrUnset = TypeVar('TVStrUnset', bound='Unset | int')
    with pytest.raises(TypeError):
        class _BadTVStrUnset(SQLModelBase):
            x: Annotated[TVStrUnset, Field(ge=1)] = Unset

    TVStrNullable = TypeVar('TVStrNullable', bound='int | None')
    with pytest.raises(TypeError):
        class _BadTVStrNullableVal(SQLModelBase):
            x: Annotated[TVStrNullable, BeforeValidator(lambda v: v), Field(ge=1)] = None

    TVStrOnlyUnset = TypeVar('TVStrOnlyUnset', bound='Unset')
    with pytest.raises(TypeError):
        class _BadTVStrOnlyUnsetNullable(SQLModelBase):
            x: Annotated[TVStrOnlyUnset | None, Field(ge=1)] = Unset

    TVStrNullableConstraints = TypeVar('TVStrNullableConstraints', 'int', 'None')

    class _GoodTVStrNullableConstraints(SQLModelBase):
        x: Annotated[TVStrNullableConstraints, Field(ge=1)] = None

    assert _GoodTVStrNullableConstraints(x=None).x is None
    assert _GoodTVStrNullableConstraints(x=3).x == 3

    with pytest.raises(TypeError):
        class _BadStrUnionAlias(SQLModelBase):
            x: Annotated[_Final3StrUnionAlias, Field(ge=10)]

    with pytest.raises(TypeError):
        class _BadStrUnsetAlias(SQLModelBase):
            x: Annotated[_Final3StrUnsetAlias | None, Field(ge=1)] = Unset

    if sys.version_info >= (3, 13):
        TVStrDefaultUnion = TypeVar('TVStrDefaultUnion', default='bool | int')
        with pytest.raises(TypeError):
            class _BadTVStrDefaultUnion(SQLModelBase):
                x: Annotated[TVStrDefaultUnion, Field(ge=10)]


# ==================== Pair 5: _evaluated paths, alias push, typing_extensions & NameError repro ====================


def test_pair5_evaluated_paths_alias_push_and_typing_extensions() -> None:
    """0f2eb77: _evaluated (union members / entry / _resolve), alias ns push (generic T & cross-module), typing_extensions aliases, rejected subclasses."""
    # 1. Union member _evaluated (Union['int', 'None'] inside TypeVar bound)
    TVUnionStrNone = TypeVar('TVUnionStrNone', bound=Union['int', 'None'])

    class _GoodUnionStrNone(SQLModelBase):
        x: Annotated[TVUnionStrNone, Field(ge=1)] = None

    assert _GoodUnionStrNone(x=None).x is None
    assert _GoodUnionStrNone(x=3).x == 3

    # 2. Entry _evaluated (Annotated['bool | int', 'tag'] inside TypeVar bound)
    TVAnnStrUnion = TypeVar('TVAnnStrUnion', bound=Annotated['bool | int', 'tag'])
    with pytest.raises(TypeError):
        class _BadAnnStrUnion(SQLModelBase):
            x: Annotated[TVAnnStrUnion, Field(ge=10)]

    # 3. _resolve _evaluated (Annotated['Unset', 'tag'] inside TypeVar bound in union with None)
    TVAnnStrUnset = TypeVar('TVAnnStrUnset', bound=Annotated['Unset', 'tag'])
    with pytest.raises(TypeError):
        class _BadAnnStrUnset(SQLModelBase):
            x: Annotated[TVAnnStrUnset | None, Field(ge=1)] = Unset

    # 4. Generic PEP 695 alias with string value referencing its own type param T + recursive string alias
    class _GoodStrGeneric(SQLModelBase):
        xs: _Pair5StrGenericGood[int]
        rec: _Pair5StrRec = 1

    assert _GoodStrGeneric(xs=[1, 2], rec=[1, [2]]).xs == [1, 2]

    with pytest.raises(TypeError):
        class _BadStrGeneric(SQLModelBase):
            x: _Pair5StrGenericBad[int]

    # String generic alias whose constraint targets T directly: requires eval_type BEFORE replace_types
    with pytest.raises(TypeError):
        class _BadStrGenericConstrained(SQLModelBase):
            x: _Pair5StrGenericConstrained[bool | int]

    # Alias to TypeVar whose string constraints both evaluate to int: Python would collapse Union[int, int],
    # but Pydantic builds a two-member union schema and applies ge to it generically (JSON schema
    # {'$ref': ..., 'ge': 1}), so it is rejected. (This case was allowed while the check read annotations.)
    with pytest.raises(TypeError, match='attaches the constraint'):
        class _BadSameIntAlias(SQLModelBase):
            x: Annotated[_Pair5SameIntAlias, Field(ge=1)]

    # 5. Cross-module alias push (typing & typing_extensions) prevents shadowing by model's module
    mod_a_name = '_uc_pair5_alias_mod_a'
    mod_b_name = '_uc_pair5_alias_mod_b'
    mod_a = types.ModuleType(mod_a_name)
    mod_b = types.ModuleType(mod_b_name)
    sys.modules[mod_a_name] = mod_a
    sys.modules[mod_b_name] = mod_b
    try:
        exec(
            'from typing import Annotated, TypeVar\n'
            'import typing_extensions as te\n'
            'from pydantic import PlainSerializer\n'
            'from sqlmodel import Field\n'
            'from sqlmodel_ext import SQLModelBase\n'
            'class Shared(SQLModelBase):\n'
            '    v: int = 1\n'
            'TV_A = TypeVar("TV_A", bound="Shared")\n'
            'type AliasPep695 = Annotated[list[TV_A] | None, PlainSerializer(lambda v: v), Field(max_length=3)]\n'
            'AliasTE = te.TypeAliasType("AliasTE", Annotated[list["Shared"] | None, PlainSerializer(lambda v: v), Field(max_length=3)])\n',
            mod_a.__dict__,
        )
        exec(
            'from sqlmodel_ext import SQLModelBase\n'
            f'from {mod_a_name} import AliasPep695, AliasTE\n'
            'class Shared:\n'
            '    pass\n'
            'class Outer(SQLModelBase):\n'
            '    a: AliasPep695 = None\n'
            '    b: AliasTE = None\n',
            mod_b.__dict__,
        )
        outer = mod_b.__dict__['Outer'](a=None, b=None)
        assert outer.a is None
        assert outer.b is None
    finally:
        sys.modules.pop(mod_a_name, None)
        sys.modules.pop(mod_b_name, None)

    # 6. typing_extensions.TypeAliasType (plain, string, generic union, generic constrained, recursive)
    with pytest.raises(TypeError):
        class _BadTEUnion(SQLModelBase):
            x: Annotated[_Pair5TEUnion, Field(ge=10)]

    with pytest.raises(TypeError):
        class _BadTEStrUnion(SQLModelBase):
            x: Annotated[_Pair5TEStrUnion, Field(ge=10)]

    with pytest.raises(TypeError):
        class _BadTEGenericUnion(SQLModelBase):
            x: Annotated[_Pair5TEGenericUnion[int], Field(ge=10)]

    with pytest.raises(TypeError):
        class _BadTEGenericConstrained(SQLModelBase):
            x: _Pair5TEGenericConstrained[bool | int]

    class _GoodTE(SQLModelBase):
        a: _Pair5TEGenericConstrained[int]
        b: _Pair5TERec = 1

    assert _GoodTE(a=10, b=[1, [2]]).a == 10

    with pytest.raises(TypeError):
        class _BadTERec(SQLModelBase):
            x: Annotated[_Pair5TERec, Field(max_length=3)]

    # 7. Subclasses of a rejected defer_build model
    class _DefBadParent(SQLModelBase):
        model_config = SQLModelExtConfig(defer_build=True)
        x: Annotated[bool | int, Field(ge=10)]

    with pytest.raises(TypeError):
        _DefBadParent(x=15)

    class _SubFixed(_DefBadParent):
        x: int = Field(ge=10)

    assert _SubFixed(x=15).x == 15

    class _SubStillBad(_DefBadParent):
        pass

    with pytest.raises(TypeError):
        _SubStillBad(x=15)
    with pytest.raises(TypeError):
        _SubStillBad(x=15)


def test_pair5_b1_unevaluated_forward_ref_in_callable_and_opaque_generic_typevar() -> None:
    """Pair5 B1: valid models Pydantic completes without evaluating ForwardRefs inside Callable / custom / arbitrary generics must not raise NameError."""
    T = TypeVar('T')

    class _OpaqueGeneric(Generic[T]):
        @classmethod
        def __get_pydantic_core_schema__(cls, source: Any, handler: GetCoreSchemaHandler) -> core_schema.CoreSchema:
            return core_schema.any_schema()

    class _ArbGeneric(Generic[T]):
        pass

    TVCallable = TypeVar('TVCallable', bound=Callable[..., '_Pair5NeverDefined1'])
    TVOpaque = TypeVar('TVOpaque', bound=_OpaqueGeneric['_Pair5NeverDefined2'])
    TVArb = TypeVar('TVArb', bound=_ArbGeneric['_Pair5NeverDefined3'])

    class _GoodCallableTV(SQLModelBase):
        cb: TVCallable

    assert _GoodCallableTV.__pydantic_complete__ is True
    assert _GoodCallableTV(cb=lambda: 1).cb() == 1

    class _GoodOpaqueTV(SQLModelBase):
        x: TVOpaque

    assert _GoodOpaqueTV.__pydantic_complete__ is True
    assert _GoodOpaqueTV(x='any').x == 'any'

    class _GoodArbTV(SQLModelBase):
        model_config = SQLModelExtConfig(arbitrary_types_allowed=True)
        x: TVArb

    assert _GoodArbTV.__pydantic_complete__ is True
    inst = _ArbGeneric()
    assert _GoodArbTV(x=inst).x is inst

    # Direct Callable referencing an alias whose value does not resolve (_expand_alias fallback)
    class _GoodCallableUnresAlias(SQLModelBase):
        cb1: Callable[..., _Pair5UnresAlias]
        cb2: Callable[..., _Pair5PartialUnresAlias]

    assert _GoodCallableUnresAlias.__pydantic_complete__ is True
    assert _GoodCallableUnresAlias(cb1=lambda: 1, cb2=lambda: (1, 2)).cb1() == 1

    # Partial / unresolvable union members inside Callable TypeVar bound (must terminate, not recurse infinitely)
    TVPartialUnionInt = TypeVar('TVPartialUnionInt', bound=Callable[..., Union['_Pair5NeverDefined4', 'int']])
    TVPartialUnionNone = TypeVar('TVPartialUnionNone', bound=Callable[..., Union['_Pair5NeverDefined4', 'None']])
    TVUnresUnion = TypeVar('TVUnresUnion', bound=Callable[..., Union['_Pair5NeverDefined4', '_Pair5NeverDefined5']])

    class _GoodPartialUnions(SQLModelBase):
        a: TVPartialUnionInt
        b: TVPartialUnionNone
        c: TVUnresUnion

    assert _GoodPartialUnions.__pydantic_complete__ is True
    assert _GoodPartialUnions(a=lambda: 1, b=lambda: None, c=lambda: 2).a() == 1


# ==================== Final-review 4: supplemental coverage & B1/B2 repros ====================


def test_final4_supplemental_coverage() -> None:
    """Supplemental coverage: TypeAdapter on rejected defer_build, model_rebuild depth=0 & ContextVar reset, unevaluated TypeVarTuple in Callable, table BeforeValidator|None, Strict/coerce_numbers_to_str, local-name TE alias."""
    # 1. TypeAdapter on a rejected defer_build model still triggers rejection
    class _DefBadTA(SQLModelBase):
        model_config = SQLModelExtConfig(defer_build=True)
        x: Annotated[bool | int, Field(ge=10)]

    with pytest.raises(TypeError):
        _DefBadTA(x=15)
    with pytest.raises(TypeError):
        TypeAdapter(_DefBadTA).validate_python({'x': 15})

    # 2. model_rebuild(_parent_namespace_depth=0) does not read caller locals, and a failing rebuild resets ContextVar
    class _DepthZeroModel(SQLModelBase):
        x: '_DepthZeroLocal | None' = None  # pyright: ignore[reportUndefinedVariable]

    class _DepthZeroLocal(SQLModelBase):
        v: int = 1

    with pytest.raises(PydanticUndefinedAnnotation):
        _DepthZeroModel.model_rebuild(_parent_namespace_depth=0)
    assert _DepthZeroModel.model_rebuild() is True
    assert _DepthZeroModel(x=_DepthZeroLocal(v=3)).x is not None

    class _FailingRebuildModel(SQLModelBase):
        x: 'Annotated[_DepthZeroLocal | bool, Field(ge=1)]'

    with pytest.raises(TypeError):
        _FailingRebuildModel.model_rebuild(_types_namespace={'_DepthZeroLocal': _DepthZeroLocal, 'Annotated': Annotated, 'Field': Field, '_ModuleMyStr': object})

    class _AfterFailedRebuild(SQLModelBase):
        x: Annotated[_StrBoundTV | None, PlainSerializer(str), Field(max_length=3)] = None

    assert _AfterFailedRebuild(x=None).x is None

    # 3. Unevaluated TypeVarTuple alias with >1 unpacked args inside Callable stays valid
    class _GoodCallableTypeVarTuple(SQLModelBase):
        cb: Callable[..., _Final4WithTs[int, str, float]]

    assert _GoodCallableTypeVarTuple.__pydantic_complete__ is True

    # 4. Table class: Annotated[str, BeforeValidator, Field(max_length=64)] | None preserves column length and accepts None
    tbl_cls: type[SQLModelBase] | None = None
    try:
        class _GoodTableValOpt(SQLModelBase, UUIDTableBaseMixin, table=True):
            __tablename__ = 'uc_f4_table_val_opt'
            x: Annotated[str, BeforeValidator(lambda v: v.strip() if isinstance(v, str) else v), Field(max_length=64)] | None = None

        tbl_cls = _GoodTableValOpt
        assert tbl_cls.__table__.c['x'].type.length == 64  # pyright: ignore[reportAttributeAccessIssue]
        assert tbl_cls.model_validate({'x': None}).x is None
        assert tbl_cls.model_validate({'x': ' hi '}).x == 'hi'
    finally:
        if tbl_cls is not None and hasattr(tbl_cls, '__table__'):
            SQLModel.metadata.remove(tbl_cls.__table__)  # pyright: ignore[reportAttributeAccessIssue]

    # 5. Strict on Unset | int (Pydantic 2.12 raises RuntimeError first; 2.13+ pushes down so our check raises TypeError)
    # and AllowInfNan / coerce_numbers_to_str behind BeforeValidator on T | None
    pydantic_minor = tuple(int(part) for part in pydantic.__version__.split('.')[:2])
    with pytest.raises(TypeError if pydantic_minor >= (2, 13) else RuntimeError):
        class _BadStrictUnset(SQLModelBase):
            x: Annotated[Unset | int, Strict()] = Unset

    with pytest.raises(TypeError):
        class _BadAllowInfNanAfterVal(SQLModelBase):
            x: Annotated[float | None, BeforeValidator(lambda v: v), AllowInfNan(False)] = None

    with pytest.raises(TypeError):
        class _BadCoerceStrAfterVal(SQLModelBase):
            x: Annotated[str | None, BeforeValidator(lambda v: v), PydanticField(coerce_numbers_to_str=True)] = None

    # 6. typing_extensions.TypeAliasType with string referencing a type_param not in module globals
    _local_tv = TypeVar('_Final4HiddenParam')
    _hidden_te = te.TypeAliasType(
        '_Final4HiddenTE', 'Annotated[_Final4HiddenParam | bool, Field(ge=10)]', type_params=(_local_tv,),
    )
    with pytest.raises(TypeError):
        class _BadHiddenTE(SQLModelBase):
            x: _hidden_te[int]


def test_final4_b1_typing_extensions_typevar_default_on_py312() -> None:
    """B1: _type_var_target must honor typing_extensions.TypeVar(..., default=...) on Python 3.12 (both FN and FP)."""
    TUnionDef = te.TypeVar('TUnionDef', default=bool | int)
    with pytest.raises(TypeError):
        class _BadTEUnionDefault(SQLModelBase):
            x: Annotated[TUnionDef, Field(ge=10)]

    TStrUnionDef = te.TypeVar('TStrUnionDef', default='bool | int')
    with pytest.raises(TypeError):
        class _BadTEStrUnionDefault(SQLModelBase):
            x: Annotated[TStrUnionDef, Field(ge=10)]

    TUnsetDef = te.TypeVar('TUnsetDef', default=Unset)
    with pytest.raises(TypeError):
        class _BadTEUnsetDefault(SQLModelBase):
            x: Annotated[TUnsetDef | None, Field(ge=1)] = Unset

    # Default=int overrides constraints=(int, str) in Pydantic; must not false-positive on 3.12
    TIntDefOverUnion = te.TypeVar('TIntDefOverUnion', int, str, default=int)

    class _GoodTEIntDefault(SQLModelBase):
        x: Annotated[TIntDefOverUnion, Field(ge=10)]

    assert _GoodTEIntDefault(x=10).x == 10

    # Unparameterized alias whose parameter has a typing_extensions union default
    with pytest.raises(TypeError):
        class _BadTEBareDefaultAlias(SQLModelBase):
            x: _Final4TEBareDefaultAlias


def test_final4_b2_generic_alias_with_paramspec_and_pep696_default_collapse() -> None:
    """B2: _expand_alias must substitute TypeVars even alongside ParamSpec/TypeVarTuple and match Pydantic's PEP 696 default filling."""
    # 1. Generic aliases mixing TypeVar with ParamSpec or TypeVarTuple
    with pytest.raises(TypeError):
        class _BadWithP(SQLModelBase):
            x: _Final4WithP[bool | int, [int]]

    with pytest.raises(TypeError):
        class _BadWithPFirst(SQLModelBase):
            x: _Final4WithPFirst[[int], bool | int]

    with pytest.raises(TypeError):
        class _BadWithTsUnused(SQLModelBase):
            x: _Final4WithTsUnused[bool | int, str]

    # 2. Omitted PEP 696 default collapsing T | U to int or int | None:
    # Pydantic 2.13+ fills defaults via get_standard_typevars_map (standard non-union / nullable schema);
    # Pydantic 2.12 does not fill them and crashes on None with bare TypeError.
    pydantic_minor = tuple(int(part) for part in pydantic.__version__.split('.')[:2])
    if pydantic_minor >= (2, 13):
        class _GoodCollapseInt(SQLModelBase):
            x: _Final4CollapseInt[int]

        assert _GoodCollapseInt(x=10).x == 10

        class _GoodCollapseNone(SQLModelBase):
            x: _Final4CollapseNone[int] = None

        assert _GoodCollapseNone(x=None).x is None
        assert _GoodCollapseNone(x=12).x == 12

        class _GoodDepAlias(SQLModelBase):
            x: _Final4DepAlias[int]

        assert _GoodDepAlias(x=10).x == 10
    else:
        with pytest.raises(TypeError):
            class _BadCollapseNone212(SQLModelBase):
                x: _Final4CollapseNone[int] = None

        with pytest.raises(TypeError):
            class _BadDepAlias212(SQLModelBase):
                x: _Final4DepAlias[int]

    with pytest.raises(TypeError):
        class _BadDepAliasUnion(SQLModelBase):
            x: _Final4DepAlias[bool | int]

    with pytest.raises(TypeError):
        class _BadStrDefAlias(SQLModelBase):
            x: _Final4StrBadDef[str]

    # 3. Literal[None] in union and Final[bool | int] match Pydantic's rejection / stripping
    with pytest.raises(TypeError):
        class _BadLiteralNone(SQLModelBase):
            x: Annotated[int | Literal[None], Field(ge=1)] = None

    with pytest.raises(TypeError):
        class _BadFinalUnion(SQLModelBase):
            x: Annotated[Final[bool | int], Field(ge=10)]


# ==================== Final-review 5: B1/B2 repros ====================


def test_final5_b1_recursive_alias_back_edge_constraint_rejected() -> None:
    """B1: constraints attached to a union alias on its recursive / mutually recursive back-edge must still be rejected."""
    with pytest.raises(TypeError):
        class _BadRec(SQLModelBase):
            x: _Final5RecConstrained

    with pytest.raises(TypeError):
        class _BadRecGeneric(SQLModelBase):
            x: _Final5RecGenericConstrained[int]

    with pytest.raises(TypeError):
        class _BadMut(SQLModelBase):
            x: _Final5MutA

    with pytest.raises(TypeError):
        class _BadRecOpt(SQLModelBase):
            x: _Final5RecOptConstrained

    with pytest.raises(TypeError):
        class _BadRecNullableWrap(SQLModelBase):
            x: _Final5RecNullableWrap

    # Non-union recursive alias with back-edge constraint stays allowed
    class _GoodNonUnionRec(SQLModelBase):
        x: _Final5NonUnionRec

    assert _GoodNonUnionRec(x=[]).x == []
    with pytest.raises(ValidationError):
        _GoodNonUnionRec(x=[[]])


def test_final5_b2_unexpected_exception_resets_model_state(monkeypatch: pytest.MonkeyPatch) -> None:
    """B2-3: any unexpected exception escaping __pydantic_on_complete__ must still reset model state."""
    import sqlmodel_ext.base as base_mod

    class _DefModel(SQLModelBase):
        model_config = SQLModelExtConfig(defer_build=True)
        x: int

    def _boom(*_args: Any, **_kwargs: Any) -> list[tuple[Any, list[str]]]:
        raise RuntimeError('injected check failure')

    with monkeypatch.context() as mp:
        mp.setattr(base_mod._ConstraintRecorder, 'constrained_unions', _boom)
        with pytest.raises(RuntimeError, match='injected check failure'):
            _DefModel(x=1)
        assert _DefModel.__pydantic_complete__ is False
        with pytest.raises(RuntimeError, match='injected check failure'):
            _DefModel(x=1)

    assert _DefModel(x=1).x == 1
    assert _DefModel.__pydantic_complete__ is True


def test_final5_b2_stays_nullable_in_non_schema_and_plain_validator_positions() -> None:
    """B2: _stays_nullable must not crash with PydanticSchemaGenerationError / PydanticUndefinedAnnotation on valid BaseModel fields."""
    class _CustomObj:
        pass

    T = TypeVar('T')

    class _Opaque(Generic[T]):
        @classmethod
        def __get_pydantic_core_schema__(cls, source: Any, handler: GetCoreSchemaHandler) -> core_schema.CoreSchema:
            return core_schema.any_schema()

    class _GoodCallableCustom(SQLModelBase):
        cb: Callable[..., Annotated[_CustomObj | None, PlainSerializer(lambda v: v), Field(min_length=1)]]

    assert _GoodCallableCustom.__pydantic_complete__ is True
    assert _GoodCallableCustom(cb=lambda: None).cb() is None

    class _GoodOpaqueCustom(SQLModelBase):
        x: _Opaque[Annotated[_CustomObj | None, PlainSerializer(lambda v: v), Field(min_length=1)]]

    assert _GoodOpaqueCustom.__pydantic_complete__ is True
    assert _GoodOpaqueCustom(x='ok').x == 'ok'

    class _GoodCallableUnres(SQLModelBase):
        cb: Callable[..., _Final5UnresNullableAlias]

    assert _GoodCallableUnres.__pydantic_complete__ is True
    assert _GoodCallableUnres(cb=lambda: None).cb() is None

    class _GoodOpaqueUnres(SQLModelBase):
        x: _Opaque[_Final5UnresNullableAlias]

    assert _GoodOpaqueUnres.__pydantic_complete__ is True
    assert _GoodOpaqueUnres(x='ok').x == 'ok'

    class _GoodPlainValAfterConstraint(SQLModelBase):
        x: Annotated[_CustomObj | None, PlainSerializer(lambda v: v), Field(min_length=1), PlainValidator(lambda v: v)]

    assert _GoodPlainValAfterConstraint.__pydantic_complete__ is True
    assert _GoodPlainValAfterConstraint(x=None).x is None

    with pytest.raises(TypeError):
        class _BadConstraintAfterPlainVal(SQLModelBase):
            x: Annotated[
                _CustomObj | None,
                PlainSerializer(lambda v: v),
                PlainValidator(lambda v: v),
                Field(min_length=1),
            ]


# ==================== Final-review 6: supplemental coverage & B1 repros ====================


def test_final6_supplemental_coverage() -> None:
    """Supplemental coverage: partial=True from RHS Field(ge, alias), Predicate before ge on T|None, @field_validator(mode='before'), NewType wrapping union alias, no zombie table in metadata on rejected table=True."""
    # 1. partial=True from RHS Field(ge=1, alias='a') on int | None
    class _RhsOptBase(SQLModelBase):
        x: int | None = Field(default=None, ge=1, alias='a')

    class _RhsOptPatch(_RhsOptBase, partial=True):
        pass

    assert _RhsOptPatch().x is Unset
    assert _RhsOptPatch(a=None).x is None
    assert _RhsOptPatch(a=5).x == 5
    with pytest.raises(ValidationError):
        _RhsOptPatch(a=0)

    # 2. annotated_types.Predicate before constraint on T | None stays nullable in Pydantic
    class _PredBeforeGe(SQLModelBase):
        x: Annotated[int | None, at.Predicate(lambda v: v > 0), Field(ge=1)] = None

    assert _PredBeforeGe(x=None).x is None
    assert _PredBeforeGe(x=3).x == 3
    with pytest.raises(ValidationError):
        _PredBeforeGe(x=0)

    # 3. @field_validator(mode='before') runs outside field_info.metadata; T | None + constraint stays allowed
    class _BeforeDeco(SQLModelBase):
        x: Annotated[int | None, Field(ge=1)] = None

        @field_validator('x', mode='before')
        @classmethod
        def _passthrough(cls, v: Any) -> Any:
            return v

    assert _BeforeDeco(x=None).x is None
    assert _BeforeDeco(x=2).x == 2

    # 4. NewType wrapping a PEP 695 union alias + constraint is rejected (matches BaseModel bare TypeError on None)
    _NOpt = NewType('_Final6NOpt', _NullableIntAlias)
    with pytest.raises(TypeError):
        class _BadNewTypeUnionAlias(SQLModelBase):
            x: Annotated[_NOpt, Field(ge=1)]

    # 5. Rejected table=True model must not leave a zombie Table in SQLModel.metadata
    before_tables = set(SQLModel.metadata.tables.keys())
    with pytest.raises(TypeError):
        class _BadTableZombie(SQLModelBase, table=True):
            __tablename__ = 'uc_f6_bad_table_zombie'
            id: int = Field(primary_key=True)
            x: Annotated[bool | int, Field(ge=10)] = Field(sa_type=JSON)
    assert set(SQLModel.metadata.tables.keys()) == before_tables


def test_final6_b1_lazy_pep695_alias_and_typevar_in_non_schema_positions() -> None:
    """B1: unquoted PEP 695 lazy type aliases and lazy TypeVars in non-schema positions (Callable / opaque generic) complete on BaseModel and must not crash SQLModelBase with NameError."""
    T = TypeVar('T')

    class _Opaque(Generic[T]):
        @classmethod
        def __get_pydantic_core_schema__(cls, source: Any, handler: GetCoreSchemaHandler) -> core_schema.CoreSchema:
            return core_schema.any_schema()

    class _BmLazy(BaseModel):
        cb1: Callable[..., _Final6UnresLazyAlias]
        cb2: Callable[..., _Final6UnresLazyAlias | str]
        cb3: Callable[..., Annotated[_Final6UnresLazyAlias, PydanticField(ge=1)]]
        op: _Opaque[_Final6UnresLazyAlias]
        tv_b: _Final6CbBound
        tv_c: _Final6CbConstr

    assert _BmLazy.__pydantic_complete__ is True

    class _SmLazyAlias(SQLModelBase):
        cb1: Callable[..., _Final6UnresLazyAlias]
        cb2: Callable[..., _Final6UnresLazyAlias | str]
        cb3: Callable[..., Annotated[_Final6UnresLazyAlias, Field(ge=1)]]
        op: _Opaque[_Final6UnresLazyAlias]

    assert _SmLazyAlias.__pydantic_complete__ is True
    assert _SmLazyAlias(cb1=lambda: 1, cb2=lambda: 'a', cb3=lambda: 2, op='ok').op == 'ok'

    class _SmLazyTV(SQLModelBase):
        tv_b: _Final6CbBound
        tv_c: _Final6CbConstr

    assert _SmLazyTV.__pydantic_complete__ is True
    assert _SmLazyTV(tv_b=lambda x: x, tv_c=lambda x: x).tv_b(1) == 1

    if sys.version_info >= (3, 13):
        ns: dict[str, Any] = {'BaseModel': BaseModel, 'SQLModelBase': SQLModelBase, 'Callable': Callable}
        exec(
            'type _F6CbDef[T = _F6NeverDef313] = Callable[[T], T]\n'
            'class _BmDef(BaseModel):\n'
            '    cb: _F6CbDef\n'
            'assert _BmDef.__pydantic_complete__ is True\n'
            'class _SmDef(SQLModelBase):\n'
            '    cb: _F6CbDef\n'
            'assert _SmDef.__pydantic_complete__ is True\n',
            ns,
        )


def test_final6_b1_stays_nullable_lazy_typevar_and_typevartuple_in_non_schema_positions() -> None:
    """B1: _stays_nullable must not crash with raw NameError (lazy PEP 695/696 TypeVar) or TypeError (TypeVarTuple alias) in non-schema positions where BaseModel completes."""
    T = TypeVar('T')

    class _Opaque(Generic[T]):
        @classmethod
        def __get_pydantic_core_schema__(cls, source: Any, handler: GetCoreSchemaHandler) -> core_schema.CoreSchema:
            return core_schema.any_schema()

    class _BmStays(BaseModel):
        tv_b: _Final6CbStaysBound
        tv_c: _Final6CbStaysConstr
        ts_cb: Callable[..., Annotated[_Final4WithTs[int, str, float] | None, PlainSerializer(lambda v: v), PydanticField(min_length=1)]]
        ts_op: _Opaque[Annotated[_Final4WithTs[int, str, float] | None, PlainSerializer(lambda v: v), PydanticField(min_length=1)]]

    assert _BmStays.__pydantic_complete__ is True

    class _SmStaysTV(SQLModelBase):
        tv_b: _Final6CbStaysBound
        tv_c: _Final6CbStaysConstr

    assert _SmStaysTV.__pydantic_complete__ is True
    assert _SmStaysTV(tv_b=lambda: None, tv_c=lambda: None).tv_b() is None

    class _SmStaysTs(SQLModelBase):
        ts_cb: Callable[..., Annotated[_Final4WithTs[int, str, float] | None, PlainSerializer(lambda v: v), Field(min_length=1)]]
        ts_op: _Opaque[Annotated[_Final4WithTs[int, str, float] | None, PlainSerializer(lambda v: v), Field(min_length=1)]]

    assert _SmStaysTs.__pydantic_complete__ is True
    assert _SmStaysTs(ts_cb=lambda: None, ts_op='ok').ts_op == 'ok'

    if sys.version_info >= (3, 13):
        ns: dict[str, Any] = {
            'BaseModel': BaseModel,
            'SQLModelBase': SQLModelBase,
            'Callable': Callable,
            'Annotated': Annotated,
            'PlainSerializer': PlainSerializer,
            'Field': Field,
        }
        exec(
            'type _F6CbStaysDef[T = _F6NeverDef313b] = Callable[..., Annotated[T | None, PlainSerializer(lambda v: v), Field(min_length=1)]]\n'
            'class _BmStaysDef(BaseModel):\n'
            '    cb: _F6CbStaysDef\n'
            'assert _BmStaysDef.__pydantic_complete__ is True\n'
            'class _SmStaysDef(SQLModelBase):\n'
            '    cb: _F6CbStaysDef\n'
            'assert _SmStaysDef.__pydantic_complete__ is True\n',
            ns,
        )


def test_pair8_b1_fix_guards() -> None:
    """Pair8 guards: resolvable lazy PEP 695 alias is still rejected, and _stays_nullable broad except does not swallow real boundaries."""
    # 1. Lazy PEP 695 alias referencing a later-defined class is still rejected when constrained
    with pytest.raises(TypeError):
        class _BadLazyLater(SQLModelBase):
            x: Annotated[_Final6LazyLater, Field(ge=1)]

    # 2. Wrapping hook with __get_pydantic_json_schema__ + WithJsonSchema / SkipJsonSchema
    class _WrappingWithJS:
        def __get_pydantic_core_schema__(self, source: Any, handler: GetCoreSchemaHandler) -> core_schema.CoreSchema:
            return core_schema.no_info_before_validator_function(lambda v: v, handler(source))

        def __get_pydantic_json_schema__(self, cs: core_schema.CoreSchema, handler: GetJsonSchemaHandler) -> JsonSchemaValue:
            js = handler(cs)
            js['x-custom'] = True
            return js

    with pytest.raises(TypeError):
        class _BadWrapJS(SQLModelBase):
            x: Annotated[int | None, _WrappingWithJS(), Field(ge=1)] = None

    with pytest.raises(TypeError):
        class _BadWithJSBefore(SQLModelBase):
            x: Annotated[int | None, WithJsonSchema({'type': 'integer'}), SkipJsonSchema(), BeforeValidator(lambda v: v), Field(ge=1)] = None

    # 3. arbitrary_types_allowed + Self + model_rebuild(_types_namespace=...) still detect wrapping boundary
    class _CustomArb:
        pass

    with pytest.raises(TypeError):
        class _BadArbWrap(SQLModelBase):
            model_config = SQLModelExtConfig(arbitrary_types_allowed=True)
            x: Annotated[_CustomArb | None, BeforeValidator(lambda v: v), Field(min_length=1)] = None

    with pytest.raises(TypeError):
        class _BadSelfWrap(SQLModelBase):
            child: Annotated[Self | None, BeforeValidator(lambda v: v), Field(min_length=1)] = None

    class _RebuiltBadWrap(SQLModelBase):
        x: 'Annotated[_Pair8Target | None, _Pair8Wrap(), Field(min_length=1)]' = None  # pyright: ignore[reportUndefinedVariable]

    class _Pair8Target(SQLModelBase):
        v: str

    class _Pair8Wrap:
        def __get_pydantic_core_schema__(self, source: Any, handler: GetCoreSchemaHandler) -> core_schema.CoreSchema:
            return core_schema.no_info_before_validator_function(lambda v: v, handler(source))

    with pytest.raises(TypeError):
        _RebuiltBadWrap.model_rebuild(
            _types_namespace={'_Pair8Target': _Pair8Target, '_Pair8Wrap': _Pair8Wrap, 'Annotated': Annotated, 'Field': Field},
        )


# ==================== Final-review 7: supplemental coverage & B1/B2 repros ====================


def test_final7_supplemental_coverage() -> None:
    """Supplemental coverage: model_rebuild(_types_namespace={}), create_model local rebuild, NewType(int|None), 2-level partial with Strict/multi-union, FieldInfo-with-validator."""
    # 1. model_rebuild(_types_namespace={}) does not fall back to caller locals (matches Pydantic)
    class _EmptyNsModel(SQLModelBase):
        x: Annotated['_EmptyNsLocal', Field(ge=1)]  # pyright: ignore[reportUndefinedVariable]

    _EmptyNsLocal = bool | int
    with pytest.raises(PydanticUndefinedAnnotation):
        _EmptyNsModel.model_rebuild(_types_namespace={})
    assert _EmptyNsModel.__pydantic_complete__ is False
    with pytest.raises(TypeError):
        _EmptyNsModel.model_rebuild()
    assert _EmptyNsModel.__pydantic_complete__ is False

    # 2. create_model with local forward ref defers until model_rebuild(), then rejects
    _CreateLocalInt = int
    dyn = create_model(
        '_Final7DynLocal',
        __base__=SQLModelBase,
        x=(Annotated['_CreateLocalInt | None', BeforeValidator(lambda v: v), Field(ge=1)], None),  # pyright: ignore[reportUndefinedVariable]
    )
    assert dyn.__pydantic_complete__ is False
    with pytest.raises(TypeError):
        dyn.model_rebuild()
    assert dyn.__pydantic_complete__ is False
    del _EmptyNsLocal, _CreateLocalInt

    # 3. NewType wrapping int | None stays nullable in Pydantic and accepts None
    _NtOptInt = NewType('_Final7NtOptInt', int | None)

    class _GoodNtOpt(SQLModelBase):
        x: Annotated[_NtOptInt, Field(ge=1)] = _NtOptInt(None)

    assert _GoodNtOpt(x=_NtOptInt(None)).x is None
    assert _GoodNtOpt(x=_NtOptInt(5)).x == 5
    with pytest.raises(ValidationError):
        _GoodNtOpt(x=_NtOptInt(0))

    # 4. 2-level partial=True from Strict + multi-member union with alias
    class _MultiAliasBase(SQLModelBase):
        s: Annotated[int | None, PydanticField(strict=True)] = None
        u: bool | Annotated[int, Field(ge=10)] = Field(alias='v')

    class _MultiAliasPatch1(_MultiAliasBase, partial=True):
        pass

    class _MultiAliasPatch2(_MultiAliasPatch1, partial=True):
        pass

    assert _MultiAliasPatch1().u is Unset
    assert _MultiAliasPatch2().s is Unset
    assert _MultiAliasPatch1(v=True).u is True
    assert _MultiAliasPatch1(v=10).u == 10
    with pytest.raises(ValidationError):
        _MultiAliasPatch1(v=5)

    # 5. FieldInfo carrying a BeforeValidator inside Annotated on T | None is expanded and rejected
    fi_with_bv = pydantic.fields.FieldInfo.from_annotation(Annotated[str, BeforeValidator(lambda v: v)])
    with pytest.raises(TypeError):
        class _BadFiWithBv(SQLModelBase):
            x: list[Annotated[str | None, fi_with_bv, Field(min_length=1)]]


def test_final7_b1_final_wrapper_in_nested_and_alias_rejected() -> None:
    """B1: Pydantic unwraps Final[T] in nested positions and aliases; _union_level_constraints and _resolve must unwrap Final too."""
    # 1. Nested Final[bool | int] with constraint (typing.Final & typing_extensions.Final)
    with pytest.raises(TypeError):
        class _BadNestedFinal(SQLModelBase):
            x: list[Annotated[Final[bool | int], Field(ge=10)]]  # pyright: ignore[reportInvalidTypeForm]

    with pytest.raises(TypeError):
        class _BadNestedTeFinal(SQLModelBase):
            x: list[Annotated[te.Final[bool | int], Field(ge=10)]]  # pyright: ignore[reportInvalidTypeForm]

    # 2. Type alias whose value is Final[bool | int] with outer constraint
    with pytest.raises(TypeError):
        class _BadAliasFinal(SQLModelBase):
            x: Annotated[_Final7FinalUnion, Field(ge=10)]

    # 3. Nested Final[str | None] behind BeforeValidator + constraint (runtime bare TypeError on None)
    with pytest.raises(TypeError):
        class _BadNestedFinalValidator(SQLModelBase):
            x: list[Annotated[Final[str | None], BeforeValidator(lambda v: v), Field(min_length=1)]]  # pyright: ignore[reportInvalidTypeForm]

    # 4. Valid guard: nested Final[int | None] with constraint in front stays allowed
    class _GoodNestedFinalOpt(SQLModelBase):
        x: list[Annotated[Final[int | None], Field(ge=1)]]  # pyright: ignore[reportInvalidTypeForm]

    assert _GoodNestedFinalOpt(x=[None, 2]).x == [None, 2]
    with pytest.raises(ValidationError):
        _GoodNestedFinalOpt(x=[0])


def test_final7_b2_lazy_attribute_and_type_error_in_non_schema_positions() -> None:
    """B2: lazy PEP 695/696 aliases and TypeVars raising AttributeError (e.g. TYPE_CHECKING submodule) or TypeError in non-schema positions must not crash SQLModelBase."""
    T = TypeVar('T')

    class _Opaque(Generic[T]):
        @classmethod
        def __get_pydantic_core_schema__(cls, source: Any, handler: GetCoreSchemaHandler) -> core_schema.CoreSchema:
            return core_schema.any_schema()

    class _BmNonSchema(BaseModel):
        cb_attr: Callable[..., _Final7LazyAttr]
        op_attr: _Opaque[_Final7LazyAttr]
        cb_str_attr: Callable[..., _Final7LazyStrAttr]
        cb_tv_attr: Callable[..., _Final7AttrBoundTV]
        cb_bound: _Final7LazyBound
        cb_type_err: Callable[..., _Final7LazyTypeErr]
        cb_non_type_union: Callable[..., _Final7LazyNonTypeUnion]

    assert _BmNonSchema.__pydantic_complete__ is True

    class _SmNonSchema(SQLModelBase):
        cb_attr: Callable[..., _Final7LazyAttr]
        op_attr: _Opaque[_Final7LazyAttr]
        cb_str_attr: Callable[..., _Final7LazyStrAttr]
        cb_tv_attr: Callable[..., _Final7AttrBoundTV]
        cb_bound: _Final7LazyBound
        cb_type_err: Callable[..., _Final7LazyTypeErr]
        cb_non_type_union: Callable[..., _Final7LazyNonTypeUnion]

    assert _SmNonSchema.__pydantic_complete__ is True
    inst = _SmNonSchema(
        cb_attr=lambda: None,
        op_attr='ok',
        cb_str_attr=lambda: None,
        cb_tv_attr=lambda: None,
        cb_bound=lambda x: x,
        cb_type_err=lambda: None,
        cb_non_type_union=lambda: None,
    )
    assert inst.op_attr == 'ok'


# ==================== Pair9: supplemental guards & B1-B4 repros ====================


type _Pair9DefUnion = Annotated[bool | int, Field(default=1)]
type _Pair9DefNull = Annotated[int | None, Field(default=None)]
type _Pair9DefFactory = Annotated[bool | int, Field(default_factory=lambda: 1)]


class _Pair9Opaque:
    pass


type _Pair9OpaqueUnion = _Pair9Opaque | int
type _Pair9OpaqueNull = _Pair9Opaque | None
_Pair9NTDef = NewType('_Pair9NTDef', Annotated[bool | int, Field(default=1)])  # pyright: ignore[reportGeneralTypeIssues]  # NewType over Annotated is valid at runtime and handled by Pydantic
_Pair9OpaqueNT = NewType('_Pair9OpaqueNT', _Pair9Opaque | int)  # pyright: ignore[reportGeneralTypeIssues]  # NewType over Union is valid at runtime and handled by Pydantic


def test_pair9_supplemental_guards() -> None:
    """Supplemental guards: M4/M5/M6 mutation kills, Json[...], built-in union-coercion types, TypedDict/NamedTuple/dict-key, CopyHook."""
    # 1. Kills M4: _apply_single_annotation passes False so UnsupportedFieldAttributeWarning is not duplicated
    with warnings.catch_warnings(record=True) as plain_warns:
        warnings.simplefilter('always')

        class _PlainWarnModel(BaseModel):
            x: list[Annotated[int, PydanticField(default=1)]]

    with warnings.catch_warnings(record=True) as ext_warns:
        warnings.simplefilter('always')

        class _ExtWarnModel(SQLModelBase):
            x: list[Annotated[int, PydanticField(default=1)]]

    assert len(plain_warns) == 1
    assert len(ext_warns) == 1
    assert _PlainWarnModel(x=[2]).x == [2]
    assert _ExtWarnModel(x=[2]).x == [2]

    # 2. Kills M5: import-time guard fails loudly with ImportError if a recorded GenerateSchema method is missing
    import sqlmodel_ext as _pkg

    assert _pkg.__file__ is not None
    pkg_parent = str(pathlib.Path(_pkg.__file__).resolve().parent.parent)
    env = {**os.environ, 'PYTHONPATH': pkg_parent}
    probe_m5 = subprocess.run(
        [
            sys.executable,
            '-c',
            (
                'from pydantic._internal._generate_schema import GenerateSchema\n'
                'delattr(GenerateSchema, "_apply_single_annotation")\n'
                'import sqlmodel_ext.base\n'
            ),
        ],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert probe_m5.returncode != 0
    assert 'ImportError' in probe_m5.stderr
    assert '_apply_single_annotation' in probe_m5.stderr

    # 3. Kills M6: importing sqlmodel_ext under -W error emits no GenerateSchema subclassing UserWarning
    probe_m6 = subprocess.run(
        [sys.executable, '-W', 'error', '-c', 'import sqlmodel_ext'],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert probe_m6.returncode == 0, probe_m6.stderr

    # 4. Json[...] wrapping union/nullable with outer constraint rejected; Json[int] allowed
    with pytest.raises(TypeError, match='attaches the constraint'):
        class _BadJsonUnion(SQLModelBase):
            x: Annotated[Json[bool | int], Field(ge=10)]

    with pytest.raises(TypeError, match='attaches the constraint'):
        class _BadJsonNull(SQLModelBase):
            x: Annotated[Json[int | None], Field(ge=1)]

    class _GoodJsonInt(SQLModelBase):
        x: Annotated[Json[int], Field(ge=1)]

    assert _GoodJsonInt(x='5').x == 5

    # 5. Built-in Pydantic types that internally use union schemas for coercion stay allowed
    class _GoodBuiltins(SQLModelBase):
        size: Annotated[ByteSize, Field(ge=1024)]
        secret: Annotated[SecretStr, Field(min_length=1)]
        path: Annotated[pathlib.Path, PydanticField(strict=True)]

    built = _GoodBuiltins(size=ByteSize(2048), secret=SecretStr('abc'), path=pathlib.Path('.'))
    assert int(built.size) == 2048

    # 6. Annotated[Unset | None, Field(ge=1)] rejected; Unset | Annotated[int | None, Field(ge=1)] allowed
    with pytest.raises(TypeError, match='attaches the constraint'):
        class _BadUnsetNone(SQLModelBase):
            x: Annotated[Unset | None, Field(ge=1)] = Unset

    class _GoodUnsetOpt(SQLModelBase):
        x: Unset | Annotated[int | None, Field(ge=1)] = Unset

    assert _GoodUnsetOpt().x is Unset
    assert _GoodUnsetOpt(x=None).x is None
    assert _GoodUnsetOpt(x=3).x == 3

    # 7. TypedDict / NamedTuple / dict key with union constraint rejected; ConfigDict str_min_length allowed
    class _BadTD(TypedDict):
        y: Annotated[bool | int, Field(ge=10)]

    class _BadNT(NamedTuple):
        y: Annotated[bool | int, Field(ge=10)]

    with pytest.raises(TypeError, match='attaches the constraint'):
        class _BadWithTD(SQLModelBase):
            x: _BadTD

    with pytest.raises(TypeError, match='attaches the constraint'):
        class _BadWithNT(SQLModelBase):
            x: _BadNT

    with pytest.raises(TypeError, match='attaches the constraint'):
        class _BadDictKey(SQLModelBase):
            x: dict[Annotated[bool | int, Field(ge=10)], str]

    class _GoodConfigStrMin(SQLModelBase):
        model_config = SQLModelExtConfig(str_min_length=1)
        x: str | int

    assert _GoodConfigStrMin(x=5).x == 5

    # 8. CopyHook returning handler(source).copy(): nullable stays allowed, BeforeValidator(nullable) rejected
    class _CopyHook:
        def __get_pydantic_core_schema__(self, source: Any, handler: GetCoreSchemaHandler) -> core_schema.CoreSchema:
            return handler(source).copy()

    class _GoodCopyNull(SQLModelBase):
        x: Annotated[int | None, _CopyHook(), Field(ge=1)] = None

    assert _GoodCopyNull(x=None).x is None

    with pytest.raises(TypeError, match='attaches the constraint'):
        class _BadCopyBeforeNull(SQLModelBase):
            x: Annotated[int | None, BeforeValidator(lambda v: v), _CopyHook(), Field(ge=1)] = None


def test_pair9_b1_default_wrapper_in_alias_and_newtype_rejected() -> None:
    """B1: _annotated_schema wraps Field(default=...) in a 'default' CoreSchema outside _apply_single_annotation; constraints applied from outside must still be rejected."""
    with pytest.raises(TypeError, match='attaches the constraint'):
        class _BadDefUnion(SQLModelBase):
            x: Annotated[_Pair9DefUnion, Field(ge=10)]

    with pytest.raises(TypeError, match='attaches the constraint'):
        class _BadDefNull(SQLModelBase):
            x: Annotated[_Pair9DefNull, Field(ge=1)]

    with pytest.raises(TypeError, match='attaches the constraint'):
        class _BadDefFactory(SQLModelBase):
            x: Annotated[_Pair9DefFactory, Field(ge=10)]

    with pytest.raises(TypeError, match='attaches the constraint'):
        class _BadNTDef(SQLModelBase):
            x: Annotated[_Pair9NTDef, Field(ge=10)]  # pyright: ignore[reportInvalidTypeForm]  # runtime NewType over Annotated


def test_pair9_b2_hook_nullable_wrapper_and_generate_schema_rejected() -> None:
    """B2: hooks returning nullable(wrapped_union) or calling handler.generate_schema(source) must not evade union derivation tracking."""
    class _NullableWrap:
        def __get_pydantic_core_schema__(self, source: Any, handler: GetCoreSchemaHandler) -> core_schema.CoreSchema:
            return core_schema.nullable_schema(core_schema.no_info_before_validator_function(lambda v: v, handler(source)))

    with pytest.raises(TypeError, match='attaches the constraint'):
        class _BadNullableWrap(SQLModelBase):
            x: Annotated[bool | int, _NullableWrap(), Field(ge=10)]

    class _GenSchemaWrap:
        def __get_pydantic_core_schema__(self, source: Any, handler: GetCoreSchemaHandler) -> core_schema.CoreSchema:
            return core_schema.no_info_before_validator_function(lambda v: v, handler.generate_schema(source))

    with pytest.raises(TypeError, match='attaches the constraint'):
        class _BadGenSchemaAlias(SQLModelBase):
            x: Annotated[_BoolOrIntAlias, _GenSchemaWrap(), Field(ge=10)]


def test_pair9_b3_plain_validator_on_aliased_or_newtype_opaque_union_rejected() -> None:
    """B3: PlainValidator over an ungeneratable union behind TypeAliasType or NewType must still be rejected when followed by a constraint."""
    with pytest.raises(TypeError, match='attaches the constraint'):
        class _BadOpaqueNullAlias(SQLModelBase):
            x: Annotated[_Pair9OpaqueNull, PlainValidator(lambda v: None), Field(ge=1)]

    with pytest.raises(TypeError, match='attaches the constraint'):
        class _BadOpaqueUnionAlias(SQLModelBase):
            x: Annotated[_Pair9OpaqueUnion, PlainValidator(lambda v: 1), Field(ge=1)]

    with pytest.raises(TypeError, match='attaches the constraint'):
        class _BadOpaqueNT(SQLModelBase):
            x: Annotated[_Pair9OpaqueNT, PlainValidator(lambda v: 1), Field(ge=1)]  # pyright: ignore[reportInvalidTypeForm]  # runtime NewType over Union


def test_pair9_b4_field_discriminator_passed_to_recorder() -> None:
    """B4: field_info.discriminator must be applied during _ConstraintRecorder generation so valid BaseModel hooks expecting tagged-union do not crash."""
    class _ExpectTagged:
        def __get_pydantic_core_schema__(self, source: Any, handler: GetCoreSchemaHandler) -> core_schema.CoreSchema:
            s = handler(source)
            if s['type'] != 'tagged-union':
                raise RuntimeError(f"Expected tagged-union, got {s['type']}")
            return s

    class _PlainAnnotatedDisc(BaseModel):
        x: Annotated[_Cat | _Dog, Field(discriminator='kind'), _ExpectTagged()]

    class _PlainRhsDisc(BaseModel):
        x: Annotated[_Cat | _Dog, _ExpectTagged()] = Field(discriminator='kind')

    assert _PlainAnnotatedDisc.__pydantic_complete__ is True
    assert _PlainRhsDisc.__pydantic_complete__ is True

    class _ExtAnnotatedDisc(SQLModelBase):
        x: Annotated[_Cat | _Dog, Field(discriminator='kind'), _ExpectTagged()]

    class _ExtRhsDisc(SQLModelBase):
        x: Annotated[_Cat | _Dog, _ExpectTagged()] = Field(discriminator='kind')

    assert _ExtAnnotatedDisc.__pydantic_complete__ is True
    assert _ExtRhsDisc.__pydantic_complete__ is True
    assert isinstance(_ExtAnnotatedDisc(x={'kind': 'cat'}).x, _Cat)
    assert isinstance(_ExtRhsDisc(x={'kind': 'dog'}).x, _Dog)


# ==================== Pair9 Round 2: supplemental guards & R2-B1/R2-B2 repros ====================


type _Pair9R2Id[T] = T
type _Pair9R2FinalOpaqueNull = Final[_Pair9Opaque | None]  # pyright: ignore[reportInvalidTypeForm]  # Pydantic unwraps Final inside TypeAliasType
_Pair9R2OpaqueTV = TypeVar('_Pair9R2OpaqueTV', _Pair9Opaque, int)


def test_pair9_r2_supplemental_guards() -> None:
    """Pair9 R2 guards: @field_serializer return type & rebuild, @field_validator(before) on nullable, DeepCopyHook on wrapped/union, NullableBeforeHook on nullable, reordered generate_schema."""
    # 1. @field_serializer returning union-constrained type rejected; valid forward-ref return type rebuilds cleanly
    with pytest.raises(TypeError, match='attaches the constraint'):
        class _BadSerRet(SQLModelBase):
            x: int

            @field_serializer('x')
            def ser_x(self, v: int) -> Annotated[bool | int, Field(ge=10)]:
                return v

    class _SerFwdModel(SQLModelBase):
        x: int

        @field_serializer('x')
        def ser_x(self, v: int) -> '_SerFwdRet':
            return _SerFwdRet(a=v)

    class _SerFwdRet(SQLModelBase):
        a: int

    _ = _SerFwdModel.model_rebuild()
    assert _SerFwdModel(x=2).model_dump() == {'x': {'a': 2}}

    # 2. @field_validator(mode='before') runs outside field metadata, so Annotated[int | None, Field(ge=1)] stays allowed
    class _GoodFieldValOpt(SQLModelBase):
        x: Annotated[int | None, Field(ge=1)] = None

        @field_validator('x', mode='before')
        @classmethod
        def v_x(cls, v: Any) -> Any:
            return v

    assert _GoodFieldValOpt(x=None).x is None
    assert _GoodFieldValOpt(x=3).x == 3

    # 3. Guards against over-weakening R2-B1 fix: DeepCopyHook on wrapped nullable / union & NullableBeforeHook on nullable stay rejected
    class _DeepCopyHook:
        def __get_pydantic_core_schema__(self, source: Any, handler: GetCoreSchemaHandler) -> core_schema.CoreSchema:
            return copy.deepcopy(handler(source))

    with pytest.raises(TypeError, match='attaches the constraint'):
        class _BadBeforeDeepCopy(SQLModelBase):
            x: Annotated[int | None, BeforeValidator(lambda v: v), _DeepCopyHook(), Field(ge=1)] = None

    with pytest.raises(TypeError, match='attaches the constraint'):
        class _BadUnionDeepCopy(SQLModelBase):
            x: Annotated[bool | int, _DeepCopyHook(), Field(ge=10)]

    class _NullableBeforeHook:
        def __get_pydantic_core_schema__(self, source: Any, handler: GetCoreSchemaHandler) -> core_schema.CoreSchema:
            return core_schema.nullable_schema(
                core_schema.no_info_before_validator_function(lambda v: None if v == '' else v, handler(source)),
            )

    with pytest.raises(TypeError, match='attaches the constraint'):
        class _BadNullableBeforeOpt(SQLModelBase):
            x: Annotated[int | None, _NullableBeforeHook(), Field(ge=1)] = None

    # 4. Hook calling handler.generate_schema with equivalent reordered union still rejected
    class _ReorderGenHook:
        def __get_pydantic_core_schema__(self, source: Any, handler: GetCoreSchemaHandler) -> core_schema.CoreSchema:
            return core_schema.no_info_before_validator_function(lambda v: v, handler.generate_schema(int | bool))

    with pytest.raises(TypeError, match='attaches the constraint'):
        class _BadReorderGen(SQLModelBase):
            x: Annotated[bool | int, _ReorderGenHook(), Field(ge=10)]


def test_pair9_r2_b1_nullable_hook_non_union_inner_not_false_positive() -> None:
    """R2-B1: hooks returning nullable(<non-union leaf>) (deepcopy, immutable inner copy, fresh int_schema) let Pydantic push ge onto int and must not false-positive."""
    class _DeepCopyHook:
        def __get_pydantic_core_schema__(self, source: Any, handler: GetCoreSchemaHandler) -> core_schema.CoreSchema:
            return copy.deepcopy(handler(source))

    class _RewrapNullable:
        def __get_pydantic_core_schema__(self, source: Any, handler: GetCoreSchemaHandler) -> core_schema.CoreSchema:
            s = handler(source)
            assert s['type'] == 'nullable'
            return core_schema.nullable_schema({**s['schema'], 'metadata': {'tag': 1}})  # pyright: ignore[reportArgumentType]  # dict spread over CoreSchema keeps valid schema shape

    class _FreshNullableInt:
        def __get_pydantic_core_schema__(self, source: Any, handler: GetCoreSchemaHandler) -> core_schema.CoreSchema:
            return core_schema.nullable_schema(core_schema.int_schema())

    class _GoodDeepCopyOpt(SQLModelBase):
        x: Annotated[int | None, _DeepCopyHook(), Field(ge=1)] = None

    class _GoodRewrapOpt(SQLModelBase):
        x: Annotated[int | None, _RewrapNullable(), Field(ge=1)] = None

    class _GoodFreshOpt(SQLModelBase):
        x: Annotated[int | None, _FreshNullableInt(), Field(ge=1)] = None

    for cls in (_GoodDeepCopyOpt, _GoodRewrapOpt, _GoodFreshOpt):
        assert cls(x=None).x is None
        assert cls(x=5).x == 5
        with pytest.raises(ValidationError):
            _ = cls(x=0)


def test_pair9_r2_b2_plain_validator_generic_alias_final_typevar_opaque_union_rejected() -> None:
    """R2-B2: PlainValidator over an ungeneratable union behind generic TypeAliasType, Final alias, or constrained TypeVar must be rejected."""
    with pytest.raises(TypeError, match='attaches the constraint'):
        class _BadGenericIdOpaque(SQLModelBase):
            x: Annotated[_Pair9R2Id[_Pair9Opaque | None], PlainValidator(lambda v: None), Field(ge=1)]

    with pytest.raises(TypeError, match='attaches the constraint'):
        class _BadFinalOpaqueNull(SQLModelBase):
            x: Annotated[_Pair9R2FinalOpaqueNull, PlainValidator(lambda v: None), Field(ge=1)]

    with pytest.raises(TypeError, match='attaches the constraint'):
        class _BadTypeVarOpaque(SQLModelBase):
            x: Annotated[_Pair9R2OpaqueTV, PlainValidator(lambda v: 1), Field(ge=1)]  # pyright: ignore[reportGeneralTypeIssues]  # standalone constrained TypeVar handled by Pydantic


# ==================== Pair9 Round 3: supplemental guards (R3-M3) & R3-B1/R3-B2 repros ====================


type _Pair9R3StrOpaqueNull = '_Pair9Opaque | None'


class _Pair9R3CountingNoCall:
    calls: int = 0

    def __get_pydantic_core_schema__(self, source: Any, handler: GetCoreSchemaHandler) -> core_schema.CoreSchema:
        _Pair9R3CountingNoCall.calls += 1
        return core_schema.no_info_plain_validator_function(lambda v: v)


type _Pair9R3RecValid = Annotated[_Pair9R3RecValid, _Pair9R3CountingNoCall()]


def test_pair9_r3_supplemental_guards() -> None:
    """Pair9 R3 guards: kills R3-M3 (model_type_stack & field_name_stack in _generates_union), non-union arbitrary types & string alias under PlainValidator."""
    # 1. Kills R3-M3 (model_type_stack): Self | Opaque under PlainValidator + ge=1
    with pytest.raises(TypeError, match='attaches the constraint'):
        class _BadSelfOpaque(SQLModelBase):
            x: Annotated[Self | _Pair9Opaque, PlainValidator(lambda v: 1), Field(ge=1)]

    # 2. Kills R3-M3 (field_name_stack): hook reading handler.field_name inside union with Opaque under PlainValidator + ge=1
    class _NeedsFieldName:
        @classmethod
        def __get_pydantic_core_schema__(cls, source: Any, handler: GetCoreSchemaHandler) -> core_schema.CoreSchema:
            if handler.field_name != 'target_field':
                raise RuntimeError(f'bad field_name: {handler.field_name!r}')
            return core_schema.union_schema([core_schema.int_schema(), core_schema.str_schema()])

    with pytest.raises(TypeError, match='attaches the constraint'):
        class _BadFieldNameOpaque(SQLModelBase):
            target_field: Annotated[_NeedsFieldName | _Pair9Opaque, PlainValidator(lambda v: 1), Field(ge=1)]

    # 3. _generates_union non-FP guards (non-union arbitrary type, list containing arbitrary union) & string-valued alias FN guard
    class _GoodPlainArb(SQLModelBase):
        x: Annotated[_Pair9Opaque, PlainValidator(lambda v: 1), Field(ge=1)]
        y: Annotated[list[_Pair9Opaque | int], PlainValidator(lambda v: [1]), Field(min_length=1)]

    assert _GoodPlainArb(x='a', y='b').x == 1

    with pytest.raises(TypeError, match='attaches the constraint'):
        class _BadStrOpaqueNull(SQLModelBase):
            x: Annotated[_Pair9R3StrOpaqueNull, PlainValidator(lambda v: None), Field(ge=1)]


def test_pair9_r3_b1_no_unbounded_probe_recursion_on_recursive_hook() -> None:
    """R3-B1: recursive alias with a no-call hook must not trigger unbounded _generates_union recursion (~80 nested probes until RecursionError)."""
    _Pair9R3CountingNoCall.calls = 0

    class _ValidRecHook(SQLModelBase):
        x: _Pair9R3RecValid

    assert _ValidRecHook.__pydantic_complete__ is True
    assert _Pair9R3CountingNoCall.calls <= 4


def test_pair9_r3_b2_nullable_before_copied_or_rebuilt_union_rejected() -> None:
    """R3-B2: below outer nullable, a wrapper around a deep-copied or freshly constructed union must still be rejected."""
    class _NullableWrap:
        def __get_pydantic_core_schema__(self, source: Any, handler: GetCoreSchemaHandler) -> core_schema.CoreSchema:
            return core_schema.nullable_schema(
                core_schema.no_info_before_validator_function(lambda v: v, handler(source)),
            )

    class _DeepCopyHook:
        def __get_pydantic_core_schema__(self, source: Any, handler: GetCoreSchemaHandler) -> core_schema.CoreSchema:
            return copy.deepcopy(handler(source))

    with pytest.raises(TypeError, match='attaches the constraint'):
        class _BadNullableDeepCopyUnion(SQLModelBase):
            x: Annotated[bool | int, _NullableWrap(), _DeepCopyHook(), Field(ge=10)]

    class _RebuildNullableBefore:
        def __get_pydantic_core_schema__(self, source: Any, handler: GetCoreSchemaHandler) -> core_schema.CoreSchema:
            return core_schema.nullable_schema(
                core_schema.no_info_before_validator_function(
                    lambda v: v,
                    core_schema.union_schema([core_schema.bool_schema(), core_schema.int_schema()]),
                ),
            )

    with pytest.raises(TypeError, match='attaches the constraint'):
        class _BadRebuiltNullableBefore(SQLModelBase):
            x: Annotated[bool | int, _RebuildNullableBefore(), Field(ge=10)]


# ==================== Pair9 Round 4: supplemental guards (R4-M1/M2/M3) & R4-B1/R4-B2 repros ====================


class _Pair9R4AlwaysFail:
    @classmethod
    def __get_pydantic_core_schema__(cls, source: Any, handler: GetCoreSchemaHandler) -> core_schema.CoreSchema:
        raise PydanticSchemaGenerationError('always fails')


type _Pair9R4RecAF = Annotated[_Pair9R4RecAF | _Pair9R4AlwaysFail, PlainValidator(lambda v: 1)]  # pyright: ignore[reportGeneralTypeIssues]  # recursive PEP 695 union alias handled by Pydantic


class _Pair9R4NeedsFieldName:
    @classmethod
    def __get_pydantic_core_schema__(cls, source: Any, handler: GetCoreSchemaHandler) -> core_schema.CoreSchema:
        if handler.field_name != 'target_field':
            raise RuntimeError(f'bad field_name: {handler.field_name!r}')
        return core_schema.union_schema([core_schema.int_schema(), core_schema.str_schema()])


type _Pair9R4FieldNameAlias = _Pair9R4NeedsFieldName | _Pair9Opaque
type _Pair9R4SelfAlias = Self | _Pair9Opaque  # pyright: ignore[reportGeneralTypeIssues]  # Self in alias resolved inside model context


def test_pair9_r4_supplemental_guards() -> None:
    """Pair9 R4 guards: kills R4-M1 (lazy probe / N1 zero-warning), R4-M2 (_probing under constraint), R4-M3 (direct union fallback)."""
    # 1. Kills R4-M1: field without constraints never probes (0 warnings on non-type instance, exactly 2 hook calls on recursive alias)
    _non_type = object()
    with warnings.catch_warnings(record=True) as ext_warns:
        warnings.simplefilter('always')

        class _NoConstraintObj(SQLModelBase):
            x: Annotated[_non_type, PlainValidator(lambda v: 1)]  # pyright: ignore[reportInvalidTypeForm]  # runtime arbitrary non-type with PlainValidator

    assert len(ext_warns) == 0
    assert _NoConstraintObj(x='a').x == 1

    _Pair9R3CountingNoCall.calls = 0

    class _NoConstraintRec(SQLModelBase):
        x: _Pair9R3RecValid

    assert _NoConstraintRec.__pydantic_complete__ is True
    assert _Pair9R3CountingNoCall.calls == 2

    # 2. Kills R4-M2: constrained recursive no-call hook triggers lazy probe, and _probing stops recursion at <= 4 calls
    _Pair9R3CountingNoCall.calls = 0

    class _ConstrainedRec(SQLModelBase):
        x: Annotated[_Pair9R3RecValid, Field(ge=1)]

    assert _ConstrainedRec.__pydantic_complete__ is True
    assert _Pair9R3CountingNoCall.calls <= 4

    # 3. Kills R4-M3: probe failure on AlwaysFail falls back to direct-union check and rejects
    with pytest.raises(TypeError, match='attaches the constraint'):
        class _BadRecAF(SQLModelBase):
            x: Annotated[_Pair9R4RecAF, Field(ge=1)]


def test_pair9_r4_b1_lazy_generates_union_preserves_model_and_field_stacks() -> None:
    """R4-B1: lazy _generates_union runs after _common_field_schema exits, so model_type_stack and field_name_stack must be captured at recording time."""
    with pytest.raises(TypeError, match='attaches the constraint'):
        class _BadFieldNameAlias(SQLModelBase):
            target_field: Annotated[_Pair9R4FieldNameAlias, PlainValidator(lambda v: 1), Field(ge=1)]

    with pytest.raises(TypeError, match='attaches the constraint'):
        class _BadSelfAlias(SQLModelBase):
            x: Annotated[_Pair9R4SelfAlias, PlainValidator(lambda v: 1), Field(ge=1)]


def test_pair9_r4_b2_nullable_bytesize_hook_not_false_positive() -> None:
    """R4-B2: below outer nullable, ByteSize's internal coercion union must not cause DeepCopyHook or nullable(ByteSize) hooks to false-positive."""
    class _DeepCopyHook:
        def __get_pydantic_core_schema__(self, source: Any, handler: GetCoreSchemaHandler) -> core_schema.CoreSchema:
            return copy.deepcopy(handler(source))

    class _NullableByteSizeHook:
        def __get_pydantic_core_schema__(self, source: Any, handler: GetCoreSchemaHandler) -> core_schema.CoreSchema:
            return core_schema.nullable_schema(handler.generate_schema(ByteSize))

    class _GoodDeepCopyByteSize(SQLModelBase):
        x: Annotated[ByteSize | None, _DeepCopyHook(), Field(ge=1024)] = None

    class _GoodNullableByteSize(SQLModelBase):
        x: Annotated[ByteSize | None, _NullableByteSizeHook(), Field(ge=1024)] = None

    for cls in (_GoodDeepCopyByteSize, _GoodNullableByteSize):
        assert cls(x=None).x is None
        val = cls(x='2KB').x
        assert val is not None and int(val) == 2000
        with pytest.raises(ValidationError):
            _ = cls(x='512B')


def test_pair9_r5_nested_context_and_nullable_non_null_guards() -> None:
    """Pair9 R5 guards: kills R5-M3 (innermost model ns push) & R5-M4 (innermost config_wrapper), plus definition-ref and double-nullable non_null guards."""
    # 1. Cross-module nested defer_build BaseModel: kills R5-M3 (inner module ns) and R5-M4 (inner model_config)
    mod_name = '_uc_pair9_r5_inner_mod'
    mod = types.ModuleType(mod_name)
    exec(
        """
from typing import Annotated, TypeVar
from pydantic import BaseModel, ConfigDict, Field, PlainValidator
from pydantic_core import core_schema

class _InnerOpaque:
    pass

_InnerBoundTV = TypeVar('_InnerBoundTV', bound='_InnerOpaque | None')

class _InnerNeedsConfig:
    @classmethod
    def __get_pydantic_core_schema__(cls, source, handler):
        if handler._generate_schema._config_wrapper.regex_engine != 'python-re':
            raise RuntimeError('wrong config')
        return core_schema.int_schema()

type _InnerConfigUnion = _InnerNeedsConfig | _InnerOpaque

class InnerNsModel(BaseModel):
    model_config = ConfigDict(defer_build=True)
    a: Annotated[_InnerBoundTV, PlainValidator(lambda v: None), Field(ge=1)]

class InnerConfigModel(BaseModel):
    model_config = ConfigDict(defer_build=True, regex_engine='python-re')
    a: Annotated[_InnerConfigUnion, PlainValidator(lambda v: 1), Field(ge=1)]
""",
        mod.__dict__,
    )
    sys.modules[mod_name] = mod
    try:
        inner_ns: Any = mod.InnerNsModel
        inner_cfg: Any = mod.InnerConfigModel

        with pytest.raises(TypeError, match='attaches the constraint'):
            _ = create_model('_BadOuterNs', __base__=SQLModelBase, x=(inner_ns, ...))

        with pytest.raises(TypeError, match='attaches the constraint'):
            _ = create_model('_BadOuterCfg', __base__=SQLModelBase, x=(inner_cfg, ...))
    finally:
        _ = sys.modules.pop(mod_name, None)

    # 2. definition-ref, double nullable, and nullable wrapping inner schema of T | None vs A | B | None
    class _DeepCopyHook:
        def __get_pydantic_core_schema__(self, source: Any, handler: GetCoreSchemaHandler) -> core_schema.CoreSchema:
            return copy.deepcopy(handler(source))

    class _NullableBeforeHook:
        def __get_pydantic_core_schema__(self, source: Any, handler: GetCoreSchemaHandler) -> core_schema.CoreSchema:
            return core_schema.nullable_schema(
                core_schema.no_info_before_validator_function(lambda v: None if v == '' else v, handler(source)),
            )

    class _DoubleNullableBefore:
        def __get_pydantic_core_schema__(self, source: Any, handler: GetCoreSchemaHandler) -> core_schema.CoreSchema:
            return core_schema.nullable_schema(
                core_schema.nullable_schema(
                    core_schema.no_info_before_validator_function(lambda v: v, handler(source)),
                ),
            )

    class _NullableBeforeInner:
        def __get_pydantic_core_schema__(self, source: Any, handler: GetCoreSchemaHandler) -> core_schema.CoreSchema:
            s = handler(source)
            assert s['type'] == 'nullable'
            return core_schema.nullable_schema(
                core_schema.no_info_before_validator_function(lambda v: v, s['schema']),
            )

    with pytest.raises(TypeError, match='attaches the constraint'):
        class _BadNullAliasDeepCopy(SQLModelBase):
            x: Annotated[_NullableIntAlias, _DeepCopyHook(), Field(ge=1)]

    with pytest.raises(TypeError, match='attaches the constraint'):
        class _BadNullAliasBeforeDeepCopy(SQLModelBase):
            x: Annotated[_NullableIntAlias, _NullableBeforeHook(), _DeepCopyHook(), Field(ge=1)]

    with pytest.raises(TypeError, match='attaches the constraint'):
        class _BadDoubleNullable(SQLModelBase):
            x: Annotated[bool | int, _DoubleNullableBefore(), Field(ge=10)]

    class _GoodNullableBeforeInnerOpt(SQLModelBase):
        x: Annotated[int | None, _NullableBeforeInner(), Field(ge=1)] = None

    assert _GoodNullableBeforeInnerOpt(x=None).x is None
    assert _GoodNullableBeforeInnerOpt(x=5).x == 5

    with pytest.raises(TypeError, match='attaches the constraint'):
        class _BadNullableBeforeInnerMulti(SQLModelBase):
            x: Annotated[bool | int | None, _NullableBeforeInner(), Field(ge=10)] = None


# ==================== Final-review-8: supplemental guards & B1-B4 repros ====================


def test_final8_supplemental_guards() -> None:
    """Supplemental guards: all exported field_types, omitted_sentinel, Json[T|None], table metadata cleanliness, defer_build plain BaseModel."""
    import sqlmodel_ext.field_types as ft

    # 1. Every exported Annotated / TypeAliasType field type works bare, nullable, Unset, Unset | None, and partial=True
    checked_count = 0
    for attr_name in dir(ft):
        if attr_name.startswith('_'):
            continue
        alias_obj: Any = getattr(ft, attr_name)
        if not (typing.get_origin(alias_obj) is Annotated or isinstance(alias_obj, typing.TypeAliasType)):
            continue
        checked_count += 1
        variants: tuple[Any, ...] = (alias_obj, alias_obj | None, Unset | alias_obj, Unset | alias_obj | None)
        for variant in variants:
            base_cls = create_model(f'_F8FT_{attr_name}', __base__=SQLModelBase, x=(variant, ...))
            assert base_cls.__pydantic_complete__ is True
        bare_ann: Any = alias_obj
        bare_cls = create_model(f'_F8FTBase_{attr_name}', __base__=SQLModelBase, x=(bare_ann, ...))
        partial_cls = type(f'_F8FTPartial_{attr_name}', (bare_cls,), {}, partial=True)
        assert partial_cls.__pydantic_complete__ is True
    assert checked_count >= 80

    # 2. omitted_sentinel=True + partial=True allowed; union-level Unset constraint still rejected
    class _OSBase(SQLModelBase):
        a: Annotated[int, Field(ge=1)]
        b: Annotated[str | None, Field(min_length=1)] = None

    class _OSPatch(_OSBase, partial=True):
        model_config = SQLModelExtConfig(omitted_sentinel=True)

    inst = _OSPatch.model_validate({'a': '__omitted__', 'b': None})
    assert inst.a is Unset
    assert inst.b is None

    with pytest.raises(TypeError, match='attaches the constraint'):
        class _OSBad(SQLModelBase):
            model_config = SQLModelExtConfig(omitted_sentinel=True)
            a: Annotated[Unset | int, Field(ge=1)] = Unset

    # 3. Json[int | None] + ge rejected (runtime TypeError on null); Json[int] | None + ge allowed
    with pytest.raises(TypeError, match='attaches the constraint'):
        class _BadJsonNullable(SQLModelBase):
            x: Annotated[Json[int | None], Field(ge=1)]

    class _GoodJsonNullable(SQLModelBase):
        x: Annotated[Json[int] | None, Field(ge=1)] = None

    assert _GoodJsonNullable(x=None).x is None
    assert _GoodJsonNullable.model_validate({'x': '5'}).x == 5

    # 4. Rejected table=True does not leak into SQLModel.metadata.tables; inherited multi-member union keeps both branches
    tables_before = set(SQLModel.metadata.tables.keys())
    with pytest.raises(TypeError, match='attaches the constraint'):
        class _F8BadTableNoLeak(SQLModelBase, table=True):
            id: int | None = Field(default=None, primary_key=True)
            x: Annotated[bool | int, Field(ge=1)] = Field(sa_type=JSON)
    assert set(SQLModel.metadata.tables.keys()) == tables_before

    class _MultiUnionBase(SQLModelBase):
        a: Str64 | int = Field(sa_type=JSON)

    class _F8MultiUnionInherited(_MultiUnionBase, table=True):
        id: int | None = Field(default=None, primary_key=True)

    assert _F8MultiUnionInherited.model_validate({'a': 'hello'}).a == 'hello'
    assert _F8MultiUnionInherited.model_validate({'a': 42}).a == 42

    # 5. Plain defer_build BaseModel referenced by valid SQLModelBase is not mutated to complete
    class _PlainDefer(BaseModel):
        model_config = {'defer_build': True}
        x: Annotated[int, Field(ge=1)]

    class _RefPlainDefer(SQLModelBase):
        p: _PlainDefer

    assert _RefPlainDefer.__pydantic_complete__ is True
    assert _PlainDefer.__pydantic_complete__ is False


def test_final8_b1_hook_definition_ref_and_default_union_or_nullable_rejected() -> None:
    """Final8 B1 repro: hook returning definition-ref or default over union/nullable must not be masked by derivation."""
    class _MakeNullableRefHook:
        def __get_pydantic_core_schema__(self, source: Any, handler: GetCoreSchemaHandler) -> core_schema.CoreSchema:
            return core_schema.nullable_schema(handler(source), ref='f8_b1_nullable_ref')

    class _MakeUnionRefHook:
        def __get_pydantic_core_schema__(self, source: Any, handler: GetCoreSchemaHandler) -> core_schema.CoreSchema:
            return core_schema.union_schema([core_schema.bool_schema(), handler(source)], ref='f8_b1_union_ref')

    class _MakeDefaultNullableHook:
        def __get_pydantic_core_schema__(self, source: Any, handler: GetCoreSchemaHandler) -> core_schema.CoreSchema:
            return core_schema.with_default_schema(core_schema.nullable_schema(handler(source)), default=None)

    class _MakeDefaultUnionHook:
        def __get_pydantic_core_schema__(self, source: Any, handler: GetCoreSchemaHandler) -> core_schema.CoreSchema:
            return core_schema.with_default_schema(
                core_schema.union_schema([core_schema.bool_schema(), handler(source)]),
                default=10,
            )

    with pytest.raises(TypeError, match='attaches the constraint'):
        class _BadNullableRef(SQLModelBase):
            x: Annotated[int, _MakeNullableRefHook(), Field(ge=10)]

    with pytest.raises(TypeError, match='attaches the constraint'):
        class _BadUnionRef(SQLModelBase):
            x: Annotated[int, _MakeUnionRefHook(), Field(ge=10)]

    with pytest.raises(TypeError, match='attaches the constraint'):
        class _BadDefaultNullable(SQLModelBase):
            x: Annotated[int, _MakeDefaultNullableHook(), Field(ge=10)]

    with pytest.raises(TypeError, match='attaches the constraint'):
        class _BadDefaultUnion(SQLModelBase):
            x: Annotated[int, _MakeDefaultUnionHook(), Field(ge=10)]


def test_final8_b2_traced_handler_filters_by_source_and_isolates_calls() -> None:
    """Final8 B2 repro: handler(other_type) must be filtered by source and isolated across repeated calls."""
    # Direction A: Q3 consistency -- calling handler(str) on str | int must still be rejected
    class _CoerceViaHandler:
        def __get_pydantic_core_schema__(self, source: Any, handler: GetCoreSchemaHandler) -> core_schema.CoreSchema:
            return core_schema.no_info_after_validator_function(str, handler(str))

    with pytest.raises(TypeError, match='attaches the constraint'):
        class _BadCoerceHandler(SQLModelBase):
            x: Annotated[str | int, _CoerceViaHandler(), Field(max_length=5)]

    # Direction B: no false positive on pure int when an outer hook calls handler(bool | int) before handler(source)
    class _InspectThenSource:
        def __get_pydantic_core_schema__(self, source: Any, handler: GetCoreSchemaHandler) -> core_schema.CoreSchema:
            _ = handler(bool | int)
            return handler(source)

    class _GoodInspectThenInt(SQLModelBase):
        x: Annotated[int, BeforeValidator(lambda v: v), _InspectThenSource(), Field(ge=1)]

    assert _GoodInspectThenInt(x=5).x == 5


def test_final8_b3_probe_preserves_cross_module_type_alias_namespace() -> None:
    """Final8 B3 repro: _generates_union probe must keep cross-module TypeAliasType namespace for forward refs in NewType/TypeVar."""
    mod_name = '_uc_final8_b3_alias_mod'
    mod = types.ModuleType(mod_name)
    exec(
        """
from typing import Annotated, NewType, TypeVar
from pydantic import Field, PlainValidator

class _Opaque:
    pass

type _InnerNull = _Opaque | None
_NTNull = NewType('_NTNull', '_InnerNull')
type AliasNTNull = Annotated[_NTNull, PlainValidator(lambda v: v), Field(ge=1)]

_TVBound = TypeVar('_TVBound', bound='_Opaque | int')
type AliasTVBound = Annotated[_TVBound, PlainValidator(lambda v: v), Field(ge=1)]

_TVConstrained = TypeVar('_TVConstrained', '_Opaque', 'int')
type AliasTVConstrained = Annotated[_TVConstrained, PlainValidator(lambda v: v), Field(ge=1)]
""",
        mod.__dict__,
    )
    sys.modules[mod_name] = mod
    try:
        for alias_attr in ('AliasNTNull', 'AliasTVBound', 'AliasTVConstrained'):
            alias_obj: Any = getattr(mod, alias_attr)
            with pytest.raises(TypeError, match='attaches the constraint'):
                _ = create_model(f'_BadF8B3_{alias_attr}', __base__=SQLModelBase, x=(alias_obj, ...))
    finally:
        _ = sys.modules.pop(mod_name, None)


def test_final8_b4_nullable_wrapping_chain_jop_los_with_obtained_rejected() -> None:
    """Final8 B4 repro: wraps_obtained must detect obtained schema inside chain, json-or-python, and lax-or-strict."""
    class _NullableChainHook:
        def __get_pydantic_core_schema__(self, source: Any, handler: GetCoreSchemaHandler) -> core_schema.CoreSchema:
            inner = handler(source)
            return core_schema.nullable_schema(
                core_schema.chain_schema([
                    core_schema.no_info_before_validator_function(lambda v: None if v == 'none' else v, inner),
                ]),
            )

    class _NullableJopHook:
        def __get_pydantic_core_schema__(self, source: Any, handler: GetCoreSchemaHandler) -> core_schema.CoreSchema:
            inner = handler(source)
            wrapped = core_schema.no_info_before_validator_function(lambda v: None if v == 'none' else v, inner)
            return core_schema.nullable_schema(
                core_schema.json_or_python_schema(json_schema=wrapped, python_schema=wrapped),
            )

    class _NullableLosHook:
        def __get_pydantic_core_schema__(self, source: Any, handler: GetCoreSchemaHandler) -> core_schema.CoreSchema:
            inner = handler(source)
            wrapped = core_schema.no_info_before_validator_function(lambda v: None if v == 'none' else v, inner)
            return core_schema.nullable_schema(
                core_schema.lax_or_strict_schema(lax_schema=wrapped, strict_schema=wrapped),
            )

    with pytest.raises(TypeError, match='attaches the constraint'):
        class _BadNullableChain(SQLModelBase):
            x: Annotated[int | None, _NullableChainHook(), Field(ge=1)]

    with pytest.raises(TypeError, match='attaches the constraint'):
        class _BadNullableJop(SQLModelBase):
            x: Annotated[int | None, _NullableJopHook(), Field(ge=1)]

    with pytest.raises(TypeError, match='attaches the constraint'):
        class _BadNullableLos(SQLModelBase):
            x: Annotated[int | None, _NullableLosHook(), Field(ge=1)]


type _F8R2DefaultNullAlias = Annotated[int | None, Field(default=None)]


def test_final8_r2_guards() -> None:
    """Final8 R2 guards: B1 non-FP, B2 per-call slicing (same source) & equal-not-identical, B3 2-mod/rebuild/self-ref, B4 one-sided/non-wrapping, NB1."""
    # 1. B1 non-FP: default(int) and definition-ref(int) stay allowed
    class _DefaultIntHook:
        def __get_pydantic_core_schema__(self, source: Any, handler: GetCoreSchemaHandler) -> core_schema.CoreSchema:
            return core_schema.with_default_schema(handler(source), default=5)

    class _RefIntHook:
        def __get_pydantic_core_schema__(self, source: Any, handler: GetCoreSchemaHandler) -> core_schema.CoreSchema:
            return core_schema.int_schema(ref='f8_r2_ref_int_ok')

    class _GoodB1(SQLModelBase):
        a: Annotated[ByteSize, Field(ge=1)]
        b: Annotated[int, _DefaultIntHook(), Field(ge=1)]
        c: Annotated[int, _RefIntHook(), Field(ge=1)]

    assert _GoodB1.model_validate({'a': '1kb', 'b': 2, 'c': 3}).c == 3

    # 2. B2 per-call slicing kill: same source called twice, first inner returns union (discarded), second returns int (kept)
    class _FirstUnionThenInt:
        def __init__(self) -> None:
            self.calls = 0

        def __get_pydantic_core_schema__(self, source: Any, handler: GetCoreSchemaHandler) -> core_schema.CoreSchema:
            if handler is None or not hasattr(handler, 'generate_schema'):
                return core_schema.int_schema()
            self.calls += 1
            if self.calls % 2 == 1:
                return core_schema.union_schema([core_schema.bool_schema(), core_schema.int_schema()])
            return core_schema.int_schema()

    class _CallSameSourceTwiceKeepSecond:
        def __get_pydantic_core_schema__(self, source: Any, handler: GetCoreSchemaHandler) -> core_schema.CoreSchema:
            if not hasattr(handler, 'generate_schema'):
                return core_schema.int_schema()
            _ = handler(source)
            return handler(source)

    class _GoodSameSourceSlice(SQLModelBase):
        x: Annotated[int, _FirstUnionThenInt(), BeforeValidator(lambda v: v), _CallSameSourceTwiceKeepSecond(), Field(ge=1)]

    assert _GoodSameSourceSlice(x=5).x == 5

    # 3. B2 equal-but-not-identical source (str | int == int | str)
    class _EqualOrderHook:
        def __get_pydantic_core_schema__(self, source: Any, handler: GetCoreSchemaHandler) -> core_schema.CoreSchema:
            if not hasattr(handler, 'generate_schema'):
                return core_schema.any_schema()
            other = str | int
            inner = handler(other if other == source else source)
            return core_schema.no_info_after_validator_function(lambda v: v, inner)

    with pytest.raises(TypeError, match='attaches the constraint'):
        class _BadEqualOrder(SQLModelBase):
            x: Annotated[int | str, _EqualOrderHook(), Field(ge=1)]

    # 4. B3: 2-module alias chain, model_rebuild explicit ns, self-ref model inside cross-module alias probe
    m1_name, m2_name, m3_name = '_uc_f8r2_m1', '_uc_f8r2_m2', '_uc_f8r2_m3'
    m1, m2, m3 = types.ModuleType(m1_name), types.ModuleType(m2_name), types.ModuleType(m3_name)
    sys.modules[m1_name], sys.modules[m2_name], sys.modules[m3_name] = m1, m2, m3
    try:
        exec('class _Op1: pass\ntype DeepU = _Op1 | int\n', m1.__dict__)
        exec(
            f'from typing import Annotated, NewType\nfrom pydantic import Field, PlainValidator\n'
            f'from {m1_name} import DeepU\n'
            f'NT2 = NewType("NT2", "DeepU")\n'
            f'type MidAlias = Annotated[NT2, PlainValidator(lambda v: v), Field(ge=1)]\n',
            m2.__dict__,
        )
        exec(
            'from typing import Annotated, NewType\nfrom pydantic import Field, PlainValidator\n'
            'class _Op3: pass\n'
            'NT3 = NewType("NT3", "_Op3 | _F8R2SelfRef")\n'
            'type AliasSelf = Annotated[NT3, PlainValidator(lambda v: v), Field(ge=1)]\n',
            m3.__dict__,
        )
        mid_alias: Any = m2.MidAlias
        alias_self: Any = m3.AliasSelf

        with pytest.raises(TypeError, match='attaches the constraint'):
            _ = create_model('_BadF8R2TwoMod', __base__=SQLModelBase, x=(mid_alias, ...))

        with pytest.raises(TypeError, match='attaches the constraint'):
            class _F8R2SelfRef(SQLModelBase):
                x: alias_self  # pyright: ignore[reportInvalidTypeForm]  # runtime TypeAliasType loaded from synthetic module
    finally:
        for mod_n in (m1_name, m2_name, m3_name):
            _ = sys.modules.pop(mod_n, None)

    class _OpRebuild:
        pass

    rebuild_ns: dict[str, Any] = {'NewType': NewType}
    exec('_F8R2NTRebuild = NewType("_F8R2NTRebuild", "_F8R2HiddenUnion")', rebuild_ns)
    nt_rebuild: Any = rebuild_ns['_F8R2NTRebuild']
    x_ann: Any = Annotated[nt_rebuild, PlainValidator(lambda v: v), Field(ge=1)]
    y_ann: Any = '_F8R2Later'
    rebuild_cls = create_model(
        '_RebuildExplicitNS',
        __base__=SQLModelBase,
        x=(x_ann, ...),
        y=(y_ann, ...),
    )

    with pytest.raises(TypeError, match='attaches the constraint'):
        _ = rebuild_cls.model_rebuild(_types_namespace={'_F8R2HiddenUnion': _OpRebuild | None, '_F8R2Later': int})
    assert rebuild_cls.__pydantic_complete__ is False

    # 5. B4: one-sided jop & second-step chain rejected; non-wrapping jop allowed
    class _OneSidedJop:
        def __get_pydantic_core_schema__(self, source: Any, handler: GetCoreSchemaHandler) -> core_schema.CoreSchema:
            if not hasattr(handler, 'generate_schema'):
                return core_schema.int_schema()
            inner = handler(source)
            return core_schema.nullable_schema(
                core_schema.json_or_python_schema(
                    json_schema=core_schema.int_schema(),
                    python_schema=core_schema.no_info_before_validator_function(lambda v: None if v == 'none' else v, inner),
                ),
            )

    class _NonWrappingJop:
        def __get_pydantic_core_schema__(self, source: Any, handler: GetCoreSchemaHandler) -> core_schema.CoreSchema:
            if hasattr(handler, 'generate_schema'):
                _ = handler(source)
            return core_schema.nullable_schema(
                core_schema.json_or_python_schema(json_schema=core_schema.int_schema(), python_schema=core_schema.int_schema()),
            )

    with pytest.raises(TypeError, match='attaches the constraint'):
        class _BadOneSidedJop(SQLModelBase):
            x: Annotated[int | None, _OneSidedJop(), Field(ge=1)]

    class _GoodNonWrappingJop(SQLModelBase):
        x: Annotated[int | None, _NonWrappingJop(), Field(ge=1)] = None

    assert _GoodNonWrappingJop(x=None).x is None
    assert _GoodNonWrappingJop(x=5).x == 5

    # 6. NB1: _non_null_part looks through default (kills mutation removing default from _non_null_part)
    class _RebuildIntNullable:
        def __get_pydantic_core_schema__(self, source: Any, handler: GetCoreSchemaHandler) -> core_schema.CoreSchema:
            if hasattr(handler, 'generate_schema'):
                _ = handler(source)
            return core_schema.nullable_schema(core_schema.int_schema())

    with warnings.catch_warnings():
        warnings.simplefilter('ignore')

        class _GoodNB1(SQLModelBase):
            x: Annotated[_F8R2DefaultNullAlias, _RebuildIntNullable(), Field(ge=1)]

    assert _GoodNB1(x=None).x is None
    assert _GoodNB1(x=5).x == 5
    with pytest.raises(ValidationError):
        _ = _GoodNB1(x=0)


type _Final9NullInt = int | None
type _Final9NullInt2 = _Final9NullInt
type _Final9PlainInt = int


def test_final9_supplemental_guards() -> None:
    """Final9 supplemental guards: Json[T], serializer return_type, unpack-ref hook, 3-member table union, builtin field_types."""
    # 1. Json[T]: Json[int | None] and Json[bool | int] rejected; Json[int] allowed
    with pytest.raises(TypeError, match='attaches the constraint'):
        class _BadJsonNull(SQLModelBase):
            x: Annotated[Json[int | None], Field(ge=1)]

    with pytest.raises(TypeError, match='attaches the constraint'):
        class _BadJsonUnion(SQLModelBase):
            x: Annotated[Json[bool | int], Field(ge=1)]

    class _GoodJsonInt(SQLModelBase):
        x: Annotated[Json[int], Field(ge=1)]

    assert _GoodJsonInt.model_validate({'x': '5'}).x == 5
    with pytest.raises(ValidationError):
        _ = _GoodJsonInt.model_validate({'x': '0'})

    # 2. Serializer return_type attaching a constraint to a union is rejected
    with pytest.raises(TypeError, match='attaches the constraint'):
        class _BadSerializerReturnType(SQLModelBase):
            x: Annotated[int, PlainSerializer(lambda v: v, return_type=Annotated[bool | int, Field(ge=10)])]

    # 3. Hook returning handler.resolve_ref_schema(handler(source)) directly on nullable alias
    #    (still carries ref -> converted back to definition-ref -> runtime bare TypeError on None)
    class _UnpackRefOnly:
        def __get_pydantic_core_schema__(self, source: Any, handler: GetCoreSchemaHandler) -> core_schema.CoreSchema:
            if not hasattr(handler, 'resolve_ref_schema'):
                return core_schema.int_schema()
            return handler.resolve_ref_schema(handler(source))

    with pytest.raises(TypeError, match='attaches the constraint'):
        class _BadUnpackRef(SQLModelBase):
            x: Annotated[_Final9NullInt, _UnpackRefOnly(), Field(ge=1)]

    # 4. Table classes: X | None where X itself puts constraint on union is rejected;
    #    3-member union with None keeps member constraints and preserves bool/None/int validation
    with pytest.raises(TypeError, match='attaches the constraint'):
        class _BadTableUnionInOptional(SQLModelBase, table=True):
            id: int | None = Field(default=None, primary_key=True)
            x: Annotated[bool | int, Field(ge=10, sa_type=JSON)] | None = None

    class _GoodTableThreeMember(SQLModelBase, table=True):
        id: int | None = Field(default=None, primary_key=True)
        x: Annotated[int, Field(ge=10)] | bool | None = Field(default=None, sa_type=JSON)

    assert _GoodTableThreeMember.model_validate({'x': True}).x is True
    assert _GoodTableThreeMember.model_validate({'x': None}).x is None
    assert _GoodTableThreeMember.model_validate({'x': 15}).x == 15
    with pytest.raises(ValidationError):
        _ = _GoodTableThreeMember.model_validate({'x': 5})

    # 5. Library field_types aliases combined with | None / Unset | / bool | never false-positive
    class _GoodLibraryAliases(SQLModelBase):
        s_opt: Str64 | None = None
        s_unset: Unset | Str64 = Unset
        s_bool: bool | Str64 = True
        big_opt: PositiveBigInt | None = None
        dec_opt: NonNegativeWriteDecimal38_18 | None = None
        dec_unset: Unset | NonNegativeWriteDecimal38_18 = Unset

    inst = _GoodLibraryAliases()
    assert inst.s_opt is None
    assert inst.s_unset is Unset
    assert inst.s_bool is True


def test_final9_b1_in_place_mutation_of_obtained_schema_rejected() -> None:
    """Final9 B1: hooks mutating handler(source) in place must still be rejected on unions and allowed on int | None."""
    class _WrapInnerAfterInPlace:
        def __get_pydantic_core_schema__(self, source: Any, handler: GetCoreSchemaHandler) -> core_schema.CoreSchema:
            if not hasattr(handler, 'generate_schema'):
                return core_schema.int_schema()
            s = handler(source)
            if s['type'] == 'nullable':
                s['schema'] = core_schema.no_info_after_validator_function(lambda v: v, s['schema'])
            return s

    class _WrapInnerBeforeInPlace:
        def __get_pydantic_core_schema__(self, source: Any, handler: GetCoreSchemaHandler) -> core_schema.CoreSchema:
            if not hasattr(handler, 'generate_schema'):
                return core_schema.int_schema()
            s = handler(source)
            if s['type'] == 'nullable':
                s['schema'] = core_schema.no_info_before_validator_function(
                    lambda v: None if v == '' else v, s['schema'],
                )
            return s

    class _MutateWholeInPlace:
        def __get_pydantic_core_schema__(self, source: Any, handler: GetCoreSchemaHandler) -> core_schema.CoreSchema:
            if not hasattr(handler, 'generate_schema'):
                return core_schema.int_schema()
            raw: Any = handler(source)
            wrapped = core_schema.no_info_after_validator_function(lambda v: v, raw.copy())
            raw.clear()
            raw.update(wrapped)
            return raw

    class _MetadataOnlyInPlace:
        def __get_pydantic_core_schema__(self, source: Any, handler: GetCoreSchemaHandler) -> core_schema.CoreSchema:
            if not hasattr(handler, 'generate_schema'):
                return core_schema.int_schema()
            s = handler(source)
            s.setdefault('metadata', {})['final9_tag'] = True
            return s

    with pytest.raises(TypeError, match='attaches the constraint'):
        class _BadB1BoolIntNull(SQLModelBase):
            x: Annotated[bool | int | None, _WrapInnerAfterInPlace(), Field(ge=10)]

    with pytest.raises(TypeError, match='attaches the constraint'):
        class _BadB1AliasNull(SQLModelBase):
            x: Annotated[_Final9NullInt | None, _WrapInnerBeforeInPlace(), Field(ge=1)]

    with pytest.raises(TypeError, match='attaches the constraint'):
        class _BadB1Whole(SQLModelBase):
            x: Annotated[bool | int, _MutateWholeInPlace(), Field(ge=10)]

    class _GoodB1Nullable(SQLModelBase):
        a: Annotated[int | None, _WrapInnerAfterInPlace(), Field(ge=10)] = None
        b: Annotated[int | None, _MetadataOnlyInPlace(), Field(ge=1)] = None

    assert _GoodB1Nullable(a=None, b=None).a is None
    assert _GoodB1Nullable(a=15, b=2).a == 15
    with pytest.raises(ValidationError):
        _ = _GoodB1Nullable(a=5)


def test_final9_b2_resolve_ref_schema_in_hook_rejected() -> None:
    """Final9 B2: handler.resolve_ref_schema(handler(source)) wrapped with wrap validator inside nullable is rejected."""
    class _ResolveAndWrapNullable:
        def __get_pydantic_core_schema__(self, source: Any, handler: GetCoreSchemaHandler) -> core_schema.CoreSchema:
            if not hasattr(handler, 'resolve_ref_schema'):
                return core_schema.int_schema()
            s = handler(source)
            while s['type'] == 'definition-ref':
                s = handler.resolve_ref_schema(s)
            return core_schema.nullable_schema(
                core_schema.no_info_wrap_validator_function(
                    lambda v, h: h(None if v == '' else v),
                    s,
                )
            )

    with pytest.raises(TypeError, match='attaches the constraint'):
        class _BadB2Direct(SQLModelBase):
            x: Annotated[_Final9NullInt, _ResolveAndWrapNullable(), Field(ge=1)]

    with pytest.raises(TypeError, match='attaches the constraint'):
        class _BadB2Chained(SQLModelBase):
            x: Annotated[_Final9NullInt2, _ResolveAndWrapNullable(), Field(ge=1)]

    class _GoodB2PlainInt(SQLModelBase):
        x: Annotated[_Final9PlainInt, _ResolveAndWrapNullable(), Field(ge=1)] = 5

    assert _GoodB2PlainInt(x=10).x == 10
    with pytest.raises(ValidationError):
        _ = _GoodB2PlainInt(x=0)


def test_final9_b3_result_preserving_wrappers_rejected() -> None:
    """Final9 B3: custom-error, json, function-before, chain wrapping union/nullable are rejected; non-union allowed."""
    class _CustomErrNullable:
        @classmethod
        def __get_pydantic_core_schema__(cls, source: Any, handler: GetCoreSchemaHandler) -> core_schema.CoreSchema:
            return core_schema.custom_error_schema(
                core_schema.nullable_schema(core_schema.int_schema()),
                custom_error_type='final9_err',
                custom_error_message='bad',
            )

    class _CustomErrUnion:
        @classmethod
        def __get_pydantic_core_schema__(cls, source: Any, handler: GetCoreSchemaHandler) -> core_schema.CoreSchema:
            return core_schema.custom_error_schema(
                core_schema.union_schema([core_schema.bool_schema(), core_schema.int_schema()]),
                custom_error_type='final9_err',
                custom_error_message='bad',
            )

    class _JsonNullable:
        @classmethod
        def __get_pydantic_core_schema__(cls, source: Any, handler: GetCoreSchemaHandler) -> core_schema.CoreSchema:
            return core_schema.json_schema(core_schema.nullable_schema(core_schema.int_schema()))

    class _BeforeNullable:
        @classmethod
        def __get_pydantic_core_schema__(cls, source: Any, handler: GetCoreSchemaHandler) -> core_schema.CoreSchema:
            return core_schema.no_info_before_validator_function(
                lambda v: v,
                core_schema.nullable_schema(core_schema.int_schema()),
            )

    class _ChainEndingInUnion:
        @classmethod
        def __get_pydantic_core_schema__(cls, source: Any, handler: GetCoreSchemaHandler) -> core_schema.CoreSchema:
            return core_schema.chain_schema([
                core_schema.any_schema(),
                core_schema.union_schema([core_schema.bool_schema(), core_schema.int_schema()]),
            ])

    class _GoodWrappers:
        @classmethod
        def __get_pydantic_core_schema__(cls, source: Any, handler: GetCoreSchemaHandler) -> core_schema.CoreSchema:
            return core_schema.custom_error_schema(
                core_schema.no_info_before_validator_function(
                    lambda v: v,
                    core_schema.chain_schema([core_schema.any_schema(), core_schema.int_schema()]),
                ),
                custom_error_type='final9_err',
                custom_error_message='bad',
            )

    class _GoodBareJson:
        @classmethod
        def __get_pydantic_core_schema__(cls, source: Any, handler: GetCoreSchemaHandler) -> core_schema.CoreSchema:
            return core_schema.json_schema()

    for bad_cls in (_CustomErrNullable, _CustomErrUnion, _JsonNullable, _BeforeNullable, _ChainEndingInUnion):
        bad_ann: Any = Annotated[bad_cls, Field(ge=1)]
        with pytest.raises(TypeError, match='attaches the constraint'):
            _ = create_model(f'_BadB3_{bad_cls.__name__}', __base__=SQLModelBase, x=(bad_ann, ...))

    class _GoodB3(SQLModelBase):
        a: Annotated[_GoodWrappers, Field(ge=1)]
        b: Annotated[_GoodBareJson, Field(min_length=1)]

    assert _GoodB3.model_validate({'a': 5, 'b': '"ok"'}).a == 5


def test_final9_non_null_part_preserves_member_ref_inside_nullable() -> None:
    """Final9: _non_null_part stops at a definition-ref inside nullable (N | None keeps N as a union)."""
    class _RebuildNullableInt:
        def __get_pydantic_core_schema__(self, source: Any, handler: GetCoreSchemaHandler) -> core_schema.CoreSchema:
            if hasattr(handler, 'generate_schema'):
                _ = handler(source)
            return core_schema.nullable_schema(core_schema.int_schema())

    with pytest.raises(TypeError, match='attaches the constraint'):
        class _BadNullAliasMember(SQLModelBase):
            x: Annotated[_Final9NullInt | None, _RebuildNullableInt(), Field(ge=1)]

    class _GoodPlainAliasMember(SQLModelBase):
        x: Annotated[_Final9PlainInt | None, _RebuildNullableInt(), Field(ge=1)] = None

    assert _GoodPlainAliasMember(x=None).x is None
    assert _GoodPlainAliasMember(x=5).x == 5
    with pytest.raises(ValidationError):
        _ = _GoodPlainAliasMember(x=0)


def test_final9_r2_b1_in_place_mutation_preserves_prior_hook_derivations() -> None:
    """Final9 R2-B1: in-place mutation judges obtained schema as obtained (frozen), preserving prior hooks & derivations."""
    class _Opaque:
        pass

    class _NullableBeforeWrap:
        def __get_pydantic_core_schema__(self, source: Any, handler: GetCoreSchemaHandler) -> core_schema.CoreSchema:
            if not hasattr(handler, 'generate_schema'):
                return core_schema.int_schema()
            inner = handler(source)
            return core_schema.nullable_schema(
                core_schema.no_info_before_validator_function(lambda v: None if v == '' else v, inner),
            )

    class _NullableAfterWrap:
        def __get_pydantic_core_schema__(self, source: Any, handler: GetCoreSchemaHandler) -> core_schema.CoreSchema:
            if not hasattr(handler, 'generate_schema'):
                return core_schema.int_schema()
            inner = handler(source)
            return core_schema.nullable_schema(
                core_schema.no_info_after_validator_function(lambda v: v, inner),
            )

    class _MakeUnion:
        def __get_pydantic_core_schema__(self, source: Any, handler: GetCoreSchemaHandler) -> core_schema.CoreSchema:
            return core_schema.union_schema([core_schema.bool_schema(), core_schema.int_schema()])

    class _MakeNullableUnion:
        def __get_pydantic_core_schema__(self, source: Any, handler: GetCoreSchemaHandler) -> core_schema.CoreSchema:
            return core_schema.nullable_schema(
                core_schema.union_schema([core_schema.bool_schema(), core_schema.int_schema()]),
            )

    class _MakeNullableInt:
        def __get_pydantic_core_schema__(self, source: Any, handler: GetCoreSchemaHandler) -> core_schema.CoreSchema:
            return core_schema.nullable_schema(core_schema.int_schema())

    class _WrapInnerAfterInPlace:
        def __get_pydantic_core_schema__(self, source: Any, handler: GetCoreSchemaHandler) -> core_schema.CoreSchema:
            if not hasattr(handler, 'generate_schema'):
                return core_schema.int_schema()
            s = handler(source)
            if s['type'] == 'nullable':
                s['schema'] = core_schema.no_info_after_validator_function(lambda v: v, s['schema'])
            return s

    class _MutateWholeInPlace:
        def __get_pydantic_core_schema__(self, source: Any, handler: GetCoreSchemaHandler) -> core_schema.CoreSchema:
            if not hasattr(handler, 'generate_schema'):
                return core_schema.int_schema()
            raw: Any = handler(source)
            wrapped = core_schema.no_info_after_validator_function(lambda v: v, raw.copy())
            raw.clear()
            raw.update(wrapped)
            return raw

    # Chained hook + in-place mutation must still see prior hook's nullable/union/derivation
    with pytest.raises(TypeError, match='attaches the constraint'):
        class _BadR2B1BeforeInPlace(SQLModelBase):
            x: Annotated[int | None, _NullableBeforeWrap(), _WrapInnerAfterInPlace(), Field(ge=1)]

    with pytest.raises(TypeError, match='attaches the constraint'):
        class _BadR2B1AfterInPlace(SQLModelBase):
            x: Annotated[int | None, _NullableAfterWrap(), _WrapInnerAfterInPlace(), Field(ge=1)]

    with pytest.raises(TypeError, match='attaches the constraint'):
        class _BadR2B1MakeUnionWhole(SQLModelBase):
            x: Annotated[int, _MakeUnion(), _MutateWholeInPlace(), Field(ge=10)]

    with pytest.raises(TypeError, match='attaches the constraint'):
        class _BadR2B1MakeNullUnionInner(SQLModelBase):
            x: Annotated[int, _MakeNullableUnion(), _WrapInnerAfterInPlace(), Field(ge=10)]

    with pytest.raises(TypeError, match='attaches the constraint'):
        class _BadR2B1PlainValWhole(SQLModelBase):
            x: Annotated[_Opaque | int, PlainValidator(lambda v: 1), _MutateWholeInPlace(), Field(ge=1)]

    # Non-FP control: MakeNullableInt + WrapInnerAfterInPlace stays allowed
    class _GoodR2B1MakeNullInt(SQLModelBase):
        x: Annotated[int, _MakeNullableInt(), _WrapInnerAfterInPlace(), Field(ge=1)]

    assert _GoodR2B1MakeNullInt.model_validate({'x': None}).x is None
    assert _GoodR2B1MakeNullInt(x=5).x == 5
    with pytest.raises(ValidationError):
        _ = _GoodR2B1MakeNullInt(x=0)


def test_final9_r2_b2_resolve_ref_schema_subpart_and_copy_rejected() -> None:
    """Final9 R2-B2: resolve_ref_schema on a sub-part or shallow copy of an obtained schema is tracked."""
    class _AddDefault:
        def __get_pydantic_core_schema__(self, source: Any, handler: GetCoreSchemaHandler) -> core_schema.CoreSchema:
            if not hasattr(handler, 'generate_schema'):
                return core_schema.int_schema()
            return core_schema.with_default_schema(handler(source), default=1)

    class _ResolveSubpartAndWrap:
        def __get_pydantic_core_schema__(self, source: Any, handler: GetCoreSchemaHandler) -> core_schema.CoreSchema:
            if not hasattr(handler, 'resolve_ref_schema'):
                return core_schema.int_schema()
            s: Any = handler(source)
            resolved = handler.resolve_ref_schema(s['schema'])
            return core_schema.nullable_schema(
                core_schema.no_info_wrap_validator_function(lambda v, h: h(None if v == '' else v), resolved),
            )

    class _CopyThenResolveAndWrap:
        def __get_pydantic_core_schema__(self, source: Any, handler: GetCoreSchemaHandler) -> core_schema.CoreSchema:
            if not hasattr(handler, 'resolve_ref_schema'):
                return core_schema.int_schema()
            s = handler(source).copy()
            resolved = handler.resolve_ref_schema(s)
            return core_schema.nullable_schema(
                core_schema.no_info_wrap_validator_function(lambda v, h: h(None if v == '' else v), resolved),
            )

    with pytest.raises(TypeError, match='attaches the constraint'):
        class _BadR2B2Subpart(SQLModelBase):
            x: Annotated[_Final9NullInt, _AddDefault(), _ResolveSubpartAndWrap(), Field(ge=1)]

    with pytest.raises(TypeError, match='attaches the constraint'):
        class _BadR2B2Copy(SQLModelBase):
            x: Annotated[_Final9NullInt, _CopyThenResolveAndWrap(), Field(ge=1)]

    # Non-FP controls: plain int alias with subpart/copy resolve stays allowed
    class _GoodR2B2PlainInt(SQLModelBase):
        a: Annotated[_Final9PlainInt, _AddDefault(), _ResolveSubpartAndWrap(), Field(ge=1)] = 5
        b: Annotated[_Final9PlainInt, _CopyThenResolveAndWrap(), Field(ge=1)] = 5

    assert _GoodR2B2PlainInt(a=10, b=10).b == 10
    with pytest.raises(ValidationError):
        _ = _GoodR2B2PlainInt(a=0, b=10)


def test_final10_supplemental_guards() -> None:
    """Final10 supplemental guards: SkipValidation, FailFast, SecretStr/ByteSize, serializer return_type, defer_build nesting, table outer Annotated."""
    with pytest.raises(TypeError, match='attaches the constraint'):
        class _BadSkipUnion(SQLModelBase):
            x: Annotated[SkipValidation[int | str], Field(ge=1)]

    with pytest.raises(TypeError, match='attaches the constraint'):
        class _BadSkipNullable(SQLModelBase):
            x: Annotated[SkipValidation[int | None], Field(ge=1)]

    with pytest.raises(TypeError, match='attaches the constraint'):
        class _BadPlainSerRet(SQLModelBase):
            x: Annotated[int, PlainSerializer(lambda v: v, return_type=Annotated[bool | int, Field(ge=10)])]

    with pytest.raises(TypeError, match='attaches the constraint'):
        class _BadFieldSerRet(SQLModelBase):
            x: int

            @field_serializer('x', return_type=Annotated[bool | int, Field(ge=10)])
            def _ser_x(self, v: int) -> Any:
                return v

    class _DeferredBadChild(SQLModelBase):
        model_config = SQLModelExtConfig(defer_build=True)
        x: Annotated[bool | int, Field(ge=10)]

    assert _DeferredBadChild.__pydantic_complete__ is False
    with pytest.raises(TypeError, match='attaches the constraint'):
        class _EagerParentOfDeferred(SQLModelBase):
            child: _DeferredBadChild
    assert _DeferredBadChild.__pydantic_complete__ is False
    with pytest.raises(TypeError, match='attaches the constraint'):
        _ = _DeferredBadChild(x=10)

    class _GoodBuiltins(SQLModelBase):
        a: Annotated[SecretStr | None, Field(min_length=1)] = None
        b: Annotated[ByteSize | None, Field(ge=1)] = None
        c: Annotated[list[int] | None, FailFast(), Field(min_length=1)] = None

    assert _GoodBuiltins(a=None, b=None, c=None).a is None
    assert _GoodBuiltins(a=SecretStr('ok'), b=ByteSize(4), c=[1]).b == 4

    class _GoodTableOuterAnnotatedUnion(SQLModelBase, table=True, table_name='uc_final10_outer_ann_union'):
        id: int | None = Field(default=None, primary_key=True)
        payload: Annotated[int | str, Field(sa_type=JSON)]

    assert _GoodTableOuterAnnotatedUnion.model_validate({'payload': 'hi'}).payload == 'hi'

    with pytest.raises(TypeError, match='attaches the constraint'):
        class _BadTableOuterAnnotatedUnion(SQLModelBase, table=True, table_name='uc_final10_outer_ann_union_bad'):
            id: int | None = Field(default=None, primary_key=True)
            payload: Annotated[int | str, Field(sa_type=JSON, ge=10)]


def test_final10_b1_in_place_mutation_of_inner_union_inside_nullable_rejected() -> None:
    """Final10 B1: mutating s['schema'] in place (same dict id) inside an unchanged outer nullable must still be rejected."""
    class _MutateInnerInPlaceToAfter:
        def __get_pydantic_core_schema__(self, source: Any, handler: GetCoreSchemaHandler) -> core_schema.CoreSchema:
            if not hasattr(handler, 'generate_schema'):
                return core_schema.int_schema()
            s: Any = handler(source)
            inner_copy = s['schema'].copy()
            s['schema'].clear()
            s['schema'].update(core_schema.no_info_after_validator_function(lambda v: v, inner_copy))
            return s

    class _MutateInnerUnionToIntInPlace:
        def __get_pydantic_core_schema__(self, source: Any, handler: GetCoreSchemaHandler) -> core_schema.CoreSchema:
            if not hasattr(handler, 'generate_schema'):
                return core_schema.int_schema()
            s: Any = handler(source)
            s['schema'].clear()
            s['schema'].update(core_schema.int_schema())
            return s

    with pytest.raises(TypeError, match='attaches the constraint'):
        class _BadB1InnerAfter(SQLModelBase):
            x: Annotated[int | str | None, _MutateInnerInPlaceToAfter(), Field(ge=1)]

    with pytest.raises(TypeError, match='attaches the constraint'):
        class _BadB1InnerCollapsed(SQLModelBase):
            x: Annotated[int | str | None, _MutateInnerUnionToIntInPlace(), Field(ge=1)]

    # Non-FP control: mutating int inside int | None to function-after(int) stays allowed
    class _GoodB1NullableInt(SQLModelBase):
        x: Annotated[int | None, _MutateInnerInPlaceToAfter(), Field(ge=1)] = None

    assert _GoodB1NullableInt(x=None).x is None
    assert _GoodB1NullableInt(x=5).x == 5
    with pytest.raises(ValidationError):
        _ = _GoodB1NullableInt(x=0)


def test_final10_b2_ref_hook_resolved_into_nullable_or_unpacked_rejected() -> None:
    """Final10 B2: a hook returning a schema with ref must keep its derivation on the stored definition too."""
    class _RefAfterHook:
        def __init__(self, ref_name: str) -> None:
            self._ref_name = ref_name

        def __get_pydantic_core_schema__(self, source: Any, handler: GetCoreSchemaHandler) -> core_schema.CoreSchema:
            if not hasattr(handler, 'generate_schema'):
                return core_schema.int_schema()
            return core_schema.no_info_after_validator_function(
                lambda v: v, handler(source), ref=self._ref_name,
            )

    class _NullableResolveHook:
        def __get_pydantic_core_schema__(self, source: Any, handler: GetCoreSchemaHandler) -> core_schema.CoreSchema:
            if not hasattr(handler, 'resolve_ref_schema'):
                return core_schema.int_schema()
            return core_schema.nullable_schema(handler.resolve_ref_schema(handler(source)))

    class _PopRefResolveHook:
        def __get_pydantic_core_schema__(self, source: Any, handler: GetCoreSchemaHandler) -> core_schema.CoreSchema:
            if not hasattr(handler, 'resolve_ref_schema'):
                return core_schema.int_schema()
            resolved: Any = handler.resolve_ref_schema(handler(source))
            resolved.pop('ref', None)
            return resolved

    with pytest.raises(TypeError, match='attaches the constraint'):
        class _BadB2NullableResolve(SQLModelBase):
            x: Annotated[int | str, _RefAfterHook('final10_b2_ref_1'), _NullableResolveHook(), Field(ge=1)]

    with pytest.raises(TypeError, match='attaches the constraint'):
        class _BadB2PopRefResolve(SQLModelBase):
            x: Annotated[int | str, _RefAfterHook('final10_b2_ref_2'), _PopRefResolveHook(), Field(ge=1)]

    # Non-FP control: same hooks on plain int stay allowed
    class _GoodB2PlainInt(SQLModelBase):
        a: Annotated[int, _RefAfterHook('final10_b2_ref_ok1'), _NullableResolveHook(), Field(ge=1)] = 5
        b: Annotated[int, _RefAfterHook('final10_b2_ref_ok2'), _PopRefResolveHook(), Field(ge=1)] = 5

    assert _GoodB2PlainInt(a=10, b=10).a == 10
    with pytest.raises(ValidationError):
        _ = _GoodB2PlainInt(a=0, b=10)


def test_final10_b3_nullable_wrapping_copied_obtained_nullable_rejected() -> None:
    """Final10 B3: nullable(wrap(s.copy())) / nullable(wrap(deepcopy(s))) on T | None or nullable alias must be rejected."""
    class _WrapCopyInNullable:
        def __get_pydantic_core_schema__(self, source: Any, handler: GetCoreSchemaHandler) -> core_schema.CoreSchema:
            if not hasattr(handler, 'generate_schema'):
                return core_schema.int_schema()
            s = handler(source)
            return core_schema.nullable_schema(
                core_schema.no_info_wrap_validator_function(
                    lambda v, nxt: nxt(None if v == 'empty' else v),
                    s.copy(),
                ),
            )

    class _WrapDeepCopyInNullable:
        def __get_pydantic_core_schema__(self, source: Any, handler: GetCoreSchemaHandler) -> core_schema.CoreSchema:
            if not hasattr(handler, 'generate_schema'):
                return core_schema.int_schema()
            s = handler(source)
            return core_schema.nullable_schema(
                core_schema.no_info_wrap_validator_function(
                    lambda v, nxt: nxt(None if v == 'empty' else v),
                    copy.deepcopy(s),
                ),
            )

    class _DirectDeepCopy:
        def __get_pydantic_core_schema__(self, source: Any, handler: GetCoreSchemaHandler) -> core_schema.CoreSchema:
            if not hasattr(handler, 'generate_schema'):
                return core_schema.int_schema()
            return copy.deepcopy(handler(source))

    with pytest.raises(TypeError, match='attaches the constraint'):
        class _BadB3ShallowCopy(SQLModelBase):
            x: Annotated[int | None, _WrapCopyInNullable(), Field(ge=1)]

    with pytest.raises(TypeError, match='attaches the constraint'):
        class _BadB3DeepCopy(SQLModelBase):
            x: Annotated[int | None, _WrapDeepCopyInNullable(), Field(ge=1)]

    with pytest.raises(TypeError, match='attaches the constraint'):
        class _BadB3AliasShallowCopy(SQLModelBase):
            x: Annotated[_Final9NullInt, _WrapCopyInNullable(), Field(ge=1)]

    # Non-FP control: returning deepcopy(handler(source)) directly keeps outer nullable over int
    class _GoodB3DirectDeepCopy(SQLModelBase):
        x: Annotated[int | None, _DirectDeepCopy(), Field(ge=1)] = None

    assert _GoodB3DirectDeepCopy(x=None).x is None
    assert _GoodB3DirectDeepCopy(x=5).x == 5
    with pytest.raises(ValidationError):
        _ = _GoodB3DirectDeepCopy(x=0)


def test_final10_b4_pydantic_extra_union_constraint_rejected() -> None:
    """Final10 B4: typed __pydantic_extra__ with extra='allow' must be checked for union-level constraints."""
    with pytest.raises(TypeError, match='attaches the constraint'):
        class _BadB4ExtraPattern(SQLModelBase):
            model_config = SQLModelExtConfig(extra='allow')
            __pydantic_extra__: dict[str, Annotated[str | int, PydanticField(pattern='^a')]]

    with pytest.raises(TypeError, match='attaches the constraint'):
        class _BadB4ExtraGe(SQLModelBase):
            model_config = SQLModelExtConfig(extra='allow')
            __pydantic_extra__: dict[str, Annotated[bool | int, Field(ge=10)]]

    # Non-FP control: nullable single-member constraint on __pydantic_extra__ stays allowed
    class _GoodB4ExtraNullable(SQLModelBase):
        model_config = SQLModelExtConfig(extra='allow')
        __pydantic_extra__: dict[str, Annotated[int | None, Field(ge=1)]]

    good = _GoodB4ExtraNullable.model_validate({'a': None, 'b': 5})
    assert good.model_extra == {'a': None, 'b': 5}
    with pytest.raises(ValidationError):
        _ = _GoodB4ExtraNullable.model_validate({'b': 0})


def test_final10_r2_computed_field_and_extra_field_guards() -> None:
    """Final10 R2: computed fields (with serializers/rebuild), extra field keys/inheritance/string annotation, and multi-requested resolve_ref_schema."""
    with pytest.raises(TypeError, match='attaches the constraint'):
        class _BadCFProp(SQLModelBase):
            a: int

            @computed_field
            @property
            def y(self) -> Annotated[bool | int, Field(ge=10)]:
                return True

    with pytest.raises(TypeError, match='attaches the constraint'):
        class _BadCFExplicitReturnType(SQLModelBase):
            a: int

            @computed_field(return_type=Annotated[bool | int, Field(ge=10)])
            @property
            def y(self) -> Any:
                return True

    with pytest.raises(TypeError, match='attaches the constraint'):
        class _BadCFWithFieldSerializer(SQLModelBase):
            a: int

            @computed_field
            @property
            def y(self) -> int:
                return self.a

            @field_serializer('y', return_type=Annotated[bool | int, Field(ge=10)])
            def _ser_y(self, v: int) -> Any:
                return v

    class _BadCFFwd(SQLModelBase):
        a: int

        @computed_field
        @property
        def y(self) -> 'Annotated[_Final10R2CFFwdRef, Field(ge=10)]':  # pyright: ignore[reportUndefinedVariable]
            return 10

    with pytest.raises(TypeError, match='attaches the constraint'):
        _ = _BadCFFwd.model_rebuild(_types_namespace={'_Final10R2CFFwdRef': bool | int})
    assert _BadCFFwd.__pydantic_complete__ is False

    class _GoodCF(SQLModelBase):
        a: int

        @computed_field
        @cached_property
        def y(self) -> Annotated[int | None, Field(ge=1)]:
            return self.a

        @computed_field
        def z(self) -> int:
            return self.a

    assert _GoodCF(a=5).model_dump() == {'a': 5, 'y': 5, 'z': 5}

    # Extra field keys union constraint
    with pytest.raises(TypeError, match='attaches the constraint'):
        class _BadExtraKey(SQLModelBase):
            model_config = SQLModelExtConfig(extra='allow')
            __pydantic_extra__: dict[Annotated[str | int, PydanticField(min_length=1)], int]

    # Extra field string annotation from a plain mixin (stays str in __annotations__, exercising 2.12 eval_type)
    class _BadStrExtraMixin:
        pass

    _BadStrExtraMixin.__annotations__ = {'__pydantic_extra__': 'dict[str, Annotated[bool | int, Field(ge=10)]]'}

    with pytest.raises(TypeError, match='__pydantic_extra__'):
        class _ChildFromMixinBadStrExtra(SQLModelBase, _BadStrExtraMixin):
            model_config = SQLModelExtConfig(extra='allow')

    class _GoodStrExtraMixin:
        pass

    _GoodStrExtraMixin.__annotations__ = {'__pydantic_extra__': 'dict[str, Annotated[int | None, Field(ge=1)]]'}

    class _ChildFromMixinGoodStrExtra(SQLModelBase, _GoodStrExtraMixin):
        model_config = SQLModelExtConfig(extra='allow')
        a: int = 1

    assert _ChildFromMixinGoodStrExtra.model_validate({'a': 1, 'k': 5}).model_extra == {'k': 5}

    # Extra field inherited from parent (parent has default extra='forbid', child enables extra='allow')
    class _ParentExtraForbid(SQLModelBase):
        __pydantic_extra__: dict[str, Annotated[bool | int, Field(ge=10)]]

    with pytest.raises(TypeError, match='__pydantic_extra__'):
        class _ChildExtraAllow(_ParentExtraForbid):
            model_config = SQLModelExtConfig(extra='allow')

    class _ParentGoodExtra(SQLModelBase):
        __pydantic_extra__: dict[str, Annotated[int | None, Field(ge=1)]]

    class _ChildGoodExtra(_ParentGoodExtra):
        model_config = SQLModelExtConfig(extra='allow')
        a: int = 1

    assert _ChildGoodExtra.model_validate({'a': 1, 'k': 5}).model_extra == {'k': 5}

    # Multi-requested resolve_ref_schema: earlier call obtains same ref for a different type
    class _MultiObtainResolveHook:
        def __get_pydantic_core_schema__(self, source: Any, handler: GetCoreSchemaHandler) -> core_schema.CoreSchema:
            if not hasattr(handler, 'resolve_ref_schema'):
                return core_schema.int_schema()
            _ = handler.generate_schema(Annotated[_Final9NullInt, 'tag'])
            s = handler(source)
            resolved = handler.resolve_ref_schema(s)
            return core_schema.nullable_schema(
                core_schema.no_info_wrap_validator_function(
                    lambda v, nxt: nxt(None if v == 'empty' else v),
                    resolved,
                ),
            )

    with pytest.raises(TypeError, match='attaches the constraint'):
        class _BadMultiObtainResolve(SQLModelBase):
            x: Annotated[_Final9NullInt, _MultiObtainResolveHook(), Field(ge=1)]


def test_final10_r2_b1_hook_returning_existing_def_ref_does_not_pollute_shared_def() -> None:
    """Final10 R2-B1: a hook returning a definition-ref to another type must not pollute that shared definition."""
    class _ReturnPlainIntAlias:
        def __get_pydantic_core_schema__(self, source: Any, handler: GetCoreSchemaHandler) -> core_schema.CoreSchema:
            if not hasattr(handler, 'generate_schema'):
                return core_schema.int_schema()
            return handler.generate_schema(_Final9PlainInt)

    class _SharedModel(SQLModelBase):
        v: int

    class _ReturnSharedModel:
        def __get_pydantic_core_schema__(self, source: Any, handler: GetCoreSchemaHandler) -> core_schema.CoreSchema:
            if not hasattr(handler, 'generate_schema'):
                return core_schema.int_schema()
            return handler.generate_schema(_SharedModel)

    class _ReturnPlainIntFromListItem:
        def __get_pydantic_core_schema__(self, source: Any, handler: GetCoreSchemaHandler) -> core_schema.CoreSchema:
            if not hasattr(handler, 'generate_schema'):
                return core_schema.int_schema()
            list_schema: Any = handler.generate_schema(list[_Final9PlainInt])
            return list_schema['items_schema']

    # Unconstrained hook on union + constrained plain alias/model in the same field must NOT false-positive
    class _GoodSharedAliasAfter(SQLModelBase):
        x: tuple[Annotated[int | str, _ReturnPlainIntAlias()], Annotated[_Final9PlainInt, Field(ge=1)]]

    class _GoodSharedAliasBefore(SQLModelBase):
        x: tuple[Annotated[_Final9PlainInt, Field(ge=1)], Annotated[int | str, _ReturnPlainIntAlias()]]

    class _GoodSharedAliasFromContainer(SQLModelBase):
        x: tuple[Annotated[int | str, _ReturnPlainIntFromListItem()], Annotated[_Final9PlainInt, Field(ge=1)]]

    class _GoodSharedModel(SQLModelBase):
        x: tuple[Annotated[int | str, _ReturnSharedModel()], Annotated[_SharedModel, PydanticField(strict=True)]]

    assert _GoodSharedAliasAfter(x=(1, 5)).x == (1, 5)
    assert _GoodSharedAliasBefore(x=(5, 1)).x == (5, 1)
    assert _GoodSharedAliasFromContainer(x=(1, 5)).x == (1, 5)
    assert _GoodSharedModel(x=(_SharedModel(v=1), _SharedModel(v=2))).x[1].v == 2

    # Control: constraining the hook output itself on int | str must still be rejected (Q3)
    with pytest.raises(TypeError, match='attaches the constraint'):
        class _BadHookConstrained(SQLModelBase):
            x: Annotated[int | str, _ReturnPlainIntAlias(), Field(ge=1)]


def test_final10_r2_b2_nullable_wrapping_mutated_copy_of_obtained_nullable_rejected() -> None:
    """Final10 R2-B2: nullable(wrap(c)) where c is a modified copy or rebuilt nullable must be rejected."""
    class _WrapMutatedCopyInNullable:
        def __get_pydantic_core_schema__(self, source: Any, handler: GetCoreSchemaHandler) -> core_schema.CoreSchema:
            if not hasattr(handler, 'generate_schema'):
                return core_schema.int_schema()
            c = handler(source).copy()
            c['metadata'] = {'tag': 1}
            return core_schema.nullable_schema(
                core_schema.no_info_wrap_validator_function(
                    lambda v, nxt: nxt(None if v == 'empty' else v),
                    c,
                ),
            )

    class _WrapRebuiltNullableInNullable:
        def __get_pydantic_core_schema__(self, source: Any, handler: GetCoreSchemaHandler) -> core_schema.CoreSchema:
            if not hasattr(handler, 'generate_schema'):
                return core_schema.int_schema()
            _ = handler(source)
            return core_schema.nullable_schema(
                core_schema.no_info_wrap_validator_function(
                    lambda v, nxt: nxt(None if v == 'empty' else v),
                    core_schema.nullable_schema(core_schema.int_schema(strict=True)),
                ),
            )

    with pytest.raises(TypeError, match='attaches the constraint'):
        class _BadMutatedCopyIntNull(SQLModelBase):
            x: Annotated[int | None, _WrapMutatedCopyInNullable(), Field(ge=1)]

    with pytest.raises(TypeError, match='attaches the constraint'):
        class _BadMutatedCopyAliasNull(SQLModelBase):
            x: Annotated[_Final9NullInt, _WrapMutatedCopyInNullable(), Field(ge=1)]

    with pytest.raises(TypeError, match='attaches the constraint'):
        class _BadRebuiltNullable(SQLModelBase):
            x: Annotated[int | None, _WrapRebuiltNullableInNullable(), Field(ge=1)]


def test_final11_supplemental_guards() -> None:
    """Final11 supplemental guards: field/inline serializers, json_schema_input_type, JsonValue, defer_build json_schema, table cleanup."""
    # @field_serializer on regular field: return annotation, explicit return_type, wrap mode, wildcard '*'
    with pytest.raises(TypeError, match='attaches the constraint'):
        class _BadFSerAnn(SQLModelBase):
            x: int = 1

            @field_serializer('x')
            def _ser(self, v: int) -> Annotated[bool | int, Field(ge=10)]:
                return v

    with pytest.raises(TypeError, match='attaches the constraint'):
        class _BadFSerKwarg(SQLModelBase):
            x: int = 1

            @field_serializer('x', return_type=Annotated[bool | int, Field(ge=10)])
            def _ser(self, v: int) -> Any:
                return v

    with pytest.raises(TypeError, match='attaches the constraint'):
        class _BadFSerWrap(SQLModelBase):
            x: int = 1

            @field_serializer('x', mode='wrap')
            def _ser(self, v: int, nxt: Any) -> Annotated[bool | int, Field(ge=10)]:
                return nxt(v)

    with pytest.raises(TypeError, match='attaches the constraint'):
        class _BadFSerWildcard(SQLModelBase):
            x: int = 1

            @field_serializer('*')
            def _ser(self, v: Any) -> Annotated[bool | int, Field(ge=10)]:
                return v

    # PlainSerializer / WrapSerializer return_type with union constraint
    with pytest.raises(TypeError, match='attaches the constraint'):
        class _BadPlainSerReturn(SQLModelBase):
            x: Annotated[int, PlainSerializer(lambda v: v, return_type=Annotated[bool | int, Field(ge=10)])]

    with pytest.raises(TypeError, match='attaches the constraint'):
        class _BadWrapSerReturn(SQLModelBase):
            x: Annotated[int, WrapSerializer(lambda v, h: h(v), return_type=Annotated[bool | int, Field(ge=10)])]

    # @field_validator json_schema_input_type with union constraint
    with pytest.raises(TypeError, match='attaches the constraint'):
        class _BadFVInputType(SQLModelBase):
            x: int = 1

            @field_validator('x', mode='before', json_schema_input_type=Annotated[bool | int, Field(ge=10)])
            @classmethod
            def _val(cls, v: Any) -> int:
                return int(v)

    # Built-in recursive union JsonValue + constraint rejected; AllowInfNan / StringConstraints on union vs T | None
    with pytest.raises(TypeError, match='attaches the constraint'):
        class _BadJsonValue(SQLModelBase):
            x: Annotated[JsonValue, Field(ge=1)]

    with pytest.raises(TypeError, match='strip_whitespace'):
        class _BadStrConstraintsUnion(SQLModelBase):
            x: Annotated[str | int, StringConstraints(strip_whitespace=True)]

    with pytest.raises(TypeError, match='allow_inf_nan'):
        class _BadAllowInfNanUnion(SQLModelBase):
            x: Annotated[float | int, AllowInfNan(False)]

    class _GoodOptionalConstraints(SQLModelBase):
        s: Annotated[str | None, StringConstraints(strip_whitespace=True, min_length=1)] = None
        f: Annotated[float | None, AllowInfNan(False)] = None

    assert _GoodOptionalConstraints(s=' hi ', f=1.5).model_dump() == {'s': 'hi', 'f': 1.5}
    assert _GoodOptionalConstraints().model_dump() == {'s': None, 'f': None}

    # defer_build=True rejected model stays incomplete across validate, __init__, and model_json_schema
    class _BadDeferredAllEntrypoints(SQLModelBase):
        model_config = SQLModelExtConfig(defer_build=True)
        x: Annotated[bool | int, Field(ge=10)]

    with pytest.raises(TypeError, match='attaches the constraint'):
        _ = _BadDeferredAllEntrypoints.model_validate({'x': 10})
    assert _BadDeferredAllEntrypoints.__pydantic_complete__ is False
    with pytest.raises(TypeError, match='attaches the constraint'):
        _ = _BadDeferredAllEntrypoints.model_json_schema()
    assert _BadDeferredAllEntrypoints.__pydantic_complete__ is False
    with pytest.raises(TypeError, match='attaches the constraint'):
        _ = _BadDeferredAllEntrypoints(x=10)
    assert _BadDeferredAllEntrypoints.__pydantic_complete__ is False

    # Rejected table class does not leak a table into SQLModel.metadata
    before_tables = set(SQLModel.metadata.tables.keys())
    with pytest.raises(TypeError, match='attaches the constraint'):
        class _BadTableNoLeak(SQLModelBase, table=True):
            __tablename__ = 'final11_bad_table_no_leak'  # pyright: ignore[reportAssignmentType]
            id: int | None = Field(default=None, primary_key=True)
            x: Annotated[bool | int, Field(ge=10)] = Field(sa_type=JSON)
    assert set(SQLModel.metadata.tables.keys()) == before_tables


def test_final11_b1_model_serializer_union_constraint_rejected() -> None:
    """Final11 B1: @model_serializer return_type generates a core schema via _apply_model_serializers and must be checked."""
    with pytest.raises(TypeError, match=r'_BadMSAnn\._ser attaches the constraint'):
        class _BadMSAnn(SQLModelBase):
            x: int = 1

            @model_serializer
            def _ser(self) -> Annotated[bool | int, Field(ge=10)]:
                return True

    with pytest.raises(TypeError, match=r'_BadMSKwarg\._ser_kw attaches the constraint'):
        class _BadMSKwarg(SQLModelBase):
            x: int = 1

            @model_serializer(return_type=Annotated[bool | int, Field(ge=10)])
            def _ser_kw(self) -> Any:
                return True

    with pytest.raises(TypeError, match=r'_BadMSWrap\._ser_wrap attaches the constraint'):
        class _BadMSWrap(SQLModelBase):
            x: int = 1

            @model_serializer(mode='wrap', when_used='json')
            def _ser_wrap(self, handler: Any, info: Any) -> Annotated[Unset | int, Field(ge=1)]:
                _ = info
                return handler(self)

    class _BadMSFwd(SQLModelBase):
        x: int = 1

        @model_serializer
        def _ser_fwd(self) -> 'Annotated[_Final11MSFwd, Field(ge=10)]':  # pyright: ignore[reportUndefinedVariable]
            return True

    with pytest.raises(TypeError, match=r'_BadMSFwd\._ser_fwd attaches the constraint'):
        _ = _BadMSFwd.model_rebuild(_types_namespace={'_Final11MSFwd': bool | int})
    assert _BadMSFwd.__pydantic_complete__ is False

    # defer_build=True with bad @model_serializer fails on first use and stays incomplete
    class _BadMSDeferred(SQLModelBase):
        model_config = SQLModelExtConfig(defer_build=True)
        x: int = 1

        @model_serializer
        def _ser_def(self) -> Annotated[bool | int, Field(ge=10)]:
            return True

    with pytest.raises(TypeError, match=r'_BadMSDeferred\._ser_def attaches the constraint'):
        _ = _BadMSDeferred(x=1)
    assert _BadMSDeferred.__pydantic_complete__ is False

    # Valid controls: nullable single-member return_type with when_used + info_arg; subclass overriding bad deferred parent
    class _GoodMSNullable(SQLModelBase):
        x: int = 1

        @model_serializer(when_used='json')
        def _ser(self, info: Any) -> Annotated[int | None, Field(ge=1)]:
            _ = info
            return self.x

    assert _GoodMSNullable(x=5).model_dump(mode='json') == 5

    class _BadMSDeferredParent(SQLModelBase):
        model_config = SQLModelExtConfig(defer_build=True)
        x: int = 1

        @model_serializer
        def _ser(self) -> Annotated[bool | int, Field(ge=10)]:
            return True

    class _GoodMSOverrideChild(_BadMSDeferredParent):
        model_config = SQLModelExtConfig(defer_build=False)

        @model_serializer
        def _ser_override(self) -> Annotated[int | None, Field(ge=1)]:
            return self.x

    assert _GoodMSOverrideChild(x=5).model_dump() == 5

    # Subclass inheriting bad deferred parent's serializer without overriding is rejected
    with pytest.raises(TypeError, match=r'_BadMSInheritChild\._ser attaches the constraint'):
        class _BadMSInheritChild(_BadMSDeferredParent):
            model_config = SQLModelExtConfig(defer_build=False)

    # Subclass overriding good parent's serializer with bad one reports the child's active serializer name
    with pytest.raises(TypeError, match=r'_BadMSOverrideChild\._ser_bad attaches the constraint'):
        class _BadMSOverrideChild(_GoodMSNullable):
            @model_serializer
            def _ser_bad(self) -> Annotated[bool | int, Field(ge=10)]:
                return True

    # Table class & partial=True also check @model_serializer
    with pytest.raises(TypeError, match=r'_BadMSTable\._ser_tbl attaches the constraint'):
        class _BadMSTable(SQLModelBase, table=True):
            __tablename__ = 'final11_bad_ms_table'  # pyright: ignore[reportAssignmentType]
            id: int | None = Field(default=None, primary_key=True)

            @model_serializer
            def _ser_tbl(self) -> Annotated[bool | int, Field(ge=10)]:
                return True

    with pytest.raises(TypeError, match=r'_BadMSPartial\._ser_p attaches the constraint'):
        class _BadMSPartial(_GoodMSNullable, partial=True):
            @model_serializer
            def _ser_p(self) -> Annotated[bool | int, Field(ge=10)]:
                return True

    # Cross-module inherited @model_serializer resolving private alias from parent's module globals
    mod_ms = types.ModuleType('_final11_mod_ms')
    sys.modules['_final11_mod_ms'] = mod_ms
    try:
        exec(
            'from typing import Annotated\n'
            'from pydantic import Field, model_serializer\n'
            'from sqlmodel_ext import SQLModelBase, SQLModelExtConfig\n'
            '_ModOk = Annotated[int | None, Field(ge=1)]\n'
            '_ModBad = Annotated[bool | int, Field(ge=10)]\n'
            'class ParentOk(SQLModelBase):\n'
            '    x: int = 1\n'
            '    @model_serializer\n'
            '    def _ser(self) -> "_ModOk":\n'
            '        return self.x\n'
            'class ParentBadDef(SQLModelBase):\n'
            '    model_config = SQLModelExtConfig(defer_build=True)\n'
            '    x: int = 1\n'
            '    @model_serializer\n'
            '    def _ser(self) -> "_ModBad":\n'
            '        return True\n',
            mod_ms.__dict__,
        )

        class _CrossModChildOk(mod_ms.ParentOk):  # pyright: ignore[reportUntypedBaseClass]
            y: int = 2

        assert _CrossModChildOk(x=3).model_dump() == 3

        with pytest.raises(TypeError, match=r'_CrossModChildBad\._ser attaches the constraint'):
            class _CrossModChildBad(mod_ms.ParentBadDef):  # pyright: ignore[reportUntypedBaseClass]
                model_config = SQLModelExtConfig(defer_build=False)
    finally:
        _ = sys.modules.pop('_final11_mod_ms', None)


def test_final12_supplemental_guards() -> None:
    """Final12 supplemental guards: Self in computed/serializer, wildcard serializer on computed-only model, json_schema_input_type, generic dataclass/TypedDict probes, and aliased Json unions."""
    # Self in @computed_field, @field_serializer, @model_serializer
    class _ValidSelf(SQLModelBase):
        x: int = 1

        @computed_field
        @property
        def me(self) -> Self | None:
            return None

        @field_serializer('x')
        def _ser_x(self, v: int) -> Self | None:
            _ = v
            return None

        @model_serializer
        def _ser_m(self) -> dict[str, Self]:
            return {}

    assert _ValidSelf(x=1).model_dump() == {}

    with pytest.raises(TypeError, match=r'_BadSelfSer\._ser_m attaches the constraint'):
        class _BadSelfSer(SQLModelBase):
            x: int = 1

            @model_serializer
            def _ser_m(self) -> Annotated[Self | int, Field(ge=1)]:
                return 1

    with pytest.raises(TypeError, match=r'_BadSelfComp\.me attaches the constraint'):
        class _BadSelfComp(SQLModelBase):
            x: int = 1

            @computed_field
            @property
            def me(self) -> Annotated[Self | int, Field(ge=1)]:
                return 1

    # @field_serializer('*') on a model with only a @computed_field (no regular fields)
    with pytest.raises(TypeError, match=r'_BadWildcardCompSer\.c attaches the constraint'):
        class _BadWildcardCompSer(SQLModelBase):
            @computed_field
            @property
            def c(self) -> int:
                return 1

            @field_serializer('*')
            def _ser_all(self, v: Any) -> Annotated[bool | int, Field(ge=1)]:
                return v

    # PlainValidator json_schema_input_type: constrained union inside input type rejected; unconstrained union input on plain int allowed
    with pytest.raises(TypeError, match=r'_BadJsonInputType\.x attaches the constraint'):
        class _BadJsonInputType(SQLModelBase):
            x: Annotated[
                int,
                PlainValidator(lambda v: 1, json_schema_input_type=Annotated[bool | int, Field(ge=1)]),
            ]

    class _GoodJsonInputType(SQLModelBase):
        x: Annotated[
            int,
            PlainValidator(lambda v: int(v), json_schema_input_type=bool | int),
            Field(ge=1),
        ]

    assert _GoodJsonInputType(x=5).x == 5

    # Generic dataclass and TypedDict with PlainValidator probe on opaque union vs opaque single type
    class _Opaque12:
        pass

    _T12 = TypeVar('_T12')

    @dataclasses.dataclass
    class _GenDC(Generic[_T12]):
        x: Annotated[_T12, PlainValidator(lambda v: 1), Field(ge=1)]

    class _GenTD(TypedDict, Generic[_T12]):
        x: Annotated[_T12, PlainValidator(lambda v: 1), Field(ge=1)]

    with pytest.raises(TypeError, match=r'_BadGenDC\.dc attaches the constraint'):
        class _BadGenDC(SQLModelBase):
            dc: _GenDC[_Opaque12 | int]

    with pytest.raises(TypeError, match=r'_BadGenTD\.td attaches the constraint'):
        class _BadGenTD(SQLModelBase):
            td: _GenTD[_Opaque12 | int]

    class _GoodGenDC(SQLModelBase):
        dc: _GenDC[_Opaque12]

    assert _GoodGenDC.model_validate({'dc': {'x': 'raw'}}).dc.x == 1

    # Aliased Json[bool | int] and Json[int | None] with outer constraint
    with pytest.raises(TypeError, match=r'_BadJsonAliasUnion\.x attaches the constraint'):
        class _BadJsonAliasUnion(SQLModelBase):
            x: Annotated[_Final12JsonBoolInt, Field(ge=1)]

    with pytest.raises(TypeError, match=r'_BadJsonAliasOpt\.x attaches the constraint'):
        class _BadJsonAliasOpt(SQLModelBase):
            x: Annotated[_Final12JsonOptInt, Field(ge=1)]


def test_final12_b1_root_model_nullable_not_false_positive_in_keeps_none() -> None:
    """Final12 B1 (Path A): ModelSchema ('model') is not a value-forwarding wrapper; _keeps_none must not descend into RootModel[int | None]['schema']."""
    class _NullableIntRoot(RootModel[int | None]):
        def __len__(self) -> int:
            return 0 if self.root is None else self.root

    class _WrapOnlyNonNull:
        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            inner = handler(source)
            assert inner['type'] == 'nullable'
            return core_schema.nullable_schema(
                core_schema.no_info_before_validator_function(lambda v: v, inner['schema']),
            )

    class _BMRootOpt(BaseModel):
        x: Annotated[_NullableIntRoot | None, _WrapOnlyNonNull(), Field(max_length=5)]

    assert _BMRootOpt.model_validate({'x': None}).x is None
    assert _BMRootOpt.model_validate({'x': 3}).x == _NullableIntRoot(3)
    assert _BMRootOpt.model_validate({'x': _NullableIntRoot(None)}).x == _NullableIntRoot(None)
    with pytest.raises(ValidationError):
        _ = _BMRootOpt.model_validate({'x': 10})

    class _SMRootOpt(SQLModelBase):
        x: Annotated[_NullableIntRoot | None, _WrapOnlyNonNull(), Field(max_length=5)]

    assert _SMRootOpt.model_validate({'x': None}).x is None
    assert _SMRootOpt.model_validate({'x': 3}).x == _NullableIntRoot(3)
    with pytest.raises(ValidationError):
        _ = _SMRootOpt.model_validate({'x': 10})


def test_final12_b1_root_model_resolve_ref_not_false_positive_in_traced_handler() -> None:
    """Final12 B1 (Path B): _TracedHandler.resolve_ref_schema must not treat RootModel['schema'] as a value-chain ref for the single RootModel class."""
    class _RecUnionRoot(RootModel[_Final12RecUnion]):
        def __len__(self) -> int:
            return 1

    class _InspectRootHook:
        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            s = handler(source)
            defn = handler.resolve_ref_schema(s)
            assert defn['type'] == 'model'
            _ = handler.resolve_ref_schema(defn['schema'])
            return core_schema.no_info_after_validator_function(lambda v: v, s)

    class _BMRootRec(BaseModel):
        x: Annotated[_RecUnionRoot, _InspectRootHook(), Field(max_length=5)]

    assert _BMRootRec.model_validate({'x': True}).x == _RecUnionRoot(True)

    class _SMRootRec(SQLModelBase):
        x: Annotated[_RecUnionRoot, _InspectRootHook(), Field(max_length=5)]

    assert _SMRootRec.model_validate({'x': True}).x == _RecUnionRoot(True)


def test_final12_r2_model_dataclass_wrapper_non_leak_guards() -> None:
    """Final12 R2: excluding model/dataclass from _VALUE_WRAPPER_TYPES does not leak union-wrapping hooks, deferred RootModel, or custom-schema dataclasses."""
    class _WrapRoot(RootModel[bool | int]):
        def __len__(self) -> int:
            return 1

    class _HookWrapInModel:
        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            return core_schema.model_schema(_WrapRoot, handler(source), root_model=True)

    with pytest.raises(TypeError, match=r'_BadHookModel\.x attaches the constraint'):
        class _BadHookModel(SQLModelBase):
            x: Annotated[bool | int, _HookWrapInModel(), Field(max_length=5)]

    @dataclasses.dataclass
    class _WrapDC:
        v: Any

        def __len__(self) -> int:
            return 1

    class _HookWrapInDC:
        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            args_schema = core_schema.dataclass_args_schema(
                '_WrapDC', [core_schema.dataclass_field('v', handler(source))],
            )
            return core_schema.dataclass_schema(_WrapDC, args_schema, ['v'])

    with pytest.raises(TypeError, match=r'_BadHookDC\.x attaches the constraint'):
        class _BadHookDC(SQLModelBase):
            x: Annotated[bool | int, _HookWrapInDC(), Field(max_length=5)]

    # Single RootModel[bool | int] with outer constraint is allowed (matches BaseModel)
    class _GoodRootConstrained(SQLModelBase):
        x: Annotated[_WrapRoot, Field(max_length=5)]

    assert _GoodRootConstrained.model_validate({'x': True}).x == _WrapRoot(True)

    # Deferred RootModel with bad internal union constraint is rejected when used as a field
    class _DeferredBadRoot(RootModel[Annotated[bool | int, Field(ge=10)]]):
        model_config = {'defer_build': True}

    with pytest.raises(TypeError, match=r'_BadDeferredRootField\.x attaches the constraint'):
        class _BadDeferredRootField(SQLModelBase):
            x: _DeferredBadRoot

    # Dataclass with custom __get_pydantic_core_schema__ returning a union is rejected when constrained
    @dataclasses.dataclass
    class _UnionDC:
        v: int

        @classmethod
        def __get_pydantic_core_schema__(
            cls, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            _ = (source, handler)
            return core_schema.union_schema([core_schema.bool_schema(), core_schema.int_schema()])

    with pytest.raises(TypeError, match=r'_BadUnionDC\.x attaches the constraint'):
        class _BadUnionDC(SQLModelBase):
            x: Annotated[_UnionDC, Field(ge=10)]

    # Hook wrapping int | None into nullable(model_schema(RootModel[int | None], inner)) is allowed (matches BaseModel)
    class _OptRoot(RootModel[int | None]):
        def __len__(self) -> int:
            return 0 if self.root is None else self.root

    class _HookNullableModel:
        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            return core_schema.nullable_schema(
                core_schema.model_schema(_OptRoot, handler(source), root_model=True),
            )

    class _GoodNullableModelHook(SQLModelBase):
        x: Annotated[int | None, _HookNullableModel(), Field(max_length=5)]

    assert _GoodNullableModelHook.model_validate({'x': None}).x is None
    assert _GoodNullableModelHook.model_validate({'x': 3}).x == _OptRoot(3)
    with pytest.raises(ValidationError):
        _ = _GoodNullableModelHook.model_validate({'x': 10})


class _Final13NullableAfterHook:
    def __get_pydantic_core_schema__(
        self, source: Any, handler: GetCoreSchemaHandler,
    ) -> core_schema.CoreSchema:
        _ = handler(source)
        return core_schema.nullable_schema(
            core_schema.no_info_after_validator_function(lambda v: v, core_schema.int_schema()),
        )


type _Final13RecNullableAfter = Annotated[_Final13RecNullableAfter, _Final13NullableAfterHook(), Field(ge=1)]


def test_final13_b1_hook_stripping_outer_wrapper_cannot_bypass_derivation() -> None:
    """Final13 B1: a hook stripping an outer wrapper to return an inner child must not bypass derivation via `theirs`."""
    class _WrapDefaultAfter:
        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            return core_schema.with_default_schema(
                core_schema.no_info_after_validator_function(lambda v: v, handler(source)),
                default=1,
            )

    class _StripOuterWrapper:
        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            inner = handler(source)
            if inner['type'] == 'default':
                return inner['schema']
            assert inner['type'] == 'nullable'
            return inner['schema']

    # Baseline proof on BaseModel: constraint falls on function-after(union) and crashes with bare TypeError on int.
    class _BMB1a(BaseModel):
        x: Annotated[str | int, _WrapDefaultAfter(), _StripOuterWrapper(), PydanticField(pattern='^a')]

    assert _BMB1a.model_validate({'x': 'abc'}).x == 'abc'
    with pytest.raises(TypeError, match="Unable to apply constraint 'pattern'"):
        _ = _BMB1a.model_validate({'x': 1})

    with pytest.raises(TypeError, match=r'_BadB1aStrInt\.x attaches the constraint'):
        class _BadB1aStrInt(SQLModelBase):
            x: Annotated[str | int, _WrapDefaultAfter(), _StripOuterWrapper(), PydanticField(pattern='^a')]

    with pytest.raises(TypeError, match=r'_BadB1aBoolInt\.x attaches the constraint'):
        class _BadB1aBoolInt(SQLModelBase):
            x: Annotated[bool | int, _WrapDefaultAfter(), _StripOuterWrapper(), Field(ge=10)]

    # Same bypass through below_nullable=True: Hook1 returns nullable(default(after(union))), Hook2 returns nullable(after(union)).
    class _WrapNullableDefaultAfter:
        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            return core_schema.nullable_schema(
                core_schema.with_default_schema(
                    core_schema.no_info_after_validator_function(lambda v: v, handler(source)),
                    default=1,
                ),
            )

    def _unwrap_default(s: core_schema.CoreSchema) -> core_schema.CoreSchema:
        if s['type'] == 'default':
            return s['schema']
        raise AssertionError(f"unexpected inner schema: {s['type']}")

    class _StripInnerDefault:
        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            outer = handler(source)
            assert outer['type'] == 'nullable'
            return core_schema.nullable_schema(_unwrap_default(outer['schema']))

    class _BMB1b(BaseModel):
        x: Annotated[str | int, _WrapNullableDefaultAfter(), _StripInnerDefault(), PydanticField(pattern='^a')]

    assert _BMB1b.model_validate({'x': 'abc'}).x == 'abc'
    with pytest.raises(TypeError, match="Unable to apply constraint 'pattern'"):
        _ = _BMB1b.model_validate({'x': 1})

    with pytest.raises(TypeError, match=r'_BadB1bNullable\.x attaches the constraint'):
        class _BadB1bNullable(SQLModelBase):
            x: Annotated[str | int, _WrapNullableDefaultAfter(), _StripInnerDefault(), PydanticField(pattern='^a')]

    # Single-hook Q1/Q3 bypass: stripping nullable or missing-sentinel (2.14) to return its inner child directly.
    with pytest.raises(TypeError, match=r'_BadB1cStripNone\.x attaches the constraint'):
        class _BadB1cStripNone(SQLModelBase):
            x: Annotated[int | None, _StripOuterWrapper(), Field(ge=1)]

    class _StripMissingIfWrapped:
        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            inner = handler(source)
            if inner['type'] == 'missing-sentinel' and (wrapped := inner.get('schema')) is not None:
                return wrapped
            return inner

    with pytest.raises(TypeError, match=r'_BadB1cStripUnset\.x attaches the constraint'):
        class _BadB1cStripUnset(SQLModelBase):
            x: Annotated[Unset | int, _StripMissingIfWrapped(), Field(ge=1)]


def test_final13_b2_recursive_alias_with_nullable_hook_does_not_recurse_infinitely() -> None:
    """Final13 B2: _non_null_part must carry followed refs back to _stands_for_union so recursive aliases do not hit RecursionError."""
    class _BMB2(BaseModel):
        x: _Final13RecNullableAfter

    assert _BMB2.model_validate({'x': None}).x is None
    assert _BMB2.model_validate({'x': 5}).x == 5
    with pytest.raises(ValidationError):
        _ = _BMB2.model_validate({'x': 0})

    class _SMB2(SQLModelBase):
        x: _Final13RecNullableAfter

    assert _SMB2.model_validate({'x': None}).x is None
    assert _SMB2.model_validate({'x': 5}).x == 5
    with pytest.raises(ValidationError):
        _ = _SMB2.model_validate({'x': 0})


def test_final13_supplemental_guards() -> None:
    """Final13 supplemental guards: validator json_schema_input_type, PlainSerializer return_type, inherited extra forward ref, defer_build reset across entry points, custom nullable ref."""
    # @field_validator json_schema_input_type with union constraint is rejected
    with pytest.raises(TypeError, match=r'_BadFVInputType\.x attaches the constraint'):
        class _BadFVInputType(SQLModelBase):
            x: int

            @field_validator('x', mode='before', json_schema_input_type=Annotated[bool | int, Field(ge=1)])
            @classmethod
            def _coerce(cls, v: Any) -> int:
                return int(v)

    # PlainSerializer return_type with union constraint is rejected
    with pytest.raises(TypeError, match=r'_BadPSReturnType\.x attaches the constraint'):
        class _BadPSReturnType(SQLModelBase):
            x: Annotated[int, PlainSerializer(lambda v: v, return_type=Annotated[bool | int, Field(ge=1)])]

    # Inherited __pydantic_extra__ from extra='forbid' parent checked on extra='allow' child during model_rebuild()
    class _ForbidParent(SQLModelBase):
        __pydantic_extra__: dict[str, '_LocalExtraUnion']  # pyright: ignore[reportInvalidTypeForm]  # forward ref defined below for model_rebuild()

    class _AllowChild(_ForbidParent):
        model_config: typing.ClassVar[SQLModelExtConfig] = SQLModelExtConfig(extra='allow')

    assert not _AllowChild.__pydantic_complete__
    _LocalExtraUnion = Annotated[bool | int, Field(ge=1)]
    _ = _LocalExtraUnion
    with pytest.raises(TypeError, match=r'_AllowChild\.__pydantic_extra__ attaches the constraint'):
        _ = _AllowChild.model_rebuild()
    assert not _AllowChild.__pydantic_complete__

    # defer_build=True rejected model stays rejected across init, model_validate, and model_json_schema
    class _DeferredBad(SQLModelBase):
        model_config: typing.ClassVar[SQLModelExtConfig] = SQLModelExtConfig(defer_build=True)
        x: Annotated[bool | int, Field(ge=1)]

    with pytest.raises(TypeError, match=r'_DeferredBad\.x attaches the constraint'):
        _ = _DeferredBad(x=5)
    with pytest.raises(TypeError, match=r'_DeferredBad\.x attaches the constraint'):
        _ = _DeferredBad(x=5)
    with pytest.raises(TypeError, match=r'_DeferredBad\.x attaches the constraint'):
        _ = _DeferredBad.model_validate({'x': 5})
    with pytest.raises(TypeError, match=r'_DeferredBad\.x attaches the constraint'):
        _ = _DeferredBad.model_json_schema()

    # Custom type returning nullable_schema WITH ref crashes BaseModel on None and is rejected; WITHOUT ref is allowed
    class _CustomNullableRef:
        @classmethod
        def __get_pydantic_core_schema__(
            cls, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            _ = (source, handler)
            return core_schema.nullable_schema(
                core_schema.no_info_before_validator_function(lambda v: v, core_schema.int_schema()),
                ref='final13_custom_nullable_ref',
            )

    class _BMCustomRef(BaseModel):
        x: Annotated[_CustomNullableRef, Field(ge=1)]

    with pytest.raises(TypeError, match="Unable to apply constraint 'ge'"):
        _ = _BMCustomRef.model_validate({'x': None})

    with pytest.raises(TypeError, match=r'_BadCustomNullableRef\.x attaches the constraint'):
        class _BadCustomNullableRef(SQLModelBase):
            x: Annotated[_CustomNullableRef, Field(ge=1)]

    class _CustomNullablePlain:
        @classmethod
        def __get_pydantic_core_schema__(
            cls, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            _ = (source, handler)
            return core_schema.nullable_schema(
                core_schema.no_info_before_validator_function(lambda v: v, core_schema.int_schema()),
            )

    class _GoodCustomNullablePlain(SQLModelBase):
        x: Annotated[_CustomNullablePlain, Field(ge=1)]

    assert _GoodCustomNullablePlain.model_validate({'x': None}).x is None
    assert _GoodCustomNullablePlain.model_validate({'x': 5}).x == 5


class _Final13NullBeforeSelf:
    def __get_pydantic_core_schema__(
        self, source: Any, handler: GetCoreSchemaHandler,
    ) -> core_schema.CoreSchema:
        return core_schema.nullable_schema(
            core_schema.no_info_before_validator_function(lambda v: v, handler(source)),
        )


type _Final13RecMutA = Annotated[_Final13RecMutB, _Final13NullableAfterHook(), Field(ge=1)]
type _Final13RecMutB = Annotated[_Final13RecMutA, _Final13NullableAfterHook(), Field(ge=1)]
type _Final13RecKeepNone = Annotated[_Final13RecKeepNone, _Final13NullBeforeSelf(), Field(ge=1)]


def test_final13_r2_branch2_non_null_as_is_and_recursion_guards() -> None:
    """Final13 R2: guards branch (2) non_null_as_is (kills dropping it), non-union strip, multi-layer nullable, and mutual/keeps_none recursion termination."""
    class _CoalesceToInt:
        @classmethod
        def __get_pydantic_core_schema__(
            cls, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            _ = (source, handler)
            return core_schema.no_info_after_validator_function(
                lambda v: 0 if v is None else v,
                core_schema.nullable_schema(core_schema.int_schema()),
            )

    class _RebuildNullable:
        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            inner = handler(source)
            assert inner['type'] == 'nullable'
            return core_schema.nullable_schema(inner['schema'])

    # Branch (2) guard: PlainSerializer and nullable(s['schema']) on a custom type with internal nullable
    class _BMCoalesceSer(BaseModel):
        x: Annotated[_CoalesceToInt | None, PlainSerializer(lambda v: v), Field(ge=1)]

    class _SMCoalesceSer(SQLModelBase):
        x: Annotated[_CoalesceToInt | None, PlainSerializer(lambda v: v), Field(ge=1)]

    assert _BMCoalesceSer.model_validate({'x': None}).x is None
    assert _SMCoalesceSer.model_validate({'x': None}).x is None
    assert _SMCoalesceSer.model_validate({'x': 5}).x == 5
    with pytest.raises(ValidationError):
        _ = _SMCoalesceSer.model_validate({'x': 0})

    class _SMCoalesceRebuild(SQLModelBase):
        x: Annotated[_CoalesceToInt | None, _RebuildNullable(), Field(ge=1)]

    assert _SMCoalesceRebuild.model_validate({'x': None}).x is None
    assert _SMCoalesceRebuild.model_validate({'x': 5}).x == 5

    # Stripping default / custom-error around a non-union int stays allowed (matches BaseModel)
    class _WrapDefault:
        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            return core_schema.with_default_schema(handler(source), default=5)

    class _WrapCustomErr:
        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            return core_schema.custom_error_schema(handler(source), custom_error_type='my_err')

    class _StripInner:
        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            inner = handler(source)
            if inner['type'] == 'default':
                return inner['schema']
            assert inner['type'] == 'custom-error'
            return inner['schema']

    class _SMStripDefaultInt(SQLModelBase):
        x: Annotated[int, _WrapDefault(), _StripInner(), Field(ge=1)]

    class _SMStripCustomErrInt(SQLModelBase):
        x: Annotated[int, _WrapCustomErr(), _StripInner(), Field(ge=1)]

    assert _SMStripDefaultInt.model_validate({'x': 5}).x == 5
    assert _SMStripCustomErrInt.model_validate({'x': 5}).x == 5

    # Multi-layer nullable: nullable(nullable(int)) -> nullable(int) allowed; -> bare int rejected
    def _unwrap_nullable(s: core_schema.CoreSchema) -> core_schema.CoreSchema:
        assert s['type'] == 'nullable'
        return s['schema']

    class _DoubleNullable:
        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            return core_schema.nullable_schema(handler(source))

    class _StripToSingleNullable:
        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            return core_schema.nullable_schema(_unwrap_nullable(_unwrap_nullable(handler(source))))

    class _StripAllNullables:
        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            return _unwrap_nullable(_unwrap_nullable(handler(source)))

    class _SMDoubleNullKeep(SQLModelBase):
        x: Annotated[int | None, _DoubleNullable(), _StripToSingleNullable(), Field(ge=1)]

    assert _SMDoubleNullKeep.model_validate({'x': None}).x is None
    assert _SMDoubleNullKeep.model_validate({'x': 5}).x == 5

    with pytest.raises(TypeError, match=r'_BadDoubleNullStripAll\.x attaches the constraint'):
        class _BadDoubleNullStripAll(SQLModelBase):
            x: Annotated[int | None, _DoubleNullable(), _StripAllNullables(), Field(ge=1)]

    # Mutual recursion with _non_null_part and self-recursion with _keeps_none terminate cleanly
    class _BMMutRec(BaseModel):
        x: _Final13RecMutA

    class _SMMutRec(SQLModelBase):
        x: _Final13RecMutA

    assert _BMMutRec.model_validate({'x': None}).x is None
    assert _SMMutRec.model_validate({'x': None}).x is None
    assert _SMMutRec.model_validate({'x': 5}).x == 5

    with pytest.raises(TypeError, match=r'_BadRecKeepNone\.x attaches the constraint'):
        class _BadRecKeepNone(SQLModelBase):
            x: _Final13RecKeepNone


type _Final14Union = bool | int
type _Final14Nullable = int | None
type _Final14PlainInt = int


def test_final14_b1_inplace_schema_ref_mutation_cannot_bypass_derivation() -> None:
    """Final14 B1: mutating `schema_ref` in place on an obtained `definition-ref` must not pass `theirs`."""
    class _MutateRefInPlace:
        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            plain_ref = handler.generate_schema(_Final14PlainInt)
            assert plain_ref['type'] == 'definition-ref'
            inner = handler(source)
            assert inner['type'] == 'definition-ref'
            inner['schema_ref'] = plain_ref['schema_ref']
            return inner

    class _MutateInnerRefInPlace:
        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            plain_ref = handler.generate_schema(_Final14PlainInt)
            assert plain_ref['type'] == 'definition-ref'
            inner = handler(source)
            assert inner['type'] == 'nullable'
            nested: Any = inner['schema']
            assert nested['type'] == 'definition-ref'
            nested['schema_ref'] = plain_ref['schema_ref']
            return inner

    # By Q3, turning a declared union alias into a single type via in-place schema_ref mutation must be rejected,
    # just like returning handler.generate_schema(_Final14PlainInt) directly.
    with pytest.raises(TypeError, match=r'_BadMutateUnionRef\.x attaches the constraint'):
        class _BadMutateUnionRef(SQLModelBase):
            x: Annotated[_Final14Union, _MutateRefInPlace(), Field(ge=1)]

    with pytest.raises(TypeError, match=r'_BadMutateNullableRef\.x attaches the constraint'):
        class _BadMutateNullableRef(SQLModelBase):
            x: Annotated[_Final14Nullable, _MutateRefInPlace(), Field(ge=1)]

    with pytest.raises(TypeError, match=r'_BadMutateInnerUnionRef\.x attaches the constraint'):
        class _BadMutateInnerUnionRef(SQLModelBase):
            x: Annotated[_Final14Union | None, _MutateInnerRefInPlace(), Field(ge=1)]


def test_final14_b2_reusable_hook_ref_isolated_across_positions() -> None:
    """Final14 B2: a hook returning a schema with a fixed `ref` at two positions in one field must neither FP nor FN."""
    class _FixedRefHook:
        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            _ = handler(source)
            return core_schema.int_schema(ref='final14-fixed-hook-ref')

    # B2a (false positive): valid int+ge=1 followed by unconstrained union with the same hook ref
    class _BMValidWithLaterUnion(BaseModel):
        x: tuple[
            Annotated[int, _FixedRefHook(), Field(ge=1)],
            Annotated[_Final14Union, _FixedRefHook()],
        ]

    assert _BMValidWithLaterUnion.model_validate({'x': (5, 2)}).x == (5, 2)

    class _SMValidWithLaterUnion(SQLModelBase):
        x: tuple[
            Annotated[int, _FixedRefHook(), Field(ge=1)],
            Annotated[_Final14Union, _FixedRefHook()],
        ]

    assert _SMValidWithLaterUnion.model_validate({'x': (5, 2)}).x == (5, 2)

    # B2b (false negative): invalid union+ge=1 followed by unconstrained int with the same hook ref
    with pytest.raises(TypeError, match=r'_BadUnionWithLaterInt\.x attaches the constraint'):
        class _BadUnionWithLaterInt(SQLModelBase):
            x: tuple[
                Annotated[_Final14Union, _FixedRefHook(), Field(ge=1)],
                Annotated[int, _FixedRefHook()],
            ]


def test_final14_supplemental_guards() -> None:
    """Final14 supplemental guards: all library field_types aliases, field_validator json_schema_input_type, inherited extra, table metadata cleanup, defer_build repeat failure."""
    import sqlmodel_ext.field_types as ft

    # 1. Every public field_types alias + | None + partial=True produces zero union-constraint false positives
    tested = 0
    for name in dir(ft):
        if name.startswith('_') or name in ('max_length_of', 'Array', 'Numeric', 'Decimal', 'Annotated', 'Any', 'Field'):
            continue
        obj: Any = getattr(ft, name)
        if isinstance(obj, (types.ModuleType, types.FunctionType)):
            continue
        try:
            base_cls = type(f'_F14Base_{name}', (SQLModelBase,), {'__annotations__': {'a': obj, 'b': obj | None}})
            _ = type(f'_F14Patch_{name}', (base_cls,), {}, partial=True)
            tested += 1
        except TypeError as exc:
            if 'attaches the constraint' in str(exc):
                pytest.fail(f'Unexpected union-constraint rejection on field_types.{name}: {exc}')
        except Exception:
            pass
    assert tested >= 50

    # 2. @field_validator(json_schema_input_type=...) with constrained union is rejected
    with pytest.raises(TypeError, match=r'_BadFVJsonInput\.x attaches the constraint'):
        class _BadFVJsonInput(SQLModelBase):
            x: int

            @field_validator('x', mode='before', json_schema_input_type=Annotated[bool | int, Field(ge=1)])
            @classmethod
            def _coerce(cls, v: Any) -> int:
                return int(v)

    # 3. Inherited __pydantic_extra__ from extra='forbid' base checked when subclass enables extra='allow'
    class _ForbidBaseWithExtra(SQLModelBase):
        __pydantic_extra__: dict[str, Annotated[bool | int, PydanticField(ge=1)]]

    with pytest.raises(TypeError, match=r'_AllowChildInheritsExtra\.__pydantic_extra__ attaches the constraint'):
        class _AllowChildInheritsExtra(_ForbidBaseWithExtra):
            model_config = SQLModelExtConfig(extra='allow')

    # 4. table=True failing __pydantic_on_complete__ leaves no table registered in SQLModel.metadata
    with pytest.raises(TypeError, match=r'_F14BadTable\.x attaches the constraint'):
        class _F14BadTable(SQLModelBase, table=True):
            id: int | None = Field(default=None, primary_key=True)
            x: Annotated[bool | int, Field(ge=10)] = Field(sa_type=JSON)
    assert '_f14badtable' not in SQLModel.metadata.tables

    # 5. table=True BeforeValidator + sqlmodel.Field allowed (hoisted before validator) vs pydantic.Field rejected
    class _F14TableBvSqlmodel(SQLModelBase, table=True):
        id: int | None = Field(default=None, primary_key=True)
        x: Annotated[str | None, BeforeValidator(lambda v: v), Field(min_length=1)] = None

    assert _F14TableBvSqlmodel.model_validate({'x': None}).x is None
    assert _F14TableBvSqlmodel.model_validate({'x': 'ok'}).x == 'ok'

    with pytest.raises(TypeError, match=r'_F14TableBvPydantic\.x attaches the constraint'):
        class _F14TableBvPydantic(SQLModelBase, table=True):
            id: int | None = Field(default=None, primary_key=True)
            x: Annotated[str | None, BeforeValidator(lambda v: v), PydanticField(min_length=1)] = None

    # 6. defer_build=True failure stays rejected across init, model_validate, model_json_schema, and model_rebuild
    class _F14DeferBad(SQLModelBase):
        model_config = SQLModelExtConfig(defer_build=True)
        x: Annotated[bool | int, Field(ge=1)]

    with pytest.raises(TypeError, match=r'_F14DeferBad\.x attaches the constraint'):
        _ = _F14DeferBad(x=5)
    with pytest.raises(TypeError, match=r'_F14DeferBad\.x attaches the constraint'):
        _ = _F14DeferBad(x=5)
    with pytest.raises(TypeError, match=r'_F14DeferBad\.x attaches the constraint'):
        _ = _F14DeferBad.model_validate({'x': 5})
    with pytest.raises(TypeError, match=r'_F14DeferBad\.x attaches the constraint'):
        _ = _F14DeferBad.model_json_schema()
    with pytest.raises(TypeError, match=r'_F14DeferBad\.x attaches the constraint'):
        _ = _F14DeferBad.model_rebuild()


type _Final14RecBV = list[Annotated['_Final14RecBV', BeforeValidator(lambda v: v), Field(min_length=1)]] | None
type _Final14RecOk = list['_Final14RecOk'] | Annotated[int, Field(ge=1)] | None
type _Final14AliasToUnion = _Final14Union


def test_final14_r2_b1_result_wrapper_over_fixed_ref_not_polluted_by_later_union() -> None:
    """Final14 R2-B1: _result_schema wrappers over a valid fixed-ref int must not FP when a later unconstrained union reuses the same ref with int_schema."""
    class _FixedRefInt:
        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            _ = handler(source)
            return core_schema.int_schema(ref='final14-r2-b1-fixed-ref')

    class _WrapDefault:
        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            return core_schema.with_default_schema(handler(source), default=5)

    class _WrapCustomError:
        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            return core_schema.custom_error_schema(handler(source), custom_error_type='e', custom_error_message='e')

    class _WrapJson:
        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            return core_schema.json_schema(handler(source))

    class _WrapDefs:
        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            return core_schema.definitions_schema(handler(source), [])

    class _WrapChain:
        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            return core_schema.chain_schema([core_schema.any_schema(), handler(source)])

    cases: list[tuple[str, Any, tuple[Any, int]]] = [
        ('before', BeforeValidator(lambda v: v), (5, 2)),
        ('default', _WrapDefault(), (5, 2)),
        ('custom_error', _WrapCustomError(), (5, 2)),
        ('json', _WrapJson(), ('5', 2)),
        ('definitions', _WrapDefs(), (5, 2)),
        ('chain', _WrapChain(), (5, 2)),
    ]
    for label, wrapper, sample in cases:
        ann = tuple[Annotated[int, _FixedRefInt(), wrapper, Field(ge=1)], Annotated[_Final14Union, _FixedRefInt()]]
        bm_cls = create_model(f'_BMR2B1_{label}', x=(ann, ...))
        assert bm_cls.model_validate({'x': sample}).model_dump() == {'x': (5, 2)}

        sm_cls = type(f'_SMR2B1_{label}', (SQLModelBase,), {'__annotations__': {'x': ann}})
        assert sm_cls.model_validate({'x': sample}).model_dump() == {'x': (5, 2)}


def test_final14_r2_fixed_ref_after_nullable_recursive_and_resolved_mutation_guards() -> None:
    """Final14 R2 guards: _frozen definition capture (kills M3), nullable-ref overwrite, direct-ref overwrite, recursive alias, resolved-ref mutation."""
    class _FixedRefInt:
        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            _ = handler(source)
            return core_schema.int_schema(ref='final14-r2-after-ref')

    # 1. AfterValidator over fixed-ref: valid int+after+ge=1 followed by union passes; union+after+ge=1 followed by int rejected (kills _frozen M3)
    class _SMValidAfterRef(SQLModelBase):
        x: tuple[
            Annotated[int, _FixedRefInt(), AfterValidator(lambda v: v), Field(ge=1)],
            Annotated[_Final14Union, _FixedRefInt()],
        ]

    assert _SMValidAfterRef.model_validate({'x': (5, 2)}).x == (5, 2)

    with pytest.raises(TypeError, match=r'_BadUnionAfterRef\.x attaches the constraint'):
        class _BadUnionAfterRef(SQLModelBase):
            x: tuple[
                Annotated[_Final14Union, _FixedRefInt(), AfterValidator(lambda v: v), Field(ge=1)],
                Annotated[int, _FixedRefInt()],
            ]

    # 2. Nullable with ref overwritten later by int: Pydantic copies nullable at Ge(1) time -> crashes on None -> must reject
    class _MakeNullRef:
        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            _ = handler(source)
            return core_schema.nullable_schema(core_schema.int_schema(), ref='final14-r2-null-ref')

    class _MakeIntSameNullRef:
        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            _ = handler(source)
            return core_schema.int_schema(ref='final14-r2-null-ref')

    class _BMNullThenInt(BaseModel):
        x: tuple[
            Annotated[int | None, _MakeNullRef(), Field(ge=1)],
            Annotated[int, _MakeIntSameNullRef()],
        ]

    with pytest.raises(TypeError, match="Unable to apply constraint 'ge'"):
        _ = _BMNullThenInt.model_validate({'x': (None, 1)})

    with pytest.raises(TypeError, match=r'_BadNullThenInt\.x attaches the constraint'):
        class _BadNullThenInt(SQLModelBase):
            x: tuple[
                Annotated[int | None, _MakeNullRef(), Field(ge=1)],
                Annotated[int, _MakeIntSameNullRef()],
            ]

    # 3. BeforeValidator over fixed-ref int overwritten later by nullable(int): Pydantic validates against current nullable -> crashes on None -> must reject
    class _BMIntBvThenNull(BaseModel):
        x: tuple[
            Annotated[int, _MakeIntSameNullRef(), BeforeValidator(lambda v: v), Field(ge=1)],
            Annotated[int | None, _MakeNullRef()],
        ]

    with pytest.raises(TypeError, match="Unable to apply constraint 'ge'"):
        _ = _BMIntBvThenNull.model_validate({'x': (None, None)})

    with pytest.raises(TypeError, match=r'_BadIntBvThenNull\.x attaches the constraint'):
        class _BadIntBvThenNull(SQLModelBase):
            x: tuple[
                Annotated[int, _MakeIntSameNullRef(), BeforeValidator(lambda v: v), Field(ge=1)],
                Annotated[int | None, _MakeNullRef()],
            ]

    # 4. Recursive alias: back-edge constraint behind BeforeValidator rejected; valid leaf constraint allowed
    with pytest.raises(TypeError, match=r'_BadRecBV\.x attaches the constraint'):
        class _BadRecBV(SQLModelBase):
            x: _Final14RecBV

    class _GoodRecOk(SQLModelBase):
        x: _Final14RecOk

    assert _GoodRecOk.model_validate({'x': [1, [2, None]]}).x == [1, [2, None]]

    # 5. In-place schema_ref mutation on a definition-ref obtained via resolve_ref_schema rejected
    class _MutateResolvedRef:
        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            plain_ref = handler.generate_schema(_Final14PlainInt)
            assert plain_ref['type'] == 'definition-ref'
            resolved = handler.resolve_ref_schema(handler(source))
            assert resolved['type'] == 'definition-ref'
            resolved['schema_ref'] = plain_ref['schema_ref']
            return resolved

    with pytest.raises(TypeError, match=r'_BadMutateResolvedRef\.x attaches the constraint'):
        class _BadMutateResolvedRef(SQLModelBase):
            x: Annotated[_Final14AliasToUnion, _MutateResolvedRef(), Field(ge=1)]


def test_final14_r3_b1_peek_overwriting_ref_before_constraint_or_after() -> None:
    """Final14 R3-B1: _Meaning must preserve the first-observed definition separately from the validated definition when a hook peeks another type sharing the same ref."""
    class _FixedRef:
        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            _ = handler(source)
            return core_schema.int_schema(ref='final14-r3-b1-ref')

    class _PeekIntReturnMine:
        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            inner = handler(source)
            _ = handler.generate_schema(Annotated[int, _FixedRef()])
            return inner

    class _PeekUnionReturnMine:
        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            inner = handler(source)
            _ = handler.generate_schema(Annotated[_Final14Union, _FixedRef()])
            return inner

    # 1a (FN): U -> FixedRef -> PeekIntReturnMine -> ge=1 must still be rejected per Q3
    with pytest.raises(TypeError, match=r'_BadPeekIntDirect\.x attaches the constraint'):
        class _BadPeekIntDirect(SQLModelBase):
            x: Annotated[_Final14Union, _FixedRef(), _PeekIntReturnMine(), Field(ge=1)]

    # 1b (FP): int -> FixedRef -> PeekUnionReturnMine -> ge=1 is valid on BaseModel and must be allowed
    class _BMPeekUnionDirect(BaseModel):
        x: Annotated[int, _FixedRef(), _PeekUnionReturnMine(), Field(ge=1)]

    assert _BMPeekUnionDirect.model_validate({'x': 5}).x == 5

    class _SMPeekUnionDirect(SQLModelBase):
        x: Annotated[int, _FixedRef(), _PeekUnionReturnMine(), Field(ge=1)]

    assert _SMPeekUnionDirect.model_validate({'x': 5}).x == 5

    # 1c (FN): U -> FixedRef -> PeekIntReturnMine -> AfterValidator -> ge=1 must still be rejected
    with pytest.raises(TypeError, match=r'_BadPeekIntAfter\.x attaches the constraint'):
        class _BadPeekIntAfter(SQLModelBase):
            x: Annotated[_Final14Union, _FixedRef(), _PeekIntReturnMine(), AfterValidator(lambda v: v), Field(ge=1)]

    # 1d (FP): int -> FixedRef -> PeekUnionReturnMine -> AfterValidator -> ge=1 is valid on BaseModel and must be allowed
    class _BMPeekUnionAfter(BaseModel):
        x: Annotated[int, _FixedRef(), _PeekUnionReturnMine(), AfterValidator(lambda v: v), Field(ge=1)]

    assert _BMPeekUnionAfter.model_validate({'x': 5}).x == 5

    class _SMPeekUnionAfter(SQLModelBase):
        x: Annotated[int, _FixedRef(), _PeekUnionReturnMine(), AfterValidator(lambda v: v), Field(ge=1)]

    assert _SMPeekUnionAfter.model_validate({'x': 5}).x == 5


def test_final14_r3_meaning_and_observe_guards() -> None:
    """Final14 R3 guards: kills recorded/_observe, _frozen/_observe, _observe-no-overwrite mutations, plus dual-constrained, alternating 3-slot, and mutate-restore refs."""
    class _FixedRef:
        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            _ = handler(source)
            return core_schema.int_schema(ref='final14-r3-guard-ref')

    # 1. Copy-then-before inside one hook (kills dropping recorded's `_observe`)
    class _CopyAndBefore:
        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            return core_schema.no_info_before_validator_function(lambda v: v, handler(source).copy())

    class _SMCopyBefore(SQLModelBase):
        x: tuple[
            Annotated[int, _FixedRef(), _CopyAndBefore(), Field(ge=1)],
            Annotated[_Final14Union, _FixedRef()],
        ]

    assert _SMCopyBefore.model_validate({'x': (5, 2)}).x == (5, 2)

    # 2. Obtain ref, peek union overwriting same ref, then wrap original ref in before (kills dropping `_frozen`'s `_observe` AND kills `_observe` overwriting existing records)
    class _PeekUnionWrapBefore:
        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            inner = handler(source)
            _ = handler.generate_schema(Annotated[_Final14Union, _FixedRef()])
            return core_schema.no_info_before_validator_function(lambda v: v, inner)

    class _BMPeekWrapBefore(BaseModel):
        x: Annotated[int, _FixedRef(), _PeekUnionWrapBefore(), Field(ge=1)]

    assert _BMPeekWrapBefore.model_validate({'x': 5}).x == 5

    class _SMPeekWrapBefore(SQLModelBase):
        x: Annotated[int, _FixedRef(), _PeekUnionWrapBefore(), Field(ge=1)]

    assert _SMPeekWrapBefore.model_validate({'x': 5}).x == 5

    # 2b. Obtain ref directly from a TypeAliasType (no prior hook `recorded`), overwrite that ref via a union hook, then wrap original ref in before (kills dropping `_frozen`'s `_observe` AND kills `_observe` overwriting)
    class _OverwriteGivenRef:
        def __init__(self, target_ref: str) -> None:
            self.target_ref = target_ref

        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            _ = handler(source)
            return core_schema.int_schema(ref=self.target_ref)

    class _PeekOverwriteAliasRefWrapBefore:
        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            inner = handler(source)
            assert inner['type'] == 'definition-ref'
            _ = handler.generate_schema(Annotated[_Final14Union, _OverwriteGivenRef(inner['schema_ref'])])
            return core_schema.no_info_before_validator_function(lambda v: v, inner)

    class _BMOverwriteAliasBefore(BaseModel):
        x: Annotated[_Final14PlainInt, _PeekOverwriteAliasRefWrapBefore(), Field(ge=1)]

    assert _BMOverwriteAliasBefore.model_validate({'x': 5}).x == 5

    class _SMOverwriteAliasBefore(SQLModelBase):
        x: Annotated[_Final14PlainInt, _PeekOverwriteAliasRefWrapBefore(), Field(ge=1)]

    assert _SMOverwriteAliasBefore.model_validate({'x': 5}).x == 5

    # 3. Both positions constrained + wrapped; 3 positions alternating U / int / U and int / U / int
    class _SMBothConstrained(SQLModelBase):
        x: tuple[
            Annotated[int, _FixedRef(), BeforeValidator(lambda v: v), Field(ge=1)],
            Annotated[int, _FixedRef(), BeforeValidator(lambda v: v), Field(le=10)],
        ]

    assert _SMBothConstrained.model_validate({'x': (5, 5)}).x == (5, 5)

    class _SMAltOk(SQLModelBase):
        x: tuple[
            Annotated[_Final14Union, _FixedRef()],
            Annotated[int, _FixedRef(), BeforeValidator(lambda v: v), Field(ge=1)],
            Annotated[_Final14Union, _FixedRef()],
        ]

    assert _SMAltOk.model_validate({'x': (1, 5, 2)}).x == (1, 5, 2)

    with pytest.raises(TypeError, match=r'_BadAltMid\.x attaches the constraint'):
        class _BadAltMid(SQLModelBase):
            x: tuple[
                Annotated[int, _FixedRef()],
                Annotated[_Final14Union, _FixedRef(), BeforeValidator(lambda v: v), Field(ge=1)],
                Annotated[int, _FixedRef()],
            ]

    # 4. Mutate schema_ref then restore original ref in same hook
    class _MutateThenRestore:
        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            plain_ref = handler.generate_schema(_Final14PlainInt)
            assert plain_ref['type'] == 'definition-ref'
            inner = handler(source)
            assert inner['type'] == 'definition-ref'
            orig = inner['schema_ref']
            inner['schema_ref'] = plain_ref['schema_ref']
            inner['schema_ref'] = orig
            return inner

    class _SMRestoreOk(SQLModelBase):
        x: Annotated[_Final14PlainInt, _MutateThenRestore(), Field(ge=1)]

    assert _SMRestoreOk.model_validate({'x': 5}).x == 5

    with pytest.raises(TypeError, match=r'_BadRestoreUnion\.x attaches the constraint'):
        class _BadRestoreUnion(SQLModelBase):
            x: Annotated[_Final14Union, _MutateThenRestore(), Field(ge=1)]


def test_final14_r4_made_validated_interleaving_guards() -> None:
    """Final14 R4 guards: peek-nullable, freeze-then-peek, multi-constraint ge+le, and 3-stage overwrite matching BaseModel."""
    class _MakeIntRef:
        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            _ = handler(source)
            return core_schema.int_schema(ref='final14-r4-ref')

    class _MakeNullRef:
        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            _ = handler(source)
            return core_schema.nullable_schema(core_schema.int_schema(), ref='final14-r4-ref')

    class _PeekNullReturnMine:
        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            inner = handler(source)
            _ = handler.generate_schema(Annotated[int | None, _MakeNullRef()])
            return inner

    class _PeekUnionReturnMine:
        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            inner = handler(source)
            _ = handler.generate_schema(Annotated[_Final14Union, _MakeIntRef()])
            return inner

    class _PeekIntReturnMine:
        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            inner = handler(source)
            _ = handler.generate_schema(Annotated[int, _MakeIntRef()])
            return inner

    # 1. Peek nullable -> direct / AfterValidator / BeforeValidator: BaseModel crashes on None -> rejected
    peek_null_cases: list[tuple[str, Any]] = [
        ('direct', Annotated[int, _MakeIntRef(), _PeekNullReturnMine(), Field(ge=1)]),
        ('after', Annotated[int, _MakeIntRef(), _PeekNullReturnMine(), AfterValidator(lambda v: v), Field(ge=1)]),
        ('before', Annotated[int, _MakeIntRef(), _PeekNullReturnMine(), BeforeValidator(lambda v: v), Field(ge=1)]),
    ]
    for label, ann in peek_null_cases:
        bm_cls = create_model(f'_BMPeekNull_{label}', x=(ann, ...))
        with pytest.raises(TypeError, match="Unable to apply constraint 'ge'"):
            _ = bm_cls.model_validate({'x': None})
        with pytest.raises(TypeError, match=rf'_BadPeekNull_{label}\.x attaches the constraint'):
            _ = type(f'_BadPeekNull_{label}', (SQLModelBase,), {'__annotations__': {'x': ann}})

    # 2. Multiple constraints ge=1, le=10 + freeze-then-peek (bidirectional)
    class _SMMultiOk(SQLModelBase):
        x: Annotated[int, _MakeIntRef(), _PeekUnionReturnMine(), Field(ge=1), Field(le=10)]

    assert _SMMultiOk.model_validate({'x': 5}).x == 5

    with pytest.raises(TypeError, match=r'_BadMultiU\.x attaches the constraint'):
        class _BadMultiU(SQLModelBase):
            x: Annotated[_Final14Union, _MakeIntRef(), _PeekIntReturnMine(), Field(ge=1), Field(le=10)]

    class _SMFreezeThenPeekOk(SQLModelBase):
        x: Annotated[int, _MakeIntRef(), AfterValidator(lambda v: v), _PeekUnionReturnMine(), Field(ge=1)]

    assert _SMFreezeThenPeekOk.model_validate({'x': 5}).x == 5

    with pytest.raises(TypeError, match=r'_BadFreezeThenPeekU\.x attaches the constraint'):
        class _BadFreezeThenPeekU(SQLModelBase):
            x: Annotated[_Final14Union, _MakeIntRef(), AfterValidator(lambda v: v), _PeekIntReturnMine(), Field(ge=1)]

    # 3. 3-stage overwrite: int -> peek-union(int) -> ge=1 -> later null allowed; int -> peek-null -> ge=1 -> later int rejected
    class _BM3StageOk(BaseModel):
        x: tuple[
            Annotated[int, _MakeIntRef(), _PeekUnionReturnMine(), Field(ge=1)],
            Annotated[int | None, _MakeNullRef()],
        ]

    assert _BM3StageOk.model_validate({'x': (5, None)}).x == (5, None)

    class _SM3StageOk(SQLModelBase):
        x: tuple[
            Annotated[int, _MakeIntRef(), _PeekUnionReturnMine(), Field(ge=1)],
            Annotated[int | None, _MakeNullRef()],
        ]

    assert _SM3StageOk.model_validate({'x': (5, None)}).x == (5, None)

    class _BM3StageBad(BaseModel):
        x: tuple[
            Annotated[int, _MakeIntRef(), _PeekNullReturnMine(), Field(ge=1)],
            Annotated[int, _MakeIntRef()],
        ]

    with pytest.raises(TypeError, match="Unable to apply constraint 'ge'"):
        _ = _BM3StageBad.model_validate({'x': (None, 5)})

    with pytest.raises(TypeError, match=r'_Bad3Stage\.x attaches the constraint'):
        class _Bad3Stage(SQLModelBase):
            x: tuple[
                Annotated[int, _MakeIntRef(), _PeekNullReturnMine(), Field(ge=1)],
                Annotated[int, _MakeIntRef()],
            ]


type _Final15Union = int | str
type _Final15RecAfter = list[Annotated[_Final15RecAfter, AfterValidator(lambda v: v), Field(min_length=1)]] | int
type _Final15GenPlain[T] = Annotated[T, PlainValidator(lambda v: 1), Field(ge=1)]


def test_final15_b1_fixed_ref_overwritten_after_after_or_wrap_validator_rejected() -> None:
    """B1: a fixed ref wrapped by AfterValidator/WrapValidator and later overwritten to union/nullable crashes at runtime."""
    class _MakeIntRef:
        def __init__(self, ref: str) -> None:
            self._ref: str = ref

        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            _ = handler(source)
            return core_schema.int_schema(ref=self._ref)

    class _MakeUnionRef:
        def __init__(self, ref: str) -> None:
            self._ref: str = ref

        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            _ = handler(source)
            return core_schema.union_schema([core_schema.int_schema(), core_schema.str_schema()], ref=self._ref)

    class _MakeNullRef:
        def __init__(self, ref: str) -> None:
            self._ref: str = ref

        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            _ = handler(source)
            return core_schema.nullable_schema(core_schema.int_schema(), ref=self._ref)

    class _PeekNullAfter:
        def __init__(self, ref: str) -> None:
            self._ref: str = ref

        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            inner = handler(source)
            _ = handler.generate_schema(Annotated[int, _MakeNullRef(self._ref)])
            return inner

    # 1. AfterValidator + later tuple element overwrites ref to union
    class _BMAfterUnion(BaseModel):
        x: tuple[
            Annotated[int, _MakeIntRef('f15-after-u'), AfterValidator(lambda v: v), Field(ge=1)],
            Annotated[int, _MakeUnionRef('f15-after-u')],
        ]

    with pytest.raises(TypeError, match="Unable to apply constraint 'ge'"):
        _ = _BMAfterUnion.model_validate({'x': ('abc', 'abc')})

    with pytest.raises(TypeError, match=r'_SMAfterUnion\.x attaches the constraint'):
        class _SMAfterUnion(SQLModelBase):
            x: tuple[
                Annotated[int, _MakeIntRef('f15-after-u'), AfterValidator(lambda v: v), Field(ge=1)],
                Annotated[int, _MakeUnionRef('f15-after-u')],
            ]

    # 2. AfterValidator + later tuple element overwrites ref to nullable
    class _BMAfterNull(BaseModel):
        x: tuple[
            Annotated[int, _MakeIntRef('f15-after-n'), AfterValidator(lambda v: v), Field(ge=1)],
            Annotated[int, _MakeNullRef('f15-after-n')],
        ]

    with pytest.raises(TypeError, match="Unable to apply constraint 'ge'"):
        _ = _BMAfterNull.model_validate({'x': (None, None)})

    with pytest.raises(TypeError, match=r'_SMAfterNull\.x attaches the constraint'):
        class _SMAfterNull(SQLModelBase):
            x: tuple[
                Annotated[int, _MakeIntRef('f15-after-n'), AfterValidator(lambda v: v), Field(ge=1)],
                Annotated[int, _MakeNullRef('f15-after-n')],
            ]

    # 3. WrapValidator + later tuple element overwrites ref to union
    class _BMWrapUnion(BaseModel):
        x: tuple[
            Annotated[int, _MakeIntRef('f15-wrap-u'), WrapValidator(lambda v, h: h(v)), Field(ge=1)],
            Annotated[int, _MakeUnionRef('f15-wrap-u')],
        ]

    with pytest.raises(TypeError, match="Unable to apply constraint 'ge'"):
        _ = _BMWrapUnion.model_validate({'x': ('abc', 'abc')})

    with pytest.raises(TypeError, match=r'_SMWrapUnion\.x attaches the constraint'):
        class _SMWrapUnion(SQLModelBase):
            x: tuple[
                Annotated[int, _MakeIntRef('f15-wrap-u'), WrapValidator(lambda v, h: h(v)), Field(ge=1)],
                Annotated[int, _MakeUnionRef('f15-wrap-u')],
            ]

    # 4. Peek hook overwrites ref to nullable right after AfterValidator, before Field(ge=1)
    class _BMPeekAfter(BaseModel):
        x: Annotated[int, _MakeIntRef('f15-peek-n'), AfterValidator(lambda v: v), _PeekNullAfter('f15-peek-n'), Field(ge=1)]

    with pytest.raises(TypeError, match="Unable to apply constraint 'ge'"):
        _ = _BMPeekAfter.model_validate({'x': None})

    with pytest.raises(TypeError, match=r'_SMPeekAfter\.x attaches the constraint'):
        class _SMPeekAfter(SQLModelBase):
            x: Annotated[int, _MakeIntRef('f15-peek-n'), AfterValidator(lambda v: v), _PeekNullAfter('f15-peek-n'), Field(ge=1)]


def test_final15_b2_inplace_resolved_definition_mutation_rejected() -> None:
    """B2: mutating a resolved definition in place cannot hide a prior constrained union or Q3 union->single rewrite."""
    class _MutateDefReturnRef:
        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            s = handler(source)
            raw: Any = handler.resolve_ref_schema(s)
            ref = s['schema_ref'] if s['type'] == 'definition-ref' else ''
            raw.clear()
            raw.update(core_schema.int_schema(ref=ref))
            return s

    # 1. Place 1 applies Field(ge=1) to union alias (Pydantic copies union), Place 2 mutates defs[U] in place -> runtime TypeError
    class _BMMutateAfterConstraint(BaseModel):
        x: tuple[Annotated[_Final15Union, Field(ge=1)], Annotated[_Final15Union, _MutateDefReturnRef()]]

    with pytest.raises(TypeError, match="Unable to apply constraint 'ge'"):
        _ = _BMMutateAfterConstraint.model_validate({'x': ('abc', 1)})

    with pytest.raises(TypeError, match=r'_SMMutateAfterConstraint\.x attaches the constraint'):
        class _SMMutateAfterConstraint(SQLModelBase):
            x: tuple[Annotated[_Final15Union, Field(ge=1)], Annotated[_Final15Union, _MutateDefReturnRef()]]

    # 2. Single field: hook mutates resolved union definition to int in place and returns original ref (Q3)
    with pytest.raises(TypeError, match=r'_SMMutateSingle\.x attaches the constraint'):
        class _SMMutateSingle(SQLModelBase):
            x: Annotated[_Final15Union, _MutateDefReturnRef(), Field(ge=1)]


def test_final15_supplemental_guards() -> None:
    """Supplemental guards: generic dataclass/TypedDict/unbuilt BaseModel PlainValidator probe, recursive AfterValidator alias, class definitions_schema."""
    class _Opaque:
        pass

    # 1. Generic alias / dataclass / TypedDict / unbuilt BaseModel with PlainValidator probe
    with pytest.raises(TypeError, match=r'_BadGenPlain\.x attaches the constraint'):
        class _BadGenPlain(SQLModelBase):
            x: _Final15GenPlain[_Opaque | int]

    class _OkGenPlain(SQLModelBase):
        x: _Final15GenPlain[_Opaque]

    assert _OkGenPlain.model_validate({'x': _Opaque()}).x == 1

    @dataclasses.dataclass
    class _Box[T]:
        v: Annotated[T, PlainValidator(lambda x: 1), Field(ge=1)]

    with pytest.raises(TypeError, match=r'_BadBox\.x attaches the constraint'):
        class _BadBox(SQLModelBase):
            x: _Box[_Opaque | int]

    class _OkBox(SQLModelBase):
        x: _Box[_Opaque]

    assert _OkBox.model_validate({'x': {'v': _Opaque()}}).x.v == 1

    class _TD[T](TypedDict):
        v: Annotated[T, PlainValidator(lambda x: 1), Field(ge=1)]

    with pytest.raises(TypeError, match=r'_BadTD\.x attaches the constraint'):
        class _BadTD(SQLModelBase):
            x: _TD[_Opaque | int]

    _T = TypeVar('_T')

    class _DeferredPlainBase(BaseModel, Generic[_T]):
        model_config: typing.ClassVar[pydantic.ConfigDict] = pydantic.ConfigDict(defer_build=True)
        v: Annotated[_T, PlainValidator(lambda x: 1), Field(ge=1)]

    with pytest.raises(TypeError, match=r'_BadDeferredBase\.x attaches the constraint'):
        class _BadDeferredBase(SQLModelBase):
            x: _DeferredPlainBase[_Opaque | int]

    # 2. Recursive PEP 695 alias with AfterValidator inside its own definition
    with pytest.raises(TypeError, match=r'_BadRecAfter\.x attaches the constraint'):
        class _BadRecAfter(SQLModelBase):
            x: _Final15RecAfter

    # 3. Custom class returning definitions_schema with union is unpacked and rejected
    class _DefsUnionClass:
        @classmethod
        def __get_pydantic_core_schema__(
            cls, _source: Any, _handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            return core_schema.definitions_schema(
                core_schema.definition_reference_schema('f15-cls-u'),
                [core_schema.union_schema([core_schema.int_schema(), core_schema.str_schema()], ref='f15-cls-u')],
            )

    with pytest.raises(TypeError, match=r'_BadDefsClass\.x attaches the constraint'):
        class _BadDefsClass(SQLModelBase):
            x: Annotated[_DefsUnionClass, Field(ge=1)]

    # 4. Table class: Annotated[str | None, BeforeValidator, Field(min_length=1)] stays valid
    class _F15TableNullableBefore(SQLModelBase, UUIDTableBaseMixin, table=True):
        a: Annotated[str | None, BeforeValidator(lambda v: v), Field(min_length=1)] = None

    assert _F15TableNullableBefore.model_validate({'a': None}).a is None


type _Final15PlainInt = int
type _Final15TopBefore = Annotated[int, BeforeValidator(lambda v: v)]
type _Final15NestedBefore = Annotated[Annotated[int, BeforeValidator(lambda v: v)], BeforeValidator(lambda v: v)]
type _Final15RecNull = _Final15RecNull | None
type _Final15RecBefore = Annotated[_Final15RecBefore, BeforeValidator(lambda v: v)]
type _Final15MutA = Annotated[_Final15MutB, BeforeValidator(lambda v: v)]
type _Final15MutB = _Final15MutA | None


def test_final15_r2_b1_frozen_ref_not_polluted_by_later_overwrite_when_unreferenced() -> None:
    """R2-B1: hooks that copy/resolve/discard an obtained ref must not be falsely rejected when a later position overwrites that ref."""
    class _MakeIntRef:
        def __init__(self, ref: str) -> None:
            self._ref: str = ref

        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            _ = handler(source)
            return core_schema.int_schema(ref=self._ref)

    class _MakeUnionRef:
        def __init__(self, ref: str) -> None:
            self._ref: str = ref

        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            _ = handler(source)
            return core_schema.union_schema([core_schema.int_schema(), core_schema.str_schema()], ref=self._ref)

    class _CopyRefHook:
        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            return handler(source).copy()

    class _ResolveCopyAfter:
        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            s = handler(source)
            resolved: Any = handler.resolve_ref_schema(s).copy()
            resolved.pop('ref', None)
            return core_schema.no_info_after_validator_function(lambda v: v, resolved)

    class _DiscardRefReturnInt:
        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            _ = handler(source)
            return core_schema.int_schema()

    # 1. CopyRefHook + Field(ge=1) copies int_schema immediately; later union overwrite does not affect item 0
    class _BMCopyRef(BaseModel):
        x: tuple[
            Annotated[int, _MakeIntRef('f15-r2-copy'), _CopyRefHook(), Field(ge=1)],
            Annotated[int, _MakeUnionRef('f15-r2-copy')],
        ]

    assert _BMCopyRef.model_validate({'x': (5, 'abc')}).x == (5, 'abc')
    with pytest.raises(ValidationError):
        _ = _BMCopyRef.model_validate({'x': ('abc', 'abc')})

    class _SMCopyRef(SQLModelBase):
        x: tuple[
            Annotated[int, _MakeIntRef('f15-r2-copy'), _CopyRefHook(), Field(ge=1)],
            Annotated[int, _MakeUnionRef('f15-r2-copy')],
        ]

    assert _SMCopyRef.model_validate({'x': (5, 'abc')}).x == (5, 'abc')

    # 2. ResolveCopyAfter wraps a copy of int_schema, dropping the ref; later union overwrite does not affect item 0
    class _BMResolveCopy(BaseModel):
        x: tuple[
            Annotated[int, _MakeIntRef('f15-r2-res'), _ResolveCopyAfter(), Field(ge=1)],
            Annotated[int, _MakeUnionRef('f15-r2-res')],
        ]

    assert _BMResolveCopy.model_validate({'x': (5, 'abc')}).x == (5, 'abc')
    with pytest.raises(ValidationError):
        _ = _BMResolveCopy.model_validate({'x': ('abc', 'abc')})

    class _SMResolveCopy(SQLModelBase):
        x: tuple[
            Annotated[int, _MakeIntRef('f15-r2-res'), _ResolveCopyAfter(), Field(ge=1)],
            Annotated[int, _MakeUnionRef('f15-r2-res')],
        ]

    assert _SMResolveCopy.model_validate({'x': (5, 'abc')}).x == (5, 'abc')

    # 3. DiscardRefReturnInt returns plain int_schema; later union overwrite does not affect item 0
    class _BMDiscard(BaseModel):
        x: tuple[
            Annotated[int, _MakeIntRef('f15-r2-disc'), _DiscardRefReturnInt(), Field(ge=1)],
            Annotated[int, _MakeUnionRef('f15-r2-disc')],
        ]

    assert _BMDiscard.model_validate({'x': (5, 'abc')}).x == (5, 'abc')

    class _SMDiscard(SQLModelBase):
        x: tuple[
            Annotated[int, _MakeIntRef('f15-r2-disc'), _DiscardRefReturnInt(), Field(ge=1)],
            Annotated[int, _MakeUnionRef('f15-r2-disc')],
        ]

    assert _SMDiscard.model_validate({'x': (5, 'abc')}).x == (5, 'abc')


def test_final15_r2_inplace_mutation_and_recursive_guards() -> None:
    """R2 guards: plain-int constrained before in-place union mutation, shallow vs nested mutation, recursive aliases."""
    class _MutateToUnion:
        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            s = handler(source)
            raw: Any = handler.resolve_ref_schema(s)
            ref = s['schema_ref'] if s['type'] == 'definition-ref' else ''
            raw.clear()
            raw.update(core_schema.union_schema([core_schema.int_schema(), core_schema.str_schema()], ref=ref))
            return s

    class _MutateTopKeyToUnion:
        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            s = handler(source)
            raw: Any = handler.resolve_ref_schema(s)
            raw['schema'] = core_schema.union_schema([core_schema.int_schema(), core_schema.str_schema()])
            return s

    class _MutateNestedToUnion:
        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            s = handler(source)
            raw: Any = handler.resolve_ref_schema(s)
            raw['schema']['schema'] = core_schema.union_schema([core_schema.int_schema(), core_schema.str_schema()])
            return s

    class _MutateRecToInt:
        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            s = handler(source)
            raw: Any = handler.resolve_ref_schema(s)
            ref = s['schema_ref'] if s['type'] == 'definition-ref' else ''
            raw.clear()
            raw.update(core_schema.int_schema(ref=ref))
            return s

    # 1. PlainInt constrained before later in-place union mutation (kills Mut C: validated must be copied)
    class _BMPlainBeforeMut(BaseModel):
        x: tuple[Annotated[_Final15PlainInt, Field(ge=1)], Annotated[_Final15PlainInt, _MutateToUnion()]]

    assert _BMPlainBeforeMut.model_validate({'x': (5, 'abc')}).x == (5, 'abc')
    with pytest.raises(ValidationError):
        _ = _BMPlainBeforeMut.model_validate({'x': ('abc', 'abc')})

    class _SMPlainBeforeMut(SQLModelBase):
        x: tuple[Annotated[_Final15PlainInt, Field(ge=1)], Annotated[_Final15PlainInt, _MutateToUnion()]]

    assert _SMPlainBeforeMut.model_validate({'x': (5, 'abc')}).x == (5, 'abc')

    # 2. Single-key top-level mutation after constraint: Pydantic shallow copy keeps int -> allowed
    class _BMTopKey(BaseModel):
        x: tuple[Annotated[_Final15TopBefore, Field(ge=1)], Annotated[_Final15TopBefore, _MutateTopKeyToUnion()]]

    assert _BMTopKey.model_validate({'x': (5, 'abc')}).x == (5, 'abc')

    class _SMTopKey(SQLModelBase):
        x: tuple[Annotated[_Final15TopBefore, Field(ge=1)], Annotated[_Final15TopBefore, _MutateTopKeyToUnion()]]

    assert _SMTopKey.model_validate({'x': (5, 'abc')}).x == (5, 'abc')

    # 3. Nested node mutation after constraint: Pydantic shallow copy shares inner node -> crashes -> rejected
    class _BMNestedMut(BaseModel):
        x: tuple[Annotated[_Final15NestedBefore, Field(ge=1)], Annotated[_Final15NestedBefore, _MutateNestedToUnion()]]

    with pytest.raises(TypeError, match="Unable to apply constraint 'ge'"):
        _ = _BMNestedMut.model_validate({'x': ('abc', 1)})

    with pytest.raises(TypeError, match=r'_SMNestedMut\.x attaches the constraint'):
        class _SMNestedMut(SQLModelBase):
            x: tuple[Annotated[_Final15NestedBefore, Field(ge=1)], Annotated[_Final15NestedBefore, _MutateNestedToUnion()]]

    # 4. Recursive / mutually recursive aliases + in-place mutation (placeholder stops infinite recursion)
    with pytest.raises(TypeError, match=r'_SMRecNull\.x attaches the constraint'):
        class _SMRecNull(SQLModelBase):
            x: Annotated[_Final15RecNull, _MutateRecToInt(), Field(ge=1)]

    class _SMRecBefore(SQLModelBase):
        x: Annotated[_Final15RecBefore, _MutateRecToInt(), Field(ge=1)]

    assert _SMRecBefore.model_validate({'x': 5}).x == 5

    with pytest.raises(TypeError, match=r'_SMMutRec\.x attaches the constraint'):
        class _SMMutRec(SQLModelBase):
            x: Annotated[_Final15MutA, _MutateRecToInt(), Field(ge=1)]


type _Final15RawSize = int | str
type _Final15RecInt = list[_Final15RecInt] | int


def test_final15_r3_b1_non_source_union_alias_in_after_or_chain_not_false_positive() -> None:
    """R3-B1: ByteSize-style hooks on a single type parsing a union alias (not obtained for source) must not be falsely rejected."""
    class _ParseSizeAlias:
        def __get_pydantic_core_schema__(
            self, _source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            return core_schema.no_info_after_validator_function(
                lambda v: int(v),
                handler.generate_schema(_Final15RawSize),
            )

    class _ChainParseAlias:
        def __get_pydantic_core_schema__(
            self, _source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            return core_schema.chain_schema([
                handler.generate_schema(_Final15RawSize),
                core_schema.no_info_plain_validator_function(lambda v: int(v)),
            ])

    # 1. after(to_int, generate_schema(RawSize)) on `int` (same pattern as ByteSize, using a type alias)
    class _BMParseAlias(BaseModel):
        x: Annotated[int, _ParseSizeAlias(), Field(ge=1)]

    assert _BMParseAlias.model_validate({'x': '42'}).x == 42
    with pytest.raises(ValidationError):
        _ = _BMParseAlias.model_validate({'x': '0'})

    class _SMParseAlias(SQLModelBase):
        x: Annotated[int, _ParseSizeAlias(), Field(ge=1)]

    assert _SMParseAlias.model_validate({'x': '42'}).x == 42

    # 2. chain([generate_schema(RawSize), plain(to_int)]) on `int`
    class _BMChainAlias(BaseModel):
        x: Annotated[int, _ChainParseAlias(), Field(ge=1)]

    assert _BMChainAlias.model_validate({'x': '42'}).x == 42

    class _SMChainAlias(SQLModelBase):
        x: Annotated[int, _ChainParseAlias(), Field(ge=1)]

    assert _SMChainAlias.model_validate({'x': '42'}).x == 42


def test_final15_r3_live_ref_nested_nullable_and_recursive_guards() -> None:
    """R3 guards: live ref nested in after(before)/json-or-python, under hook nullable with later nullable/union, and recursive alias."""
    class _MakeIntRef:
        def __init__(self, ref: str) -> None:
            self._ref: str = ref

        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            _ = handler(source)
            return core_schema.int_schema(ref=self._ref)

    class _MakeUnionRef:
        def __init__(self, ref: str) -> None:
            self._ref: str = ref

        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            _ = handler(source)
            return core_schema.union_schema([core_schema.int_schema(), core_schema.str_schema()], ref=self._ref)

    class _MakeNullRef:
        def __init__(self, ref: str) -> None:
            self._ref: str = ref

        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            _ = handler(source)
            return core_schema.nullable_schema(core_schema.int_schema(), ref=self._ref)

    class _JopWrap:
        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            return core_schema.json_or_python_schema(json_schema=handler(source), python_schema=core_schema.int_schema())

    class _NullAfterBeforeWrap:
        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            s = handler(source)
            return core_schema.nullable_schema(
                core_schema.no_info_after_validator_function(
                    lambda v: v,
                    core_schema.no_info_before_validator_function(lambda v: None if v == 'null' else v, s),
                )
            )

    class _NullAfterWrap:
        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            return core_schema.nullable_schema(core_schema.no_info_after_validator_function(lambda v: v, handler(source)))

    # 1. Nested after(before(ref)) + later union overwrite
    class _BMNested(BaseModel):
        x: tuple[
            Annotated[int, _MakeIntRef('f15-r3-ab'), BeforeValidator(lambda v: v), AfterValidator(lambda v: v), Field(ge=1)],
            Annotated[int, _MakeUnionRef('f15-r3-ab')],
        ]

    with pytest.raises(TypeError, match="Unable to apply constraint 'ge'"):
        _ = _BMNested.model_validate({'x': ('abc', 'abc')})

    with pytest.raises(TypeError, match=r'_SMNested\.x attaches the constraint'):
        class _SMNested(SQLModelBase):
            x: tuple[
                Annotated[int, _MakeIntRef('f15-r3-ab'), BeforeValidator(lambda v: v), AfterValidator(lambda v: v), Field(ge=1)],
                Annotated[int, _MakeUnionRef('f15-r3-ab')],
            ]

    # 2. json-or-python keeping live ref + later union overwrite
    class _BMJop(BaseModel):
        x: tuple[
            Annotated[int, _MakeIntRef('f15-r3-jop'), _JopWrap(), Field(ge=1)],
            Annotated[int, _MakeUnionRef('f15-r3-jop')],
        ]

    with pytest.raises(TypeError, match="Unable to apply constraint 'ge'"):
        _ = _BMJop.model_validate_json('{"x": ["abc", "abc"]}')

    with pytest.raises(TypeError, match=r'_SMJop\.x attaches the constraint'):
        class _SMJop(SQLModelBase):
            x: tuple[
                Annotated[int, _MakeIntRef('f15-r3-jop'), _JopWrap(), Field(ge=1)],
                Annotated[int, _MakeUnionRef('f15-r3-jop')],
            ]

    # 3. Hook's nullable wrapping live ref + later nullable overwrite (_keeps_none True -> bare TypeError)
    class _BMNullAfter(BaseModel):
        x: tuple[
            Annotated[int, _MakeIntRef('f15-r3-na'), _NullAfterBeforeWrap(), Field(ge=1)],
            Annotated[int, _MakeNullRef('f15-r3-na')],
        ]

    with pytest.raises(TypeError, match="Unable to apply constraint 'ge'"):
        _ = _BMNullAfter.model_validate({'x': ('null', None)})

    with pytest.raises(TypeError, match=r'_SMNullAfter\.x attaches the constraint'):
        class _SMNullAfter(SQLModelBase):
            x: tuple[
                Annotated[int, _MakeIntRef('f15-r3-na'), _NullAfterBeforeWrap(), Field(ge=1)],
                Annotated[int, _MakeNullRef('f15-r3-na')],
            ]

    # 4. Hook's nullable wrapping live ref + later union overwrite (non_null part is still union)
    with pytest.raises(TypeError, match=r'_SMNullUnion\.x attaches the constraint'):
        class _SMNullUnion(SQLModelBase):
            x: tuple[
                Annotated[int, _MakeIntRef('f15-r3-nu'), _NullAfterWrap(), Field(ge=1)],
                Annotated[int, _MakeUnionRef('f15-r3-nu')],
            ]

    # 5. Live ref pointing to recursive union alias inside AfterValidator
    with pytest.raises(TypeError, match=r'_SMRecAfter\.x attaches the constraint'):
        class _SMRecAfter(SQLModelBase):
            x: Annotated[_Final15RecInt, AfterValidator(lambda v: v), Field(ge=1)]


class _Final15R4MakeIntRef:
    def __init__(self, ref: str) -> None:
        self._ref: str = ref

    def __get_pydantic_core_schema__(
        self, source: Any, handler: GetCoreSchemaHandler,
    ) -> core_schema.CoreSchema:
        _ = handler(source)
        return core_schema.int_schema(ref=self._ref)


type _Final15R4OuterAfterDirect = Annotated[int, _Final15R4MakeIntRef('f15-r4-direct'), AfterValidator(lambda v: v)]
type _Final15R4OuterAfterNested = Annotated[int, _Final15R4MakeIntRef('f15-r4-nested'), AfterValidator(lambda v: v)]
type _Final15R4InnerWrapped = Annotated[int, _Final15R4MakeIntRef('f15-r4-inner')]


def test_final15_r4_b1_alias_wrapping_after_validator_over_fixed_ref_rejected() -> None:
    """R4-B1: a type alias whose body is AfterValidator(fixed_ref) crashes at runtime when fixed_ref is overwritten to union."""
    class _MakeUnionRef:
        def __init__(self, ref: str) -> None:
            self._ref: str = ref

        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            _ = handler(source)
            return core_schema.union_schema([core_schema.int_schema(), core_schema.str_schema()], ref=self._ref)

    # 1. Direct Field(ge=1) on OuterAfterDirect + later union overwrite
    class _BMDirect(BaseModel):
        x: tuple[
            Annotated[_Final15R4OuterAfterDirect, Field(ge=1)],
            Annotated[int, _MakeUnionRef('f15-r4-direct')],
        ]

    with pytest.raises(TypeError, match="Unable to apply constraint 'ge'"):
        _ = _BMDirect.model_validate({'x': ('abc', 'abc')})

    with pytest.raises(TypeError, match=r'_SMDirect\.x attaches the constraint'):
        class _SMDirect(SQLModelBase):
            x: tuple[
                Annotated[_Final15R4OuterAfterDirect, Field(ge=1)],
                Annotated[int, _MakeUnionRef('f15-r4-direct')],
            ]

    # 2. OuterAfterNested wrapped in a second AfterValidator + later union overwrite
    class _BMNested(BaseModel):
        x: tuple[
            Annotated[_Final15R4OuterAfterNested, AfterValidator(lambda v: v), Field(ge=1)],
            Annotated[int, _MakeUnionRef('f15-r4-nested')],
        ]

    with pytest.raises(TypeError, match="Unable to apply constraint 'ge'"):
        _ = _BMNested.model_validate({'x': ('abc', 'abc')})

    with pytest.raises(TypeError, match=r'_SMNested\.x attaches the constraint'):
        class _SMNested(SQLModelBase):
            x: tuple[
                Annotated[_Final15R4OuterAfterNested, AfterValidator(lambda v: v), Field(ge=1)],
                Annotated[int, _MakeUnionRef('f15-r4-nested')],
            ]


def test_final15_r4_obtained_refs_edge_and_container_guards() -> None:
    """R4 guards: same-source generate_schema, resolve_ref_schema into AfterValidator, redirected ref, container items ref."""
    class _MakeUnionRef:
        def __init__(self, ref: str) -> None:
            self._ref: str = ref

        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            _ = handler(source)
            return core_schema.union_schema([core_schema.int_schema(), core_schema.str_schema()], ref=self._ref)

    # 1. handler(source) + handler.generate_schema(source) on same alias
    class _BothCallsSameSource:
        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            _ = handler(source)
            return core_schema.no_info_after_validator_function(lambda v: v, handler.generate_schema(source))

    class _SMBothOk(SQLModelBase):
        x: Annotated[_Final15PlainInt, _BothCallsSameSource(), Field(ge=1)]

    assert _SMBothOk.model_validate({'x': 5}).x == 5

    with pytest.raises(TypeError, match=r'_SMBothBad\.x attaches the constraint'):
        class _SMBothBad(SQLModelBase):
            x: Annotated[_Final15Union, _BothCallsSameSource(), Field(ge=1)]

    # 2. Ref obtained via resolve_ref_schema wrapped in AfterValidator + later union overwrite
    class _ResolveThenAfter:
        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            s = handler(source)
            d = handler.resolve_ref_schema(s)
            return core_schema.no_info_after_validator_function(lambda v: v, d)

    class _BMResolveAfter(BaseModel):
        x: tuple[
            Annotated[_Final15R4InnerWrapped, _ResolveThenAfter(), Field(ge=1)],
            Annotated[int, _MakeUnionRef('f15-r4-inner')],
        ]

    with pytest.raises(TypeError, match="Unable to apply constraint 'ge'"):
        _ = _BMResolveAfter.model_validate({'x': ('abc', 'abc')})

    with pytest.raises(TypeError, match=r'_SMResolveAfter\.x attaches the constraint'):
        class _SMResolveAfter(SQLModelBase):
            x: tuple[
                Annotated[_Final15R4InnerWrapped, _ResolveThenAfter(), Field(ge=1)],
                Annotated[int, _MakeUnionRef('f15-r4-inner')],
            ]

    # 3. Self-generated ref redirected in place to obtained ref + later union overwrite
    class _RedirectSelfRef:
        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            s = handler(source)
            other: Any = handler.generate_schema(_Final15PlainInt)
            other['schema_ref'] = s['schema_ref'] if s['type'] == 'definition-ref' else ''
            return core_schema.no_info_after_validator_function(lambda v: v, other)

    class _BMRedir(BaseModel):
        x: tuple[
            Annotated[int, _Final15R4MakeIntRef('f15-r4-redir'), _RedirectSelfRef(), Field(ge=1)],
            Annotated[int, _MakeUnionRef('f15-r4-redir')],
        ]

    with pytest.raises(TypeError, match="Unable to apply constraint 'ge'"):
        _ = _BMRedir.model_validate({'x': ('abc', 'abc')})

    with pytest.raises(TypeError, match=r'_SMRedir\.x attaches the constraint'):
        class _SMRedir(SQLModelBase):
            x: tuple[
                Annotated[int, _Final15R4MakeIntRef('f15-r4-redir'), _RedirectSelfRef(), Field(ge=1)],
                Annotated[int, _MakeUnionRef('f15-r4-redir')],
            ]

    # 4. Container items_schema ref vs value-chain obtained_refs (kills _mentioned_refs mutation)
    class _ListSourceParsesRawSize:
        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            _ = handler(source)
            return core_schema.no_info_after_validator_function(
                lambda v: int(v),
                handler.generate_schema(_Final15RawSize),
            )

    class _BMListRaw(BaseModel):
        x: Annotated[list[_Final15RawSize], _ListSourceParsesRawSize(), Field(ge=1)]

    assert _BMListRaw.model_validate({'x': '42'}).x == 42

    class _SMListRaw(SQLModelBase):
        x: Annotated[list[_Final15RawSize], _ListSourceParsesRawSize(), Field(ge=1)]

    assert _SMListRaw.model_validate({'x': '42'}).x == 42


type _Final15R5L1 = Annotated[int, _Final15R4MakeIntRef('f15-r5-l3'), AfterValidator(lambda v: v)]
type _Final15R5L2 = Annotated[_Final15R5L1, AfterValidator(lambda v: v)]
type _Final15R5L3 = _Final15R5L2


def test_final15_r5_schemas_only_nested_alias_and_chained_refs_guards() -> None:
    """R5 guards: schemas_only skips made_from while still following obtained live refs across multi-layer aliases and chained replacements."""
    class _MakeUnionRef:
        def __init__(self, ref: str) -> None:
            self._ref: str = ref

        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            _ = handler(source)
            return core_schema.union_schema([core_schema.int_schema(), core_schema.str_schema()], ref=self._ref)

    class _WrapObtainedIntoRef:
        def __init__(self, ref: str) -> None:
            self._ref: str = ref

        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            return core_schema.no_info_after_validator_function(lambda v: v, handler(source), ref=self._ref)

    class _ParseRawSizeIntoRef:
        def __init__(self, ref: str) -> None:
            self._ref: str = ref

        def __get_pydantic_core_schema__(
            self, _source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            return core_schema.no_info_after_validator_function(
                lambda v: int(v), handler.generate_schema(_Final15RawSize), ref=self._ref,
            )

    # 1a. Replaced def keeps live ref from its own obtained union -> crashes -> rejected
    class _BM1a(BaseModel):
        x: tuple[
            Annotated[int, _Final15R4MakeIntRef('f15-r5-1a'), AfterValidator(lambda v: v), Field(ge=1)],
            Annotated[_Final15RawSize, _WrapObtainedIntoRef('f15-r5-1a')],
        ]

    with pytest.raises(TypeError, match="Unable to apply constraint 'ge'"):
        _ = _BM1a.model_validate({'x': ('abc', 'abc')})

    with pytest.raises(TypeError, match=r'_SM1a\.x attaches the constraint'):
        class _SM1a(SQLModelBase):
            x: tuple[
                Annotated[int, _Final15R4MakeIntRef('f15-r5-1a'), AfterValidator(lambda v: v), Field(ge=1)],
                Annotated[_Final15RawSize, _WrapObtainedIntoRef('f15-r5-1a')],
            ]

    # 1b. Replaced def parses self-generated union alias to int -> valid -> allowed
    class _BM1b(BaseModel):
        x: tuple[
            Annotated[int, _Final15R4MakeIntRef('f15-r5-1b'), AfterValidator(lambda v: v), Field(ge=1)],
            Annotated[int, _ParseRawSizeIntoRef('f15-r5-1b')],
        ]

    assert _BM1b.model_validate({'x': ('42', '42')}).x == (42, 42)

    class _SM1b(SQLModelBase):
        x: tuple[
            Annotated[int, _Final15R4MakeIntRef('f15-r5-1b'), AfterValidator(lambda v: v), Field(ge=1)],
            Annotated[int, _ParseRawSizeIntoRef('f15-r5-1b')],
        ]

    assert _SM1b.model_validate({'x': ('42', '42')}).x == (42, 42)

    # 2. 3-level nested aliases over fixed ref -> crashes when overwritten to union -> rejected
    class _BM2(BaseModel):
        x: tuple[Annotated[_Final15R5L3, Field(ge=1)], Annotated[int, _MakeUnionRef('f15-r5-l3')]]

    with pytest.raises(TypeError, match="Unable to apply constraint 'ge'"):
        _ = _BM2.model_validate({'x': ('abc', 'abc')})

    with pytest.raises(TypeError, match=r'_SM2\.x attaches the constraint'):
        class _SM2(SQLModelBase):
            x: tuple[Annotated[_Final15R5L3, Field(ge=1)], Annotated[int, _MakeUnionRef('f15-r5-l3')]]

    # 3a. Chained replaced refs: r_a -> after(r_b), r_b -> union -> crashes -> rejected
    class _BM3a(BaseModel):
        x: tuple[
            Annotated[int, _Final15R4MakeIntRef('f15-r5-a'), AfterValidator(lambda v: v), Field(ge=1)],
            Annotated[int, _Final15R4MakeIntRef('f15-r5-b'), _WrapObtainedIntoRef('f15-r5-a')],
            Annotated[int, _MakeUnionRef('f15-r5-b')],
        ]

    with pytest.raises(TypeError, match="Unable to apply constraint 'ge'"):
        _ = _BM3a.model_validate({'x': ('abc', 'abc', 'abc')})

    with pytest.raises(TypeError, match=r'_SM3a\.x attaches the constraint'):
        class _SM3a(SQLModelBase):
            x: tuple[
                Annotated[int, _Final15R4MakeIntRef('f15-r5-a'), AfterValidator(lambda v: v), Field(ge=1)],
                Annotated[int, _Final15R4MakeIntRef('f15-r5-b'), _WrapObtainedIntoRef('f15-r5-a')],
                Annotated[int, _MakeUnionRef('f15-r5-b')],
            ]

    # 3b. Chained replaced refs: r_a2 -> after(r_b2), r_b2 -> int_schema(from union) -> valid -> allowed
    class _BM3b(BaseModel):
        x: tuple[
            Annotated[int, _Final15R4MakeIntRef('f15-r5-a2'), AfterValidator(lambda v: v), Field(ge=1)],
            Annotated[int, _Final15R4MakeIntRef('f15-r5-b2'), _WrapObtainedIntoRef('f15-r5-a2')],
            Annotated[_Final15RawSize, _Final15R4MakeIntRef('f15-r5-b2')],
        ]

    assert _BM3b.model_validate({'x': (5, 5, 5)}).x == (5, 5, 5)

    class _SM3b(SQLModelBase):
        x: tuple[
            Annotated[int, _Final15R4MakeIntRef('f15-r5-a2'), AfterValidator(lambda v: v), Field(ge=1)],
            Annotated[int, _Final15R4MakeIntRef('f15-r5-b2'), _WrapObtainedIntoRef('f15-r5-a2')],
            Annotated[_Final15RawSize, _Final15R4MakeIntRef('f15-r5-b2')],
        ]

    assert _SM3b.model_validate({'x': (5, 5, 5)}).x == (5, 5, 5)


type _Final16B2DefaultUnion = Annotated[bool | int, Field(default=1)]
type _Final16B3SharedInt = int


def test_final16_b1_predicate_and_not_on_fixed_ref_match_pydantic() -> None:
    """B1: non-constraint metadata handled by apply_known_metadata (Predicate/Not) copies definition-ref at application time."""
    class _MakeIntRef:
        def __init__(self, ref: str) -> None:
            self._ref: str = ref

        def __get_pydantic_core_schema__(
            self, _source: Any, _handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            return core_schema.int_schema(ref=self._ref)

    class _MakeUnionRef:
        def __init__(self, ref: str) -> None:
            self._ref: str = ref

        def __get_pydantic_core_schema__(
            self, _source: Any, _handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            return core_schema.union_schema([core_schema.int_schema(), core_schema.str_schema()], ref=self._ref)

    # B1a: fixed ref is int when Predicate / Not copies it, later replaced by union -> valid in BaseModel, must be allowed
    for idx, meta in enumerate((at.Predicate(lambda v: True), at.Not(lambda v: False))):
        ref_name = f'f16-b1a-{idx}'

        class _BMOk(BaseModel):
            x: tuple[
                Annotated[int, _MakeIntRef(ref_name), meta, Field(ge=1)],
                Annotated[int, _MakeUnionRef(ref_name)],
            ]

        assert _BMOk.model_validate({'x': (5, 'abc')}).x == (5, 'abc')
        with pytest.raises(ValidationError):
            _ = _BMOk.model_validate({'x': ('abc', 'abc')})

        class _SMOk(SQLModelBase):
            x: tuple[
                Annotated[int, _MakeIntRef(ref_name), meta, Field(ge=1)],
                Annotated[int, _MakeUnionRef(ref_name)],
            ]

        assert _SMOk.model_validate({'x': (5, 'abc')}).x == (5, 'abc')

    # B1b: class-level __get_pydantic_core_schema__ produces union ref copied by Predicate / Not, later replaced by int -> crashes in BaseModel, must be rejected
    for idx, meta in enumerate((at.Predicate(lambda v: True), at.Not(lambda v: False))):
        ref_name = f'f16-b1b-{idx}'

        class _UnionRefCls:
            @classmethod
            def __get_pydantic_core_schema__(
                cls, _source: Any, _handler: GetCoreSchemaHandler,
            ) -> core_schema.CoreSchema:
                return core_schema.union_schema([core_schema.int_schema(), core_schema.str_schema()], ref=ref_name)

        class _IntRefCls:
            @classmethod
            def __get_pydantic_core_schema__(
                cls, _source: Any, _handler: GetCoreSchemaHandler,
            ) -> core_schema.CoreSchema:
                return core_schema.int_schema(ref=ref_name)

        class _BMBad(BaseModel):
            x: tuple[Annotated[_UnionRefCls, meta, Field(ge=1)], _IntRefCls]

        with pytest.raises(TypeError, match="Unable to apply constraint 'ge'"):
            _ = _BMBad.model_validate({'x': ('abc', 1)})

        with pytest.raises(TypeError, match=r'_SMBad\.x attaches the constraint'):
            class _SMBad(SQLModelBase):
                x: tuple[Annotated[_UnionRefCls, meta, Field(ge=1)], _IntRefCls]


def test_final16_b2_in_place_mutation_of_value_chain_descendant_rejected() -> None:
    """B2: mutating a descendant node of an obtained value chain in place must not pass as unchanged."""
    class _DefaultUnionCls:
        @classmethod
        def __get_pydantic_core_schema__(
            cls, _source: Any, _handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            return core_schema.with_default_schema(
                core_schema.union_schema([core_schema.bool_schema(), core_schema.int_schema()]),
                default=1,
            )

    class _MutateChildInPlace:
        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            schema: Any = handler(source)
            inner: dict[str, Any] = schema['schema']
            inner.clear()
            inner.update(core_schema.int_schema())
            return schema

    class _MutateGrandchildInPlace:
        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            schema: Any = handler(source)  # nullable(default(union))
            inner: dict[str, Any] = schema['schema']['schema']
            inner.clear()
            inner.update(core_schema.int_schema())
            return schema

    class _MutateResolvedAliasChild:
        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            schema: Any = handler.resolve_ref_schema(handler(source))
            _ = schema.pop('ref', None)
            inner: dict[str, Any] = schema['schema']
            inner.clear()
            inner.update(core_schema.int_schema())
            return schema

    with pytest.raises(TypeError, match=r'_SMDirect\.x attaches the constraint'):
        class _SMDirect(SQLModelBase):
            x: Annotated[_DefaultUnionCls, _MutateChildInPlace(), Field(ge=1)]

    with pytest.raises(TypeError, match=r'_SMNullable\.x attaches the constraint'):
        class _SMNullable(SQLModelBase):
            x: Annotated[_DefaultUnionCls | None, _MutateGrandchildInPlace(), Field(ge=1)]

    with pytest.raises(TypeError, match=r'_SMAlias\.x attaches the constraint'):
        class _SMAlias(SQLModelBase):
            x: Annotated[_Final16B2DefaultUnion, _MutateResolvedAliasChild(), Field(ge=1)]


def test_final16_b3_cross_field_shared_defs_match_pydantic() -> None:
    """B3: all fields/extras/computed_fields/model_serializers of a model share one GenerateSchema.defs in Pydantic."""
    class _MakeIntRef:
        def __init__(self, ref: str) -> None:
            self._ref: str = ref

        def __get_pydantic_core_schema__(
            self, _source: Any, _handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            return core_schema.int_schema(ref=self._ref)

    class _MakeUnionRef:
        def __init__(self, ref: str) -> None:
            self._ref: str = ref

        def __get_pydantic_core_schema__(
            self, _source: Any, _handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            return core_schema.union_schema([core_schema.int_schema(), core_schema.str_schema()], ref=self._ref)

    class _MakeNullableRef:
        def __init__(self, ref: str) -> None:
            self._ref: str = ref

        def __get_pydantic_core_schema__(
            self, _source: Any, _handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            return core_schema.nullable_schema(core_schema.int_schema(), ref=self._ref)

    # 1. Cross-field fixed ref replacement (union)
    class _BMCrossUnion(BaseModel):
        a: Annotated[int, _MakeIntRef('f16-b3-u'), BeforeValidator(lambda v: v), Field(ge=1)]
        b: Annotated[int, _MakeUnionRef('f16-b3-u')]

    with pytest.raises(TypeError, match="Unable to apply constraint 'ge'"):
        _ = _BMCrossUnion.model_validate({'a': 'abc', 'b': 'xyz'})

    with pytest.raises(TypeError, match=r'_SMCrossUnion\.a attaches the constraint'):
        class _SMCrossUnion(SQLModelBase):
            a: Annotated[int, _MakeIntRef('f16-b3-u'), BeforeValidator(lambda v: v), Field(ge=1)]
            b: Annotated[int, _MakeUnionRef('f16-b3-u')]

    # 2. Cross-field fixed ref replacement (nullable + AfterValidator)
    class _BMCrossNullable(BaseModel):
        a: Annotated[int, _MakeIntRef('f16-b3-n'), AfterValidator(lambda v: v), Field(ge=1)]
        b: Annotated[int, _MakeNullableRef('f16-b3-n')]

    with pytest.raises(TypeError, match="Unable to apply constraint 'ge'"):
        _ = _BMCrossNullable.model_validate({'a': None, 'b': None})

    with pytest.raises(TypeError, match=r'_SMCrossNullable\.a attaches the constraint'):
        class _SMCrossNullable(SQLModelBase):
            a: Annotated[int, _MakeIntRef('f16-b3-n'), AfterValidator(lambda v: v), Field(ge=1)]
            b: Annotated[int, _MakeNullableRef('f16-b3-n')]

    # 3. Cross-field in-place mutation of shared type alias definition
    class _MutateSharedAlias:
        def __get_pydantic_core_schema__(
            self, _source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            defn: Any = handler.resolve_ref_schema(handler.generate_schema(_Final16B3SharedInt))
            defn.clear()
            defn.update(core_schema.union_schema([core_schema.int_schema(), core_schema.str_schema()]))
            return core_schema.int_schema()

    class _BMCrossMutate(BaseModel):
        a: Annotated[_Final16B3SharedInt, BeforeValidator(lambda v: v), Field(ge=1)]
        b: Annotated[int, _MutateSharedAlias()]

    with pytest.raises(TypeError, match="Unable to apply constraint 'ge'"):
        _ = _BMCrossMutate.model_validate({'a': 'abc', 'b': 1})

    with pytest.raises(TypeError, match=r'_SMCrossMutate\.a attaches the constraint'):
        class _SMCrossMutate(SQLModelBase):
            a: Annotated[_Final16B3SharedInt, BeforeValidator(lambda v: v), Field(ge=1)]
            b: Annotated[int, _MutateSharedAlias()]

    # 4. Order guard: Pydantic generates extras BEFORE fields, so a field's ref overrides extras' ref
    class _BMExtraBeforeField(BaseModel):
        model_config: typing.ClassVar[pydantic.ConfigDict] = pydantic.ConfigDict(extra='allow')
        __pydantic_extra__: dict[str, Annotated[int, _MakeUnionRef('f16-b3-order')]]
        a: Annotated[int, _MakeIntRef('f16-b3-order'), BeforeValidator(lambda v: v), Field(ge=1)]

    assert _BMExtraBeforeField.model_validate({'a': 5, 'k': 3}).a == 5
    with pytest.raises(ValidationError):
        _ = _BMExtraBeforeField.model_validate({'a': 'abc'})

    class _SMExtraBeforeField(SQLModelBase):
        model_config: typing.ClassVar[SQLModelExtConfig] = SQLModelExtConfig(extra='allow')
        __pydantic_extra__: dict[str, Annotated[int, _MakeUnionRef('f16-b3-order')]]
        a: Annotated[int, _MakeIntRef('f16-b3-order'), BeforeValidator(lambda v: v), Field(ge=1)]

    assert _SMExtraBeforeField.model_validate({'a': 5, 'k': 3}).a == 5


def test_final16_supplemental_guards() -> None:
    """Supplemental passing guards: regular-field @field_serializer, PlainSerializer/WrapSerializer return_type."""
    # Regular field serializer return_type with union constraint is rejected
    with pytest.raises(TypeError, match=r'_SMFieldSer\.x attaches the constraint'):
        class _SMFieldSer(SQLModelBase):
            x: int

            @field_serializer('x')
            def ser_x(self, v: int) -> Annotated[bool | int, Field(ge=1)]:
                return v

    # PlainSerializer / WrapSerializer on int | None with return_type allowed; bad return_type rejected
    class _SMSerOk(SQLModelBase):
        a: Annotated[int | None, PlainSerializer(lambda v: v, return_type=int | None), Field(ge=1)] = None
        b: Annotated[int | None, WrapSerializer(lambda v, h: h(v), return_type=int), Field(ge=1)] = None

    assert _SMSerOk(a=None, b=None).a is None
    assert _SMSerOk(a=2, b=3).b == 3

    with pytest.raises(TypeError, match=r'_SMPlainSerBad\.x attaches the constraint'):
        class _SMPlainSerBad(SQLModelBase):
            x: Annotated[int, PlainSerializer(lambda v: v, return_type=Annotated[bool | int, Field(ge=1)])]

    with pytest.raises(TypeError, match=r'_SMWrapSerBad\.x attaches the constraint'):
        class _SMWrapSerBad(SQLModelBase):
            x: Annotated[int, WrapSerializer(lambda v, h: h(v), return_type=Annotated[bool | int, Field(ge=1)])]


def test_final16_r2_b1_self_ref_does_not_pollute_shared_defs() -> None:
    """R2-B1: self-referencing model must not unpack its already-built core schema into recorder.defs."""
    class _MakeIntRef:
        def __init__(self, ref: str) -> None:
            self._ref: str = ref

        def __get_pydantic_core_schema__(
            self, _source: Any, _handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            return core_schema.int_schema(ref=self._ref)

    class _MakeUnionRef:
        def __init__(self, ref: str) -> None:
            self._ref: str = ref

        def __get_pydantic_core_schema__(
            self, _source: Any, _handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            return core_schema.union_schema([core_schema.int_schema(), core_schema.str_schema()], ref=self._ref)

    class _UseRefOnly:
        def __init__(self, ref: str) -> None:
            self._ref: str = ref

        def __get_pydantic_core_schema__(
            self, _source: Any, _handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            return core_schema.definition_reference_schema(self._ref)

    # R2-B1a (FP): z defines int ref, self-ref field precedes a (which copies int), b replaces with union after a
    class _BMSrFp(BaseModel):
        z: Annotated[int, _MakeIntRef('f16-r2-b1a')]
        children: list['_BMSrFp'] = []
        a: Annotated[int, _UseRefOnly('f16-r2-b1a'), Field(ge=1)]
        b: Annotated[int, _MakeUnionRef('f16-r2-b1a')]

    assert _BMSrFp.model_validate({'z': 1, 'a': 5, 'b': 'xyz'}).a == 5
    with pytest.raises(ValidationError):
        _ = _BMSrFp.model_validate({'z': 1, 'a': 'abc', 'b': 'xyz'})

    class _SMSrFp(SQLModelBase):
        z: Annotated[int, _MakeIntRef('f16-r2-b1a')]
        children: list['_SMSrFp'] = []
        a: Annotated[int, _UseRefOnly('f16-r2-b1a'), Field(ge=1)]
        b: Annotated[int, _MakeUnionRef('f16-r2-b1a')]

    assert _SMSrFp.model_validate({'z': 1, 'a': 5, 'b': 'xyz'}).a == 5

    # R2-B1b (FN): z defines union ref, self-ref field precedes a (which copies union), b replaces with int after a
    class _BMSrFn(BaseModel):
        z: Annotated[int, _MakeUnionRef('f16-r2-b1b')]
        children: list['_BMSrFn'] = []
        a: Annotated[int, _UseRefOnly('f16-r2-b1b'), Field(ge=1)]
        b: Annotated[int, _MakeIntRef('f16-r2-b1b')]

    with pytest.raises(TypeError, match="Unable to apply constraint 'ge'"):
        _ = _BMSrFn.model_validate({'z': 'xyz', 'a': 'abc', 'b': 1})

    with pytest.raises(TypeError, match=r'_SMSrFn\.a attaches the constraint'):
        class _SMSrFn(SQLModelBase):
            z: Annotated[int, _MakeUnionRef('f16-r2-b1b')]
            children: list['_SMSrFn'] = []
            a: Annotated[int, _UseRefOnly('f16-r2-b1b'), Field(ge=1)]
            b: Annotated[int, _MakeIntRef('f16-r2-b1b')]


def test_final16_r2_b2_model_serializer_sharing_field_name_does_not_corrupt_slices() -> None:
    """R2-B2: starts dict keyed by name must not collide when a @model_serializer shares a field's name."""
    # R2-B2a: field x has a union constraint, @model_serializer is also named x -> must still reject field x
    with pytest.raises(TypeError, match=r'_SMDrop\.x attaches the constraint'):
        class _SMDrop(SQLModelBase):
            x: Annotated[bool | int, Field(ge=10)]
            y: int = 2

            @model_serializer
            def x(self) -> int:
                return 1

    # R2-B2b: @model_serializer named x has a union constraint -> must report x, not unrelated field y
    with pytest.raises(TypeError, match=r'_SMWrongAttr\.x attaches the constraint'):
        class _SMWrongAttr(SQLModelBase):
            x: int
            y: int = 2

            @model_serializer
            def x(self) -> Annotated[bool | int, Field(ge=10)]:
                return 1


def test_final16_r2_supplemental_guards() -> None:
    """R2 supplemental guards: cross-section defs, multi-child B2, inherited cross-field ref, report order."""
    class _MakeIntRef:
        def __init__(self, ref: str) -> None:
            self._ref: str = ref

        def __get_pydantic_core_schema__(
            self, _source: Any, _handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            return core_schema.int_schema(ref=self._ref)

    class _MakeUnionRef:
        def __init__(self, ref: str) -> None:
            self._ref: str = ref

        def __get_pydantic_core_schema__(
            self, _source: Any, _handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            return core_schema.union_schema([core_schema.int_schema(), core_schema.str_schema()], ref=self._ref)

    # 1. Cross-section: computed_field / model_serializer / field overwriting earlier ref
    with pytest.raises(TypeError, match=r'_SMFieldComp\.a attaches the constraint'):
        class _SMFieldComp(SQLModelBase):
            a: Annotated[int, _MakeIntRef('f16-r2-fc'), BeforeValidator(lambda v: v), Field(ge=1)]

            @computed_field
            @property
            def c(self) -> Annotated[int, _MakeUnionRef('f16-r2-fc')]:
                return 1

    with pytest.raises(TypeError, match=r'_SMFieldSer\.a attaches the constraint'):
        class _SMFieldSer(SQLModelBase):
            a: Annotated[int, _MakeIntRef('f16-r2-fs'), BeforeValidator(lambda v: v), Field(ge=1)]

            @model_serializer
            def ser(self) -> Annotated[int, _MakeUnionRef('f16-r2-fs')]:
                return 1

    with pytest.raises(TypeError, match=r'_SMExtraField\.__pydantic_extra__ attaches the constraint'):
        class _SMExtraField(SQLModelBase):
            model_config: typing.ClassVar[SQLModelExtConfig] = SQLModelExtConfig(extra='allow')
            __pydantic_extra__: dict[str, Annotated[int, _MakeIntRef('f16-r2-ef'), BeforeValidator(lambda v: v), Field(ge=1)]]
            a: Annotated[int, _MakeUnionRef('f16-r2-ef')]

    # 3. B2 multi-child value chains: json-or-python and chain branch mutated in place
    class _WrapJopNullable:
        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            return core_schema.nullable_schema(
                core_schema.json_or_python_schema(json_schema=core_schema.int_schema(), python_schema=handler(source)),
            )

    class _MutateJopPython:
        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            schema: Any = handler(source)
            schema['schema']['python_schema'].clear()
            schema['schema']['python_schema'].update(core_schema.int_schema())
            return schema

    with pytest.raises(TypeError, match=r'_SMJopMut\.x attaches the constraint'):
        class _SMJopMut(SQLModelBase):
            x: Annotated[int | None, _WrapJopNullable(), _MutateJopPython(), Field(ge=1)]

    class _ChainUnionCls:
        @classmethod
        def __get_pydantic_core_schema__(
            cls, _source: Any, _handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            return core_schema.chain_schema([
                core_schema.int_schema(),
                core_schema.union_schema([core_schema.int_schema(), core_schema.str_schema()]),
            ])

    class _MutateChainStep:
        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            schema: Any = handler(source)
            schema['steps'][1].clear()
            schema['steps'][1].update(core_schema.int_schema())
            return schema

    with pytest.raises(TypeError, match=r'_SMChainMut\.x attaches the constraint'):
        class _SMChainMut(SQLModelBase):
            x: Annotated[_ChainUnionCls, _MutateChainStep(), Field(ge=1)]

    # 4. Reporting order: fields -> computed_fields -> __pydantic_extra__ -> model_serializer
    with pytest.raises(TypeError, match=r'_SMOrd1\.a attaches the constraint'):
        class _SMOrd1(SQLModelBase):
            model_config: typing.ClassVar[SQLModelExtConfig] = SQLModelExtConfig(extra='allow')
            __pydantic_extra__: dict[str, Annotated[bool | int, Field(ge=1)]]
            a: Annotated[bool | int, Field(ge=1)]

            @computed_field
            @property
            def c(self) -> Annotated[bool | int, Field(ge=1)]:
                return 1

            @model_serializer
            def s(self) -> Annotated[bool | int, Field(ge=1)]:
                return 1


    with pytest.raises(TypeError, match=r'_SMOrd2\.c attaches the constraint'):
        class _SMOrd2(SQLModelBase):
            model_config: typing.ClassVar[SQLModelExtConfig] = SQLModelExtConfig(extra='allow')
            __pydantic_extra__: dict[str, Annotated[bool | int, Field(ge=1)]]
            a: int = 1

            @computed_field
            @property
            def c(self) -> Annotated[bool | int, Field(ge=1)]:
                return 1

            @model_serializer
            def s(self) -> Annotated[bool | int, Field(ge=1)]:
                return 1


    with pytest.raises(TypeError, match=r'_SMOrd3\.__pydantic_extra__ attaches the constraint'):
        class _SMOrd3(SQLModelBase):
            model_config: typing.ClassVar[SQLModelExtConfig] = SQLModelExtConfig(extra='allow')
            __pydantic_extra__: dict[str, Annotated[bool | int, Field(ge=1)]]
            a: int = 1

            @model_serializer
            def s(self) -> Annotated[bool | int, Field(ge=1)]:
                return 1


def test_final16_r3_b1_custom_get_pydantic_core_schema_on_model() -> None:
    """R3-B1: SQLModelBase overriding __get_pydantic_core_schema__ (no outer ref or custom outer ref) must work like BaseModel."""
    class _MakeIntRef:
        def __init__(self, ref: str) -> None:
            self._ref: str = ref

        def __get_pydantic_core_schema__(
            self, _source: Any, _handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            return core_schema.int_schema(ref=self._ref)

    class _MakeUnionRef:
        def __init__(self, ref: str) -> None:
            self._ref: str = ref

        def __get_pydantic_core_schema__(
            self, _source: Any, _handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            return core_schema.union_schema([core_schema.int_schema(), core_schema.str_schema()], ref=self._ref)

    class _UseRefOnly:
        def __init__(self, ref: str) -> None:
            self._ref: str = ref

        def __get_pydantic_core_schema__(
            self, _source: Any, _handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            return core_schema.definition_reference_schema(self._ref)

    # 1. Custom __get_pydantic_core_schema__ wrapping handler(source) without outer ref must not raise RuntimeError
    class _BMCustom(BaseModel):
        x: int = 1

        @classmethod
        def __get_pydantic_core_schema__(
            cls, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            return core_schema.no_info_before_validator_function(lambda v: v, handler(source))

    assert _BMCustom(x=2).x == 2

    class _SMCustom(SQLModelBase):
        x: int = 1

        @classmethod
        def __get_pydantic_core_schema__(
            cls, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            return core_schema.no_info_before_validator_function(lambda v: v, handler(source))

    assert _SMCustom(x=2).x == 2

    # 2. Custom __get_pydantic_core_schema__ with custom outer ref + self-ref must still guard model_type_ref
    class _BMCustomRef(BaseModel):
        z: Annotated[int, _MakeIntRef('f16-r3-cr')]
        children: list['_BMCustomRef'] = []
        a: Annotated[int, _UseRefOnly('f16-r3-cr'), Field(ge=1)]
        b: Annotated[int, _MakeUnionRef('f16-r3-cr')]

        @classmethod
        def __get_pydantic_core_schema__(
            cls, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            return core_schema.no_info_before_validator_function(lambda v: v, handler(source), ref='f16-r3-custom-outer')

    assert _BMCustomRef.model_validate({'z': 1, 'a': 5, 'b': 'xyz'}).a == 5
    with pytest.raises(ValidationError):
        _ = _BMCustomRef.model_validate({'z': 1, 'a': 'abc', 'b': 'xyz'})

    class _SMCustomRef(SQLModelBase):
        z: Annotated[int, _MakeIntRef('f16-r3-cr')]
        children: list['_SMCustomRef'] = []
        a: Annotated[int, _UseRefOnly('f16-r3-cr'), Field(ge=1)]
        b: Annotated[int, _MakeUnionRef('f16-r3-cr')]

        @classmethod
        def __get_pydantic_core_schema__(
            cls, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            return core_schema.no_info_before_validator_function(lambda v: v, handler(source), ref='f16-r3-custom-outer')

    assert _SMCustomRef.model_validate({'z': 1, 'a': 5, 'b': 'xyz'}).a == 5


def test_final16_r3_inside_mutual_rebuild_and_inheritance_guards() -> None:
    """R3 passing guards for _inside: mutual recursion A<->B, model_rebuild self-ref, subclass referencing parent."""
    class _MakeIntRef:
        def __init__(self, ref: str) -> None:
            self._ref: str = ref

        def __get_pydantic_core_schema__(
            self, _source: Any, _handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            return core_schema.int_schema(ref=self._ref)

    class _MakeUnionRef:
        def __init__(self, ref: str) -> None:
            self._ref: str = ref

        def __get_pydantic_core_schema__(
            self, _source: Any, _handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            return core_schema.union_schema([core_schema.int_schema(), core_schema.str_schema()], ref=self._ref)

    class _UseRefOnly:
        def __init__(self, ref: str) -> None:
            self._ref: str = ref

        def __get_pydantic_core_schema__(
            self, _source: Any, _handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            return core_schema.definition_reference_schema(self._ref)

    # 1. Mutually recursive A <-> B: FP and FN both match BaseModel
    class _MutAOk(SQLModelBase):
        b: '_MutBOk | None' = None

    class _MutBOk(SQLModelBase):
        z: Annotated[int, _MakeIntRef('f16-r3-mut-ok')]
        a: _MutAOk | None = None
        x: Annotated[int, _UseRefOnly('f16-r3-mut-ok'), Field(ge=1)]
        u: Annotated[int, _MakeUnionRef('f16-r3-mut-ok')]

    _ = _MutAOk.model_rebuild()
    assert _MutBOk.model_validate({'z': 1, 'x': 5, 'u': 's'}).x == 5

    class _MutABad(SQLModelBase):
        b: '_MutBBad | None' = None

    with pytest.raises(TypeError, match=r'_MutBBad\.x attaches the constraint'):
        class _MutBBad(SQLModelBase):
            z: Annotated[int, _MakeUnionRef('f16-r3-mut-bad')]
            a: _MutABad | None = None
            x: Annotated[int, _UseRefOnly('f16-r3-mut-bad'), Field(ge=1)]
            u: Annotated[int, _MakeIntRef('f16-r3-mut-bad')]

    # 2. Self-referencing model_rebuild: FP allowed, FN rejected
    class _RebOk(SQLModelBase):
        z: Annotated[int, _MakeIntRef('f16-r3-reb-ok')]
        children: list['_RebOk'] = []
        a: Annotated[int, _UseRefOnly('f16-r3-reb-ok'), Field(ge=1)]
        b: '_RebUnionAlias'  # pyright: ignore[reportInvalidTypeForm]  # forward ref defined below for model_rebuild()

    _RebUnionAlias = Annotated[int, _MakeUnionRef('f16-r3-reb-ok')]
    _ = _RebOk.model_rebuild()
    assert _RebOk.model_validate({'z': 1, 'a': 5, 'b': 's'}).a == 5

    class _RebBad(SQLModelBase):
        z: Annotated[int, _MakeUnionRef('f16-r3-reb-bad')]
        children: list['_RebBad'] = []
        a: Annotated[int, _UseRefOnly('f16-r3-reb-bad'), Field(ge=1)]
        b: '_RebIntAlias'  # pyright: ignore[reportInvalidTypeForm]  # forward ref defined below for model_rebuild()

    _RebIntAlias = Annotated[int, _MakeIntRef('f16-r3-reb-bad')]
    with pytest.raises(TypeError, match=r'_RebBad\.a attaches the constraint'):
        _ = _RebBad.model_rebuild()
    assert _RebBad.__pydantic_complete__ is False

    # 3. Subclass referencing parent class as field type (parent/child each guarded independently)
    class _ParentRef(SQLModelBase):
        p: int = 1
        p_self: '_ParentRef | None' = None

    class _ChildRef(_ParentRef):
        z: Annotated[int, _MakeIntRef('f16-r4-pc')]
        self_ref: '_ChildRef | None' = None
        a: Annotated[int, _UseRefOnly('f16-r4-pc'), Field(ge=1)]
        b: Annotated[int, _MakeUnionRef('f16-r4-pc')]
        parent: _ParentRef | None = None

    assert _ChildRef.model_validate({'z': 1, 'a': 5, 'b': 'x', 'parent': {'p': 2}}).a == 5

    # 4. Custom __get_pydantic_core_schema__ FN direction (both no outer ref and custom outer ref) + model_rebuild
    for idx, use_ref in enumerate((False, True)):
        ref_k = f'f16-r4-fn-{idx}'
        with pytest.raises(TypeError, match=r'_SMCustomBad\.a attaches the constraint'):
            class _SMCustomBad(SQLModelBase):
                z: Annotated[int, _MakeUnionRef(ref_k)]
                children: list['_SMCustomBad'] = []
                a: Annotated[int, _UseRefOnly(ref_k), Field(ge=1)]
                b: Annotated[int, _MakeIntRef(ref_k)]

                @classmethod
                def __get_pydantic_core_schema__(
                    cls, source: Any, handler: GetCoreSchemaHandler,
                ) -> core_schema.CoreSchema:
                    if use_ref:
                        return core_schema.no_info_before_validator_function(
                            lambda v: v, handler(source), ref=f'f16-r4-outer-{idx}',
                        )
                    return core_schema.no_info_before_validator_function(lambda v: v, handler(source))

    class _SMCustomReb(SQLModelBase):
        z: Annotated[int, _MakeIntRef('f16-r4-creb')]
        children: list['_SMCustomReb'] = []
        a: Annotated[int, _UseRefOnly('f16-r4-creb'), Field(ge=1)]
        b: '_CustomRebUnion'  # pyright: ignore[reportInvalidTypeForm]  # forward ref defined below for model_rebuild()

        @classmethod
        def __get_pydantic_core_schema__(
            cls, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            return core_schema.no_info_before_validator_function(lambda v: v, handler(source))

    _CustomRebUnion = Annotated[int, _MakeUnionRef('f16-r4-creb')]
    _ = _SMCustomReb.model_rebuild()
    assert _SMCustomReb.model_validate({'z': 1, 'a': 5, 'b': 'x'}).a == 5


def test_final17_b1_cached_ref_metadata_does_not_overwrite_derivation() -> None:
    """Pydantic's ``<ref>_<repr(metadata)>`` cache hit keeps its original derivation and is judged at both."""
    class _HAfterRef:
        def __init__(self, ref: str) -> None:
            self.ref = ref

        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            return core_schema.no_info_after_validator_function(lambda v: v, handler(source), ref=self.ref)

    class _HIntRef:
        def __init__(self, ref: str) -> None:
            self.ref = ref

        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            return core_schema.int_schema(ref=self.ref)

    class _HUnionRef:
        def __init__(self, ref: str) -> None:
            self.ref = ref

        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            return core_schema.union_schema([core_schema.str_schema(), core_schema.int_schema()], ref=self.ref)

    class _ToDef:
        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            return handler(source)

    class _HBeforeRef:
        def __init__(self, ref: str) -> None:
            self.ref = ref

        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            return core_schema.no_info_before_validator_function(
                lambda v: v, core_schema.definition_reference_schema(self.ref),
            )

    # 1. FN: Field b hits cached after(f, str | int) under r_Strict(strict=None); BaseModel raises bare TypeError
    class _BMFn(BaseModel):
        a: Annotated[str | int, _HAfterRef('f17-b1-fn'), Strict(strict=None), _ToDef()]
        b: Annotated[int, _HIntRef('f17-b1-fn'), Strict(strict=None), PydanticField(pattern='^a')]

    with pytest.raises(TypeError, match="Unable to apply constraint 'pattern'"):
        _ = _BMFn(a='a', b=1)

    with pytest.raises(TypeError, match=r'_SMFn\.b attaches the constraint'):
        class _SMFn(SQLModelBase):
            a: Annotated[str | int, _HAfterRef('f17-b1-fn'), Strict(strict=None), _ToDef()]
            b: Annotated[int, _HIntRef('f17-b1-fn'), Strict(strict=None), PydanticField(pattern='^a')]

    # 2. FP: Field b (no constraint) hits cached after(f, int) and must not poison Field c (pure int + ge=10)
    class _BMFp(BaseModel):
        a: Annotated[int, _HAfterRef('f17-b1-fp'), Strict(strict=None), _ToDef()]
        b: Annotated[str | int, _HUnionRef('f17-b1-fp'), Strict(strict=None)]
        c: Annotated[int, _HBeforeRef('f17-b1-fp_Strict(strict=None)'), Field(ge=10)]

    assert _BMFp(a=1, b=2, c=15).c == 15

    class _SMFp(SQLModelBase):
        a: Annotated[int, _HAfterRef('f17-b1-fp'), Strict(strict=None), _ToDef()]
        b: Annotated[str | int, _HUnionRef('f17-b1-fp'), Strict(strict=None)]
        c: Annotated[int, _HBeforeRef('f17-b1-fp_Strict(strict=None)'), Field(ge=10)]

    assert _SMFp(a=1, b=2, c=15).c == 15

    # 3. Control: two int fields hitting same cached ref both allowed
    class _SMOk(SQLModelBase):
        a: Annotated[int, _HIntRef('f17-b1-ok'), Field(ge=1), _ToDef()]
        b: Annotated[int, _HIntRef('f17-b1-ok'), Field(ge=1)]

    assert _SMOk(a=5, b=6).b == 6

    # 4. Union declared hitting cached int under same <ref>_<Ge(1)> is still rejected
    with pytest.raises(TypeError, match=r'_SMUnionHitsInt\.b attaches the constraint'):
        class _SMUnionHitsInt(SQLModelBase):
            a: Annotated[int, _HIntRef('f17-b1-uhi'), Field(ge=1), _ToDef()]
            b: Annotated[str | int, _HUnionRef('f17-b1-uhi'), Field(ge=1)]


def test_final17_b2_frozen_deep_value_chain_and_non_null_union_made() -> None:
    """``_frozen`` snapshots a reference's deep value chain; ``_non_null_union`` preserves ``meaning.made``."""
    type _NUnion = Annotated[bool | int | None, BeforeValidator(lambda v: v)]
    type _NInt = Annotated[int | None, BeforeValidator(lambda v: v)]

    class _RebuildNullableInt:
        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            _ = handler(source)
            return core_schema.nullable_schema(core_schema.int_schema())

    class _MutateInnerToInt:
        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            s = handler(source)
            d: Any = handler.resolve_ref_schema(s)
            d['schema']['schema'].clear()
            d['schema']['schema'].update(core_schema.int_schema())
            return s

    class _MutateInnerToUnion:
        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            s = handler(source)
            d: Any = handler.resolve_ref_schema(s)
            d['schema']['schema'].clear()
            d['schema']['schema'].update(
                core_schema.union_schema([core_schema.bool_schema(), core_schema.int_schema()]),
            )
            return s

    # 1. FN: Field b mutating nested defs[_NUnion]['schema']['schema'] to int must not hide Field a's union
    with pytest.raises(TypeError, match=r'_SMFn\.a attaches the constraint'):
        class _SMFn(SQLModelBase):
            a: Annotated[_NUnion, _RebuildNullableInt(), Field(ge=10)]
            b: Annotated[_NUnion, _MutateInnerToInt()]

    # 2. FP: Field b mutating nested defs[_NInt]['schema']['schema'] to union must not reject pure int|None Field a
    class _BMFp(BaseModel):
        a: Annotated[_NInt, _RebuildNullableInt(), Field(ge=10)]
        b: Annotated[_NInt, _MutateInnerToUnion()]

    assert _BMFp(a=15, b=True).a == 15

    class _SMFp(SQLModelBase):
        a: Annotated[_NInt, _RebuildNullableInt(), Field(ge=10)]
        b: Annotated[_NInt, _MutateInnerToUnion()]

    assert _SMFp(a=15, b=True).a == 15

    # 3. _non_null_union preserves meaning.made when ref is replaced with nullable(int) before RebuildNullableInt
    class _HNullableUnionRef:
        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            return core_schema.nullable_schema(
                core_schema.union_schema([core_schema.bool_schema(), core_schema.int_schema()]),
                ref='f17-b2-made',
            )

    class _HNullableIntRef:
        def __init__(self, ref: str) -> None:
            self.ref = ref

        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            return core_schema.nullable_schema(core_schema.int_schema(), ref=self.ref)

    class _ReplaceWithNullableInt:
        def __init__(self, ref: str) -> None:
            self.ref = ref

        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            s = handler(source)
            _ = handler.generate_schema(Annotated[int | None, _HNullableIntRef(self.ref)])
            return s

    with pytest.raises(TypeError, match=r'_SMMade\.a attaches the constraint'):
        class _SMMade(SQLModelBase):
            a: Annotated[
                bool | int | None,
                _HNullableUnionRef(),
                _ReplaceWithNullableInt('f17-b2-made'),
                _RebuildNullableInt(),
                Field(ge=10),
            ]

    # Control: meaning.made is nullable(int), ReN only wraps non-None part -> allowed
    class _SMMadeOk(SQLModelBase):
        a: Annotated[
            int | None,
            _HNullableIntRef('f17-b2-made-ok'),
            _ReplaceWithNullableInt('f17-b2-made-ok'),
            _RebuildNullableInt(),
            Field(ge=10),
        ]

    assert _SMMadeOk(a=15).a == 15

    # 4. Self-referential value-chain alias does not recurse infinitely in _frozen
    type _RecBefore = Annotated['_RecBefore', BeforeValidator(lambda v: v)]  # pyright: ignore[reportInvalidTypeForm]

    class _SMRec(SQLModelBase):
        x: Annotated[_RecBefore, _RebuildNullableInt(), Field(ge=1)]

    assert _SMRec(x=5).x == 5


def test_final17_b3_replacement_ref_after_union_rejected_and_controls() -> None:
    """A replaced fixed ``ref`` whose definition is ``after(f, union/nullable)`` is caught under ``schemas_only``."""
    class _HIntRef:
        def __init__(self, ref: str) -> None:
            self.ref = ref

        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            return core_schema.int_schema(ref=self.ref)

    class _HAfterRef:
        def __init__(self, ref: str) -> None:
            self.ref = ref

        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            return core_schema.no_info_after_validator_function(lambda v: v, handler(source), ref=self.ref)

    class _HAfterSelfGenUnionRef:
        def __init__(self, ref: str) -> None:
            self.ref = ref

        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            return core_schema.no_info_after_validator_function(
                lambda v: int(v), handler.generate_schema(str | int), ref=self.ref,
            )

    # 1. FN: replaced with after(f, nullable(int)) -> BaseModel raises bare TypeError on None
    class _BMNull(BaseModel):
        a: Annotated[int, _HIntRef('f17-b3-null'), BeforeValidator(lambda v: v), Field(ge=10)]
        b: Annotated[int | None, _HAfterRef('f17-b3-null')]

    with pytest.raises(TypeError, match="Unable to apply constraint 'ge'"):
        _ = _BMNull(a=None, b=None)  # pyright: ignore[reportArgumentType]  # testing BaseModel runtime behavior on replaced ref

    with pytest.raises(TypeError, match=r'_SMNull\.a attaches the constraint'):
        class _SMNull(SQLModelBase):
            a: Annotated[int, _HIntRef('f17-b3-null'), BeforeValidator(lambda v: v), Field(ge=10)]
            b: Annotated[int | None, _HAfterRef('f17-b3-null')]

    # 2. FN: replaced with after(f, str | int) + pattern -> BaseModel raises bare TypeError on int
    class _BMPat(BaseModel):
        a: Annotated[int, _HIntRef('f17-b3-pat'), BeforeValidator(lambda v: v), PydanticField(pattern='^a')]
        b: Annotated[str | int, _HAfterRef('f17-b3-pat')]

    with pytest.raises(TypeError, match="Unable to apply constraint 'pattern'"):
        _ = _BMPat(a=1, b=1)

    with pytest.raises(TypeError, match=r'_SMPat\.a attaches the constraint'):
        class _SMPat(SQLModelBase):
            a: Annotated[int, _HIntRef('f17-b3-pat'), BeforeValidator(lambda v: v), PydanticField(pattern='^a')]
            b: Annotated[str | int, _HAfterRef('f17-b3-pat')]

    # 3. Control: replaced with after(f, int) -> allowed
    class _SMIntOk(SQLModelBase):
        a: Annotated[int, _HIntRef('f17-b3-int'), BeforeValidator(lambda v: v), Field(ge=10)]
        b: Annotated[int, _HAfterRef('f17-b3-int')]

    assert _SMIntOk(a=12, b=3).a == 12

    # 4. Control: replaced with after(f, generate_schema(str | int)) on int -> allowed (self-generated parser)
    class _SMSelfGenOk(SQLModelBase):
        a: Annotated[int, _HIntRef('f17-b3-sg'), BeforeValidator(lambda v: v), Field(ge=10)]
        b: Annotated[int, _HAfterSelfGenUnionRef('f17-b3-sg')]

    assert _SMSelfGenOk(a=12, b=3).a == 12


def test_final17_r2_b1_replacement_ref_nested_copy_and_unwrapped_rejected() -> None:
    """``schemas_only`` walks value children down through nested/copied/unwrapped hooks while excluding ``chosen``."""
    class _HIntRef:
        def __init__(self, ref: str) -> None:
            self.ref = ref

        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            return core_schema.int_schema(ref=self.ref)

    class _HAfterRef:
        def __init__(self, ref: str) -> None:
            self.ref = ref

        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            return core_schema.no_info_after_validator_function(lambda v: v, handler(source), ref=self.ref)

    class _HAfterCopyRef:
        def __init__(self, ref: str) -> None:
            self.ref = ref

        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            return core_schema.no_info_after_validator_function(lambda v: v, handler(source).copy(), ref=self.ref)

    class _HAfterInnerRef:
        def __init__(self, ref: str) -> None:
            self.ref = ref

        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            s: Any = handler(source)
            return core_schema.no_info_after_validator_function(lambda v: v, s['schema'], ref=self.ref)

    # 1. Two-layer AfterValidator + HAfterRef (no .copy())
    class _BMTwoLayer(BaseModel):
        a: Annotated[int, _HIntRef('f17-r2-b1-2l'), BeforeValidator(lambda v: v), Field(ge=10)]
        b: Annotated[int | None, AfterValidator(lambda v: v), _HAfterRef('f17-r2-b1-2l')]

    with pytest.raises(TypeError, match="Unable to apply constraint 'ge'"):
        _ = _BMTwoLayer(a=None, b=None)  # pyright: ignore[reportArgumentType]

    with pytest.raises(TypeError, match=r'_SMTwoLayer\.a attaches the constraint'):
        class _SMTwoLayer(SQLModelBase):
            a: Annotated[int, _HIntRef('f17-r2-b1-2l'), BeforeValidator(lambda v: v), Field(ge=10)]
            b: Annotated[int | None, AfterValidator(lambda v: v), _HAfterRef('f17-r2-b1-2l')]

    # 2. Copy of obtained schema inside after(..., ref=...)
    class _BMCopy(BaseModel):
        a: Annotated[int, _HIntRef('f17-r2-b1-cp'), BeforeValidator(lambda v: v), Field(ge=10)]
        b: Annotated[int | None, _HAfterCopyRef('f17-r2-b1-cp')]

    with pytest.raises(TypeError, match="Unable to apply constraint 'ge'"):
        _ = _BMCopy(a=None, b=None)  # pyright: ignore[reportArgumentType]

    with pytest.raises(TypeError, match=r'_SMCopy\.a attaches the constraint'):
        class _SMCopy(SQLModelBase):
            a: Annotated[int, _HIntRef('f17-r2-b1-cp'), BeforeValidator(lambda v: v), Field(ge=10)]
            b: Annotated[int | None, _HAfterCopyRef('f17-r2-b1-cp')]

    # 3. Unwrapped inner s['schema'] from BeforeValidator inside after(..., ref=...)
    class _BMInner(BaseModel):
        a: Annotated[int, _HIntRef('f17-r2-b1-in'), BeforeValidator(lambda v: v), Field(ge=10)]
        b: Annotated[int | None, BeforeValidator(lambda v: v), _HAfterInnerRef('f17-r2-b1-in')]

    with pytest.raises(TypeError, match="Unable to apply constraint 'ge'"):
        _ = _BMInner(a=None, b=None)  # pyright: ignore[reportArgumentType]

    with pytest.raises(TypeError, match=r'_SMInner\.a attaches the constraint'):
        class _SMInner(SQLModelBase):
            a: Annotated[int, _HIntRef('f17-r2-b1-in'), BeforeValidator(lambda v: v), Field(ge=10)]
            b: Annotated[int | None, BeforeValidator(lambda v: v), _HAfterInnerRef('f17-r2-b1-in')]

    # 4. Control: chosen alias ref (generate_schema of another type) excluded under schemas_only
    type _ParseInput = str | int

    class _HAfterChosenAlias:
        def __init__(self, ref: str) -> None:
            self.ref = ref

        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            return core_schema.no_info_after_validator_function(
                lambda v: int(v), handler.generate_schema(_ParseInput), ref=self.ref,
            )

    class _SMChosenAliasOk(SQLModelBase):
        a: Annotated[int, _HIntRef('f17-r2-b1-ch'), BeforeValidator(lambda v: v), Field(ge=10)]
        b: Annotated[int, _HAfterChosenAlias('f17-r2-b1-ch')]

    assert _SMChosenAliasOk(a=15, b=3).a == 15


def test_final17_r2_b2_non_null_judges_result_wrapper_derivation() -> None:
    """``non_null`` checks a ``before``/result wrapper's own derivation before unwrapping ``_result_schema``."""
    class _HBeforeNullableInt:
        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            _ = handler(source)
            return core_schema.no_info_before_validator_function(
                lambda v: v, core_schema.nullable_schema(core_schema.int_schema()),
            )

    class _RebuildNullableInt:
        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            _ = handler(source)
            return core_schema.nullable_schema(core_schema.int_schema())

    # 1. bool | int | None -> before(nullable(int)) -> ReN -> ge=10 rejected (Q3)
    with pytest.raises(TypeError, match=r'_SMBeforeUnion\.a attaches the constraint'):
        class _SMBeforeUnion(SQLModelBase):
            a: Annotated[bool | int | None, _HBeforeNullableInt(), _RebuildNullableInt(), Field(ge=10)]

    # 2. Control: int | None -> before(nullable(int)) -> ReN -> ge=10 allowed (non-None part is int)
    class _SMBeforeIntOk(SQLModelBase):
        a: Annotated[int | None, _HBeforeNullableInt(), _RebuildNullableInt(), Field(ge=10)]

    assert _SMBeforeIntOk(a=15).a == 15
    assert _SMBeforeIntOk(a=None).a is None


def test_final17_r2_b3_kept_cache_elsewhere_does_not_pollute_clean_field() -> None:
    """A cached definition reused in another field is judged ``elsewhere`` (``schemas_only``), not by the creator's Q3."""
    class _HTurnUnionIntoIntRef:
        def __init__(self, ref: str) -> None:
            self.ref = ref

        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            _ = handler(source)
            return core_schema.int_schema(ref=self.ref)

    class _HIntRef:
        def __init__(self, ref: str) -> None:
            self.ref = ref

        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            return core_schema.int_schema(ref=self.ref)

    class _ToDef:
        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            return handler(source)

    # 1. Field a has no constraint; Field b (pure int) hits cached int_schema -> allowed, matching BaseModel
    class _BMOk(BaseModel):
        a: Annotated[bool | int, _HTurnUnionIntoIntRef('f17-r2-b3-ok'), Strict(strict=None), _ToDef()]
        b: Annotated[int, _HIntRef('f17-r2-b3-ok'), Strict(strict=None), Field(ge=10)]

    assert _BMOk(a=1, b=15).b == 15

    class _SMOk(SQLModelBase):
        a: Annotated[bool | int, _HTurnUnionIntoIntRef('f17-r2-b3-ok'), Strict(strict=None), _ToDef()]
        b: Annotated[int, _HIntRef('f17-r2-b3-ok'), Strict(strict=None), Field(ge=10)]

    assert _SMOk(a=1, b=15).b == 15

    # 2. Control: Field a itself constraining after conversion is still rejected by Q3 even if Field b also hits cache
    with pytest.raises(TypeError, match=r'_SMCreatorConstrained\.a attaches the constraint'):
        class _SMCreatorConstrained(SQLModelBase):
            a: Annotated[bool | int, _HTurnUnionIntoIntRef('f17-r2-b3-cc'), Strict(strict=None), _ToDef(), Field(ge=10)]
            b: Annotated[int, _HIntRef('f17-r2-b3-cc'), Strict(strict=None)]


def test_final17_r3_b1_keeps_none_through_black_box_hook_and_controls() -> None:
    """``_keeps_none`` sees ``None`` from another hook's black box (``PlainValidator`` on ``T | None``), without breaking non-``None`` stacks."""
    class _HNullableAfter:
        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            return core_schema.nullable_schema(
                core_schema.no_info_after_validator_function(lambda v: v, handler(source)),
            )

    class _HNonNullBefore:
        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            s: Any = handler(source)
            return core_schema.nullable_schema(
                core_schema.no_info_before_validator_function(lambda v: v, s['schema']),
            )

    # 1. PlainValidator on int | None wrapped in nullable(after(...)) -> BaseModel raises bare TypeError on 'null'
    class _BMPlainNull(BaseModel):
        x: Annotated[int | None, PlainValidator(lambda v: None if v == 'null' else v), _HNullableAfter(), Field(ge=10)]

    with pytest.raises(TypeError, match="Unable to apply constraint 'ge'"):
        _ = _BMPlainNull(x='null')  # pyright: ignore[reportArgumentType]

    with pytest.raises(TypeError, match=r'_SMPlainNull\.x attaches the constraint'):
        class _SMPlainNull(SQLModelBase):
            x: Annotated[int | None, PlainValidator(lambda v: None if v == 'null' else v), _HNullableAfter(), Field(ge=10)]

    # 2. Control: PlainValidator on int (not nullable) wrapped in nullable(after(...)) -> allowed
    class _SMPlainIntOk(SQLModelBase):
        x: Annotated[int, PlainValidator(lambda v: int(v)), _HNullableAfter(), Field(ge=10)]

    assert _SMPlainIntOk(x=15).x == 15

    # 3. Control: two stacked non-None hooks on int | None -> allowed
    class _SMTwoNonNullOk(SQLModelBase):
        x: Annotated[int | None, _HNonNullBefore(), _HNonNullBefore(), Field(ge=10)]

    assert _SMTwoNonNullOk(x=15).x == 15
    assert _SMTwoNonNullOk(x=None).x is None


def test_final17_r3_b2_kept_cache_here_enforces_q3_and_clears_between_places() -> None:
    """``_kept`` records ``here`` for the current place (enforcing Q3) and clears across places (``_place``)."""
    class _HTurnUnionIntoIntRef:
        def __init__(self, ref: str) -> None:
            self.ref = ref

        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            _ = handler(source)
            return core_schema.int_schema(ref=self.ref)

    class _HIntRef:
        def __init__(self, ref: str) -> None:
            self.ref = ref

        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            return core_schema.int_schema(ref=self.ref)

    class _ToDef:
        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            return handler(source)

    # 1. Field b declaring union + hitting cache from Field a is still rejected by Q3 (via ``here``)
    with pytest.raises(TypeError, match=r'_SMCacheQ3\.b attaches the constraint'):
        class _SMCacheQ3(SQLModelBase):
            a: Annotated[bool | int, _HTurnUnionIntoIntRef('f17-r3-b2-q3'), Strict(strict=None), _ToDef()]
            b: Annotated[bool | int, _HTurnUnionIntoIntRef('f17-r3-b2-q3'), Strict(strict=None), Field(ge=10)]

    # 2. Computed field and model serializer hitting cache from Field a: clean int allowed, union rejected
    class _SMCrossPlaceOk(SQLModelBase):
        a: Annotated[bool | int, _HTurnUnionIntoIntRef('f17-r3-b2-cp1'), Strict(strict=None), _ToDef()]
        a2: Annotated[bool | int, _HTurnUnionIntoIntRef('f17-r3-b2-cp2'), Strict(strict=None), _ToDef()]

        @computed_field
        @property
        def cf(self) -> Annotated[int, _HIntRef('f17-r3-b2-cp1'), Strict(strict=None), Field(ge=10)]:
            return 15

        @model_serializer
        def ser(self) -> Annotated[int, _HIntRef('f17-r3-b2-cp2'), Strict(strict=None), Field(ge=10)]:
            return 15

    assert _SMCrossPlaceOk(a=1, a2=1).cf == 15
    assert _SMCrossPlaceOk(a=1, a2=1).model_dump() == 15

    with pytest.raises(TypeError, match=r'_SMCfBad\.cf attaches the constraint'):
        class _SMCfBad(SQLModelBase):
            a: Annotated[bool | int, _HTurnUnionIntoIntRef('f17-r3-b2-cfb'), Strict(strict=None), _ToDef()]

            @computed_field
            @property
            def cf(self) -> Annotated[bool | int, _HTurnUnionIntoIntRef('f17-r3-b2-cfb'), Strict(strict=None), Field(ge=10)]:
                return 15

    # 3. Same field tuple: earlier element hits cache without constraint, later clean element hits cache with constraint
    class _SMSameFieldOk(SQLModelBase):
        x: tuple[
            Annotated[bool | int, _HTurnUnionIntoIntRef('f17-r3-b2-sf'), Strict(strict=None), _ToDef()],
            Annotated[bool | int, _HTurnUnionIntoIntRef('f17-r3-b2-sf'), Strict(strict=None)],
            Annotated[int, _HIntRef('f17-r3-b2-sf'), Strict(strict=None), Field(ge=10)],
        ]

    assert _SMSameFieldOk(x=(1, 2, 15)).x == (1, 2, 15)


def test_final17_r3_b3_validates_union_accumulates_chosen_down_wrappers() -> None:
    """``_validates_union`` carries ``chosen`` through intermediate wrappers (e.g. ``before`` inside ``after``)."""
    class _HIntRef:
        def __init__(self, ref: str) -> None:
            self.ref = ref

        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            return core_schema.int_schema(ref=self.ref)

    class _HParseBeforeChosen:
        def __init__(self, ref: str) -> None:
            self.ref = ref

        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            return core_schema.no_info_after_validator_function(
                lambda v: int(v),
                core_schema.no_info_before_validator_function(
                    lambda v: v,
                    handler.generate_schema(str | int),
                ),
                ref=self.ref,
            )

    class _BMOk(BaseModel):
        a: Annotated[int, _HIntRef('f17-r3-b3-ok'), BeforeValidator(lambda v: v), Field(ge=10)]
        b: Annotated[int, _HParseBeforeChosen('f17-r3-b3-ok')]

    assert _BMOk(a='15', b='3').a == 15  # pyright: ignore[reportArgumentType]

    class _SMOk(SQLModelBase):
        a: Annotated[int, _HIntRef('f17-r3-b3-ok'), BeforeValidator(lambda v: v), Field(ge=10)]
        b: Annotated[int, _HParseBeforeChosen('f17-r3-b3-ok')]

    assert _SMOk(a='15', b='3').a == 15  # pyright: ignore[reportArgumentType]


def test_final17_r4_b1_chosen_by_identity_does_not_mask_declared_alias_refs() -> None:
    """``_validates_union`` excludes ``chosen`` by object identity only, not by reference name."""
    type _N = int | None
    type _Alias = _N

    class _HIntRef:
        def __init__(self, ref: str) -> None:
            self.ref = ref

        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            return core_schema.int_schema(ref=self.ref)

    class _HPeekListAndWrap:
        def __init__(self, ref: str) -> None:
            self.ref = ref

        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            _ = handler.generate_schema(list[source])
            return core_schema.no_info_after_validator_function(lambda v: v, handler(source), ref=self.ref)

    class _HPeekNAndWrap:
        def __init__(self, ref: str) -> None:
            self.ref = ref

        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            _ = handler.generate_schema(_N)
            return core_schema.no_info_after_validator_function(lambda v: v, handler(source), ref=self.ref)

    # 1. Peeking list[N] must not mask handler(N) inside after(..., ref=...)
    class _BMList(BaseModel):
        a: Annotated[int, _HIntRef('f17-r4-b1-list'), BeforeValidator(lambda v: v), Field(ge=10)]
        b: Annotated[_N, _HPeekListAndWrap('f17-r4-b1-list')]

    with pytest.raises(TypeError, match="Unable to apply constraint 'ge'"):
        _ = _BMList(a=None, b=None)  # pyright: ignore[reportArgumentType]

    with pytest.raises(TypeError, match=r'_SMList\.a attaches the constraint'):
        class _SMList(SQLModelBase):
            a: Annotated[int, _HIntRef('f17-r4-b1-list'), BeforeValidator(lambda v: v), Field(ge=10)]
            b: Annotated[_N, _HPeekListAndWrap('f17-r4-b1-list')]

    # 2. Peeking N while wrapping Alias (= N) must not mask N reached through Alias
    class _BMAlias(BaseModel):
        a: Annotated[int, _HIntRef('f17-r4-b1-alias'), BeforeValidator(lambda v: v), Field(ge=10)]
        b: Annotated[_Alias, _HPeekNAndWrap('f17-r4-b1-alias')]

    with pytest.raises(TypeError, match="Unable to apply constraint 'ge'"):
        _ = _BMAlias(a=None, b=None)  # pyright: ignore[reportArgumentType]

    with pytest.raises(TypeError, match=r'_SMAlias\.a attaches the constraint'):
        class _SMAlias(SQLModelBase):
            a: Annotated[int, _HIntRef('f17-r4-b1-alias'), BeforeValidator(lambda v: v), Field(ge=10)]
            b: Annotated[_Alias, _HPeekNAndWrap('f17-r4-b1-alias')]


def test_final17_r4_b2_chained_cache_hit_observes_input_ref() -> None:
    """A second-level cache hit observes its input ``definition-ref`` so it sees the ``elsewhere`` copy, not the creator's uncopied def."""
    class _HTurnUnionIntoIntRef:
        def __init__(self, ref: str) -> None:
            self.ref = ref

        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            _ = handler(source)
            return core_schema.int_schema(ref=self.ref)

    class _HIntRef:
        def __init__(self, ref: str) -> None:
            self.ref = ref

        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            return core_schema.int_schema(ref=self.ref)

    class _ToDef:
        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            return handler(source)

    # 1. Three fields: b and c both hit r_Strict(strict=None), then c hits second-level cache r_Strict(strict=None)_Ge(ge=10)
    class _BMFields(BaseModel):
        a: Annotated[bool | int, _HTurnUnionIntoIntRef('f17-r4-b2-f'), Strict(strict=None), _ToDef()]
        b: Annotated[int, _HIntRef('f17-r4-b2-f'), Strict(strict=None), Field(ge=10), _ToDef()]
        c: Annotated[int, _HIntRef('f17-r4-b2-f'), Strict(strict=None), Field(ge=10)]

    assert _BMFields(a=1, b=15, c=16).c == 16

    class _SMFields(SQLModelBase):
        a: Annotated[bool | int, _HTurnUnionIntoIntRef('f17-r4-b2-f'), Strict(strict=None), _ToDef()]
        b: Annotated[int, _HIntRef('f17-r4-b2-f'), Strict(strict=None), Field(ge=10), _ToDef()]
        c: Annotated[int, _HIntRef('f17-r4-b2-f'), Strict(strict=None), Field(ge=10)]

    assert _SMFields(a=1, b=15, c=16).c == 16

    # 2. Computed field and model serializer sharing the exact same ref (no ToDef needed on cf)
    class _BMCs(BaseModel):
        a: Annotated[bool | int, _HTurnUnionIntoIntRef('f17-r4-b2-cs'), Strict(strict=None), _ToDef()]

        @computed_field
        @property
        def cf(self) -> Annotated[int, _HIntRef('f17-r4-b2-cs'), Strict(strict=None), Field(ge=10)]:
            return 15

        @model_serializer
        def ser(self) -> Annotated[int, _HIntRef('f17-r4-b2-cs'), Strict(strict=None), Field(ge=10)]:
            return 16

    assert _BMCs(a=1).cf == 15
    assert _BMCs(a=1).model_dump() == 16

    class _SMCs(SQLModelBase):
        a: Annotated[bool | int, _HTurnUnionIntoIntRef('f17-r4-b2-cs'), Strict(strict=None), _ToDef()]

        @computed_field
        @property
        def cf(self) -> Annotated[int, _HIntRef('f17-r4-b2-cs'), Strict(strict=None), Field(ge=10)]:
            return 15

        @model_serializer
        def ser(self) -> Annotated[int, _HIntRef('f17-r4-b2-cs'), Strict(strict=None), Field(ge=10)]:
            return 16

    assert _SMCs(a=1).cf == 15
    assert _SMCs(a=1).model_dump() == 16

    # 3. Control: creator a constraining before b/c hit cache is still rejected by Q3
    with pytest.raises(TypeError, match=r'_SMCreatorStillBad\.a attaches the constraint'):
        class _SMCreatorStillBad(SQLModelBase):
            a: Annotated[bool | int, _HTurnUnionIntoIntRef('f17-r4-b2-cc'), Strict(strict=None), _ToDef(), Field(ge=10)]
            b: Annotated[int, _HIntRef('f17-r4-b2-cc'), Strict(strict=None), Field(ge=10), _ToDef()]
            c: Annotated[int, _HIntRef('f17-r4-b2-cc'), Strict(strict=None), Field(ge=10)]


def test_final18_b1_nullable_cache_hit_does_not_bypass_kept() -> None:
    """Inside ``nullable``, a metadata cache hit returns the cached dict directly to the next annotation without converting it to a ``definition-ref``."""
    class _MakeIntRef:
        def __init__(self, ref: str) -> None:
            self.ref = ref

        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            return core_schema.int_schema(ref=self.ref)

    class _ReturnRef:
        def __init__(self, ref: str) -> None:
            self.ref = ref

        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            return core_schema.definition_reference_schema(self.ref)

    # 1. FN direct: field a caches ref_Strict(strict=None) from clean int; field b hits cache inside nullable then applies ge=1 on union-turned-int
    with pytest.raises(TypeError, match=r'_SMFnDirect\.b attaches the constraint'):
        class _SMFnDirect(SQLModelBase):
            a: Annotated[int, _MakeIntRef('f18-b1-fn'), Strict(strict=None)]
            b: Annotated[Annotated[int | str, _MakeIntRef('f18-b1-fn')] | None, Strict(strict=None), Field(ge=1)]

    # 2. FN via Predicate: Predicate wraps the un-copied cached dict before ge=1
    with pytest.raises(TypeError, match=r'_SMFnPred\.b attaches the constraint'):
        class _SMFnPred(SQLModelBase):
            a: Annotated[int, _MakeIntRef('f18-b1-pred'), Strict(strict=None)]
            b: Annotated[
                Annotated[int | str, _MakeIntRef('f18-b1-pred')] | None,
                Strict(strict=None),
                at.Predicate(lambda _v: True),
                Field(ge=1),
            ]

    # 3. FP direct: field a has no constraint (Strict(strict=None) only); field b is clean int | None with ge=1
    class _BMFp(BaseModel):
        a: Annotated[int | str, _MakeIntRef('f18-b1-fp'), Strict(strict=None)]
        b: Annotated[Annotated[int, _ReturnRef('f18-b1-fp')] | None, Strict(strict=None), Field(ge=1)]

    assert _BMFp(a=1, b=None).b is None
    assert _BMFp(a=1, b=5).b == 5

    class _SMFp(SQLModelBase):
        a: Annotated[int | str, _MakeIntRef('f18-b1-fp'), Strict(strict=None)]
        b: Annotated[Annotated[int, _ReturnRef('f18-b1-fp')] | None, Strict(strict=None), Field(ge=1)]

    assert _SMFp(a=1, b=None).b is None
    assert _SMFp(a=1, b=5).b == 5


def test_final18_b2_validates_union_handles_mutated_and_def_ref_derivations() -> None:
    """``_validates_union`` must not return early on a derivation without checking ``definition-ref`` and ``_UNION_SCHEMA_TYPES``."""
    def _identity(v: Any) -> Any:
        return v

    # 1. Derivation dict mutated in place into a union (or nullable)
    class _MakeMutRef:
        def __init__(self, ref: str) -> None:
            self.ref = ref

        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            return core_schema.int_schema(ref=self.ref)

    class _ReturnMutRef:
        def __init__(self, ref: str) -> None:
            self.ref = ref

        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            return core_schema.definition_reference_schema(self.ref)

    class _MutateToUnion:
        def __init__(self, ref: str) -> None:
            self.ref = ref

        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            d = handler.resolve_ref_schema(core_schema.definition_reference_schema(self.ref))
            d.clear()
            d.update(core_schema.union_schema([core_schema.int_schema(), core_schema.str_schema()], ref=self.ref))
            return core_schema.int_schema()

    class _MutateToNullable:
        def __init__(self, ref: str) -> None:
            self.ref = ref

        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            d = handler.resolve_ref_schema(core_schema.definition_reference_schema(self.ref))
            d.clear()
            d.update(core_schema.nullable_schema(core_schema.int_schema(), ref=self.ref))
            return core_schema.int_schema()

    class _BMMutUnion(BaseModel):
        a: Annotated[int, _MakeMutRef('f18-b2-mut-u')]
        b: Annotated[int, _ReturnMutRef('f18-b2-mut-u'), AfterValidator(_identity), Field(ge=1)]
        c: Annotated[int, _MutateToUnion('f18-b2-mut-u')]

    with pytest.raises(TypeError, match="Unable to apply constraint 'ge'"):
        _ = _BMMutUnion(a=1, b='hello', c=1)  # pyright: ignore[reportArgumentType]

    with pytest.raises(TypeError, match=r'_SMMutUnion\.b attaches the constraint'):
        class _SMMutUnion(SQLModelBase):
            a: Annotated[int, _MakeMutRef('f18-b2-mut-u')]
            b: Annotated[int, _ReturnMutRef('f18-b2-mut-u'), AfterValidator(_identity), Field(ge=1)]
            c: Annotated[int, _MutateToUnion('f18-b2-mut-u')]

    class _BMMutNull(BaseModel):
        a: Annotated[int, _MakeMutRef('f18-b2-mut-n')]
        b: Annotated[int, _ReturnMutRef('f18-b2-mut-n'), AfterValidator(_identity), Field(ge=1)]
        c: Annotated[int, _MutateToNullable('f18-b2-mut-n')]

    with pytest.raises(TypeError, match="Unable to apply constraint 'ge'"):
        _ = _BMMutNull(a=1, b=None, c=1)  # pyright: ignore[reportArgumentType]

    with pytest.raises(TypeError, match=r'_SMMutNull\.b attaches the constraint'):
        class _SMMutNull(SQLModelBase):
            a: Annotated[int, _MakeMutRef('f18-b2-mut-n')]
            b: Annotated[int, _ReturnMutRef('f18-b2-mut-n'), AfterValidator(_identity), Field(ge=1)]
            c: Annotated[int, _MutateToNullable('f18-b2-mut-n')]

    # 2. Derivation whose schema is a definition-ref to a union wrapped under a fixed ref
    type _U = int | str

    class _ReturnRefToU:
        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            ref_schema = handler.generate_schema(_U)
            assert ref_schema['type'] == 'definition-ref'
            return core_schema.definition_reference_schema(ref_schema['schema_ref'])

    class _ReplaceWithAfter:
        def __init__(self, ref: str) -> None:
            self.ref = ref

        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            return core_schema.no_info_after_validator_function(_identity, handler(source), ref=self.ref)

    class _BMDefRefDeriv(BaseModel):
        u_anchor: _U
        a: Annotated[int, _MakeMutRef('f18-b2-defref'), AfterValidator(_identity), Field(ge=1)]
        b: Annotated[int, _ReturnRefToU(), _ReplaceWithAfter('f18-b2-defref')]

    with pytest.raises(TypeError, match="Unable to apply constraint 'ge'"):
        _ = _BMDefRefDeriv(u_anchor=1, a='hello', b=1)  # pyright: ignore[reportArgumentType]

    with pytest.raises(TypeError, match=r'_SMDefRefDeriv\.a attaches the constraint'):
        class _SMDefRefDeriv(SQLModelBase):
            u_anchor: _U
            a: Annotated[int, _MakeMutRef('f18-b2-defref'), AfterValidator(_identity), Field(ge=1)]
            b: Annotated[int, _ReturnRefToU(), _ReplaceWithAfter('f18-b2-defref')]


def test_final18_b3_keeps_none_checks_root_derivation_across_ref_and_made_from() -> None:
    """``_keeps_none`` must not skip the root derivation after following a ``definition-ref``, ``made_from``, or ``_declared_keeps_none``."""
    def _empty_to_none(v: Any) -> Any:
        return None if v == '' else v

    def _identity(v: Any) -> Any:
        return v

    class _WrapNullableAfter:
        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            return core_schema.nullable_schema(
                core_schema.no_info_after_validator_function(_identity, handler(source)),
            )

    # 1. Via type alias (definition-ref target is the PlainValidator derivation itself)
    type _P = Annotated[int | None, PlainValidator(_empty_to_none)]

    class _BMAlias(BaseModel):
        x: Annotated[_P, _WrapNullableAfter(), Field(ge=1)]

    with pytest.raises(TypeError, match="Unable to apply constraint 'ge'"):
        _ = _BMAlias(x='')  # pyright: ignore[reportArgumentType]

    with pytest.raises(TypeError, match=r'_SMAlias\.x attaches the constraint'):
        class _SMAlias(SQLModelBase):
            x: Annotated[_P, _WrapNullableAfter(), Field(ge=1)]

    # 2. Via made_from (outer plain hook obtains inner PlainValidator via handler(source))
    class _PlainThroughHandler:
        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            _ = handler(source)
            return core_schema.no_info_plain_validator_function(_empty_to_none)

    class _BMMadeFrom(BaseModel):
        x: Annotated[int | None, PlainValidator(_empty_to_none), _PlainThroughHandler(), _WrapNullableAfter(), Field(ge=1)]

    with pytest.raises(TypeError, match="Unable to apply constraint 'ge'"):
        _ = _BMMadeFrom(x='')  # pyright: ignore[reportArgumentType]

    with pytest.raises(TypeError, match=r'_SMMadeFrom\.x attaches the constraint'):
        class _SMMadeFrom(SQLModelBase):
            x: Annotated[int | None, PlainValidator(_empty_to_none), _PlainThroughHandler(), _WrapNullableAfter(), Field(ge=1)]

    # 3. Via _declared_keeps_none (probed opaque type alias whose root is PlainValidator)
    class _Opaque:
        pass

    type _POpaque = Annotated[_Opaque | None, PlainValidator(_empty_to_none)]

    class _BMDeclared(BaseModel):
        x: Annotated[_POpaque, PlainValidator(_empty_to_none), _WrapNullableAfter(), Field(ge=1)]

    with pytest.raises(TypeError, match="Unable to apply constraint 'ge'"):
        _ = _BMDeclared(x='')  # pyright: ignore[reportArgumentType]

    with pytest.raises(TypeError, match=r'_SMDeclared\.x attaches the constraint'):
        class _SMDeclared(SQLModelBase):
            x: Annotated[_POpaque, PlainValidator(_empty_to_none), _WrapNullableAfter(), Field(ge=1)]


def test_final18_r2_keeps_none_here_and_normal_guards() -> None:
    """``_keeps_none`` checks ``here`` on ``elsewhere`` derivations (R2-M4), rejects cached black-box ``PlainValidator``, and has no FP on normal aliases / ``ByteSize``."""
    def _empty_to_none(v: Any) -> Any:
        return None if v == '' else v

    def _identity(v: Any) -> Any:
        return v

    class _MakeIntRef:
        def __init__(self, ref: str) -> None:
            self.ref = ref

        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            return core_schema.int_schema(ref=self.ref)

    class _MakePlainRef:
        def __init__(self, ref: str) -> None:
            self.ref = ref

        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            return core_schema.no_info_plain_validator_function(_empty_to_none, ref=self.ref)

    class _WrapNullableAfterWhole:
        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            return core_schema.nullable_schema(
                core_schema.no_info_after_validator_function(_identity, handler(source)),
            )

    class _WrapNullableAfterNonNull:
        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            s = handler(source)
            assert s['type'] == 'nullable'
            return core_schema.nullable_schema(
                core_schema.no_info_after_validator_function(_identity, s['schema']),
            )

    # 1. `here` path in `_keeps_none` on an `elsewhere` derivation (via Predicate copying cached def)
    with pytest.raises(TypeError, match=r'_SMHereViaPred\.b attaches the constraint'):
        class _SMHereViaPred(SQLModelBase):
            a: Annotated[int, _MakeIntRef('f18-r2-here'), Strict(strict=None)]
            b: Annotated[
                int | None,
                _MakePlainRef('f18-r2-here'),
                Strict(strict=None),
                at.Predicate(lambda _v: True),
                _WrapNullableAfterWhole(),
                Field(ge=1),
            ]

    # 2. Cached black-box PlainValidator from field a crashes BaseModel on field b -> must reject
    class _BMBlackBoxCached(BaseModel):
        a: Annotated[int | None, _MakePlainRef('f18-r2-bb'), Strict(strict=None)]
        b: Annotated[Annotated[int, _MakeIntRef('f18-r2-bb'), Strict(strict=None)] | None, _WrapNullableAfterNonNull(), Field(ge=1)]

    with pytest.raises(TypeError, match="Unable to apply constraint 'ge'"):
        _ = _BMBlackBoxCached(a=1, b='')  # pyright: ignore[reportArgumentType]

    with pytest.raises(TypeError, match=r'_SMBlackBoxCached\.b attaches the constraint'):
        class _SMBlackBoxCached(SQLModelBase):
            a: Annotated[int | None, _MakePlainRef('f18-r2-bb'), Strict(strict=None)]
            b: Annotated[Annotated[int, _MakeIntRef('f18-r2-bb'), Strict(strict=None)] | None, _WrapNullableAfterNonNull(), Field(ge=1)]

    # 3. Normal type aliases & ByteSize under WrapNullableAfterNonNull stay allowed
    type _MyInt = int
    type _MySafePlain = Annotated[int, PlainValidator(lambda x: int(x))]

    class _SMNormal(SQLModelBase):
        a: Annotated[_MyInt, Strict(strict=None)]
        b: Annotated[Annotated[_MyInt, Strict(strict=None)] | None, _WrapNullableAfterNonNull(), Field(ge=1)]
        c: Annotated[_MySafePlain | None, _WrapNullableAfterNonNull(), Field(ge=1)]
        d: Annotated[ByteSize | None, _WrapNullableAfterNonNull(), Field(ge=1)]

    inst = _SMNormal(a=1, b=None, c='5', d='1KB')  # pyright: ignore[reportArgumentType]
    assert inst.b is None and inst.c == 5 and inst.d == 1000


def test_final19_b1_normal_type_alias_custom_hook_not_false_positive() -> None:
    """B1: normal PEP 695 ``type`` alias wrapping a single-type custom ``Annotated`` hook must not be falsely rejected."""
    class _CoerceNoneToZero:
        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            return core_schema.no_info_after_validator_function(
                lambda v: 0 if v is None else v,
                core_schema.nullable_schema(handler(source)),
            )

        def __get_pydantic_json_schema__(
            self, cs: core_schema.CoreSchema, handler: GetJsonSchemaHandler,
        ) -> JsonSchemaValue:
            return {'type': 'integer'}

    class _ParseStrOrInt:
        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            return core_schema.no_info_after_validator_function(
                lambda v: int(v),
                core_schema.union_schema([core_schema.int_schema(), core_schema.str_schema()]),
            )

    class _ParseViaSingleGen:
        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            return core_schema.no_info_after_validator_function(
                lambda v: int(v),
                handler.generate_schema(str | int),
            )

    type _ZeroIfNone = Annotated[int, _CoerceNoneToZero()]
    type _ParsedInt = Annotated[int, _ParseStrOrInt()]
    type _GenInt = Annotated[int, _ParseViaSingleGen()]

    # Controls: inline usage works identically on BaseModel and SQLModelBase
    class _BMInline(BaseModel):
        a: Annotated[int, _CoerceNoneToZero(), Field(ge=1)]
        b: Annotated[int, _ParseStrOrInt(), Field(ge=1)]

    assert _BMInline(a=5, b='5').a == 5  # pyright: ignore[reportArgumentType]
    with pytest.raises(ValidationError):
        _ = _BMInline(a=None, b=5)  # pyright: ignore[reportArgumentType]

    class _SMInline(SQLModelBase):
        a: Annotated[int, _CoerceNoneToZero(), Field(ge=1)]
        b: Annotated[int, _ParseStrOrInt(), Field(ge=1)]

    assert _SMInline.model_validate({'a': 5, 'b': '5'}).a == 5

    # B1-a: normal PEP 695 alias directly constrained (no fixed ref, no mutation, no cache hit)
    class _BMDirectAlias(BaseModel):
        a: _ZeroIfNone = Field(ge=1)

    assert _BMDirectAlias(a=5).a == 5
    with pytest.raises(ValidationError):
        _ = _BMDirectAlias.model_validate({'a': None})

    class _SMDirectAlias(SQLModelBase):
        a: _ZeroIfNone = Field(ge=1)

    assert _SMDirectAlias(a=5).a == 5
    with pytest.raises(ValidationError):
        _ = _SMDirectAlias.model_validate({'a': None})

    # B1-b: normal PEP 695 alias behind AfterValidator (triggers both L1492 and L1477 live-ref check)
    class _SMAliasAfter(SQLModelBase):
        a: Annotated[_ZeroIfNone, AfterValidator(lambda v: v), Field(ge=1)]

    assert _SMAliasAfter(a=5).a == 5

    # B1-c: ByteSize-style after(union([int, str])) Annotated hook wrapped in a normal PEP 695 alias
    class _SMParsedAlias(SQLModelBase):
        a: Annotated[_ParsedInt, Field(ge=1)]

    assert _SMParsedAlias.model_validate({'a': '5'}).a == 5

    # B1-d: handler.generate_schema(str | int) alias with Strict(strict=None) + Field(ge=1) in a single field
    class _SMGenStrictNone(SQLModelBase):
        a: Annotated[_GenInt, Strict(strict=None), Field(ge=1)]  # pyright: ignore[reportArgumentType]

    assert _SMGenStrictNone.model_validate({'a': '5'}).a == 5


def test_final19_supplemental_normal_guards() -> None:
    """Supplemental normal-pattern guards: SkipValidation, AllowInfNan, StringConstraints, serializers, GroupedMetadata, table cleanup."""
    # 1. SkipValidation on union / nullable + constraint rejected; single type allowed
    with pytest.raises(TypeError, match=r'_SMSkipUnion\.x attaches the constraint'):
        class _SMSkipUnion(SQLModelBase):
            x: Annotated[SkipValidation[bool | int], Field(ge=1)]

    with pytest.raises(TypeError, match=r'_SMSkipOpt\.x attaches the constraint'):
        class _SMSkipOpt(SQLModelBase):
            x: Annotated[SkipValidation[int | None], Field(ge=1)]

    class _SMSkipInt(SQLModelBase):
        x: Annotated[SkipValidation[int], Field(ge=1)]

    assert _SMSkipInt(x=5).x == 5

    # 2. AllowInfNan / StringConstraints on union rejected, on T | None allowed
    with pytest.raises(TypeError, match=r'_SMInfNanUnion\.x attaches the constraint'):
        class _SMInfNanUnion(SQLModelBase):
            x: Annotated[float | str, AllowInfNan(False)]

    with pytest.raises(TypeError, match=r'_SMStrConstUnion\.x attaches the constraint'):
        class _SMStrConstUnion(SQLModelBase):
            x: Annotated[str | int, StringConstraints(strip_whitespace=True)]

    class _SMOptMiscOk(SQLModelBase):
        a: Annotated[float | None, AllowInfNan(False), Field(ge=1)] = None
        b: Annotated[str | None, StringConstraints(strip_whitespace=True), Field(min_length=1)] = None

    assert _SMOptMiscOk().a is None

    # 3. Serializer return_type with constrained union rejected; metadata/serialization-only hooks on T | None allowed
    with pytest.raises(TypeError, match=r'_SMPlainSerBadRet\.x attaches the constraint'):
        class _SMPlainSerBadRet(SQLModelBase):
            x: Annotated[int, PlainSerializer(lambda v: v, return_type=Annotated[bool | int, Field(ge=1)])]

    with pytest.raises(TypeError, match=r'_SMWrapSerBadRet\.x attaches the constraint'):
        class _SMWrapSerBadRet(SQLModelBase):
            x: Annotated[int, WrapSerializer(lambda v, h: h(v), return_type=Annotated[bool | int, Field(ge=1)])]

    class _CopySerHook:
        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            s = copy.copy(handler(source))
            s['serialization'] = core_schema.plain_serializer_function_ser_schema(lambda v: v)
            return s

    class _CopyMetaHook:
        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            s = copy.copy(handler(source))
            s['metadata'] = {**s.get('metadata', {}), 'f19_tag': True}
            return s

    class _SMSerMetaOptOk(SQLModelBase):
        a: Annotated[int | None, _CopySerHook(), Field(ge=1)] = None
        b: Annotated[int | None, _CopyMetaHook(), Field(ge=1)] = None

    assert _SMSerMetaOptOk().a is None and _SMSerMetaOptOk(a=2, b=3).b == 3

    # 4. GroupedMetadata yielding a Pydantic Field with constraint rejected
    class _GroupField(at.GroupedMetadata):
        @typing.override
        def __iter__(self) -> Iterator[Any]:
            yield PydanticField(ge=1)

    with pytest.raises(TypeError, match=r'_SMGroupField\.x attaches the constraint'):
        class _SMGroupField(SQLModelBase):
            x: Annotated[bool | int, _GroupField()]

    # 5. Rejected table=True class does not leak into SQLModel.metadata.tables; defer_build=True rejects repeatedly
    tables_before = set(SQLModel.metadata.tables)
    with pytest.raises(TypeError, match=r'_SMBadTableLeak\.x attaches the constraint'):
        class _SMBadTableLeak(SQLModelBase, table=True, table_name='f19_bad_table_no_leak'):
            id: int | None = Field(default=None, primary_key=True)
            x: Annotated[bool | int, Field(ge=1)] = Field(sa_type=JSON)

    assert set(SQLModel.metadata.tables) == tables_before

    class _SMDeferredBadTable(SQLModelBase, table=True, table_name='f19_deferred_bad_table'):
        model_config: typing.ClassVar[SQLModelExtConfig] = SQLModelExtConfig(defer_build=True)
        id: int | None = Field(default=None, primary_key=True)
        x: Annotated[bool | int, Field(ge=1)] = Field(sa_type=JSON)

    for _ in range(2):
        with pytest.raises(TypeError, match=r'_SMDeferredBadTable\.x attaches the constraint'):
            _ = _SMDeferredBadTable.model_validate({'x': 5})
        assert _SMDeferredBadTable.__pydantic_complete__ is False


def test_final19_r2_normal_cache_hit_guards() -> None:
    """Normal PEP 695 alias hitting Pydantic's ``<ref>_<repr(metadata)>`` cache across fields stays allowed for single types and rejected for unions."""
    class _CoerceNoneToZero:
        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            return core_schema.no_info_after_validator_function(
                lambda v: 0 if v is None else v,
                core_schema.nullable_schema(handler(source)),
            )

        def __get_pydantic_json_schema__(
            self, cs: core_schema.CoreSchema, handler: GetJsonSchemaHandler,
        ) -> JsonSchemaValue:
            return {'type': 'integer'}

    type _ZeroIfNone = Annotated[int, _CoerceNoneToZero()]
    type _NullableInt = int | None
    type _UnionAlias = bool | int

    class _BMTwoFields(BaseModel):
        a: Annotated[_ZeroIfNone, Strict(strict=None)]  # pyright: ignore[reportArgumentType]
        b: Annotated[_ZeroIfNone, Strict(strict=None), Field(ge=1)]  # pyright: ignore[reportArgumentType]
        c: Annotated[_ZeroIfNone | None, Strict(strict=None), Field(ge=1)] = None  # pyright: ignore[reportArgumentType]
        d: list[Annotated[_ZeroIfNone, Strict(strict=None), Field(ge=1)]] = Field(default_factory=list)  # pyright: ignore[reportArgumentType]
        e: dict[str, Annotated[_ZeroIfNone, Strict(strict=None), Field(ge=1)]] = Field(default_factory=dict)  # pyright: ignore[reportArgumentType]

    assert _BMTwoFields.model_validate({'a': None, 'b': 5, 'c': None, 'd': [2], 'e': {'k': 3}}).b == 5
    with pytest.raises(ValidationError):
        _ = _BMTwoFields.model_validate({'a': 1, 'b': None})

    class _SMTwoFields(SQLModelBase):
        a: Annotated[_ZeroIfNone, Strict(strict=None)]  # pyright: ignore[reportArgumentType]
        b: Annotated[_ZeroIfNone, Strict(strict=None), Field(ge=1)]  # pyright: ignore[reportArgumentType]
        c: Annotated[_ZeroIfNone | None, Strict(strict=None), Field(ge=1)] = None  # pyright: ignore[reportArgumentType]
        d: list[Annotated[_ZeroIfNone, Strict(strict=None), Field(ge=1)]] = Field(default_factory=list)  # pyright: ignore[reportArgumentType]
        e: dict[str, Annotated[_ZeroIfNone, Strict(strict=None), Field(ge=1)]] = Field(default_factory=dict)  # pyright: ignore[reportArgumentType]

    assert _SMTwoFields.model_validate({'a': None, 'b': 5, 'c': None, 'd': [2], 'e': {'k': 3}}).b == 5
    with pytest.raises(ValidationError):
        _ = _SMTwoFields.model_validate({'a': 1, 'b': None})

    # Negative controls: union aliases hitting cache still rejected
    with pytest.raises(TypeError, match=r'_SMNullableCache\.b attaches the constraint'):
        class _SMNullableCache(SQLModelBase):
            a: Annotated[_NullableInt, Strict(strict=None)]  # pyright: ignore[reportArgumentType]
            b: Annotated[_NullableInt, Strict(strict=None), Field(ge=1)]  # pyright: ignore[reportArgumentType]

    with pytest.raises(TypeError, match=r'_SMUnionCache\.b attaches the constraint'):
        class _SMUnionCache(SQLModelBase):
            a: Annotated[_UnionAlias, Strict(strict=None)]  # pyright: ignore[reportArgumentType]
            b: Annotated[_UnionAlias, Strict(strict=None), Field(ge=1)]  # pyright: ignore[reportArgumentType]


def test_final19_r2_b1_unpacked_child_model_alias_fn() -> None:
    """R2-B1: pre-built nested model unpacking a shared validator-wrapped union alias must not hide the union from constraints on a sibling field."""
    type _OptAfter = Annotated[int | None, AfterValidator(lambda v: v)]
    type _UnionAfter = Annotated[bool | int, AfterValidator(lambda v: v)]
    type _UnionPlain = Annotated[bool | int, PlainValidator(lambda v: 1)]
    type _OptWrap = Annotated[int | None, WrapValidator(lambda v, h: h(v))]

    # Two fields per alias so clean_schema keeps each alias in _SMChild.__pydantic_core_schema__['definitions']
    class _SMChild(SQLModelBase):
        v1a: _OptAfter
        v1b: _OptAfter
        v2a: _UnionAfter
        v2b: _UnionAfter
        v3a: _UnionPlain
        v3b: _UnionPlain
        v4a: _OptWrap
        v4b: _OptWrap

    class _BMOptAfter(BaseModel):
        child: _SMChild
        x: Annotated[_OptAfter, Field(ge=1)]

    sample_child = _SMChild(v1a=None, v1b=None, v2a=1, v2b=1, v3a=1, v3b=1, v4a=None, v4b=None)
    with pytest.raises(TypeError, match="Unable to apply constraint 'ge'"):
        _ = _BMOptAfter(child=sample_child, x=None)

    with pytest.raises(TypeError, match=r'_SMOptAfter\.x attaches the constraint'):
        class _SMOptAfter(SQLModelBase):
            child: _SMChild
            x: Annotated[_OptAfter, Field(ge=1)]

    with pytest.raises(TypeError, match=r'_SMUnionAfter\.x attaches the constraint'):
        class _SMUnionAfter(SQLModelBase):
            child: _SMChild
            x: Annotated[_UnionAfter, Field(ge=1)]

    with pytest.raises(TypeError, match=r'_SMUnionPlain\.x attaches the constraint'):
        class _SMUnionPlain(SQLModelBase):
            child: _SMChild
            x: Annotated[_UnionPlain, Field(ge=1)]

    with pytest.raises(TypeError, match=r'_SMOptWrap\.x attaches the constraint'):
        class _SMOptWrap(SQLModelBase):
            child: _SMChild
            x: Annotated[_OptWrap, Field(ge=1)]


def test_final19_r2_b2_unpacked_child_model_shared_alias_fp() -> None:
    """R2-B2: pre-built nested model unpacking a shared normal alias must not trigger ``_changed`` / ``elsewhere`` false positive on a later cached field."""
    class _CoerceNoneToZero:
        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            return core_schema.no_info_after_validator_function(
                lambda v: 0 if v is None else v,
                core_schema.nullable_schema(handler(source)),
            )

        def __get_pydantic_json_schema__(
            self, cs: core_schema.CoreSchema, handler: GetJsonSchemaHandler,
        ) -> JsonSchemaValue:
            return {'type': 'integer'}

    type _ZeroIfNone = Annotated[int, _CoerceNoneToZero()]

    class _SMZeroChild(SQLModelBase):
        z1: _ZeroIfNone
        z2: _ZeroIfNone

    class _BMParent(BaseModel):
        x: Annotated[_ZeroIfNone, Strict(strict=None)]  # pyright: ignore[reportArgumentType]
        child: _SMZeroChild
        y: Annotated[_ZeroIfNone, Strict(strict=None), Field(ge=1)]  # pyright: ignore[reportArgumentType]

    assert _BMParent.model_validate({'x': None, 'child': {'z1': 1, 'z2': 2}, 'y': 5}).y == 5
    with pytest.raises(ValidationError):
        _ = _BMParent.model_validate({'x': 1, 'child': {'z1': 1, 'z2': 2}, 'y': None})

    class _SMParent(SQLModelBase):
        x: Annotated[_ZeroIfNone, Strict(strict=None)]  # pyright: ignore[reportArgumentType]
        child: _SMZeroChild
        y: Annotated[_ZeroIfNone, Strict(strict=None), Field(ge=1)]  # pyright: ignore[reportArgumentType]

    assert _SMParent.model_validate({'x': None, 'child': {'z1': 1, 'z2': 2}, 'y': 5}).y == 5
    with pytest.raises(ValidationError):
        _ = _SMParent.model_validate({'x': 1, 'child': {'z1': 1, 'z2': 2}, 'y': None})


def test_final19_r2_b3_made_of_drops_ref_derivation_q3_fn() -> None:
    """R2-B3: ``_made_of`` must not treat a Q3 hook returning a shared alias's ref as identical to a plain use of that alias."""
    type _MyInt = int

    class _TurnIntoMyInt:
        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            return handler.generate_schema(_MyInt)

    # Control: single field rejects (Q3)
    with pytest.raises(TypeError, match=r'_SMCtrl\.b attaches the constraint'):
        class _SMCtrl(SQLModelBase):
            b: Annotated[bool | int, _TurnIntoMyInt(), Strict(strict=None), Field(ge=1)]  # pyright: ignore[reportArgumentType]

    # With field `a` warming the `<ref>_Strict(strict=None)` cache, field `b` must still reject (Q3)
    with pytest.raises(TypeError, match=r'_SMCachedQ3\.b attaches the constraint'):
        class _SMCachedQ3(SQLModelBase):
            a: Annotated[_MyInt, Strict(strict=None)]  # pyright: ignore[reportArgumentType]
            b: Annotated[bool | int, _TurnIntoMyInt(), Strict(strict=None), Field(ge=1)]  # pyright: ignore[reportArgumentType]


def test_final19_r3_recorder_definitions_guards() -> None:
    """Guards for ``_RecorderDefinitions``: discriminated unions, built pydantic dataclass/recursive/generic/RootModel, class-level ``definitions_schema``, and ``ZeroIfNone`` control."""
    type _OptAfter = Annotated[int | None, AfterValidator(lambda v: v)]

    # 1. Built child with discriminated union + parent Field(discriminator=...)
    class _CatR3(SQLModelBase):
        kind: Literal['cat'] = 'cat'
        x: int = 1

    class _DogR3(SQLModelBase):
        kind: Literal['dog'] = 'dog'
        x: int = 2

    type _PetR3 = Annotated[_CatR3 | _DogR3, Field(discriminator='kind')]

    class _PetChild(SQLModelBase):
        p1: _PetR3
        p2: _PetR3

    class _PetParentOk(SQLModelBase):
        child: _PetChild
        p: Annotated[_CatR3 | _DogR3, Field(discriminator='kind')]
        p2: _PetR3

    inst = _PetParentOk(child=_PetChild(p1=_CatR3(), p2=_DogR3()), p=_CatR3(), p2=_DogR3())
    assert inst.p.kind == 'cat' and inst.p2.kind == 'dog'

    with pytest.raises(TypeError, match=r'_PetParentBad\.p attaches the constraint'):
        class _PetParentBad(SQLModelBase):
            child: _PetChild
            p: Annotated[_CatR3 | _DogR3, Field(discriminator='kind'), Field(ge=1)]

    # 2. Built pydantic dataclass, recursive model, generic BaseModel, RootModel unpacking shared alias
    @pydantic.dataclasses.dataclass
    class _BuiltDC:
        a: _OptAfter
        b: _OptAfter

    class _RecModel(SQLModelBase):
        v1: _OptAfter
        v2: _OptAfter
        nxt: '_RecModel | None' = None

    _RecModel.model_rebuild()

    class _GenBM[T](BaseModel):
        a: T
        b: T

    class _RootOpt(RootModel[tuple[_OptAfter, _OptAfter]]):
        pass

    for field_tp in (_BuiltDC, _RecModel, _GenBM[_OptAfter], _RootOpt):
        with pytest.raises(TypeError, match=r'_SMWithBuilt\.x attaches the constraint'):
            class _SMWithBuilt(SQLModelBase):
                f: field_tp  # pyright: ignore[reportInvalidTypeForm]
                x: Annotated[_OptAfter, Field(ge=1)]

    # 3. Class-level __get_pydantic_core_schema__ returning definitions_schema(...) (exercises _unpacked lookup)
    class _CustomDefsInt:
        @classmethod
        def __get_pydantic_core_schema__(
            cls, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            ref = 'f19_r3_custom_defs_int'
            return core_schema.definitions_schema(
                core_schema.definition_reference_schema(ref),
                [core_schema.int_schema(ref=ref)],
            )

    class _CustomDefsUnion:
        @classmethod
        def __get_pydantic_core_schema__(
            cls, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            ref = 'f19_r3_custom_defs_union'
            return core_schema.definitions_schema(
                core_schema.definition_reference_schema(ref),
                [core_schema.union_schema([core_schema.bool_schema(), core_schema.int_schema()], ref=ref)],
            )

    class _CustomDefsNullable:
        @classmethod
        def __get_pydantic_core_schema__(
            cls, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            ref = 'f19_r3_custom_defs_nullable'
            return core_schema.definitions_schema(
                core_schema.definition_reference_schema(ref),
                [core_schema.nullable_schema(core_schema.int_schema(), ref=ref)],
            )

    class _CustomDefsDiscrim:
        @classmethod
        def __get_pydantic_core_schema__(
            cls, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            a = core_schema.typed_dict_schema({'k': core_schema.typed_dict_field(core_schema.literal_schema(['a']))}, ref='f19_r3_cdd_a')
            b = core_schema.typed_dict_schema({'k': core_schema.typed_dict_field(core_schema.literal_schema(['b']))}, ref='f19_r3_cdd_b')
            return core_schema.definitions_schema(
                core_schema.union_schema([core_schema.definition_reference_schema('f19_r3_cdd_a'), core_schema.definition_reference_schema('f19_r3_cdd_b')]),
                [a, b],
            )

    class _SMCustomDefsOk(SQLModelBase):
        a: Annotated[_CustomDefsInt, Field(ge=1)]
        b: Annotated[_CustomDefsDiscrim, Field(discriminator='k')]

    assert _SMCustomDefsOk.model_validate({'a': 5, 'b': {'k': 'a'}}).a == 5

    with pytest.raises(TypeError, match=r'_SMCustomDefsUnion\.a attaches the constraint'):
        class _SMCustomDefsUnion(SQLModelBase):
            a: Annotated[_CustomDefsUnion, Field(ge=1)]

    with pytest.raises(TypeError, match=r'_SMCustomDefsNullable\.a attaches the constraint'):
        class _SMCustomDefsNullable(SQLModelBase):
            a: Annotated[_CustomDefsNullable, Field(ge=1)]

    with pytest.raises(TypeError, match=r'_SMCustomDefsDiscrimBad\.b attaches the constraint'):
        class _SMCustomDefsDiscrimBad(SQLModelBase):
            b: Annotated[_CustomDefsDiscrim, Field(discriminator='k'), Field(ge=1)]

    # 4. Control for R3-B1: single-type ZeroIfNone with Strict(strict=None) unpacked from child must stay allowed
    class _CoerceNoneToZero:
        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            return core_schema.no_info_after_validator_function(
                lambda v: 0 if v is None else v,
                core_schema.nullable_schema(handler(source)),
            )

    type _ZeroIfNone = Annotated[int, _CoerceNoneToZero()]

    class _SMZeroStrictChild(SQLModelBase):
        z1: Annotated[_ZeroIfNone, Strict(strict=None)]  # pyright: ignore[reportArgumentType]
        z2: Annotated[_ZeroIfNone, Strict(strict=None)]  # pyright: ignore[reportArgumentType]

    class _SMZeroStrictParent(SQLModelBase):
        child: _SMZeroStrictChild
        y: Annotated[_ZeroIfNone, Strict(strict=None), Field(ge=1)]  # pyright: ignore[reportArgumentType]

    assert _SMZeroStrictParent.model_validate({'child': {'z1': None, 'z2': 1}, 'y': 5}).y == 5


def test_final19_r3_b1_unpacked_cached_metadata_fn() -> None:
    """R3-B1: ``_apply_single_annotation`` hitting ``_unpacked`` for ``<ref>_<repr(metadata)>`` must not drop ``here`` and miss union constraints."""
    type _OptAfter = Annotated[int | None, AfterValidator(lambda v: v)]
    type _UnionPlain = Annotated[bool | int, PlainValidator(lambda v: 1)]
    type _UnionAfter = Annotated[bool | int, AfterValidator(lambda v: v)]

    class _SMOptStrictChild(SQLModelBase):
        v1: Annotated[_OptAfter, Strict(strict=None)]  # pyright: ignore[reportArgumentType]
        v2: Annotated[_OptAfter, Strict(strict=None)]  # pyright: ignore[reportArgumentType]
        p1: Annotated[_UnionPlain, Strict(strict=None)]  # pyright: ignore[reportArgumentType]
        p2: Annotated[_UnionPlain, Strict(strict=None)]  # pyright: ignore[reportArgumentType]
        u1: Annotated[_UnionAfter, Strict(strict=None)]  # pyright: ignore[reportArgumentType]
        u2: Annotated[_UnionAfter, Strict(strict=None)]  # pyright: ignore[reportArgumentType]

    class _BMOptStrictParent(BaseModel):
        child: _SMOptStrictChild
        y: Annotated[_OptAfter, Strict(strict=None), Field(ge=1)]  # pyright: ignore[reportArgumentType]

    sample = _SMOptStrictChild(v1=None, v2=None, p1=1, p2=1, u1=1, u2=1)
    with pytest.raises(TypeError, match="Unable to apply constraint 'ge'"):
        _ = _BMOptStrictParent(child=sample, y=None)

    with pytest.raises(TypeError, match=r'_SMOptStrictParent\.y attaches the constraint'):
        class _SMOptStrictParent(SQLModelBase):
            child: _SMOptStrictChild
            y: Annotated[_OptAfter, Strict(strict=None), Field(ge=1)]  # pyright: ignore[reportArgumentType]

    with pytest.raises(TypeError, match=r'_SMPlainStrictParent\.y attaches the constraint'):
        class _SMPlainStrictParent(SQLModelBase):
            child: _SMOptStrictChild
            y: Annotated[_UnionPlain, Strict(strict=None), Field(ge=1)]  # pyright: ignore[reportArgumentType]

    with pytest.raises(TypeError, match=r'_SMUnionStrictParent\.y attaches the constraint'):
        class _SMUnionStrictParent(SQLModelBase):
            child: _SMOptStrictChild
            y: Annotated[_UnionAfter, Strict(strict=None), Field(ge=1)]  # pyright: ignore[reportArgumentType]


def test_final19_r4_metadata_key_guards() -> None:
    """Guards for ``_RecorderDefinitions.metadata_key``: inline ref inside nullable, FieldInfo/Predicate, interleaved caches, unstable repr, and finally-restore."""
    class _CoerceNoneToZero:
        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            return core_schema.no_info_after_validator_function(
                lambda v: 0 if v is None else v,
                core_schema.nullable_schema(handler(source)),
            )

    type _OptAfter = Annotated[int | None, AfterValidator(lambda v: v)]
    type _OptToNone = Annotated[int | None, AfterValidator(lambda v: None if v == 0 else v)]
    type _ZeroIfNone = Annotated[int, _CoerceNoneToZero()]
    type _MyInt = int

    # 1. Inline ref inside nullable (second Strict(strict=None) sees inline schema['ref'], not definition-ref)
    class _ChildDoubleStrict(SQLModelBase):
        v1: Annotated[_OptToNone, Strict(strict=None), Strict(strict=None)]  # pyright: ignore[reportArgumentType]
        v2: Annotated[_OptToNone, Strict(strict=None), Strict(strict=None)]  # pyright: ignore[reportArgumentType]

    class _BMDoubleStrict(BaseModel):
        child: _ChildDoubleStrict
        y: Annotated[_OptToNone | None, Strict(strict=None), Strict(strict=None), Field(ge=1)]  # pyright: ignore[reportArgumentType]

    with pytest.raises(TypeError, match="Unable to apply constraint 'ge'"):
        _ = _BMDoubleStrict(child=_ChildDoubleStrict(v1=None, v2=None), y=0)

    with pytest.raises(TypeError, match=r'_SMDoubleStrict\.y attaches the constraint'):
        class _SMDoubleStrict(SQLModelBase):
            child: _ChildDoubleStrict
            y: Annotated[_OptToNone | None, Strict(strict=None), Strict(strict=None), Field(ge=1)]  # pyright: ignore[reportArgumentType]

    # 2. FieldInfo with multiple metadata and shared lambda Predicate across child/parent
    class _ChildOptStrict(SQLModelBase):
        v1: Annotated[_OptAfter, Strict(strict=None)]  # pyright: ignore[reportArgumentType]
        v2: Annotated[_OptAfter, Strict(strict=None)]  # pyright: ignore[reportArgumentType]

    with pytest.raises(TypeError, match=r'_SMFieldInfoMulti\.y attaches the constraint'):
        class _SMFieldInfoMulti(SQLModelBase):
            child: _ChildOptStrict
            y: Annotated[_OptAfter, PydanticField(strict=None, ge=1)]

    pred_lam = at.Predicate(lambda _v: True)

    class _ChildPred(SQLModelBase):
        v1: Annotated[_OptAfter, pred_lam]
        v2: Annotated[_OptAfter, pred_lam]

    with pytest.raises(TypeError, match=r'_SMPred\.y attaches the constraint'):
        class _SMPred(SQLModelBase):
            child: _ChildPred
            y: Annotated[_OptAfter, pred_lam, Field(ge=1)]

    # 3. Interleaved child _unpacked and parent _definitions caches (ZeroIfNone, OptAfter, Q3)
    class _ChildZeroStrict(SQLModelBase):
        z1: Annotated[_ZeroIfNone, Strict(strict=None)]  # pyright: ignore[reportArgumentType]
        z2: Annotated[_ZeroIfNone, Strict(strict=None)]  # pyright: ignore[reportArgumentType]

    class _SMZeroAfterChild(SQLModelBase):
        child: _ChildZeroStrict
        a: Annotated[_ZeroIfNone, Strict(strict=None)]  # pyright: ignore[reportArgumentType]
        b: Annotated[_ZeroIfNone, Strict(strict=None), Field(ge=1)]  # pyright: ignore[reportArgumentType]

    assert _SMZeroAfterChild.model_validate({'child': {'z1': None, 'z2': 1}, 'a': None, 'b': 5}).b == 5

    class _SMZeroSandwich(SQLModelBase):
        a: Annotated[_ZeroIfNone, Strict(strict=None)]  # pyright: ignore[reportArgumentType]
        child: _ChildZeroStrict
        b: Annotated[_ZeroIfNone, Strict(strict=None), Field(ge=1)]  # pyright: ignore[reportArgumentType]

    assert _SMZeroSandwich.model_validate({'a': None, 'child': {'z1': None, 'z2': 1}, 'b': 5}).b == 5

    with pytest.raises(TypeError, match=r'_SMOptAfterChild2\.b attaches the constraint'):
        class _SMOptAfterChild2(SQLModelBase):
            child: _ChildOptStrict
            a: Annotated[_OptAfter, Strict(strict=None)]  # pyright: ignore[reportArgumentType]
            b: Annotated[_OptAfter, Strict(strict=None), Field(ge=1)]  # pyright: ignore[reportArgumentType]

    class _TurnIntoMyInt:
        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            return handler.generate_schema(_MyInt)

    class _ChildMyIntStrict(SQLModelBase):
        m1: Annotated[_MyInt, Strict(strict=None)]  # pyright: ignore[reportArgumentType]
        m2: Annotated[_MyInt, Strict(strict=None)]  # pyright: ignore[reportArgumentType]

    with pytest.raises(TypeError, match=r'_SMQ3Interleaved\.b attaches the constraint'):
        class _SMQ3Interleaved(SQLModelBase):
            child: _ChildMyIntStrict
            a: Annotated[_MyInt, Strict(strict=None)]  # pyright: ignore[reportArgumentType]
            b: Annotated[bool | int, _TurnIntoMyInt(), Strict(strict=None), Field(ge=1)]  # pyright: ignore[reportArgumentType]

    # 4. Unstable __repr__ metadata
    class _UnstableMeta:
        def __init__(self) -> None:
            self.n = 0

        @typing.override
        def __repr__(self) -> str:
            self.n += 1
            return f'UnstableMeta({self.n})'

    um = _UnstableMeta()

    class _SMUnstableOk(SQLModelBase):
        x: Annotated[_ZeroIfNone, um, Field(ge=1)]

    assert _SMUnstableOk.model_validate({'x': 5}).x == 5

    with pytest.raises(TypeError, match=r'_SMUnstableBad\.x attaches the constraint'):
        class _SMUnstableBad(SQLModelBase):
            x: Annotated[_OptAfter, um, Field(ge=1)]

    # 5. metadata_key restored in finally: stale key from an earlier field must not hide an _unpacked ref during judgment
    class _TagMeta:
        @typing.override
        def __repr__(self) -> str:
            return 'TAG'

    class _BaseRefInt:
        @classmethod
        def __get_pydantic_core_schema__(
            cls, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            return core_schema.int_schema(ref='f19_r4_base')

    class _UnpackedCollidingUnion:
        @classmethod
        def __get_pydantic_core_schema__(
            cls, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            ref = 'f19_r4_base_TAG'
            return core_schema.definitions_schema(
                core_schema.definition_reference_schema(ref),
                [core_schema.union_schema([core_schema.bool_schema(), core_schema.int_schema()], ref=ref)],
            )

    with pytest.raises(TypeError, match=r'_SMStaleKey\.u attaches the constraint'):
        class _SMStaleKey(SQLModelBase):
            b1: Annotated[_BaseRefInt, _TagMeta()]
            u: Annotated[_UnpackedCollidingUnion, at.Ge(1)]
            b2: Annotated[_BaseRefInt, _TagMeta()]


def test_final20_b1_cached_alias_inline_inside_nullable_not_false_positive() -> None:
    """B1: ordinary PEP 695 alias with stacked metadata cached on ``Z`` and reused inside ``Z | None`` must not FP."""
    # Case 1: lax_or_strict hook with Strict(True) + Strict(False) (standard typed metadata, no pyright ignore)
    class _LaxInt:
        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            return core_schema.lax_or_strict_schema(
                lax_schema=handler.generate_schema(Annotated[int | str, AfterValidator(int)]),
                strict_schema=handler(source),
            )

    type _LaxIntAlias = Annotated[int, _LaxInt()]

    class _BMLax(BaseModel):
        a: Annotated[_LaxIntAlias, Strict(True), Strict(False)]
        b: Annotated[_LaxIntAlias | None, Strict(True), Strict(False)]

    assert _BMLax.model_validate({'a': '1', 'b': None}).a == 1
    assert _BMLax.model_validate({'a': '1', 'b': '2'}).b == 2

    # Standalone controls both pass
    class _SMLaxA(SQLModelBase):
        a: Annotated[_LaxIntAlias, Strict(True), Strict(False)]

    class _SMLaxB(SQLModelBase):
        b: Annotated[_LaxIntAlias | None, Strict(True), Strict(False)]

    assert _SMLaxA.model_validate({'a': '1'}).a == 1
    assert _SMLaxB.model_validate({'b': None}).b is None

    # Combined model: ``b`` receives cached concrete definition inline inside ``nullable``
    class _SMLaxBoth(SQLModelBase):
        a: Annotated[_LaxIntAlias, Strict(True), Strict(False)]
        b: Annotated[_LaxIntAlias | None, Strict(True), Strict(False)]

    assert _SMLaxBoth.model_validate({'a': '1', 'b': None}).a == 1
    assert _SMLaxBoth.model_validate({'a': '1', 'b': '2'}).b == 2

    # Case 2: after(f, nullable(int)) hook with stacked Strict(strict=None) + Field(ge=1)
    class _CoerceNoneToZero:
        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            return core_schema.no_info_after_validator_function(
                lambda v: 0 if v is None else v,
                core_schema.nullable_schema(handler(source)),
            )

    type _ZeroIfNone = Annotated[int, _CoerceNoneToZero()]

    class _BMZero(BaseModel):
        a: Annotated[_ZeroIfNone, Strict(strict=None), Strict(strict=None), Field(ge=1)]  # pyright: ignore[reportArgumentType]
        b: Annotated[_ZeroIfNone | None, Strict(strict=None), Strict(strict=None), Field(ge=1)]  # pyright: ignore[reportArgumentType]

    assert _BMZero.model_validate({'a': 2, 'b': None}).b is None
    assert _BMZero.model_validate({'a': 2, 'b': 3}).b == 3

    class _SMZeroBoth(SQLModelBase):
        a: Annotated[_ZeroIfNone, Strict(strict=None), Strict(strict=None), Field(ge=1)]  # pyright: ignore[reportArgumentType]
        b: Annotated[_ZeroIfNone | None, Strict(strict=None), Strict(strict=None), Field(ge=1)]  # pyright: ignore[reportArgumentType]

    assert _SMZeroBoth.model_validate({'a': 2, 'b': None}).b is None
    assert _SMZeroBoth.model_validate({'a': 2, 'b': 3}).b == 3


def test_final20_b2_self_ref_built_model_discriminated_union_hook() -> None:
    """B2: ``_RecorderDefinitions`` must not hide built self-ref models from ``_apply_discriminator_to_union``."""
    class _Cat(BaseModel):
        kind: Literal['cat']
        friend: '_Cat | None' = None

    class _Dog(BaseModel):
        kind: Literal['dog']
        friend: '_Dog | None' = None

    _ = _Cat.model_rebuild()
    _ = _Dog.model_rebuild()

    seen_types: list[str] = []

    class _ReadDiscriminator:
        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            s = handler(source)
            seen_types.append(s['type'])
            assert s['type'] == 'tagged-union'
            _ = s['discriminator']
            return s

    class _BMPet(BaseModel):
        pet: Annotated[_Cat | _Dog, Field(discriminator='kind'), _ReadDiscriminator()]

    bm = _BMPet.model_validate({'pet': {'kind': 'cat'}})
    assert isinstance(bm.pet, _Cat)
    assert seen_types == ['tagged-union']

    seen_types.clear()

    class _SMPet(SQLModelBase):
        pet: Annotated[_Cat | _Dog, Field(discriminator='kind'), _ReadDiscriminator()]

    sm = _SMPet.model_validate({'pet': {'kind': 'cat'}})
    assert isinstance(sm.pet, _Cat)
    assert seen_types == ['tagged-union', 'tagged-union']


def test_final20_b3_made_alike_does_not_conflate_dict_equal_derivations() -> None:
    """B3: ``_made_alike`` must not treat dict-equal ``made_from`` schemas with different derivations as identical (Q3)."""
    type _PlainInt = int

    def _to_int(v: Any) -> int:
        return int(v)

    class _ToIntPlain:
        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            return core_schema.no_info_plain_validator_function(_to_int)

    class _CoerceToPlainInt:
        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            _ = handler(source)
            return handler.generate_schema(_PlainInt)

    # Control: standalone field is rejected per Q3
    with pytest.raises(TypeError, match=r'_SMAlone\.b attaches the constraint'):
        class _SMAlone(SQLModelBase):
            b: Annotated[bool | int, _ToIntPlain(), _CoerceToPlainInt(), Strict(strict=None), Field(ge=1)]  # pyright: ignore[reportArgumentType]

    # With field ``a`` warming ``_PlainInt_Strict(strict=None)``, field ``b`` must still be rejected
    with pytest.raises(TypeError, match=r'_SMBoth\.b attaches the constraint'):
        class _SMBoth(SQLModelBase):
            a: Annotated[int, _ToIntPlain(), _CoerceToPlainInt(), Strict(strict=None)]  # pyright: ignore[reportArgumentType]
            b: Annotated[bool | int, _ToIntPlain(), _CoerceToPlainInt(), Strict(strict=None), Field(ge=1)]  # pyright: ignore[reportArgumentType]


def test_final20_supplemental_ordinary_guards() -> None:
    """Supplemental guards on ordinary patterns: create_model, Unset|None, serializer return types, Json, copy serializer."""
    # 1. create_model(__base__=SQLModelBase) rejects union constraints
    with pytest.raises(TypeError, match=r'_DynBad\.x attaches the constraint'):
        _ = create_model('_DynBad', __base__=SQLModelBase, x=(Annotated[bool | int, Field(ge=1)], ...))

    # 2. Annotated[Unset | None, Field(ge=1)] is rejected on all Pydantic versions
    with pytest.raises(TypeError, match=r'_SMUnsetNone\.x attaches the constraint'):
        class _SMUnsetNone(SQLModelBase):
            x: Annotated[Unset | None, Field(ge=1)] = Unset

    # 3. PlainSerializer / WrapSerializer return_type union constraints are rejected
    with pytest.raises(TypeError, match=r'_SMPlainSerRet\.x attaches the constraint'):
        class _SMPlainSerRet(SQLModelBase):
            x: Annotated[int, PlainSerializer(lambda v: v, return_type=Annotated[bool | int, Field(ge=1)])]

    with pytest.raises(TypeError, match=r'_SMWrapSerRet\.x attaches the constraint'):
        class _SMWrapSerRet(SQLModelBase):
            x: Annotated[int, WrapSerializer(lambda v, h: h(v), return_type=Annotated[bool | int, Field(ge=1)])]

    # 4. Shallow-copy serializer on int | None before Field(ge=1) stays allowed
    class _CopySerializer:
        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            s = handler(source).copy()
            s['serialization'] = core_schema.plain_serializer_function_ser_schema(str)
            return s

    class _SMOrdinaryAllowed(SQLModelBase):
        a: Annotated[int | None, _CopySerializer(), Field(ge=1)] = None
        b: Annotated[Json[int] | None, Field(ge=1)] = None
        c: Annotated[int | None, WithJsonSchema({'type': 'integer'}), Field(ge=1)] = None
        d: Annotated[SkipJsonSchema[int | None], Field(ge=1)] = None

    inst = _SMOrdinaryAllowed.model_validate({'a': None, 'b': '5', 'c': 3, 'd': None})
    assert inst.a is None and inst.b == 5 and inst.c == 3 and inst.d is None

    # 5. Json[int | None] with outer constraint is rejected (ge does not push through json schema)
    with pytest.raises(TypeError, match=r'_SMJsonNullable\.x attaches the constraint'):
        class _SMJsonNullable(SQLModelBase):
            x: Annotated[Json[int | None], Field(ge=1)]


def test_final20_r2_b1_delegating_hook_cache_hit_not_false_positive() -> None:
    """R2-B1: ordinary delegating hook hitting unreplaced alias metadata cache must not FP via ``_validates_union``."""
    class _LaxInt:
        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            return core_schema.lax_or_strict_schema(
                lax_schema=handler.generate_schema(Annotated[int | str, AfterValidator(int)]),
                strict_schema=handler(source),
            )

    type _LaxIntAlias = Annotated[int, _LaxInt()]

    class _DelegateToLaxInt:
        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            return handler.generate_schema(_LaxIntAlias)

    class _CoerceNoneToZero:
        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            return core_schema.no_info_after_validator_function(
                lambda v: 0 if v is None else v,
                core_schema.nullable_schema(handler(source)),
            )

    type _ZeroIfNone = Annotated[int, _CoerceNoneToZero()]

    class _DelegateToZeroIfNone:
        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            return handler.generate_schema(_ZeroIfNone)

    item_lax = Annotated[int, _DelegateToLaxInt(), Strict(True), Field(ge=1)]
    item_zero = Annotated[int, _DelegateToZeroIfNone(), Strict(strict=None), Field(ge=1)]  # pyright: ignore[reportArgumentType]

    # Controls: BaseModel and single-field SQLModelBase both pass
    class _BMControls(BaseModel):
        a: item_lax  # pyright: ignore[reportInvalidTypeForm]
        b: item_lax  # pyright: ignore[reportInvalidTypeForm]
        pair_lax: tuple[item_lax, item_lax]  # pyright: ignore[reportInvalidTypeForm]
        pair_zero: tuple[item_zero, item_zero]  # pyright: ignore[reportInvalidTypeForm]

    assert _BMControls.model_validate({'a': 2, 'b': 3, 'pair_lax': (4, 5), 'pair_zero': (6, 7)}).b == 3

    class _SMSingleLax(SQLModelBase):
        x: item_lax  # pyright: ignore[reportInvalidTypeForm]

    class _SMSingleZero(SQLModelBase):
        x: item_zero  # pyright: ignore[reportInvalidTypeForm]

    assert _SMSingleLax.model_validate({'x': 2}).x == 2
    assert _SMSingleZero.model_validate({'x': 2}).x == 2

    # Q3 control: declared union delegating to the same alias must still be rejected after warmup
    with pytest.raises(TypeError, match=r'_SMQ3Control\.b attaches the constraint'):
        class _SMQ3Control(SQLModelBase):
            a: Annotated[_LaxIntAlias, Strict(True)]
            b: Annotated[bool | int, _DelegateToLaxInt(), Strict(True), Field(ge=1)]

    # 1. Same-field tuple using the identical delegating alias twice (direct regression from 09fa082 identity check)
    class _SMTupleLax(SQLModelBase):
        pair: tuple[item_lax, item_lax]  # pyright: ignore[reportInvalidTypeForm]

    assert _SMTupleLax.model_validate({'pair': (2, 3)}).pair == (2, 3)

    class _SMTupleZero(SQLModelBase):
        pair: tuple[item_zero, item_zero]  # pyright: ignore[reportInvalidTypeForm]

    assert _SMTupleZero.model_validate({'pair': (2, 3)}).pair == (2, 3)

    # 2. Two fields using the same delegating alias, and direct alias warming cache before delegating hook
    class _SMTwoFieldsLax(SQLModelBase):
        a: item_lax  # pyright: ignore[reportInvalidTypeForm]
        b: item_lax  # pyright: ignore[reportInvalidTypeForm]

    assert _SMTwoFieldsLax.model_validate({'a': 2, 'b': 3}).b == 3

    class _SMAliasThenHook(SQLModelBase):
        a: Annotated[_LaxIntAlias, Strict(True)]
        b: item_lax  # pyright: ignore[reportInvalidTypeForm]

    assert _SMAliasThenHook.model_validate({'a': 2, 'b': 3}).b == 3


def test_final20_r2_all_stored_cleanup_after_discriminator() -> None:
    """``all_stored`` must remove unpacked defs after discriminator application so parent still regenerates aliases."""
    type _SharedOpt = Annotated[int | None, AfterValidator(lambda v: v)]

    class _Cat(BaseModel):
        kind: Literal['cat']
        val: _SharedOpt = None
        friend: '_Cat | None' = None

    class _Dog(BaseModel):
        kind: Literal['dog']
        friend: '_Dog | None' = None

    _ = _Cat.model_rebuild()
    _ = _Dog.model_rebuild()

    class _BMParent(BaseModel):
        pet: Annotated[_Cat | _Dog, Field(discriminator='kind')]
        x: Annotated[_SharedOpt, Field(ge=1)]

    with pytest.raises(TypeError, match="Unable to apply constraint 'ge'"):
        _ = _BMParent(pet=_Cat(kind='cat'), x=None)

    with pytest.raises(TypeError, match=r'_SMParent\.x attaches the constraint'):
        class _SMParent(SQLModelBase):
            pet: Annotated[_Cat | _Dog, Field(discriminator='kind')]
            x: Annotated[_SharedOpt, Field(ge=1)]


def test_final20_r3_b1_chained_cache_hit_delegating_hook_not_false_positive() -> None:
    """R3-B1: 2-level chained cache hit with a delegating hook (direct ref and inside nullable) must not FP."""
    class _LaxInt:
        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            return core_schema.lax_or_strict_schema(
                lax_schema=handler.generate_schema(Annotated[int | str, AfterValidator(int)]),
                strict_schema=handler(source),
            )

    type _LaxIntAlias = Annotated[int, _LaxInt()]

    class _DelegateToLaxInt:
        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            return handler.generate_schema(_LaxIntAlias)

    class _DelegateToNullableLaxInt:
        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            return core_schema.nullable_schema(handler.generate_schema(_LaxIntAlias))

    item2 = Annotated[int, _DelegateToLaxInt(), Strict(True), Strict(False), Field(ge=1)]
    item_n2 = Annotated[int | None, _DelegateToNullableLaxInt(), Strict(True), Strict(False), Field(ge=1)]

    # BaseModel and standalone SQLModelBase controls pass
    class _BM(BaseModel):
        a: Annotated[_LaxIntAlias, Strict(True), Strict(False)]
        b: item2  # pyright: ignore[reportInvalidTypeForm]
        c: item_n2  # pyright: ignore[reportInvalidTypeForm]

    bm = _BM.model_validate({'a': '1', 'b': '2', 'c': None})
    assert bm.a == 1 and bm.b == 2 and bm.c is None

    class _SMAloneDirect(SQLModelBase):
        b: item2  # pyright: ignore[reportInvalidTypeForm]

    class _SMAloneNullable(SQLModelBase):
        c: item_n2  # pyright: ignore[reportInvalidTypeForm]

    assert _SMAloneDirect.model_validate({'b': '2'}).b == 2
    assert _SMAloneNullable.model_validate({'c': None}).c is None

    # Q3 2-level controls: declared union delegating to alias must still be rejected
    with pytest.raises(TypeError, match=r'_SMQ3Direct2\.b attaches the constraint'):
        class _SMQ3Direct2(SQLModelBase):
            a: Annotated[_LaxIntAlias, Strict(True), Strict(False)]
            b: Annotated[bool | int, _DelegateToLaxInt(), Strict(True), Strict(False), Field(ge=1)]

    with pytest.raises(TypeError, match=r'_SMQ3Nullable2\.b attaches the constraint'):
        class _SMQ3Nullable2(SQLModelBase):
            a: Annotated[_LaxIntAlias, Strict(True), Strict(False)]
            b: Annotated[bool | int | None, _DelegateToNullableLaxInt(), Strict(True), Strict(False), Field(ge=1)]

    # R3-B1a: 2-level chained cache hit via definition-ref (direct alias warmup, two fields, tuple)
    class _SMChainedAliasThenHook(SQLModelBase):
        a: Annotated[_LaxIntAlias, Strict(True), Strict(False)]
        b: item2  # pyright: ignore[reportInvalidTypeForm]

    assert _SMChainedAliasThenHook.model_validate({'a': '1', 'b': '2'}).b == 2

    class _SMChainedTwoFields(SQLModelBase):
        a: item2  # pyright: ignore[reportInvalidTypeForm]
        b: item2  # pyright: ignore[reportInvalidTypeForm]

    assert _SMChainedTwoFields.model_validate({'a': '1', 'b': '2'}).b == 2

    class _SMChainedTuple(SQLModelBase):
        pair: tuple[item2, item2]  # pyright: ignore[reportInvalidTypeForm]

    assert _SMChainedTuple.model_validate({'pair': ('1', '2')}).pair == (1, 2)

    # R3-B1b: 2-level chained cache hit inside nullable (subject = _copied(d1))
    class _SMChainedNullable(SQLModelBase):
        a: Annotated[_LaxIntAlias, Strict(True), Strict(False)]
        b: item_n2  # pyright: ignore[reportInvalidTypeForm]

    assert _SMChainedNullable.model_validate({'a': '1', 'b': None}).b is None
    assert _SMChainedNullable.model_validate({'a': '1', 'b': '2'}).b == 2


def test_final20_r4_b1_chained_cache_hit_preserves_q3_rejection() -> None:
    """R4-B1: 2-level chained cache hit must not drop level-1 ``elsewhere``/``here`` Q3 origin via ``_made_of``."""
    type _PlainInt = int

    class _DelegateToPlainInt:
        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            return handler.generate_schema(_PlainInt)

    # Control: valid int 2-level and 3-level chains still pass
    class _SMValidChain(SQLModelBase):
        a: Annotated[_PlainInt, Strict(strict=None), Strict(strict=None)]  # pyright: ignore[reportArgumentType]
        b: Annotated[int, _DelegateToPlainInt(), Strict(strict=None), Strict(strict=None), Field(ge=1)]  # pyright: ignore[reportArgumentType]

    assert _SMValidChain.model_validate({'a': 1, 'b': 2}).b == 2

    # Control: standalone bool | int 2-level chain is rejected (Q3)
    with pytest.raises(TypeError, match=r'_SMQ3Alone\.b attaches the constraint'):
        class _SMQ3Alone(SQLModelBase):
            b: Annotated[bool | int, _DelegateToPlainInt(), Strict(strict=None), Strict(strict=None), Field(ge=1)]  # pyright: ignore[reportArgumentType]

    # 1. Direct alias warms 2-level cache, then delegating hook on bool | int hits 2-level cache (Q3 FN)
    with pytest.raises(TypeError, match=r'_SMQ3AliasWarm\.b attaches the constraint'):
        class _SMQ3AliasWarm(SQLModelBase):
            a: Annotated[_PlainInt, Strict(strict=None), Strict(strict=None)]  # pyright: ignore[reportArgumentType]
            b: Annotated[bool | int, _DelegateToPlainInt(), Strict(strict=None), Strict(strict=None), Field(ge=1)]  # pyright: ignore[reportArgumentType]

    # 2. Delegating hook on int warms 2-level cache, then delegating hook on bool | int hits 2-level cache (Q3 FN)
    with pytest.raises(TypeError, match=r'_SMQ3HookWarm\.b attaches the constraint'):
        class _SMQ3HookWarm(SQLModelBase):
            a: Annotated[int, _DelegateToPlainInt(), Strict(strict=None), Strict(strict=None)]  # pyright: ignore[reportArgumentType]
            b: Annotated[bool | int, _DelegateToPlainInt(), Strict(strict=None), Strict(strict=None), Field(ge=1)]  # pyright: ignore[reportArgumentType]


def test_final20_r4_empty_made_from_elsewhere_guard() -> None:
    """Guard for NB1: an ``elsewhere`` cache hit with empty ``made_from`` must not skip ``_validates_union``."""
    class _SeedBase:
        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            return core_schema.int_schema(ref='f20_r4_m3_base')

    class _CollideMetaKey:
        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            return core_schema.no_info_after_validator_function(
                lambda v: v,
                core_schema.nullable_schema(core_schema.int_schema()),
                ref='f20_r4_m3_base_Strict(strict=None)',
            )

    class _BMCollide(BaseModel):
        seed: Annotated[int, _CollideMetaKey()]
        x: Annotated[int, _SeedBase(), Strict(strict=None), Field(ge=1)]  # pyright: ignore[reportArgumentType]

    with pytest.raises(TypeError, match="Unable to apply constraint 'ge'"):
        _ = _BMCollide.model_validate({'seed': 1, 'x': None})

    with pytest.raises(TypeError, match=r'_SMCollide\.x attaches the constraint'):
        class _SMCollide(SQLModelBase):
            seed: Annotated[int, _CollideMetaKey()]
            x: Annotated[int, _SeedBase(), Strict(strict=None), Field(ge=1)]  # pyright: ignore[reportArgumentType]


def test_final20_r5_b1_stale_kept_does_not_leak_across_same_field() -> None:
    """R5-B1: ``_kept[id(result)]`` set by an unconstrained earlier element must not leak to a later ``_made_of`` hit in the same field."""
    type _PlainInt = int

    class _DelegateToPlain:
        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            return handler.generate_schema(_PlainInt)

    # Unconstrained bool | int (legal!) followed by constrained PlainInt (legal!) in the same field
    elem0 = Annotated[bool | int, _DelegateToPlain(), Strict(strict=None)]  # pyright: ignore[reportArgumentType]
    elem1 = Annotated[_PlainInt, Strict(strict=None), Field(ge=1)]  # pyright: ignore[reportArgumentType]
    elem1_nullable = Annotated[_PlainInt | None, Strict(strict=None), Field(ge=1)]  # pyright: ignore[reportArgumentType]

    # Controls: BaseModel and separate fields both pass
    class _BMPair(BaseModel):
        a: Annotated[_PlainInt, Strict(strict=None)]  # pyright: ignore[reportArgumentType]
        pair: tuple[elem0, elem1]  # pyright: ignore[reportInvalidTypeForm]
        pair_n: tuple[elem0, elem1_nullable]  # pyright: ignore[reportInvalidTypeForm]

    bm = _BMPair.model_validate({'a': 1, 'pair': (True, 2), 'pair_n': (False, None)})
    assert bm.pair == (1, 2) and bm.pair_n == (0, None)

    class _SMSeparate(SQLModelBase):
        a: Annotated[_PlainInt, Strict(strict=None)]  # pyright: ignore[reportArgumentType]
        x: elem0  # pyright: ignore[reportInvalidTypeForm]
        y: elem1  # pyright: ignore[reportInvalidTypeForm]
        z: elem1_nullable  # pyright: ignore[reportInvalidTypeForm]

    assert _SMSeparate.model_validate({'a': 1, 'x': True, 'y': 2, 'z': None}).y == 2

    # Same-field tuple (direct ref and inline nullable) must not leak elem0's _kept entry onto elem1
    class _SMPairDirect(SQLModelBase):
        a: Annotated[_PlainInt, Strict(strict=None)]  # pyright: ignore[reportArgumentType]
        pair: tuple[elem0, elem1]  # pyright: ignore[reportInvalidTypeForm]

    assert _SMPairDirect.model_validate({'a': 1, 'pair': (True, 2)}).pair == (1, 2)

    class _SMPairNullable(SQLModelBase):
        a: Annotated[_PlainInt, Strict(strict=None)]  # pyright: ignore[reportArgumentType]
        pair: tuple[elem0, elem1_nullable]  # pyright: ignore[reportInvalidTypeForm]

    assert _SMPairNullable.model_validate({'a': 1, 'pair': (True, None)}).pair == (1, None)


def test_final20_r5_same_place_deep_chain_and_mixed_tuple_guards() -> None:
    """Guards for ``same_place``: 3-level chains and mixed valid/Q3 tuples in the same field."""
    class _LaxInt:
        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            return core_schema.lax_or_strict_schema(
                lax_schema=handler.generate_schema(Annotated[int | str, AfterValidator(int)]),
                strict_schema=handler(source),
            )

    type _LaxIntAlias = Annotated[int, _LaxInt()]
    type _PlainInt = int

    class _DelegateToLax:
        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            return handler.generate_schema(_LaxIntAlias)

    class _DelegateToNullableLax:
        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            return core_schema.nullable_schema(handler.generate_schema(_LaxIntAlias))

    class _DelegateToPlain:
        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            return handler.generate_schema(_PlainInt)

    class _DelegateToNullablePlain:
        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            return core_schema.nullable_schema(handler.generate_schema(_PlainInt))

    # 3-level valid chains (direct and nullable)
    class _SM3LevelOk(SQLModelBase):
        a: Annotated[_LaxIntAlias, Strict(True), Strict(False), Strict(True)]
        b: Annotated[int, _DelegateToLax(), Strict(True), Strict(False), Strict(True), Field(ge=1)]
        c: Annotated[int | None, _DelegateToNullableLax(), Strict(True), Strict(False), Strict(True), Field(ge=1)]

    inst = _SM3LevelOk.model_validate({'a': 1, 'b': 2, 'c': None})
    assert inst.b == 2 and inst.c is None

    # 3-level Q3 chains (direct and nullable) rejected
    with pytest.raises(TypeError, match=r'_SM3LevelQ3Direct\.b attaches the constraint'):
        class _SM3LevelQ3Direct(SQLModelBase):
            a: Annotated[_PlainInt, Strict(strict=None), Strict(strict=None), Strict(strict=None)]  # pyright: ignore[reportArgumentType]
            b: Annotated[bool | int, _DelegateToPlain(), Strict(strict=None), Strict(strict=None), Strict(strict=None), Field(ge=1)]  # pyright: ignore[reportArgumentType]

    with pytest.raises(TypeError, match=r'_SM3LevelQ3Nullable\.b attaches the constraint'):
        class _SM3LevelQ3Nullable(SQLModelBase):
            a: Annotated[_PlainInt, Strict(strict=None), Strict(strict=None), Strict(strict=None)]  # pyright: ignore[reportArgumentType]
            b: Annotated[bool | int | None, _DelegateToNullablePlain(), Strict(strict=None), Strict(strict=None), Strict(strict=None), Field(ge=1)]  # pyright: ignore[reportArgumentType]

    # Mixed Q3 + valid in same tuple field (both orders) rejected
    bad_d = Annotated[bool | int, _DelegateToPlain(), Strict(strict=None), Strict(strict=None), Field(ge=1)]  # pyright: ignore[reportArgumentType]
    ok_d = Annotated[int, _DelegateToPlain(), Strict(strict=None), Strict(strict=None), Field(ge=1)]  # pyright: ignore[reportArgumentType]

    with pytest.raises(TypeError, match=r'_SMMixedBadFirst\.pair attaches the constraint'):
        class _SMMixedBadFirst(SQLModelBase):
            a: Annotated[_PlainInt, Strict(strict=None), Strict(strict=None)]  # pyright: ignore[reportArgumentType]
            pair: tuple[bad_d, ok_d]  # pyright: ignore[reportInvalidTypeForm]

    with pytest.raises(TypeError, match=r'_SMMixedOkFirst\.pair attaches the constraint'):
        class _SMMixedOkFirst(SQLModelBase):
            a: Annotated[_PlainInt, Strict(strict=None), Strict(strict=None)]  # pyright: ignore[reportArgumentType]
            pair: tuple[ok_d, bad_d]  # pyright: ignore[reportInvalidTypeForm]


def test_final20_r6_same_field_alternating_containers() -> None:
    """Alternating same/diff cache hits across tuple, dict, TypedDict, and dataclass inside one field."""
    type _PlainInt = int
    type _PlainStr = str

    class _DelegateToPlainInt:
        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            return handler.generate_schema(_PlainInt)

    class _DelegateToPlainStr:
        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            return handler.generate_schema(_PlainStr)

    diff_i = Annotated[bool | int, _DelegateToPlainInt(), Strict(strict=None)]  # pyright: ignore[reportArgumentType]
    same_i = Annotated[_PlainInt, Strict(strict=None), Field(ge=1)]  # pyright: ignore[reportArgumentType]
    diff_i_bad = Annotated[bool | int, _DelegateToPlainInt(), Strict(strict=None), Field(ge=1)]  # pyright: ignore[reportArgumentType]
    diff_s = Annotated[int | str, _DelegateToPlainStr(), Strict(strict=None)]  # pyright: ignore[reportArgumentType]
    same_s = Annotated[_PlainStr, Strict(strict=None), Field(min_length=1)]  # pyright: ignore[reportArgumentType]

    class _TD(TypedDict):
        u: diff_i  # pyright: ignore[reportInvalidTypeForm]
        v: same_i  # pyright: ignore[reportInvalidTypeForm]
        w: diff_i  # pyright: ignore[reportInvalidTypeForm]

    @dataclasses.dataclass
    class _DC:
        u: same_i  # pyright: ignore[reportInvalidTypeForm]
        v: diff_i  # pyright: ignore[reportInvalidTypeForm]
        w: same_i  # pyright: ignore[reportInvalidTypeForm]

    class _BMOk(BaseModel):
        a: Annotated[_PlainInt, Strict(strict=None)]  # pyright: ignore[reportArgumentType]
        s: Annotated[_PlainStr, Strict(strict=None)]  # pyright: ignore[reportArgumentType]
        t: tuple[same_i, diff_i, same_i]  # pyright: ignore[reportInvalidTypeForm]
        d: dict[diff_s, same_s]  # pyright: ignore[reportInvalidTypeForm]
        td: _TD
        dc: _DC

    payload = {
        'a': 1, 's': 'x',
        't': (2, True, 3),
        'd': {'k': 'v'},
        'td': {'u': False, 'v': 4, 'w': True},
        'dc': {'u': 5, 'v': True, 'w': 6},
    }
    assert _BMOk.model_validate(payload).t == (2, 1, 3)

    class _SMOk(SQLModelBase):
        a: Annotated[_PlainInt, Strict(strict=None)]  # pyright: ignore[reportArgumentType]
        s: Annotated[_PlainStr, Strict(strict=None)]  # pyright: ignore[reportArgumentType]
        t: tuple[same_i, diff_i, same_i]  # pyright: ignore[reportInvalidTypeForm]
        d: dict[diff_s, same_s]  # pyright: ignore[reportInvalidTypeForm]
        td: _TD
        dc: _DC

    inst = _SMOk.model_validate(payload)
    assert inst.t == (2, 1, 3) and inst.d == {'k': 'v'} and inst.td['v'] == 4 and inst.dc.w == 6

    with pytest.raises(TypeError, match=r'_SMAltBad\.t attaches the constraint'):
        class _SMAltBad(SQLModelBase):
            a: Annotated[_PlainInt, Strict(strict=None)]  # pyright: ignore[reportArgumentType]
            t: tuple[diff_i, same_i, diff_i_bad]  # pyright: ignore[reportInvalidTypeForm]


@pytest.mark.xfail(
    strict=False,
    reason=(
        "Known boundary (2026-12-10 Q2=B): hook returning handler.generate_schema(...) "
        "combined with repeated metadata hitting Pydantic's <ref>_<repr(metadata)> cache."
    ),
)
def test_final20_r6_b1_serializer_return_type_does_not_clobber_kept() -> None:
    """R6-B1: ``PlainSerializer(return_type=...)`` hitting the same cached definition must not pop or overwrite ``_kept`` for the outer ``nullable`` schema."""
    type _PlainInt = int

    class _DelegateToPlain:
        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            return handler.generate_schema(_PlainInt)

    class _DelegateToNullablePlain:
        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            return core_schema.nullable_schema(handler.generate_schema(_PlainInt))

    ser_pop = PlainSerializer(lambda v: v, return_type=Annotated[_PlainInt, Strict(strict=None)])  # pyright: ignore[reportArgumentType]
    ser_overwrite = PlainSerializer(lambda v: v, return_type=Annotated[int, _DelegateToPlain(), Strict(strict=None)])  # pyright: ignore[reportArgumentType]

    # Controls: standalone (no cache warmup) rejects Q3 with both serializers
    with pytest.raises(TypeError, match=r'_SMAloneSerPop\.b attaches the constraint'):
        class _SMAloneSerPop(SQLModelBase):
            b: Annotated[bool | int | None, _DelegateToNullablePlain(), Strict(strict=None), ser_pop, Field(ge=1)]  # pyright: ignore[reportArgumentType]

    with pytest.raises(TypeError, match=r'_SMAloneSerOver\.b attaches the constraint'):
        class _SMAloneSerOver(SQLModelBase):
            b: Annotated[bool | int | None, _DelegateToNullablePlain(), Strict(strict=None), ser_overwrite, Field(ge=1)]  # pyright: ignore[reportArgumentType]

    # 1. return_type triggers _made_of == True and pops _kept[id(d1)] before Field(ge=1) sees d1
    with pytest.raises(TypeError, match=r'_SMCacheSerPop\.b attaches the constraint'):
        class _SMCacheSerPop(SQLModelBase):
            a: Annotated[_PlainInt, Strict(strict=None)]  # pyright: ignore[reportArgumentType]
            b: Annotated[bool | int | None, _DelegateToNullablePlain(), Strict(strict=None), ser_pop, Field(ge=1)]  # pyright: ignore[reportArgumentType]

    # 2. return_type triggers _made_of == False and overwrites _kept[id(d1)] with int before Field(ge=1) sees d1
    with pytest.raises(TypeError, match=r'_SMCacheSerOver\.b attaches the constraint'):
        class _SMCacheSerOver(SQLModelBase):
            a: Annotated[_PlainInt, Strict(strict=None)]  # pyright: ignore[reportArgumentType]
            b: Annotated[bool | int | None, _DelegateToNullablePlain(), Strict(strict=None), ser_overwrite, Field(ge=1)]  # pyright: ignore[reportArgumentType]


def test_final21_normal_breadth_guards() -> None:
    """Normal-code breadth: library aliases, built-in Pydantic types, built pydantic dataclass, chained PEP 695 aliases, and table inheritance/cleanup."""
    from sqlmodel_ext import field_types as ft
    from sqlmodel_ext.field_types.dialects.postgresql.array import Array

    # 1. Representative sqlmodel_ext field_types aliases + partial=True + outer constraint on Optional* Decimal
    class _FTModel(SQLModelBase):
        s: ft.NonEmptyStrippedStr64 | None = None
        u_s: Unset | ft.Str64 = Unset
        big: ft.PositiveBigInt | None = None
        dec: ft.NonNegativeWriteDecimal38_18 | None = None
        opt_dec: ft.OptionalNonNegativeDecimal38_18
        url: ft.SafeHttpUrl | None = None
        ip: ft.IPAddress | None = None
        cip: ft.ClientIPAddress | None = None
        fp: ft.FilePathType | None = None
        items: ft.List10[ft.Str64] | None = None
        arr: Array[str, 10] | None = None  # pyright: ignore[reportInvalidTypeArguments]

    class _FTUpdate(_FTModel, partial=True):
        pass

    assert _FTUpdate().model_dump() == {}

    with pytest.raises(TypeError, match=r'_OptDecOuter\.a attaches the constraint'):
        class _OptDecOuter(SQLModelBase):
            a: Annotated[ft.OptionalNonNegativeDecimal38_18, Field(le=Decimal('100'))] = None

    # 2. Standard Pydantic types + json_schema_input_type + serializer return types
    class _BuiltinsOk(SQLModelBase):
        sec: Annotated[SecretStr | None, Field(min_length=3)] = None
        bs: Annotated[ByteSize | None, Field(ge=0)] = None
        js_int: Annotated[Json[int] | None, Field(ge=1)] = None
        ff: Annotated[list[int] | None, FailFast(), Field(min_length=1)] = None
        fin: Annotated[float | None, AllowInfNan(False), Field(ge=0.0)] = None
        bv: Annotated[int, BeforeValidator(lambda v: int(v), json_schema_input_type=int | str), Field(ge=1)] = 1
        pv: Annotated[int, PlainValidator(lambda v: int(v), json_schema_input_type=int | str), Field(ge=1)] = 1
        ps: Annotated[str | None, PlainSerializer(lambda v: v, return_type=str | None), Field(min_length=1)] = None
        wj: Annotated[str | None, WithJsonSchema({'type': 'string'}), Field(min_length=1)] = None
        iv: Annotated[int | None, at.Interval(ge=1, le=10)] = None

    assert _BuiltinsOk().bv == 1

    with pytest.raises(TypeError, match=r'_JsonUnion\.x attaches the constraint'):
        class _JsonUnion(SQLModelBase):
            x: Annotated[Json[bool | int], Field(ge=1)]

    with pytest.raises(TypeError, match=r'_JsonNullable\.x attaches the constraint'):
        class _JsonNullable(SQLModelBase):
            x: Annotated[Json[int | None], Field(ge=1)]

    with pytest.raises(TypeError, match=r'_SkipValUnion\.x attaches the constraint'):
        class _SkipValUnion(SQLModelBase):
            x: Annotated[bool | int, SkipValidation, Field(ge=1)]

    with pytest.raises(TypeError, match=r'_BadFieldSer\.x attaches the constraint'):
        class _BadFieldSer(SQLModelBase):
            x: int

            @field_serializer('x')
            def ser_x(self, v: int) -> Annotated[bool | int, Field(ge=1)]:
                return v

    # 3. Built pydantic dataclass sharing a PEP 695 union alias must not mask parent violation
    type _SharedUnion = bool | int

    @pydantic.dataclasses.dataclass
    class _BuiltDC:
        u: _SharedUnion = 1

    with pytest.raises(TypeError, match=r'_HostWithBuiltDC\.bad attaches the constraint'):
        class _HostWithBuiltDC(SQLModelBase):
            dc: _BuiltDC
            bad: Annotated[_SharedUnion, Field(ge=1)]

    # 4. Chained PEP 695 aliases across fields and | None
    type _BaseInt = Annotated[int, AfterValidator(lambda v: v)]
    type _PosInt = Annotated[_BaseInt, Field(ge=1)]

    class _ChainedOk(SQLModelBase):
        a: Annotated[_PosInt, Field(le=10)]
        b: Annotated[_PosInt, Field(le=10)]
        c: Annotated[_PosInt | None, Field(le=10)] = None

    assert _ChainedOk(a=5, b=6, c=None).c is None

    type _BaseUnion = Annotated[bool | int, AfterValidator(lambda v: v)]
    type _SubUnion = Annotated[_BaseUnion, at.Predicate(lambda v: True)]

    with pytest.raises(TypeError, match=r'_ChainedBad\.a attaches the constraint'):
        class _ChainedBad(SQLModelBase):
            a: Annotated[_SubUnion, Field(le=10)]

    # 5. Discriminated union inside PEP 695 alias: unconstrained allowed, constrained rejected
    class _Cat(SQLModelBase):
        kind: Literal['cat'] = 'cat'

    class _Dog(SQLModelBase):
        kind: Literal['dog'] = 'dog'

    type _Pet = Annotated[_Cat | _Dog, Field(discriminator='kind')]

    class _PetHostOk(SQLModelBase):
        p1: _Pet
        p2: _Pet | None = None
        p3: Unset | _Pet = Unset

    assert _PetHostOk(p1=_Cat()).p2 is None

    with pytest.raises(TypeError, match=r'_PetHostBad\.p attaches the constraint'):
        class _PetHostBad(SQLModelBase):
            p: Annotated[_Pet, Field(min_length=1)]

    # 6. Table inheriting a multi-member union field keeps JSON column & member-scoped validation;
    #    rejected table class does not pollute SQLModel.metadata.tables.
    class _UnionBase(SQLModelBase):
        mixed: bool | Annotated[int, Field(ge=10)] = Field(sa_type=JSON)

    class _UnionTbl(_UnionBase, table=True):
        __tablename__ = 'final21_inherited_union_tbl'
        id: int | None = Field(default=None, primary_key=True)

    assert isinstance(_UnionTbl.__table__.c['mixed'].type, JSON)
    assert _UnionTbl.model_validate({'mixed': True}).mixed is True
    with pytest.raises(ValidationError):
        _ = _UnionTbl.model_validate({'mixed': 5})

    bad_table_name = 'final21_rejected_union_tbl'
    with pytest.raises(TypeError, match=r'_RejectedTbl\.bad attaches the constraint'):
        class _RejectedTbl(SQLModelBase, table=True):
            __tablename__ = bad_table_name
            id: int | None = Field(default=None, primary_key=True)
            bad: Annotated[bool | int, Field(ge=1)] = Field(sa_type=JSON)

    assert bad_table_name not in SQLModel.metadata.tables


@pytest.mark.xfail(
    strict=True,
    reason=(
        'Known boundary (2026-12-10 Q1=B): hook writing a fixed ref overwritten by a '
        'child field while the parent field is inherited unchanged (skipped by _checked_on_base).'
    ),
)
def test_final16_r2_inherited_cross_field_ref_overwrite_known_boundary() -> None:
    """Q1=B boundary: inherited field with fixed ref overwritten by a child field."""
    class _MakeIntRef:
        def __init__(self, ref: str) -> None:
            self._ref: str = ref

        def __get_pydantic_core_schema__(
            self, _source: Any, _handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            return core_schema.int_schema(ref=self._ref)

    class _MakeUnionRef:
        def __init__(self, ref: str) -> None:
            self._ref: str = ref

        def __get_pydantic_core_schema__(
            self, _source: Any, _handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            return core_schema.union_schema([core_schema.int_schema(), core_schema.str_schema()], ref=self._ref)

    class _BaseRef(SQLModelBase):
        a: Annotated[int, _MakeIntRef('f16-r2-inh'), BeforeValidator(lambda v: v), Field(ge=1)]

    with pytest.raises(TypeError, match=r'_ChildRef\.a attaches the constraint'):
        class _ChildRef(_BaseRef):
            b: Annotated[int, _MakeUnionRef('f16-r2-inh')]


def test_skip_inherited_unchanged_fields_guards() -> None:
    """Guards for skipping unchanged inherited fields and re-judging every changed/unchecked condition."""
    # 1. Positive skip verification via schema-generation counter (pure black-box):
    #    Base runs Pydantic build + recorder check (2 calls); unchanged Child only runs Pydantic build (+1, not +2).
    calls = 0

    class _CountHook:
        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            nonlocal calls
            calls += 1
            return handler(source)

    _count_hook = _CountHook()

    class _CountBase(SQLModelBase):
        x: Annotated[int, _count_hook]

    assert calls == 3  # 1 (sa_type extraction) + 1 (Pydantic) + 1 (_ConstraintRecorder)

    class _CountChild(_CountBase):
        y: int = 1

    assert calls == 4  # +1 (Pydantic only; _ConstraintRecorder skipped x)
    assert _CountChild(x=5).x == 5

    # 2. Subclass adds @field_validator with bad json_schema_input_type on inherited field -> must still check
    class _ValidBase(SQLModelBase):
        x: int
        y: str = 'ok'

    with pytest.raises(TypeError, match=r'_AddFieldVal\.x attaches the constraint'):
        class _AddFieldVal(_ValidBase):
            @field_validator('x', mode='before', json_schema_input_type=Annotated[bool | int, PydanticField(ge=1)])
            @classmethod
            def _val_x(cls, v: Any) -> Any:
                return v

    # 3. Subclass adds @field_serializer with bad return type on inherited field -> must still check
    with pytest.raises(TypeError, match=r'_AddFieldSer\.x attaches the constraint'):
        class _AddFieldSer(_ValidBase):
            @field_serializer('x')
            def _ser_x(self, v: int) -> Annotated[bool | int, PydanticField(ge=1)]:
                return v

    # 4. Subclass adds wildcard '*' validator / serializer -> must still check inherited fields
    with pytest.raises(TypeError, match=r'_AddWildVal\.x attaches the constraint'):
        class _AddWildVal(_ValidBase):
            @field_validator('*', mode='before', json_schema_input_type=Annotated[bool | int, PydanticField(ge=1)])
            @classmethod
            def _val_all(cls, v: Any) -> Any:
                return v

    with pytest.raises(TypeError, match=r'_AddWildSer\.x attaches the constraint'):
        class _AddWildSer(_ValidBase):
            @field_serializer('*')
            def _ser_all(self, v: Any) -> Annotated[bool | int, PydanticField(ge=1)]:
                return v

    # 5. Parametrized generic (non-empty get_model_typevars_map) with identical annotation/metadata/decorators -> must check
    _T = TypeVar('_T')

    class _ResolveT:
        def __get_pydantic_core_schema__(
            self, _source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            return handler.generate_schema(typing.ForwardRef('_T'))

    class _GenBase(SQLModelBase, Generic[_T]):
        x: Annotated[int, _ResolveT(), PydanticField(ge=1)]

    _ = _GenBase.model_rebuild(_types_namespace={'_T': _T})
    assert _GenBase.__pydantic_complete__ is True

    class _GenParam(_GenBase[Any]):
        model_config: typing.ClassVar[SQLModelExtConfig] = SQLModelExtConfig(defer_build=True)

    setattr(_GenParam, '__pydantic_generic_metadata__', {'origin': _GenBase, 'args': (bool | int,), 'parameters': ()})
    with pytest.raises(TypeError, match=r'_GenParam\.x attaches the constraint'):
        _ = _GenParam.model_rebuild(_types_namespace={'_T': _T})

    # 6. Base with defer_build=True (not yet complete) -> child completes and must check
    class _DeferredBadBase(SQLModelBase):
        model_config: typing.ClassVar[SQLModelExtConfig] = SQLModelExtConfig(defer_build=True)
        x: Annotated[bool | int, PydanticField(ge=1)]

    assert _DeferredBadBase.__pydantic_complete__ is False
    with pytest.raises(TypeError, match=r'_ChildOfDeferred\.x attaches the constraint'):
        class _ChildOfDeferred(_DeferredBadBase):
            model_config: typing.ClassVar[SQLModelExtConfig] = SQLModelExtConfig(defer_build=False)

    # 7. Base rejected on model_rebuild() -> __pydantic_complete__ stays False -> child must still check
    with pytest.raises(TypeError, match=r'_DeferredBadBase\.x attaches the constraint'):
        _ = _DeferredBadBase.model_rebuild()
    assert _DeferredBadBase.__pydantic_complete__ is False
    with pytest.raises(TypeError, match=r'_ChildAfterReject\.x attaches the constraint'):
        class _ChildAfterReject(_DeferredBadBase):
            model_config: typing.ClassVar[SQLModelExtConfig] = SQLModelExtConfig(defer_build=False)

    # 8. Base incomplete due to unresolved forward ref -> child resolves only other field -> must check inherited bad field
    class _UnresolvedBase(SQLModelBase):
        bad: Annotated[bool | int, PydanticField(ge=1)]
        later: '_NeverDefinedSkipTestRef'  # pyright: ignore[reportUndefinedVariable]

    assert _UnresolvedBase.__pydantic_complete__ is False
    with pytest.raises(TypeError, match=r'_ChildResolvingOther\.bad attaches the constraint'):
        class _ChildResolvingOther(_UnresolvedBase):
            later: int

    # 9. Non-SQLModelBase parent (plain BaseModel & plain SQLModel) -> SQLModelBase subclass must check
    class _PlainPydanticBad(BaseModel):
        x: Annotated[bool | int, PydanticField(ge=1)]

    with pytest.raises(TypeError, match=r'_FromPlainBaseModel\.x attaches the constraint'):
        class _FromPlainBaseModel(_PlainPydanticBad, SQLModelBase):
            pass

    class _PlainSQLModelBad(SQLModel):
        x: Annotated[bool | int, Field(ge=1)]

    with pytest.raises(TypeError, match=r'_FromPlainSQLModel\.x attaches the constraint'):
        class _FromPlainSQLModel(_PlainSQLModelBad, SQLModelBase):
            pass

    # 10. Multiple inheritance takes leftmost base in model.__bases__
    class _GoodSMBase(SQLModelBase):
        x: int

    with pytest.raises(TypeError, match=r'_LeftBadMI\.x attaches the constraint'):
        class _LeftBadMI(_PlainPydanticBad, _GoodSMBase):
            pass

    with pytest.raises(TypeError, match=r'_LeftDeferredMI\.x attaches the constraint'):
        class _LeftDeferredMI(_DeferredBadBase, _GoodSMBase):
            model_config: typing.ClassVar[SQLModelExtConfig] = SQLModelExtConfig(defer_build=False)

    class _LeftGoodMI(_GoodSMBase, _PlainPydanticBad):
        pass

    assert _LeftGoodMI(x=3).x == 3

    # 11. Redeclared fields:
    # 11a. Same annotation, new constraint metadata -> kills _same_objects mutation
    class _UnionNoConstraintBase(SQLModelBase):
        u: bool | int

    with pytest.raises(TypeError, match=r'_AddMetaSameAnn\.u attaches the constraint'):
        class _AddMetaSameAnn(_UnionNoConstraintBase):
            u: Annotated[bool | int, PydanticField(ge=1)]

    # 11b. Different annotation, exact same metadata object -> kills annotation == mutation
    shared_ge = at.Ge(1)

    class _IntSharedMetaBase(SQLModelBase):
        v: Annotated[int, shared_ge]

    with pytest.raises(TypeError, match=r'_DiffAnnSameMeta\.v attaches the constraint'):
        class _DiffAnnSameMeta(_IntSharedMetaBase):
            v: Annotated[bool | int, shared_ge]

    # 11c. Redeclared same nullable annotation adding BeforeValidator + constraint -> must check
    class _NullableBase(SQLModelBase):
        n: int | None = None

    with pytest.raises(TypeError, match=r'_RedeclareNullableBad\.n attaches the constraint'):
        class _RedeclareNullableBad(_NullableBase):
            n: Annotated[int | None, BeforeValidator(lambda v: v), PydanticField(ge=1)] = None

    # 12. partial=True, table=True (STI/JTI), model_rebuild() paths
    class _PatchBase(SQLModelBase):
        a: Annotated[int | None, PydanticField(ge=1)] = None
        b: Str64

    class _PatchDto(_PatchBase, partial=True):
        pass

    class _PatchSub(_PatchDto):
        extra_f: int = 1

    assert _PatchSub().a is Unset

    with pytest.raises(TypeError, match=r'_PatchBadSer\.b attaches the constraint'):
        class _PatchBadSer(_PatchBase, partial=True):
            @field_serializer('b')
            def _ser_b(self, v: Any) -> Annotated[bool | int, PydanticField(ge=1)]:
                return v

    class _StiRoot(SQLModelBase, table=True, table_name='skip_inh_sti_root', polymorphic_on='kind', polymorphic_identity='root'):
        id: int | None = Field(default=None, primary_key=True)
        kind: str
        title: Str64

    class _StiChild(_StiRoot, table=True, polymorphic_identity='child'):
        note: str = ''

    assert _StiChild(kind='child', title='ok').note == ''

    with pytest.raises(TypeError, match=r'_StiBadChild\.kind attaches the constraint'):
        class _StiBadChild(_StiRoot, table=True, polymorphic_identity='bad_child'):
            @field_serializer('kind')
            def _ser_kind(self, _v: str) -> Annotated[bool | int, PydanticField(ge=1)]:
                return 1

    class _JtiRoot(SQLModelBase, table=True, table_name='skip_inh_jti_root', polymorphic_on='kind', polymorphic_identity='root'):
        id: int | None = Field(default=None, primary_key=True)
        kind: str

    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='Field name "id" in "_JtiChild" shadows an attribute', category=UserWarning)

        class _JtiChild(_JtiRoot, table=True, table_name='skip_inh_jti_child', polymorphic_identity='child'):
            id: int | None = Field(default=None, foreign_key='skip_inh_jti_root.id', primary_key=True)
            extra_col: int = 0

    assert _JtiChild(kind='child').extra_col == 0

    class _RebuildChild(_ValidBase):
        model_config: typing.ClassVar[SQLModelExtConfig] = SQLModelExtConfig(defer_build=True)

        @field_serializer('x')
        def _ser_x(self, v: int) -> Annotated[bool | int, PydanticField(ge=1)]:
            return v

    with pytest.raises(TypeError, match=r'_RebuildChild\.x attaches the constraint'):
        _ = _RebuildChild.model_rebuild()


def test_skip_inherited_overridden_field_serializer_return_type_rejected() -> None:
    """B1 regression: overriding a @field_serializer with same name/info but union-constrained return annotation must be rejected."""
    class _SerBase(SQLModelBase):
        x: int

        @field_serializer('x')
        def ser_x(self, v: int) -> int:
            return v

    # 1. Re-decorated override with identical decorator info (return_type=PydanticUndefined)
    with pytest.raises(TypeError, match=r'_SerChildRedec\.x attaches the constraint'):
        class _SerChildRedec(_SerBase):
            @field_serializer('x')
            @typing.override
            def ser_x(self, v: int) -> Annotated[bool | int, PydanticField(ge=1)]:
                return v

    # 2. Plain method override without repeating @field_serializer
    with pytest.raises(TypeError, match=r'_SerChildPlain\.x attaches the constraint'):
        class _SerChildPlain(_SerBase):
            @typing.override
            def ser_x(self, v: int) -> Annotated[bool | int, PydanticField(ge=1)]:
                return v

    # 3. Overridden wildcard '*' @field_serializer
    class _WildSerBase(SQLModelBase):
        x: int

        @field_serializer('*')
        def ser_all(self, v: int) -> int:
            return v

    with pytest.raises(TypeError, match=r'_WildSerChild\.x attaches the constraint'):
        class _WildSerChild(_WildSerBase):
            @field_serializer('*')
            @typing.override
            def ser_all(self, v: int) -> Annotated[bool | int, PydanticField(ge=1)]:
                return v

    # 4. @classmethod @field_serializer: inherited unchanged still passes (and is skipped), overridden with bad return rejected
    calls = 0

    class _ClsSerHook:
        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            nonlocal calls
            calls += 1
            return handler(source)

    _cls_hook = _ClsSerHook()

    class _ClsSerBase(SQLModelBase):
        x: Annotated[int, _cls_hook]

        @field_serializer('x')
        @classmethod
        def ser_x(cls, v: int) -> int:
            return v

    assert calls == 3

    class _ClsSerSame(_ClsSerBase):
        pass

    assert calls == 4  # unchanged classmethod serializer must still hit the skip fast path
    assert _ClsSerSame(x=1).x == 1

    with pytest.raises(TypeError, match=r'_ClsSerOverridden\.x attaches the constraint'):
        class _ClsSerOverridden(_ClsSerBase):
            @field_serializer('x')
            @classmethod
            @typing.override
            def ser_x(cls, v: int) -> Annotated[bool | int, PydanticField(ge=1)]:
                return v

    with pytest.raises(TypeError, match=r'_ClsSerPlainOverride\.x attaches the constraint'):
        class _ClsSerPlainOverride(_ClsSerBase):
            @classmethod
            @typing.override
            def ser_x(cls, v: int) -> Annotated[bool | int, PydanticField(ge=1)]:
                return v

    # 5. @staticmethod @field_serializer: inherited unchanged still skipped, plain/redecorated override rejected
    stat_calls = 0

    class _StatSerHook:
        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            nonlocal stat_calls
            stat_calls += 1
            return handler(source)

    _stat_hook = _StatSerHook()

    class _StatSerBase(SQLModelBase):
        x: Annotated[int, _stat_hook]

        @field_serializer('x')
        @staticmethod
        def ser_x(v: int) -> int:
            return v

    assert stat_calls == 3

    class _StatSerSame(_StatSerBase):
        pass

    assert stat_calls == 4
    assert _StatSerSame(x=1).x == 1

    with pytest.raises(TypeError, match=r'_StatSerOverridden\.x attaches the constraint'):
        class _StatSerOverridden(_StatSerBase):
            @field_serializer('x')
            @staticmethod
            @typing.override
            def ser_x(v: int) -> Annotated[bool | int, PydanticField(ge=1)]:
                return v

    with pytest.raises(TypeError, match=r'_StatSerPlainOverride\.x attaches the constraint'):
        class _StatSerPlainOverride(_StatSerBase):
            @staticmethod
            @typing.override
            def ser_x(v: int) -> Annotated[bool | int, PydanticField(ge=1)]:
                return v


def test_skip_inherited_final_review_guards() -> None:
    """Additional guards: metadata order, MI base lookup & mixins, cross-kind serializer override, non-field places, multi-level & validator skip."""
    # 1. Reordered identical metadata objects on T | None: constraint before validator (valid) -> behind validator (invalid)
    shared_ge = at.Ge(1)
    shared_bv = BeforeValidator(lambda v: v)

    class _OrderBase(SQLModelBase):
        n: Annotated[int | None, shared_ge, shared_bv] = None

    with pytest.raises(TypeError, match=r'_OrderChild\.n attaches the constraint'):
        class _OrderChild(_OrderBase):
            n: Annotated[int | None, shared_bv, shared_ge] = None

    # 2. Multi-level skip, model_rebuild(force=True) skip, and unchanged @field_validator / instance @field_serializer skip
    calls = 0

    class _Hook:
        def __get_pydantic_core_schema__(
            self, source: Any, handler: GetCoreSchemaHandler,
        ) -> core_schema.CoreSchema:
            nonlocal calls
            calls += 1
            return handler(source)

    hook = _Hook()

    class _GrandParent(SQLModelBase):
        x: Annotated[int, hook]

        @field_validator('x', mode='after')
        @classmethod
        def _val_x(cls, v: int) -> int:
            return v

        @field_serializer('x')
        def _ser_x(self, v: int) -> int:
            return v

    assert calls == 3  # sa_type + Pydantic + _ConstraintRecorder

    class _Parent(_GrandParent):
        pass

    assert calls == 4  # unchanged validator & instance serializer hit skip path (even when 2.14 copies info)

    class _Child(_Parent):
        pass

    assert calls == 5
    _ = _Child.model_rebuild(force=True)
    assert calls == 6  # forced rebuild still skips unchanged inherited field
    assert _Child(x=2).x == 2

    # 3. Multiple inheritance: field only on second base (skip when valid SQLModelBase; reject when plain BaseModel or incomplete)
    class _NoXBase(SQLModelBase):
        other: int = 1

    class _SecondGoodBase(_NoXBase, _GrandParent):
        pass

    assert calls == 7  # skipped from second base
    assert _SecondGoodBase(x=3).x == 3

    class _PlainBadX(BaseModel):
        x: Annotated[bool | int, PydanticField(ge=1)]

    with pytest.raises(TypeError, match=r'_SecondPlainBad\.x attaches the constraint'):
        class _SecondPlainBad(_NoXBase, _PlainBadX):
            pass

    class _DeferredBadX(SQLModelBase):
        model_config: typing.ClassVar[SQLModelExtConfig] = SQLModelExtConfig(defer_build=True)
        x: Annotated[bool | int, PydanticField(ge=1)]

    with pytest.raises(TypeError, match=r'_SecondDeferredBad\.x attaches the constraint'):
        class _SecondDeferredBad(_NoXBase, _DeferredBadX):
            model_config: typing.ClassVar[SQLModelExtConfig] = SQLModelExtConfig(defer_build=False)

    # 4. MI mixin overrides @field_serializer without re-decorating; second base contributes bad @field_serializer
    class _BadSerMixin:
        def _ser_x(self, v: int) -> Annotated[bool | int, PydanticField(ge=1)]:
            return v

    with pytest.raises(TypeError, match=r'_MixinOverrideSer\.x attaches the constraint'):
        class _MixinOverrideSer(_BadSerMixin, _GrandParent):
            pass

    class _PlainSerBase(BaseModel):
        @field_serializer('x', check_fields=False)
        def _extra_ser(self, v: Any) -> Annotated[bool | int, PydanticField(ge=1)]:
            return v

    class _SimpleXBase(SQLModelBase):
        x: int

    with pytest.raises(TypeError, match=r'_SecondBaseBadSer\.x attaches the constraint'):
        class _SecondBaseBadSer(_SimpleXBase, _PlainSerBase):
            pass

    # 5. Cross-kind serializer overrides (classmethod <-> instance) & return_type override/drop
    class _ClsSerBase(SQLModelBase):
        x: int

        @field_serializer('x')
        @classmethod
        def ser(cls, v: int) -> int:
            return v

    with pytest.raises(TypeError, match=r'_ClsToInst\.x attaches the constraint'):
        class _ClsToInst(_ClsSerBase):
            def ser(self, v: int) -> Annotated[bool | int, PydanticField(ge=1)]:
                return v

    with pytest.raises(TypeError, match=r'_InstToCls\.x attaches the constraint'):
        class _InstToCls(_GrandParent):
            @classmethod
            def _ser_x(cls, v: int) -> Annotated[bool | int, PydanticField(ge=1)]:
                return v

    class _RetTypeBase(SQLModelBase):
        x: int

        @field_serializer('x', return_type=int)
        def ser(self, v: int) -> Any:
            return v

    with pytest.raises(TypeError, match=r'_RetTypeBad\.x attaches the constraint'):
        class _RetTypeBad(_RetTypeBase):
            @field_serializer('x', return_type=Annotated[bool | int, PydanticField(ge=1)])
            @typing.override
            def ser(self, v: int) -> Any:
                return v

    with pytest.raises(TypeError, match=r'_RetTypeDropped\.x attaches the constraint'):
        class _RetTypeDropped(_RetTypeBase):
            @field_serializer('x')
            @typing.override
            def ser(self, v: int) -> Annotated[bool | int, PydanticField(ge=1)]:
                return v

    # 6. Non-field places still checked when every field is skipped
    with pytest.raises(TypeError, match=r'_SkipFieldsBadCF\.cf attaches the constraint'):
        class _SkipFieldsBadCF(_SimpleXBase):
            @computed_field
            @property
            def cf(self) -> Annotated[bool | int, PydanticField(ge=1)]:
                return 1

    with pytest.raises(TypeError, match=r'_SkipFieldsBadMS\.mser attaches the constraint'):
        class _SkipFieldsBadMS(_SimpleXBase):
            @model_serializer
            def mser(self) -> Annotated[bool | int, PydanticField(ge=1)]:
                return 1

    with pytest.raises(TypeError, match=r'_SkipFieldsBadExtra\.__pydantic_extra__ attaches the constraint'):
        class _SkipFieldsBadExtra(_SimpleXBase):
            model_config: typing.ClassVar[SQLModelExtConfig] = SQLModelExtConfig(extra='allow')
            __pydantic_extra__: dict[str, Annotated[bool | int, PydanticField(ge=1)]]


# ==================== STI / CustomTableArg queue rollback ====================


def test_sti_and_custom_table_args_rollback_across_new_failure_stages() -> None:
    """Failures in super().__new__, step 9, and step 11 roll back both queues without dropping earlier entries."""
    sti_before = list(sti_subclasses_to_register)
    custom_before = list(classes_with_custom_table_args)
    opt_before = list(optional_dto_registry)
    created_tables: list[Any] = []
    try:
        class _RbTarget(SQLModelBase, UUIDTableBaseMixin, table=True):
            __tablename__ = 'rb_new_target'
            label: Str64

        created_tables.append(_RbTarget.__table__)  # pyright: ignore[reportAttributeAccessIssue]

        class _RbRelRoot(
            SQLModelBase,
            UUIDTableBaseMixin,
            PolymorphicBaseMixin,
            table=True,
        ):
            __tablename__ = 'rb_new_rel_root'
            name: Str64
            target_id: str | None = None
            target: _RbTarget | None = Relationship()

        created_tables.append(_RbRelRoot.__table__)  # pyright: ignore[reportAttributeAccessIssue]

        class _RbDocRoot(
            SQLModelBase,
            UUIDTableBaseMixin,
            PolymorphicBaseMixin,
            table=True,
            table_args=(DeferredIndex('ix_rb_doc_good', 'good_doc_col'),),
        ):
            __tablename__ = 'rb_new_doc_root'
            name: str = Field(description='Documented parent field.')

        created_tables.append(_RbDocRoot.__table__)  # pyright: ignore[reportAttributeAccessIssue]

        class _RbGoodDocChild(_RbDocRoot, AutoPolymorphicIdentityMixin, table=True):
            good_doc_col: Str64 = 'ok'

        sti_after_good = list(sti_subclasses_to_register)
        custom_after_good = list(classes_with_custom_table_args)
        assert _RbGoodDocChild in sti_after_good
        assert any(cls is _RbDocRoot for cls, _ in custom_after_good)

        # 1. SQLModelMetaclass.__new__ failure (unmapped column type) inside super().__new__
        with pytest.raises(ValueError, match='no matching SQLAlchemy type'):
            class _RbBadSqlmodelCol(_RbDocRoot, AutoPolymorphicIdentityMixin, table=True):
                bad_unmapped: object

        assert sti_subclasses_to_register == sti_after_good
        assert classes_with_custom_table_args == custom_after_good

        # 2. Step 9 failure (redefining parent's Relationship) after super().__new__ and step 6.5
        with pytest.raises(TypeError, match='cannot redefine parent'):
            class _RbBadStep9(
                _RbRelRoot,
                AutoPolymorphicIdentityMixin,
                table=True,
                table_args=(DeferredIndex('ix_rb_bad_step9', 'step9_leaked'),),
            ):
                step9_leaked: Str64 = ''
                target: str = 'redefined'

        assert sti_subclasses_to_register == sti_after_good
        assert classes_with_custom_table_args == custom_after_good

        # 3. Step 11 failure (defer_build skips union check in super().__new__, step 10 inherits
        #    description -> needs_rebuild=True -> step 11 model_rebuild(force=True) raises TypeError)
        with pytest.raises(TypeError, match='attaches the constraint'):
            class _RbBadStep11(
                _RbDocRoot,
                AutoPolymorphicIdentityMixin,
                table=True,
                table_args=(DeferredIndex('ix_rb_bad_step11', 'step11_leaked'),),
            ):
                model_config = SQLModelExtConfig(defer_build=True)
                name: str = 'override_without_doc'
                step11_leaked: Annotated[bool | int, Field(ge=10)] = Field(sa_type=JSON)

        assert sti_subclasses_to_register == sti_after_good
        assert classes_with_custom_table_args == custom_after_good

        # 4. Non-table and partial=True subclasses inheriting AutoPolymorphicIdentityMixin
        class _RbNonTablePolyBase(SQLModelBase, AutoPolymorphicIdentityMixin):
            label: Str64

        sti_after_nontable = list(sti_subclasses_to_register)

        with pytest.raises(TypeError, match='attaches the constraint'):
            class _RbBadNonTable(_RbNonTablePolyBase):
                bad: Annotated[bool | int, Field(ge=10)]

        assert sti_subclasses_to_register == sti_after_nontable

        with pytest.raises(TypeError, match='attaches the constraint'):
            class _RbBadPartial(_RbNonTablePolyBase, partial=True):
                bad: Annotated[bool | int, Field(ge=10)] = 10

        assert sti_subclasses_to_register == sti_after_nontable
        assert optional_dto_registry == opt_before

        # 5. End-to-end Phase 1 registration: valid columns & DeferredIndex materialize,
        #    none of the rejected classes' columns appear on the parent tables.
        register_sti_columns_for_all_subclasses()
        assert 'step9_leaked' not in _RbRelRoot.__table__.c  # pyright: ignore[reportAttributeAccessIssue]
        assert 'good_doc_col' in _RbDocRoot.__table__.c  # pyright: ignore[reportAttributeAccessIssue]
        assert 'bad_unmapped' not in _RbDocRoot.__table__.c  # pyright: ignore[reportAttributeAccessIssue]
        assert 'step11_leaked' not in _RbDocRoot.__table__.c  # pyright: ignore[reportAttributeAccessIssue]
        assert any(ix.name == 'ix_rb_doc_good' for ix in _RbDocRoot.__table__.indexes)  # pyright: ignore[reportAttributeAccessIssue]
    finally:
        sti_subclasses_to_register[:] = sti_before
        classes_with_custom_table_args[:] = custom_before
        optional_dto_registry[:] = opt_before
        for tbl in created_tables:
            SQLModel.metadata.remove(tbl)


def test_b1_init_pre_mapping_relationship_failure_does_not_leak_queues() -> None:
    """B1: failures in __DeclarativeMeta.__init__ BEFORE SQLAlchemy mapping must not leak into either queue."""
    from sqlalchemy.exc import NoInspectionAvailable

    sti_before = list(sti_subclasses_to_register)
    custom_before = list(classes_with_custom_table_args)
    created_tables: list[Any] = []
    try:
        class _NotATableDto(SQLModelBase):
            x: int = 1

        # Pre-existing valid root + STI child must survive _drop_from_registration_queues(cls).
        class _RbB1StiRoot(
            SQLModelBase,
            UUIDTableBaseMixin,
            PolymorphicBaseMixin,
            table=True,
            table_args=(DeferredIndex('ix_rb_b1_good', 'good_b1_col'),),
        ):
            __tablename__ = 'rb_b1_sti_root'
            name: Str64

        created_tables.append(_RbB1StiRoot.__table__)  # pyright: ignore[reportAttributeAccessIssue]

        class _RbB1GoodStiChild(_RbB1StiRoot, AutoPolymorphicIdentityMixin, table=True):
            good_b1_col: Str64 = 'ok'

        sti_after_good = list(sti_subclasses_to_register)
        custom_after_good = list(classes_with_custom_table_args)
        assert _RbB1GoodStiChild in sti_after_good
        assert any(cls is _RbB1StiRoot for cls, _ in custom_after_good)
        assert _sa_registry_has_class('_RbB1StiRoot')
        assert _sa_registry_has_class('_RbB1GoodStiChild')

        # 1. Root table with DeferredIndex fails in _setup_relationships() before DeclarativeMeta.__init__
        tables_before = set(SQLModel.metadata.tables)
        with pytest.raises(NoInspectionAvailable):
            class _RbBadRootRel(
                SQLModelBase,
                UUIDTableBaseMixin,
                PolymorphicBaseMixin,
                table=True,
                table_args=(DeferredIndex('ix_rb_b1_root', 'payload'),),
            ):
                __tablename__ = 'rb_b1_bad_root_rel'
                items: list[_NotATableDto] = Relationship(link_model=_NotATableDto)

        assert set(SQLModel.metadata.tables) == tables_before
        assert not _sa_registry_has_class('_RbBadRootRel')
        assert classes_with_custom_table_args == custom_after_good

        # 2. STI child fails in own_rels setup before registry.map_imperatively
        with pytest.raises(NoInspectionAvailable):
            class _RbB1BadStiRel(_RbB1StiRoot, AutoPolymorphicIdentityMixin, table=True):
                leaked_sti_init_col: Str64 = ''
                items: list[_NotATableDto] = Relationship(link_model=_NotATableDto)

        assert not _sa_registry_has_class('_RbB1BadStiRel')
        assert sti_subclasses_to_register == sti_after_good

        # 3. JTI child fails in _setup_relationships() before DeclarativeMeta.__init__
        class _RbB1JtiRoot(SQLModelBase, UUIDTableBaseMixin, PolymorphicBaseMixin, table=True):
            __tablename__ = 'rb_b1_jti_root'
            name: Str64

        created_tables.append(_RbB1JtiRoot.__table__)  # pyright: ignore[reportAttributeAccessIssue]
        assert _sa_registry_has_class('_RbB1JtiRoot')
        _RbB1JtiSubId = create_subclass_id_mixin('rb_b1_jti_root')
        with pytest.raises(NoInspectionAvailable):
            class _RbB1BadJtiRel(_RbB1JtiSubId, _RbB1JtiRoot, AutoPolymorphicIdentityMixin, table=True):
                __tablename__ = 'rb_b1_bad_jti_rel'
                leaked_jti_init_col: Str64 = ''
                items: list[_NotATableDto] = Relationship(link_model=_NotATableDto)

        assert not _sa_registry_has_class('_RbB1BadJtiRel')
        assert sti_subclasses_to_register == sti_after_good

        # 4. End-to-end Phase 1 registration: succeeds without RuntimeError, materializes valid
        #    entries, and adds neither failed subclass's column.
        register_sti_columns_for_all_subclasses()
        assert 'good_b1_col' in _RbB1StiRoot.__table__.c  # pyright: ignore[reportAttributeAccessIssue]
        assert any(ix.name == 'ix_rb_b1_good' for ix in _RbB1StiRoot.__table__.indexes)  # pyright: ignore[reportAttributeAccessIssue]
        assert 'leaked_sti_init_col' not in _RbB1StiRoot.__table__.c  # pyright: ignore[reportAttributeAccessIssue]
        assert 'leaked_jti_init_col' not in _RbB1JtiRoot.__table__.c  # pyright: ignore[reportAttributeAccessIssue]
    finally:
        sti_subclasses_to_register[:] = sti_before
        classes_with_custom_table_args[:] = custom_before
        for tbl in created_tables:
            SQLModel.metadata.remove(tbl)


def test_final_review_mapping_abstract_baseexc_and_rebuild_paths() -> None:
    """Cover SA mapping failures, abstract STI intermediate classes, BaseException, in-place queue identity, and model_rebuild()."""
    from abc import ABC

    from sqlalchemy import Index
    from sqlalchemy.exc import ConstraintColumnNotFoundError

    import sqlmodel_ext.base as base_mod
    import sqlmodel_ext.mixins.polymorphic as poly_mod

    class _CustomBaseExc(BaseException):
        pass

    sti_before = list(sti_subclasses_to_register)
    custom_before = list(classes_with_custom_table_args)
    opt_before = list(optional_dto_registry)
    tables_before = set(SQLModel.metadata.tables)
    try:
        assert base_mod.sti_subclasses_to_register is poly_mod.sti_subclasses_to_register
        assert base_mod.classes_with_custom_table_args is poly_mod.classes_with_custom_table_args

        class _RbFinRoot(
            SQLModelBase,
            UUIDTableBaseMixin,
            PolymorphicBaseMixin,
            table=True,
            table_args=(DeferredIndex('ix_rb_fin_good', 'good_mid_col'),),
        ):
            __tablename__ = 'rb_fin_sti_root'
            name: Str64

        # Valid abstract intermediate STI class + concrete grandchild
        class _RbFinAbstractMid(
            _RbFinRoot,
            AutoPolymorphicIdentityMixin,
            ABC,
            table=True,
            polymorphic_abstract=True,
        ):
            good_mid_col: Str64 = 'mid'

        class _RbFinGrandchild(_RbFinAbstractMid, AutoPolymorphicIdentityMixin, table=True):
            good_grand_col: Str64 = 'grand'

        # Valid STI child with a forward-referenced field resolved later via model_rebuild()
        class _RbFinForwardChild(_RbFinRoot, AutoPolymorphicIdentityMixin, table=True):
            forward_meta: '_RbFinForwardDto | None' = Field(default=None, sa_type=JSON)  # pyright: ignore[reportUndefinedVariable]

        class _RbFinForwardDto(SQLModelBase):
            tag: Str64

        assert _RbFinForwardChild.model_rebuild(_types_namespace={'_RbFinForwardDto': _RbFinForwardDto}) is True

        # Valid JTI root for JTI SQLAlchemy mapping failure test
        class _RbFinJtiRoot(SQLModelBase, UUIDTableBaseMixin, PolymorphicBaseMixin, table=True):
            __tablename__ = 'rb_fin_jti_root'
            name: Str64

        _RbFinJtiSubId = create_subclass_id_mixin('rb_fin_jti_root')

        sti_after_valid = list(sti_subclasses_to_register)
        custom_after_valid = list(classes_with_custom_table_args)
        assert _RbFinAbstractMid in sti_after_valid
        assert _RbFinGrandchild in sti_after_valid
        assert _RbFinForwardChild in sti_after_valid
        assert any(cls is _RbFinRoot for cls, _ in custom_after_valid)

        # 1. Root table failing INSIDE SQLAlchemy DeclarativeMeta.__init__ (invalid Index column)
        with pytest.raises(ConstraintColumnNotFoundError):
            class _RbFinBadRootSa(
                SQLModelBase,
                UUIDTableBaseMixin,
                PolymorphicBaseMixin,
                table=True,
                table_args=(
                    Index('ix_rb_fin_missing', 'nonexistent_col'),
                    DeferredIndex('ix_rb_fin_bad_root_def', 'name'),
                ),
            ):
                __tablename__ = 'rb_fin_bad_root_sa'
                name: Str64

        assert classes_with_custom_table_args == custom_after_valid
        assert base_mod.classes_with_custom_table_args is poly_mod.classes_with_custom_table_args

        # 2. STI child with BOTH AutoPolymorphicIdentityMixin and DeferredIndex failing INSIDE registry.map_imperatively
        with pytest.raises(TypeError, match='unhashable'):
            class _RbFinBadStiMap(
                _RbFinRoot,
                AutoPolymorphicIdentityMixin,
                table=True,
                polymorphic_identity=[],  # pyright: ignore[reportArgumentType]
                table_args=(DeferredIndex('ix_rb_fin_bad_sti_def', 'leaked_map_col'),),
            ):
                leaked_map_col: Str64 = ''

        assert sti_subclasses_to_register == sti_after_valid
        assert classes_with_custom_table_args == custom_after_valid
        assert base_mod.sti_subclasses_to_register is poly_mod.sti_subclasses_to_register
        assert base_mod.classes_with_custom_table_args is poly_mod.classes_with_custom_table_args

        # 3. JTI child with BOTH AutoPolymorphicIdentityMixin and DeferredIndex failing INSIDE DeclarativeMeta.__init__
        with pytest.raises(ConstraintColumnNotFoundError):
            class _RbFinBadJtiSa(
                _RbFinJtiSubId,
                _RbFinJtiRoot,
                AutoPolymorphicIdentityMixin,
                table=True,
                table_args=(
                    Index('ix_rb_fin_jti_missing', 'nonexistent_jti_col'),
                    DeferredIndex('ix_rb_fin_bad_jti_def', 'leaked_jti_map_col'),
                ),
            ):
                __tablename__ = 'rb_fin_bad_jti_sa'
                leaked_jti_map_col: Str64 = ''

        assert sti_subclasses_to_register == sti_after_valid
        assert classes_with_custom_table_args == custom_after_valid

        # 4. Abstract intermediate STI class failing in __new__ (union constraint) and in __init__ (map_imperatively)
        with pytest.raises(TypeError, match='attaches the constraint'):
            class _RbFinBadAbsNew(
                _RbFinRoot,
                AutoPolymorphicIdentityMixin,
                ABC,
                table=True,
                polymorphic_abstract=True,
                table_args=(DeferredIndex('ix_rb_fin_bad_abs_new', 'leaked_abs_new_col'),),
            ):
                leaked_abs_new_col: Annotated[bool | int, Field(ge=1)] = Field(sa_type=JSON)

        assert sti_subclasses_to_register == sti_after_valid
        assert classes_with_custom_table_args == custom_after_valid

        with pytest.raises(TypeError, match='unhashable'):
            class _RbFinBadAbsInit(
                _RbFinRoot,
                AutoPolymorphicIdentityMixin,
                ABC,
                table=True,
                polymorphic_abstract=True,
                polymorphic_identity=[],  # pyright: ignore[reportArgumentType]
                table_args=(DeferredIndex('ix_rb_fin_bad_abs_init', 'leaked_abs_init_col'),),
            ):
                leaked_abs_init_col: Str64 = ''

        assert sti_subclasses_to_register == sti_after_valid
        assert classes_with_custom_table_args == custom_after_valid

        # 5. BaseException (non-Exception) in __new__ via mixin __init_subclass__ after AutoPolymorphicIdentityMixin
        class _RaisingBaseExcMixin:
            def __init_subclass__(cls, **kwargs: Any) -> None:
                super().__init_subclass__(**kwargs)
                raise _CustomBaseExc('abort in __new__')

        with pytest.raises(_CustomBaseExc):
            class _RbFinBaseExcNew(_RaisingBaseExcMixin, _RbFinRoot, AutoPolymorphicIdentityMixin, table=True):
                leaked_baseexc_new_col: Str64 = ''

        assert sti_subclasses_to_register == sti_after_valid
        assert classes_with_custom_table_args == custom_after_valid

        # 6. BaseException (non-Exception) in __init__ (inside registry.map_imperatively hashing polymorphic_identity)
        class _AbortIdentity:
            def __hash__(self) -> int:
                raise _CustomBaseExc('abort in __init__')

        with pytest.raises(_CustomBaseExc):
            class _RbFinBaseExcInit(
                _RbFinRoot,
                AutoPolymorphicIdentityMixin,
                table=True,
                polymorphic_identity=_AbortIdentity(),  # pyright: ignore[reportArgumentType]
                table_args=(DeferredIndex('ix_rb_fin_baseexc_init', 'leaked_baseexc_init_col'),),
            ):
                leaked_baseexc_init_col: Str64 = ''

        assert sti_subclasses_to_register == sti_after_valid
        assert classes_with_custom_table_args == custom_after_valid

        # 7. Valid partial=True class still registers on optional_dto_registry
        class _RbFinPartialBase(SQLModelBase):
            title: Str64

        class _RbFinGoodPartial(_RbFinPartialBase, partial=True):
            pass

        assert _RbFinGoodPartial in optional_dto_registry

        # 8. End-to-end Phase 1 registration via polymorphic consumer
        register_sti_columns_for_all_subclasses()
        assert 'good_mid_col' in _RbFinRoot.__table__.c  # pyright: ignore[reportAttributeAccessIssue]
        assert 'good_grand_col' in _RbFinRoot.__table__.c  # pyright: ignore[reportAttributeAccessIssue]
        assert 'forward_meta' in _RbFinRoot.__table__.c  # pyright: ignore[reportAttributeAccessIssue]
        assert any(ix.name == 'ix_rb_fin_good' for ix in _RbFinRoot.__table__.indexes)  # pyright: ignore[reportAttributeAccessIssue]
        for leaked in (
            'leaked_map_col',
            'leaked_abs_new_col',
            'leaked_abs_init_col',
            'leaked_baseexc_new_col',
            'leaked_baseexc_init_col',
        ):
            assert leaked not in _RbFinRoot.__table__.c  # pyright: ignore[reportAttributeAccessIssue]
        assert 'leaked_jti_map_col' not in _RbFinJtiRoot.__table__.c  # pyright: ignore[reportAttributeAccessIssue]
    finally:
        sti_subclasses_to_register[:] = sti_before
        classes_with_custom_table_args[:] = custom_before
        optional_dto_registry[:] = opt_before
        for name in list(SQLModel.metadata.tables):
            if name not in tables_before:
                SQLModel.metadata.remove(SQLModel.metadata.tables[name])

