"""
Tests for construction-time rejection of value constraints attached to a union.

Covers P1-P10 of ``SQLModelBase.__pydantic_on_complete__`` and
``_union_level_constraints``, R1 fixes (B1/B3/B4/NB1), R2 fixes
(R2-B1..R2-B3/R2-NB1), and the pre-existing B2 STI queue regression marker.
"""
import sys
import types
import typing
from typing import Annotated, Literal, TypeVar, Union

import annotated_types as at
import pytest
from pydantic import (
    AfterValidator,
    BeforeValidator,
    Field as PydanticField,
    StringConstraints,
    ValidationError,
)
from sqlalchemy import BigInteger, JSON
from sqlmodel import Field, SQLModel

from sqlmodel_ext import (
    AutoPolymorphicIdentityMixin,
    DeferredIndex,
    ExtraIgnoreModelBase,
    HttpUrl,
    NonNegativeInt,
    NonNegativeWriteDecimal38_18,
    PolymorphicBaseMixin,
    SQLModelBase,
    SQLModelExtConfig,
    Str64,
    UUIDTableBaseMixin,
    Unset,
    create_subclass_id_mixin,
    query_dependency,
)
from sqlmodel_ext.base import classes_with_custom_table_args, optional_dto_registry
from sqlmodel_ext.mixins.polymorphic import _sti_subclasses_to_register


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


class _Cat(SQLModelBase):
    kind: Literal['cat'] = 'cat'
    lives: int = 9


class _Dog(SQLModelBase):
    kind: Literal['dog'] = 'dog'
    bark: bool = True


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


def test_table_sti_jti_rejection_and_clean_state() -> None:
    """P9: table, STI, JTI reject union constraints; plain table / CustomTableArg / partial leave no residuals."""
    def _snap() -> tuple[set[str], int, int, int]:
        return (
            set(SQLModel.metadata.tables.keys()),
            len(SQLModel._sa_registry.mappers),
            len(classes_with_custom_table_args),
            len(optional_dto_registry),
        )

    s0 = _snap()
    with pytest.raises(TypeError):
        class _BadPlainTable(SQLModelBase, UUIDTableBaseMixin, table=True):
            __tablename__ = 'uc_bad_plain_table'
            x: Annotated[bool | int, Field(ge=10)] = Field(sa_type=JSON)
    assert _snap() == s0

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

    class _BaseForPartial(SQLModelBase):
        name: Str64

    s_partial = _snap()
    with pytest.raises(TypeError):
        class _BadPartial(_BaseForPartial, partial=True):
            x: Annotated[bool | int, Field(ge=10)] = 10
    assert _snap() == s_partial

    # STI & JTI bad subclasses also raise TypeError and leave MetaData / mappers clean.
    class _UcStiRoot(SQLModelBase, UUIDTableBaseMixin, PolymorphicBaseMixin, table=True):
        __tablename__ = 'uc_sti_root'
        name: Str64

    class _UcJtiRoot(SQLModelBase, UUIDTableBaseMixin, PolymorphicBaseMixin, table=True):
        __tablename__ = 'uc_jti_root'
        name: Str64

    _UcJtiSubId = create_subclass_id_mixin('uc_jti_root')
    sti_queue_before = list(_sti_subclasses_to_register)
    try:
        s_poly = _snap()
        with pytest.raises(TypeError):
            class _BadStiChild(_UcStiRoot, AutoPolymorphicIdentityMixin, table=True):
                x: Annotated[bool | int, Field(ge=10)] = Field(sa_type=JSON)
        assert _snap() == s_poly

        with pytest.raises(TypeError):
            class _BadJtiChild(_UcJtiSubId, _UcJtiRoot, AutoPolymorphicIdentityMixin, table=True):
                __tablename__ = 'uc_bad_jti_child'
                x: Annotated[bool | int, Field(ge=10)] = Field(sa_type=JSON)
        assert _snap() == s_poly
    finally:
        _sti_subclasses_to_register[:] = sti_queue_before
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


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason=(
        'Pre-existing before this change: AutoPolymorphicIdentityMixin queues a failing '
        'subclass before __pydantic_on_complete__ (reproduced on baseline e6a91e5); '
        'fix deferred to user decision'
    ),
)
def test_b2_rejected_sti_jti_child_does_not_leak_into_sti_queue() -> None:
    """B2 (pre-existing): rejected STI subclass must not remain in _sti_subclasses_to_register."""
    class _UcB2Root(SQLModelBase, UUIDTableBaseMixin, PolymorphicBaseMixin, table=True):
        __tablename__ = 'uc_b2_sti_root'
        name: Str64

    queue_before = list(_sti_subclasses_to_register)
    try:
        with pytest.raises(TypeError):
            class _UcB2BadChild(_UcB2Root, AutoPolymorphicIdentityMixin, table=True):
                leaked_col: Annotated[bool | int, Field(ge=10)] = Field(sa_type=JSON)
        assert _sti_subclasses_to_register == queue_before
    finally:
        _sti_subclasses_to_register[:] = queue_before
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
