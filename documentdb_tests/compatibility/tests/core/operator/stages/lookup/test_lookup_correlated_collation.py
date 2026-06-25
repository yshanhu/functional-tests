"""Tests for collation interaction with correlated $lookup stage.

This file tests collation behavior in correlated lookup at multiple levels:
- Command-level collation (aggregate command collation parameter)
- Collection-level collation (default collection collation)
- Index-level collation (indexes created with collation)
- Collation propagation through nested lookups
- Precedence and inheritance rules

- Command collation has highest precedence
- Local (source) collection collation inherited when command collation omitted
- Foreign collection collation is ignored
- Local collection collation propagates through nested lookups (correlated, uncorrelated, standard)
- Index collation affects performance only, not comparison results
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pytest

from documentdb_tests.compatibility.tests.core.operator.stages.lookup.utils.lookup_common import (
    FOREIGN,
    LookupTestCase,
    build_correlated_lookup,
    build_lookup_command,
    setup_lookup,
)
from documentdb_tests.framework.assertions import assertResult
from documentdb_tests.framework.executor import execute_command
from documentdb_tests.framework.parametrize import pytest_params


@dataclass(frozen=True)
class CorrelatedLookupCollationTestCase(LookupTestCase):
    """Test case for correlated $lookup with command-level collation.

    Extends LookupTestCase with optional command collation.
    Inherits foreign_indexes field for index-level collation tests.
    """

    command_collation: dict[str, Any] | None = None


# =============================================================================
# Section A: Command-Level Collation
# =============================================================================

COMMAND_LEVEL_COLLATION_TESTS: list[CorrelatedLookupCollationTestCase] = [
    # A1: Basic case-insensitive matching (strength 1)
    CorrelatedLookupCollationTestCase(
        "command_strength1_case_insensitive",
        docs=[{"_id": 1, "name": "Apple"}],
        foreign_docs=[{"_id": 10, "item": "apple"}, {"_id": 11, "item": "APPLE"}],
        pipeline=build_correlated_lookup(
            let_vars={"localName": "$name"},
            sub_pipeline=[{"$match": {"$expr": {"$eq": ["$item", "$$localName"]}}}],
        ),
        command_collation={"locale": "en", "strength": 1},
        expected=[
            {
                "_id": 1,
                "name": "Apple",
                "joined": [{"_id": 10, "item": "apple"}, {"_id": 11, "item": "APPLE"}],
            }
        ],
        msg="Command collation strength 1 should match case-insensitively in correlated lookup",
    ),
    # A2: Case-sensitive matching (strength 3)
    CorrelatedLookupCollationTestCase(
        "command_strength3_case_sensitive",
        docs=[{"_id": 1, "name": "Apple"}],
        foreign_docs=[
            {"_id": 10, "item": "apple"},
            {"_id": 11, "item": "Apple"},
            {"_id": 12, "item": "APPLE"},
        ],
        pipeline=build_correlated_lookup(
            let_vars={"localName": "$name"},
            sub_pipeline=[{"$match": {"$expr": {"$eq": ["$item", "$$localName"]}}}],
        ),
        command_collation={"locale": "en", "strength": 3},
        expected=[{"_id": 1, "name": "Apple", "joined": [{"_id": 11, "item": "Apple"}]}],
        msg="Command collation strength 3 should match case-sensitively",
    ),
    # A3: Accent-sensitive but case-insensitive (strength 2)
    CorrelatedLookupCollationTestCase(
        "command_strength2_accent_sensitive",
        docs=[{"_id": 1, "name": "cafe"}],
        foreign_docs=[
            {"_id": 10, "item": "cafe"},
            {"_id": 11, "item": "Cafe"},
            {"_id": 12, "item": "café"},
        ],
        pipeline=build_correlated_lookup(
            let_vars={"localName": "$name"},
            sub_pipeline=[{"$match": {"$expr": {"$eq": ["$item", "$$localName"]}}}],
        ),
        command_collation={"locale": "en", "strength": 2},
        expected=[
            {
                "_id": 1,
                "name": "cafe",
                "joined": [{"_id": 10, "item": "cafe"}, {"_id": 11, "item": "Cafe"}],
            }
        ],
        msg="Command collation strength 2 should be case-insensitive but accent-sensitive",
    ),
    # A4: No command collation - binary comparison
    CorrelatedLookupCollationTestCase(
        "command_no_collation_binary",
        docs=[{"_id": 1, "name": "Apple"}],
        foreign_docs=[{"_id": 10, "item": "apple"}, {"_id": 11, "item": "Apple"}],
        pipeline=build_correlated_lookup(
            let_vars={"localName": "$name"},
            sub_pipeline=[{"$match": {"$expr": {"$eq": ["$item", "$$localName"]}}}],
        ),
        expected=[{"_id": 1, "name": "Apple", "joined": [{"_id": 11, "item": "Apple"}]}],
        msg="Without command collation, should use binary comparison (exact match only)",
    ),
    # A5: locale: "simple" for explicit binary comparison
    CorrelatedLookupCollationTestCase(
        "command_locale_simple_binary",
        docs=[{"_id": 1, "name": "Test"}],
        foreign_docs=[{"_id": 10, "item": "test"}, {"_id": 11, "item": "Test"}],
        pipeline=build_correlated_lookup(
            let_vars={"localName": "$name"},
            sub_pipeline=[{"$match": {"$expr": {"$eq": ["$item", "$$localName"]}}}],
        ),
        command_collation={"locale": "simple"},
        expected=[{"_id": 1, "name": "Test", "joined": [{"_id": 11, "item": "Test"}]}],
        msg="locale: 'simple' should force binary comparison",
    ),
    # A6: Multiple let variables with collation
    CorrelatedLookupCollationTestCase(
        "command_multiple_let_variables",
        docs=[{"_id": 1, "firstName": "John", "lastName": "DOE"}],
        foreign_docs=[
            {"_id": 10, "first": "john", "last": "doe"},
            {"_id": 11, "first": "Jane", "last": "Doe"},
        ],
        pipeline=build_correlated_lookup(
            let_vars={"localFirst": "$firstName", "localLast": "$lastName"},
            sub_pipeline=[
                {
                    "$match": {
                        "$expr": {
                            "$and": [
                                {"$eq": ["$first", "$$localFirst"]},
                                {"$eq": ["$last", "$$localLast"]},
                            ]
                        }
                    }
                }
            ],
        ),
        command_collation={"locale": "en", "strength": 1},
        expected=[
            {
                "_id": 1,
                "firstName": "John",
                "lastName": "DOE",
                "joined": [{"_id": 10, "first": "john", "last": "doe"}],
            }
        ],
        msg="Command collation should apply to all let variable comparisons",
    ),
    # A7: Collation in $project expressions
    CorrelatedLookupCollationTestCase(
        "command_collation_in_project",
        docs=[{"_id": 1, "filter": "test"}],
        foreign_docs=[{"_id": 10, "val": "Test"}, {"_id": 11, "val": "TEST"}],
        pipeline=build_correlated_lookup(
            let_vars={"filterVal": "$filter"},
            sub_pipeline=[{"$project": {"val": 1, "matches": {"$eq": ["$val", "$$filterVal"]}}}],
        ),
        command_collation={"locale": "en", "strength": 1},
        expected=[
            {
                "_id": 1,
                "filter": "test",
                "joined": [
                    {"_id": 10, "val": "Test", "matches": True},
                    {"_id": 11, "val": "TEST", "matches": True},
                ],
            }
        ],
        msg="Command collation should affect $expr comparisons in $project",
    ),
    # A8: Multiple stages in sub-pipeline
    CorrelatedLookupCollationTestCase(
        "command_collation_multi_stage_subpipeline",
        docs=[{"_id": 1, "name": "Apple"}],
        foreign_docs=[
            {"_id": 10, "item": "apple", "qty": 5},
            {"_id": 11, "item": "APPLE", "qty": 3},
            {"_id": 12, "item": "banana", "qty": 10},
        ],
        pipeline=build_correlated_lookup(
            let_vars={"localName": "$name"},
            sub_pipeline=[
                {"$match": {"$expr": {"$eq": ["$item", "$$localName"]}}},
                {
                    "$project": {
                        "item": 1,
                        "qty": 1,
                        "stillMatches": {"$eq": ["$item", "$$localName"]},
                    }
                },
            ],
        ),
        command_collation={"locale": "en", "strength": 1},
        expected=[
            {
                "_id": 1,
                "name": "Apple",
                "joined": [
                    {"_id": 10, "item": "apple", "qty": 5, "stillMatches": True},
                    {"_id": 11, "item": "APPLE", "qty": 3, "stillMatches": True},
                ],
            }
        ],
        msg="Command collation should apply uniformly to all stages in sub-pipeline",
    ),
]


# =============================================================================
# Section B: Collection-Level Collation
# =============================================================================


@dataclass(frozen=True)
class CorrelatedLookupCollectionCollationTestCase(LookupTestCase):
    """Test case for correlated $lookup with collection-level collation."""

    command_collation: dict[str, Any] | None = None
    local_collection_collation: dict[str, Any] | None = None
    foreign_collection_collation: dict[str, Any] | None = None


def setup_collections_with_collation(
    db: Any,
    fixture_collection: Any,
    test_case: CorrelatedLookupCollectionCollationTestCase,
) -> tuple[Any, str]:
    """Create local and foreign collections with collations, return (local_col, foreign_name)."""

    # Create local collection with collation
    if test_case.local_collection_collation:
        local_name = f"{fixture_collection.name}_local"
        db.command("create", local_name, collation=test_case.local_collection_collation)
        local_col = db[local_name]
    else:
        local_col = fixture_collection

    if test_case.docs:
        local_col.insert_many(test_case.docs)

    # Create foreign collection with collation
    foreign_name = f"{fixture_collection.name}_foreign"
    if test_case.foreign_collection_collation:
        db.command("create", foreign_name, collation=test_case.foreign_collection_collation)
    else:
        db.create_collection(foreign_name)

    if test_case.foreign_docs:
        db[foreign_name].insert_many(test_case.foreign_docs)

    return local_col, foreign_name


COLLECTION_LEVEL_COLLATION_TESTS: list[CorrelatedLookupCollectionCollationTestCase] = [
    # B1: Local collection collation inherited when command omitted
    CorrelatedLookupCollectionCollationTestCase(
        "collection_local_inherited_omitted",
        local_collection_collation={"locale": "en", "strength": 1},
        docs=[{"_id": 1, "name": "Apple"}],
        foreign_docs=[{"_id": 10, "item": "apple"}, {"_id": 11, "item": "APPLE"}],
        pipeline=build_correlated_lookup(
            let_vars={"localName": "$name"},
            sub_pipeline=[{"$match": {"$expr": {"$eq": ["$item", "$$localName"]}}}],
        ),
        expected=[
            {
                "_id": 1,
                "name": "Apple",
                "joined": [{"_id": 10, "item": "apple"}, {"_id": 11, "item": "APPLE"}],
            }
        ],
        msg="Should inherit collation from local collection when command collation omitted",
    ),
    # B2: Null command collation uses collection default
    CorrelatedLookupCollectionCollationTestCase(
        "collection_local_inherited_null",
        local_collection_collation={"locale": "en", "strength": 1},
        command_collation=None,
        docs=[{"_id": 1, "name": "Test"}],
        foreign_docs=[{"_id": 10, "item": "test"}, {"_id": 11, "item": "TEST"}],
        pipeline=build_correlated_lookup(
            let_vars={"localName": "$name"},
            sub_pipeline=[{"$match": {"$expr": {"$eq": ["$item", "$$localName"]}}}],
        ),
        expected=[
            {
                "_id": 1,
                "name": "Test",
                "joined": [{"_id": 10, "item": "test"}, {"_id": 11, "item": "TEST"}],
            }
        ],
        msg="Null command collation should use local collection default",
    ),
    # B3: Empty {} collation uses collection default
    CorrelatedLookupCollectionCollationTestCase(
        "collection_local_inherited_empty",
        local_collection_collation={"locale": "en", "strength": 1},
        command_collation={},
        docs=[{"_id": 1, "name": "Value"}],
        foreign_docs=[{"_id": 10, "item": "value"}, {"_id": 11, "item": "VALUE"}],
        pipeline=build_correlated_lookup(
            let_vars={"localName": "$name"},
            sub_pipeline=[{"$match": {"$expr": {"$eq": ["$item", "$$localName"]}}}],
        ),
        expected=[
            {
                "_id": 1,
                "name": "Value",
                "joined": [{"_id": 10, "item": "value"}, {"_id": 11, "item": "VALUE"}],
            }
        ],
        msg="Empty {} command collation should use local collection default",
    ),
    # B4: Command collation overrides collection default
    CorrelatedLookupCollectionCollationTestCase(
        "collection_command_overrides_local",
        local_collection_collation={"locale": "en", "strength": 1},
        command_collation={"locale": "en", "strength": 3},
        docs=[{"_id": 1, "name": "Apple"}],
        foreign_docs=[{"_id": 10, "item": "apple"}, {"_id": 11, "item": "Apple"}],
        pipeline=build_correlated_lookup(
            let_vars={"localName": "$name"},
            sub_pipeline=[{"$match": {"$expr": {"$eq": ["$item", "$$localName"]}}}],
        ),
        expected=[{"_id": 1, "name": "Apple", "joined": [{"_id": 11, "item": "Apple"}]}],
        msg="Command collation should override local collection default",
    ),
    # B5: locale: "simple" at command level overrides collection default
    CorrelatedLookupCollectionCollationTestCase(
        "collection_simple_overrides_local",
        local_collection_collation={"locale": "en", "strength": 1},
        command_collation={"locale": "simple"},
        docs=[{"_id": 1, "name": "Test"}],
        foreign_docs=[{"_id": 10, "item": "test"}, {"_id": 11, "item": "Test"}],
        pipeline=build_correlated_lookup(
            let_vars={"localName": "$name"},
            sub_pipeline=[{"$match": {"$expr": {"$eq": ["$item", "$$localName"]}}}],
        ),
        expected=[{"_id": 1, "name": "Test", "joined": [{"_id": 11, "item": "Test"}]}],
        msg="locale: 'simple' should override collection default for binary comparison",
    ),
    # B6: Foreign collection collation ignored
    CorrelatedLookupCollectionCollationTestCase(
        "collection_foreign_ignored",
        foreign_collection_collation={"locale": "en", "strength": 1},
        docs=[{"_id": 1, "name": "Apple"}],
        foreign_docs=[{"_id": 10, "item": "apple"}, {"_id": 11, "item": "APPLE"}],
        pipeline=build_correlated_lookup(
            let_vars={"localName": "$name"},
            sub_pipeline=[{"$match": {"$expr": {"$eq": ["$item", "$$localName"]}}}],
        ),
        expected=[{"_id": 1, "name": "Apple", "joined": []}],
        msg=(
            "Foreign collection collation should be ignored "
            "(binary comparison used since no collation provided in local collection)"
        ),
    ),
    # B7: Both collections have collation - local wins
    CorrelatedLookupCollectionCollationTestCase(
        "collection_both_local_wins",
        local_collection_collation={"locale": "en", "strength": 1},
        foreign_collection_collation={"locale": "en", "strength": 3},
        docs=[{"_id": 1, "name": "Apple"}],
        foreign_docs=[
            {"_id": 10, "item": "apple"},
            {"_id": 11, "item": "Apple"},
            {"_id": 12, "item": "APPLE"},
        ],
        pipeline=build_correlated_lookup(
            let_vars={"localName": "$name"},
            sub_pipeline=[{"$match": {"$expr": {"$eq": ["$item", "$$localName"]}}}],
        ),
        expected=[
            {
                "_id": 1,
                "name": "Apple",
                "joined": [
                    {"_id": 10, "item": "apple"},
                    {"_id": 11, "item": "Apple"},
                    {"_id": 12, "item": "APPLE"},
                ],
            }
        ],
        msg="When both have collation, local collection's collation should take precedence",
    ),
    # B8: No collection collation, no command collation - binary
    CorrelatedLookupCollectionCollationTestCase(
        "collection_none_binary",
        docs=[{"_id": 1, "name": "Test"}],
        foreign_docs=[{"_id": 10, "item": "test"}, {"_id": 11, "item": "Test"}],
        pipeline=build_correlated_lookup(
            let_vars={"localName": "$name"},
            sub_pipeline=[{"$match": {"$expr": {"$eq": ["$item", "$$localName"]}}}],
        ),
        expected=[{"_id": 1, "name": "Test", "joined": [{"_id": 11, "item": "Test"}]}],
        msg="With no collation at any level, should use binary comparison",
    ),
]


# =============================================================================
# Section C: Nested Lookups - Collation Propagation
# =============================================================================

NESTED_LOOKUP_COLLATION_TESTS: list[CorrelatedLookupCollationTestCase] = [
    # C1: Two-level correlated - collation propagates
    CorrelatedLookupCollationTestCase(
        "nested_two_level_correlated_propagates",
        docs=[{"_id": 1, "outerVal": "Test"}],
        foreign_docs=[{"_id": 10, "middleVal": "test"}],
        pipeline=[
            {
                "$lookup": {
                    "from": FOREIGN,
                    "let": {"outerVar": "$outerVal"},
                    "pipeline": [
                        {"$match": {"$expr": {"$eq": ["$middleVal", "$$outerVar"]}}},
                        {
                            "$lookup": {
                                "from": FOREIGN,
                                "let": {"innerVar": "$middleVal"},
                                "pipeline": [
                                    {"$match": {"$expr": {"$eq": ["$middleVal", "$$outerVar"]}}}
                                ],
                                "as": "inner",
                            }
                        },
                    ],
                    "as": "outer",
                }
            }
        ],
        command_collation={"locale": "en", "strength": 1},
        expected=[
            {
                "_id": 1,
                "outerVal": "Test",
                "outer": [
                    {"_id": 10, "middleVal": "test", "inner": [{"_id": 10, "middleVal": "test"}]}
                ],
            }
        ],
        msg=(
            "Command collation should propagate through "
            "two-level nested correlated lookup (self-join)"
        ),
    ),
    # C2: Three-level correlated - full propagation
    CorrelatedLookupCollationTestCase(
        "nested_three_level_correlated_propagates",
        docs=[{"_id": 1, "val": "Level1"}],
        foreign_docs=[{"_id": 10, "val": "level1"}, {"_id": 11, "val": "LEVEL1"}],
        pipeline=[
            {
                "$lookup": {
                    "from": FOREIGN,
                    "let": {"v1": "$val"},
                    "pipeline": [
                        {"$match": {"$expr": {"$eq": ["$val", "$$v1"]}}},
                        {
                            "$lookup": {
                                "from": FOREIGN,
                                "let": {"v2": "$val"},
                                "pipeline": [
                                    {
                                        "$lookup": {
                                            "from": FOREIGN,
                                            "let": {"v3": "$val"},
                                            "pipeline": [
                                                {"$match": {"$expr": {"$eq": ["$val", "$$v1"]}}}
                                            ],
                                            "as": "level3",
                                        }
                                    }
                                ],
                                "as": "level2",
                            }
                        },
                    ],
                    "as": "level1",
                }
            }
        ],
        command_collation={"locale": "en", "strength": 1},
        expected=[
            {
                "_id": 1,
                "val": "Level1",
                "level1": [
                    {
                        "_id": 10,
                        "val": "level1",
                        "level2": [
                            {
                                "_id": 10,
                                "val": "level1",
                                "level3": [
                                    {"_id": 10, "val": "level1"},
                                    {"_id": 11, "val": "LEVEL1"},
                                ],
                            },
                            {
                                "_id": 11,
                                "val": "LEVEL1",
                                "level3": [
                                    {"_id": 10, "val": "level1"},
                                    {"_id": 11, "val": "LEVEL1"},
                                ],
                            },
                        ],
                    },
                    {
                        "_id": 11,
                        "val": "LEVEL1",
                        "level2": [
                            {
                                "_id": 10,
                                "val": "level1",
                                "level3": [
                                    {"_id": 10, "val": "level1"},
                                    {"_id": 11, "val": "LEVEL1"},
                                ],
                            },
                            {
                                "_id": 11,
                                "val": "LEVEL1",
                                "level3": [
                                    {"_id": 10, "val": "level1"},
                                    {"_id": 11, "val": "LEVEL1"},
                                ],
                            },
                        ],
                    },
                ],
            }
        ],
        msg="Command collation should propagate through three-level nested correlated lookup",
    ),
    # C3: Uncorrelated nested lookup - collation still propagates
    CorrelatedLookupCollationTestCase(
        "nested_uncorrelated_collation_propagates",
        docs=[{"_id": 1, "val": "Outer"}],
        foreign_docs=[{"_id": 10, "name": "test"}, {"_id": 11, "name": "TEST"}],
        pipeline=[
            {
                "$lookup": {
                    "from": FOREIGN,
                    "let": {"outerVar": "$val"},
                    "pipeline": [
                        {
                            "$lookup": {
                                "from": FOREIGN,
                                "pipeline": [{"$match": {"name": "test"}}],
                                "as": "inner",
                            }
                        }
                    ],
                    "as": "outer",
                }
            }
        ],
        command_collation={"locale": "en", "strength": 1},
        expected=[
            {
                "_id": 1,
                "val": "Outer",
                "outer": [
                    {
                        "_id": 10,
                        "name": "test",
                        "inner": [{"_id": 10, "name": "test"}, {"_id": 11, "name": "TEST"}],
                    },
                    {
                        "_id": 11,
                        "name": "TEST",
                        "inner": [{"_id": 10, "name": "test"}, {"_id": 11, "name": "TEST"}],
                    },
                ],
            }
        ],
        msg="Command collation should propagate to uncorrelated nested lookup",
    ),
    # C4: Standard lookup nested in correlated - collation applies
    CorrelatedLookupCollationTestCase(
        "nested_standard_lookup_collation",
        docs=[{"_id": 1, "val": "outer"}],
        foreign_docs=[
            {"_id": 10, "linkId": "Apple"},
            {"_id": "apple", "name": "fruit1"},
            {"_id": "Apple", "name": "fruit2"},
            {"_id": "APPLE", "name": "fruit3"},
        ],
        pipeline=[
            {
                "$lookup": {
                    "from": FOREIGN,
                    "let": {"outerVar": "$val"},
                    "pipeline": [
                        {"$match": {"linkId": {"$exists": True}}},
                        {
                            "$lookup": {
                                "from": FOREIGN,
                                "localField": "linkId",
                                "foreignField": "_id",
                                "as": "linked",
                            }
                        },
                    ],
                    "as": "outer",
                }
            }
        ],
        command_collation={"locale": "en", "strength": 1},
        expected=[
            {
                "_id": 1,
                "val": "outer",
                "outer": [
                    {
                        "_id": 10,
                        "linkId": "Apple",
                        "linked": [
                            {"_id": "apple", "name": "fruit1"},
                            {"_id": "Apple", "name": "fruit2"},
                            {"_id": "APPLE", "name": "fruit3"},
                        ],
                    }
                ],
            }
        ],
        msg="Command collation should apply to standard lookup nested in correlated lookup",
    ),
    # C5: Multiple stages between nested lookups
    CorrelatedLookupCollationTestCase(
        "nested_with_stages_between",
        docs=[{"_id": 1, "val": "Test"}],
        foreign_docs=[{"_id": 10, "name": "test"}, {"_id": 11, "name": "TEST"}],
        pipeline=[
            {
                "$lookup": {
                    "from": FOREIGN,
                    "let": {"outerVar": "$val"},
                    "pipeline": [
                        {"$match": {"$expr": {"$eq": ["$name", "$$outerVar"]}}},
                        {"$project": {"name": 1, "matched": {"$eq": ["$name", "$$outerVar"]}}},
                        {
                            "$lookup": {
                                "from": FOREIGN,
                                "let": {"midVar": "$name"},
                                "pipeline": [{"$match": {"$expr": {"$eq": ["$name", "$$midVar"]}}}],
                                "as": "inner",
                            }
                        },
                    ],
                    "as": "outer",
                }
            }
        ],
        command_collation={"locale": "en", "strength": 1},
        expected=[
            {
                "_id": 1,
                "val": "Test",
                "outer": [
                    {
                        "_id": 10,
                        "name": "test",
                        "matched": True,
                        "inner": [{"_id": 10, "name": "test"}, {"_id": 11, "name": "TEST"}],
                    },
                    {
                        "_id": 11,
                        "name": "TEST",
                        "matched": True,
                        "inner": [{"_id": 10, "name": "test"}, {"_id": 11, "name": "TEST"}],
                    },
                ],
            }
        ],
        msg="Collation should apply uniformly across all stages including nested lookup",
    ),
    # C6: No collation - binary at all levels
    CorrelatedLookupCollationTestCase(
        "nested_no_collation_binary",
        docs=[{"_id": 1, "val": "Test"}],
        foreign_docs=[{"_id": 10, "name": "Test"}, {"_id": 11, "name": "test"}],
        pipeline=[
            {
                "$lookup": {
                    "from": FOREIGN,
                    "let": {"outerVar": "$val"},
                    "pipeline": [
                        {"$match": {"$expr": {"$eq": ["$name", "$$outerVar"]}}},
                        {
                            "$lookup": {
                                "from": FOREIGN,
                                "let": {"midVar": "$name"},
                                "pipeline": [
                                    {"$match": {"$expr": {"$eq": ["$name", "$$outerVar"]}}}
                                ],
                                "as": "inner",
                            }
                        },
                    ],
                    "as": "outer",
                }
            }
        ],
        expected=[
            {
                "_id": 1,
                "val": "Test",
                "outer": [{"_id": 10, "name": "Test", "inner": [{"_id": 10, "name": "Test"}]}],
            }
        ],
        msg="Without collation, binary comparison should apply at all nested levels",
    ),
]


# =============================================================================
# Section D: Index-Level Collation
# =============================================================================

INDEX_LEVEL_COLLATION_TESTS: list[CorrelatedLookupCollationTestCase] = [
    # D1: Collection collation (binary) vs index collation (strength 1) - collection wins
    # No command collation, local collection has no collation (binary), index has strength 1
    CorrelatedLookupCollationTestCase(
        "index_collection_overrides_index",
        docs=[{"_id": 1, "name": "Apple"}],
        foreign_docs=[
            {"_id": 10, "item": "apple"},
            {"_id": 11, "item": "Apple"},
            {"_id": 12, "item": "APPLE"},
        ],
        foreign_indexes=[
            {"key": {"item": 1}, "name": "item_s1", "collation": {"locale": "en", "strength": 1}}
        ],
        pipeline=build_correlated_lookup(
            let_vars={"localName": "$name"},
            sub_pipeline=[{"$match": {"$expr": {"$eq": ["$item", "$$localName"]}}}],
        ),
        command_collation=None,  # No command collation - test collection vs index
        expected=[{"_id": 1, "name": "Apple", "joined": [{"_id": 11, "item": "Apple"}]}],
        msg="Collection collation (binary) overrides index collation; only exact case match",
    ),
    # D2: Index with mismatched collation - command wins
    CorrelatedLookupCollationTestCase(
        "index_mismatched_command_wins",
        docs=[{"_id": 1, "name": "Apple"}],
        foreign_docs=[
            {"_id": 10, "item": "apple"},
            {"_id": 11, "item": "Apple"},
            {"_id": 12, "item": "APPLE"},
        ],
        foreign_indexes=[
            {"key": {"item": 1}, "name": "item_s1", "collation": {"locale": "en", "strength": 1}}
        ],
        pipeline=build_correlated_lookup(
            let_vars={"localName": "$name"},
            sub_pipeline=[{"$match": {"$expr": {"$eq": ["$item", "$$localName"]}}}],
        ),
        command_collation={"locale": "en", "strength": 3},
        expected=[{"_id": 1, "name": "Apple", "joined": [{"_id": 11, "item": "Apple"}]}],
        msg="Command collation should override index collation for comparison results",
    ),
]


# =============================================================================
# Section E: Edge Cases
# =============================================================================

EDGE_CASE_COLLATION_TESTS: list[CorrelatedLookupCollationTestCase] = [
    # E1: Null values with collation
    CorrelatedLookupCollationTestCase(
        "edge_null_values_with_collation",
        docs=[{"_id": 1, "name": None}, {"_id": 2, "name": "test"}],
        foreign_docs=[{"_id": 10, "item": None}, {"_id": 11, "item": "test"}],
        pipeline=build_correlated_lookup(
            let_vars={"localName": "$name"},
            sub_pipeline=[{"$match": {"$expr": {"$eq": ["$item", "$$localName"]}}}],
        ),
        command_collation={"locale": "en", "strength": 1},
        expected=[
            {"_id": 1, "name": None, "joined": [{"_id": 10, "item": None}]},
            {"_id": 2, "name": "test", "joined": [{"_id": 11, "item": "test"}]},
        ],
        msg="Null values should match correctly regardless of collation",
    ),
    # E2: Missing fields with collation
    CorrelatedLookupCollationTestCase(
        "edge_missing_fields_with_collation",
        docs=[{"_id": 1}, {"_id": 2, "name": "test"}],
        foreign_docs=[{"_id": 10}, {"_id": 11, "item": "test"}],
        pipeline=build_correlated_lookup(
            let_vars={"localName": "$name"},
            sub_pipeline=[{"$match": {"$expr": {"$eq": ["$item", "$$localName"]}}}],
        ),
        command_collation={"locale": "en", "strength": 1},
        expected=[
            {"_id": 1, "joined": [{"_id": 10}]},
            {"_id": 2, "name": "test", "joined": [{"_id": 11, "item": "test"}]},
        ],
        msg="Missing fields should match correctly regardless of collation",
    ),
    # E3: Empty strings with collation
    CorrelatedLookupCollationTestCase(
        "edge_empty_strings_with_collation",
        docs=[{"_id": 1, "name": ""}],
        foreign_docs=[{"_id": 10, "item": ""}, {"_id": 11, "item": "test"}],
        pipeline=build_correlated_lookup(
            let_vars={"localName": "$name"},
            sub_pipeline=[{"$match": {"$expr": {"$eq": ["$item", "$$localName"]}}}],
        ),
        command_collation={"locale": "en", "strength": 1},
        expected=[{"_id": 1, "name": "", "joined": [{"_id": 10, "item": ""}]}],
        msg="Empty strings should match exactly regardless of collation",
    ),
    # E4: Array fields with collation
    CorrelatedLookupCollationTestCase(
        "edge_array_fields_with_collation",
        docs=[{"_id": 1, "names": ["Apple", "Banana"]}],
        foreign_docs=[{"_id": 10, "item": "apple"}, {"_id": 11, "item": "banana"}],
        pipeline=build_correlated_lookup(
            let_vars={"localNames": "$names"},
            sub_pipeline=[{"$match": {"$expr": {"$in": ["$item", "$$localNames"]}}}],
        ),
        command_collation={"locale": "en", "strength": 1},
        expected=[
            {
                "_id": 1,
                "names": ["Apple", "Banana"],
                "joined": [{"_id": 10, "item": "apple"}, {"_id": 11, "item": "banana"}],
            }
        ],
        msg="Array field comparisons should use collation with $in",
    ),
    # E5: Mixed types - string vs number
    CorrelatedLookupCollationTestCase(
        "edge_mixed_types_string_number",
        docs=[{"_id": 1, "val": "123"}],
        foreign_docs=[{"_id": 10, "item": 123}, {"_id": 11, "item": "123"}],
        pipeline=build_correlated_lookup(
            let_vars={"localVal": "$val"},
            sub_pipeline=[{"$match": {"$expr": {"$eq": ["$item", "$$localVal"]}}}],
        ),
        command_collation={"locale": "en", "strength": 1},
        expected=[{"_id": 1, "val": "123", "joined": [{"_id": 11, "item": "123"}]}],
        msg="Mixed type comparison should match by type, collation doesn't affect cross-type",
    ),
    # E6: Whitespace differences with collation
    CorrelatedLookupCollationTestCase(
        "edge_whitespace_with_collation",
        docs=[{"_id": 1, "name": "test"}],
        foreign_docs=[
            {"_id": 10, "item": "test"},
            {"_id": 11, "item": " test"},
            {"_id": 12, "item": "test "},
        ],
        pipeline=build_correlated_lookup(
            let_vars={"localName": "$name"},
            sub_pipeline=[{"$match": {"$expr": {"$eq": ["$item", "$$localName"]}}}],
        ),
        command_collation={"locale": "en", "strength": 1},
        expected=[{"_id": 1, "name": "test", "joined": [{"_id": 10, "item": "test"}]}],
        msg="Whitespace should be significant even with case-insensitive collation",
    ),
    # E7: Special characters with collation
    CorrelatedLookupCollationTestCase(
        "edge_special_chars_with_collation",
        docs=[{"_id": 1, "name": "test@123"}],
        foreign_docs=[{"_id": 10, "item": "test@123"}, {"_id": 11, "item": "TEST@123"}],
        pipeline=build_correlated_lookup(
            let_vars={"localName": "$name"},
            sub_pipeline=[{"$match": {"$expr": {"$eq": ["$item", "$$localName"]}}}],
        ),
        command_collation={"locale": "en", "strength": 1},
        expected=[
            {
                "_id": 1,
                "name": "test@123",
                "joined": [{"_id": 10, "item": "test@123"}, {"_id": 11, "item": "TEST@123"}],
            }
        ],
        msg="Special characters should not prevent case-insensitive matching",
    ),
    # E8: Unicode characters with collation
    CorrelatedLookupCollationTestCase(
        "edge_unicode_with_collation",
        docs=[{"_id": 1, "name": "café"}],
        foreign_docs=[{"_id": 10, "item": "café"}, {"_id": 11, "item": "cafe"}],
        pipeline=build_correlated_lookup(
            let_vars={"localName": "$name"},
            sub_pipeline=[{"$match": {"$expr": {"$eq": ["$item", "$$localName"]}}}],
        ),
        command_collation={"locale": "en", "strength": 2},
        expected=[{"_id": 1, "name": "café", "joined": [{"_id": 10, "item": "café"}]}],
        msg="Strength 2 should distinguish accented characters",
    ),
]


# Manual test for nested lookup with different collections
@pytest.mark.aggregate
def test_lookup_correlated_collation_nested_different_collections(database_client, collection):
    """Test source collection's collation applies to ALL nested lookups (no command collation).

    Creates three collections with DIFFERENT collations (strength 3, 2, 1) and runs
    aggregate WITHOUT command collation to see the SOURCE collection's collation
    is inherited by the entire pipeline, including all nested lookups.
    """
    from documentdb_tests.framework.assertions import assertSuccess
    from documentdb_tests.framework.utils import execute_command

    # Setup three collections
    local_name = f"{collection.name}_local"
    middle_name = f"{collection.name}_middle"
    inner_name = f"{collection.name}_inner"

    database_client.command(
        "create", local_name, collation={"locale": "en", "strength": 3}
    )  # Case + accent sensitive
    database_client.command(
        "create", middle_name, collation={"locale": "en", "strength": 2}
    )  # Case-insensitive, accent sensitive
    database_client.command(
        "create", inner_name, collation={"locale": "en", "strength": 1}
    )  # Case + accent insensitive

    database_client[local_name].insert_one({"_id": 1, "val": "Level1"})
    database_client[middle_name].insert_many(
        [
            {"_id": 10, "val": "level1", "link": "Level2"},
            {"_id": 11, "val": "Level1", "link": "level2"},
        ]
    )
    database_client[inner_name].insert_many(
        [{"_id": 20, "val": "level2"}, {"_id": 21, "val": "LEVEL2"}]
    )

    pipeline = [
        {
            "$lookup": {
                "from": middle_name,
                "let": {"outerVal": "$val"},
                "pipeline": [
                    {"$match": {"$expr": {"$eq": ["$val", "$$outerVal"]}}},
                    {
                        "$lookup": {
                            "from": inner_name,
                            "let": {"middleLink": "$link"},
                            "pipeline": [{"$match": {"$expr": {"$eq": ["$val", "$$middleLink"]}}}],
                            "as": "innerDocs",
                        }
                    },
                ],
                "as": "middleDocs",
            }
        }
    ]

    result = execute_command(
        collection, {"aggregate": local_name, "pipeline": pipeline, "cursor": {}}
    )

    # Expected result: Local's collation (strength 3 = case-sensitive) used at ALL levels
    expected = [
        {
            "_id": 1,
            "val": "Level1",
            "middleDocs": [
                {
                    "_id": 11,
                    "val": "Level1",
                    "link": "level2",
                    "innerDocs": [{"_id": 20, "val": "level2"}],
                }
            ],
        }
    ]

    assertSuccess(result, expected)

    # Cleanup
    database_client.drop_collection(local_name)
    database_client.drop_collection(middle_name)
    database_client.drop_collection(inner_name)


# =============================================================================
# Test Runners
# =============================================================================

ALL_COMMAND_LEVEL_TESTS = (
    COMMAND_LEVEL_COLLATION_TESTS
    + NESTED_LOOKUP_COLLATION_TESTS
    + INDEX_LEVEL_COLLATION_TESTS
    + EDGE_CASE_COLLATION_TESTS
)


@pytest.mark.aggregate
@pytest.mark.parametrize("test_case", pytest_params(ALL_COMMAND_LEVEL_TESTS))
def test_lookup_correlated_collation_command(
    collection, test_case: CorrelatedLookupCollationTestCase
):
    """Test command-level collation in correlated $lookup."""
    with setup_lookup(collection, test_case) as foreign_name:
        command = build_lookup_command(collection, test_case, foreign_name)
        if test_case.command_collation is not None:
            command["collation"] = test_case.command_collation
        result = execute_command(collection, command)
        assertResult(
            result,
            expected=test_case.expected,
            error_code=test_case.error_code,
            msg=test_case.msg,
        )


@pytest.mark.aggregate
@pytest.mark.parametrize("test_case", pytest_params(COLLECTION_LEVEL_COLLATION_TESTS))
def test_lookup_correlated_collation_collection(
    database_client, collection, test_case: CorrelatedLookupCollectionCollationTestCase
):
    """Test collection-level collation in correlated $lookup."""
    local_col, foreign_name = setup_collections_with_collation(
        database_client, collection, test_case
    )

    command = build_lookup_command(local_col, test_case, foreign_name)
    if test_case.command_collation is not None:
        command["collation"] = test_case.command_collation

    result = execute_command(local_col, command)
    assertResult(
        result,
        expected=test_case.expected,
        error_code=test_case.error_code,
        msg=test_case.msg,
    )

    # Cleanup
    if test_case.local_collection_collation:
        database_client.drop_collection(local_col.name)
    database_client.drop_collection(foreign_name)
