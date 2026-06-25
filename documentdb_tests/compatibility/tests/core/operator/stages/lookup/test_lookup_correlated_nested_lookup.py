"""
Tests for $lookup aggregation stage: correlated lookup with nested $lookup stages.

This file tests nested $lookup within correlated lookup sub-pipelines. Focus areas:
- Correlated → Standard lookup (localField/foreignField)
- Correlated → Uncorrelated lookup (pipeline without let)
- Correlated → Correlated lookup (pipeline with let)
- Variable scoping across nesting levels
- Variable shadowing
- let variable forms (constants, field references, expressions) across levels
- Data type preservation through nesting
- Maximum nesting depth
- Complex scenarios (alternating types, empty intermediate results)
- Null/missing behavior through nesting
- Error cases

Only $match, $project, and nested $lookup are supported in correlated sub-pipelines.
"""

from datetime import datetime, timezone

import pytest
from bson import Decimal128, Int64, ObjectId, Timestamp

from documentdb_tests.compatibility.tests.core.operator.stages.lookup.utils.lookup_common import (
    FOREIGN,
    LookupTestCase,
    build_lookup_command,
    setup_lookup,
)
from documentdb_tests.framework.assertions import assertResult
from documentdb_tests.framework.error_codes import (
    BAD_VALUE_ERROR,
    LET_UNDEFINED_VARIABLE_ERROR,
    TYPE_MISMATCH_ERROR,
)
from documentdb_tests.framework.executor import execute_command
from documentdb_tests.framework.parametrize import pytest_params
from documentdb_tests.framework.test_constants import (
    DECIMAL128_MAX,
    DECIMAL128_MIN,
    DECIMAL128_NEGATIVE_ZERO,
    INT32_MAX,
    INT64_MAX,
)

# =============================================================================
# Section A: Correlated → Standard Lookup
# =============================================================================

CORRELATED_TO_STANDARD_TESTS: list[LookupTestCase] = [
    LookupTestCase(
        "corr_std_basic",
        docs=[{"_id": 1, "outerVal": "test"}],
        foreign_docs=[
            {"_id": 10, "linkId": 1},
            {"_id": 11, "linkId": 2},
            {"_id": 1, "data": "a"},
            {"_id": 2, "data": "b"},
        ],
        pipeline=[
            {
                "$lookup": {
                    "from": FOREIGN,
                    "let": {"outerVar": "$outerVal"},
                    "pipeline": [
                        {"$match": {"linkId": {"$exists": True}}},
                        {"$project": {"fromOuter": "$$outerVar", "linkId": 1}},
                        {
                            "$lookup": {
                                "from": FOREIGN,
                                "localField": "linkId",
                                "foreignField": "_id",
                                "as": "nested",
                            }
                        },
                    ],
                    "as": "joined",
                }
            }
        ],
        expected=[
            {
                "_id": 1,
                "outerVal": "test",
                "joined": [
                    {
                        "_id": 10,
                        "linkId": 1,
                        "fromOuter": "test",
                        "nested": [{"_id": 1, "data": "a"}],
                    },
                    {
                        "_id": 11,
                        "linkId": 2,
                        "fromOuter": "test",
                        "nested": [{"_id": 2, "data": "b"}],
                    },
                ],
            }
        ],
        msg="Outer correlated with inner standard lookup - outer var accessible before inner",
    ),
    LookupTestCase(
        "corr_std_with_match",
        docs=[{"_id": 1, "threshold": 5}],
        foreign_docs=[
            {"_id": 10, "linkId": 1, "score": 10},
            {"_id": 11, "linkId": 2, "score": 3},
            {"_id": 1, "data": "x"},
        ],
        pipeline=[
            {
                "$lookup": {
                    "from": FOREIGN,
                    "let": {"thresh": "$threshold"},
                    "pipeline": [
                        {"$match": {"$expr": {"$gt": ["$score", "$$thresh"]}}},
                        {
                            "$lookup": {
                                "from": FOREIGN,
                                "localField": "linkId",
                                "foreignField": "_id",
                                "as": "nested",
                            }
                        },
                    ],
                    "as": "joined",
                }
            }
        ],
        expected=[
            {
                "_id": 1,
                "threshold": 5,
                "joined": [
                    {"_id": 10, "linkId": 1, "score": 10, "nested": [{"_id": 1, "data": "x"}]}
                ],
            }
        ],
        msg="$match with outer variable then inner standard lookup",
    ),
    LookupTestCase(
        "corr_std_match_after_nested",
        docs=[{"_id": 1, "minNested": 0}],
        foreign_docs=[
            {"_id": 10, "linkId": 100},
            {"_id": 11, "linkId": 200},
            {"_id": 100, "val": 5},
            {"_id": 200, "val": 15},
        ],
        pipeline=[
            {
                "$lookup": {
                    "from": FOREIGN,
                    "let": {"min": "$minNested"},
                    "pipeline": [
                        {
                            "$lookup": {
                                "from": FOREIGN,
                                "localField": "linkId",
                                "foreignField": "_id",
                                "as": "nested",
                            }
                        },
                        {"$match": {"$expr": {"$gt": [{"$size": "$nested"}, "$$min"]}}},
                    ],
                    "as": "joined",
                }
            }
        ],
        expected=[
            {
                "_id": 1,
                "minNested": 0,
                "joined": [
                    {"_id": 10, "linkId": 100, "nested": [{"_id": 100, "val": 5}]},
                    {"_id": 11, "linkId": 200, "nested": [{"_id": 200, "val": 15}]},
                ],
            }
        ],
        msg="$match after inner standard lookup using outer variable",
    ),
    LookupTestCase(
        "corr_std_array_localfield_with_outer_var",
        docs=[{"_id": 1, "val": "outer"}],
        foreign_docs=[
            {"_id": 10, "ids": [1, 2, 3]},
            {"_id": 1, "name": "first"},
            {"_id": 2, "name": "second"},
        ],
        pipeline=[
            {
                "$lookup": {
                    "from": FOREIGN,
                    "let": {"outerVal": "$val"},
                    "pipeline": [
                        {"$match": {"ids": {"$exists": True}}},
                        {"$project": {"ids": 1, "outerVal": "$$outerVal"}},
                        {
                            "$lookup": {
                                "from": FOREIGN,
                                "localField": "ids",
                                "foreignField": "_id",
                                "as": "nested",
                            }
                        },
                    ],
                    "as": "joined",
                }
            }
        ],
        expected=[
            {
                "_id": 1,
                "val": "outer",
                "joined": [
                    {
                        "_id": 10,
                        "ids": [1, 2, 3],
                        "outerVal": "outer",
                        "nested": [{"_id": 1, "name": "first"}, {"_id": 2, "name": "second"}],
                    }
                ],
            }
        ],
        msg="Inner standard lookup with array localField - outer variable accessible",
    ),
    LookupTestCase(
        "corr_std_outer_var_in_project_after",
        docs=[{"_id": 1, "prefix": "OUTER"}],
        foreign_docs=[{"_id": 10, "linkId": 100}, {"_id": 100, "val": 5}],
        pipeline=[
            {
                "$lookup": {
                    "from": FOREIGN,
                    "let": {"pre": "$prefix"},
                    "pipeline": [
                        {"$match": {"linkId": {"$exists": True}}},
                        {
                            "$lookup": {
                                "from": FOREIGN,
                                "localField": "linkId",
                                "foreignField": "_id",
                                "as": "nested",
                            }
                        },
                        {"$project": {"prefix": "$$pre", "linkId": 1, "nested": 1}},
                    ],
                    "as": "joined",
                }
            }
        ],
        expected=[
            {
                "_id": 1,
                "prefix": "OUTER",
                "joined": [
                    {
                        "_id": 10,
                        "linkId": 100,
                        "prefix": "OUTER",
                        "nested": [{"_id": 100, "val": 5}],
                    }
                ],
            }
        ],
        msg="Outer variable accessible in $project after inner standard lookup",
    ),
]

# =============================================================================
# Section B: Correlated → Uncorrelated Lookup
# =============================================================================

CORRELATED_TO_UNCORRELATED_TESTS: list[LookupTestCase] = [
    LookupTestCase(
        "corr_uncorr_basic",
        docs=[{"_id": 1, "outerVal": "test"}],
        foreign_docs=[{"_id": 10, "val": "a"}, {"_id": 11, "val": "b"}],
        pipeline=[
            {
                "$lookup": {
                    "from": FOREIGN,
                    "let": {"outerVar": "$outerVal"},
                    "pipeline": [
                        {"$project": {"fromOuter": "$$outerVar", "val": 1}},
                        {
                            "$lookup": {
                                "from": FOREIGN,
                                "pipeline": [{"$match": {"val": "a"}}],
                                "as": "nested",
                            }
                        },
                    ],
                    "as": "joined",
                }
            }
        ],
        expected=[
            {
                "_id": 1,
                "outerVal": "test",
                "joined": [
                    {
                        "_id": 10,
                        "val": "a",
                        "fromOuter": "test",
                        "nested": [{"_id": 10, "val": "a"}],
                    },
                    {
                        "_id": 11,
                        "val": "b",
                        "fromOuter": "test",
                        "nested": [{"_id": 10, "val": "a"}],
                    },
                ],
            }
        ],
        msg="Outer var accessible before uncorrelated inner, same result for all outer docs",
    ),
    # LookupTestCase(
    #     "corr_uncorr_outer_var_accessible_in_inner",
    #     docs=[{"_id": 1, "val": "outer"}],
    #     foreign_docs=[{"_id": 10, "val": "inner"}],
    #     pipeline=[{
    #         "$lookup": {
    #             "from": FOREIGN,
    #             "let": {"outerVar": "$val"},
    #             "pipeline": [
    #                 {
    #                     "$lookup": {
    #                         "from": FOREIGN,
    #                         "pipeline": [
    #                             {
    #                                 "$project": {
    #                                     "val": 1,
    #                                     "outerVal": "$$outerVar",
    #                                     "hasOuter": {"$type": "$$outerVar"},
    #                                 }
    #                             }
    #                         ],
    #                         "as": "nested"
    #                     }
    #                 }
    #             ],
    #             "as": "joined"
    #         }
    #     }],
    #     expected=[{
    #         "_id": 1,
    #         "val": "outer",
    #         "joined": [{
    #             "_id": 10,
    #             "val": "inner",
    #             "nested": [{
    #                 "_id": 10,
    #                 "val": "inner",
    #                 "outerVal": "outer",
    #                 "hasOuter": "string"
    #             }]
    #         }]
    #     }],
    #     msg="Outer variable IS accessible inside uncorrelated inner pipeline",
    # ),
    LookupTestCase(
        "corr_uncorr_match_before_uncorr",
        docs=[{"_id": 1, "filter": "keep"}],
        foreign_docs=[
            {"_id": 10, "tag": "keep"},
            {"_id": 11, "tag": "drop"},
            {"_id": 20, "name": "result"},
        ],
        pipeline=[
            {
                "$lookup": {
                    "from": FOREIGN,
                    "let": {"filterVal": "$filter"},
                    "pipeline": [
                        {"$match": {"$expr": {"$eq": ["$tag", "$$filterVal"]}}},
                        {
                            "$lookup": {
                                "from": FOREIGN,
                                "pipeline": [{"$match": {"name": {"$exists": True}}}],
                                "as": "nested",
                            }
                        },
                    ],
                    "as": "joined",
                }
            }
        ],
        expected=[
            {
                "_id": 1,
                "filter": "keep",
                "joined": [{"_id": 10, "tag": "keep", "nested": [{"_id": 20, "name": "result"}]}],
            }
        ],
        msg="$match with outer var before uncorrelated inner",
    ),
    LookupTestCase(
        "corr_uncorr_project_after_uncorr",
        docs=[{"_id": 1, "label": "LABEL"}],
        foreign_docs=[{"_id": 10}, {"_id": 20, "name": "inner"}],
        pipeline=[
            {
                "$lookup": {
                    "from": FOREIGN,
                    "let": {"outerLabel": "$label"},
                    "pipeline": [
                        {
                            "$lookup": {
                                "from": FOREIGN,
                                "pipeline": [{"$match": {"name": {"$exists": True}}}],
                                "as": "nested",
                            }
                        },
                        {"$project": {"label": "$$outerLabel", "nested": 1}},
                    ],
                    "as": "joined",
                }
            }
        ],
        expected=[
            {
                "_id": 1,
                "label": "LABEL",
                "joined": [
                    {"_id": 10, "label": "LABEL", "nested": [{"_id": 20, "name": "inner"}]},
                    {"_id": 20, "label": "LABEL", "nested": [{"_id": 20, "name": "inner"}]},
                ],
            }
        ],
        msg="Outer variable accessible in $project after uncorrelated inner",
    ),
    LookupTestCase(
        "corr_uncorr_empty_uncorr_result",
        docs=[{"_id": 1, "val": "test"}],
        foreign_docs=[{"_id": 10}],
        pipeline=[
            {
                "$lookup": {
                    "from": FOREIGN,
                    "let": {"outerVal": "$val"},
                    "pipeline": [
                        {
                            "$lookup": {
                                "from": FOREIGN,
                                "pipeline": [{"$match": {"nonexistent": "value"}}],
                                "as": "nested",
                            }
                        },
                        {"$project": {"val": "$$outerVal", "nested": 1}},
                    ],
                    "as": "joined",
                }
            }
        ],
        expected=[{"_id": 1, "val": "test", "joined": [{"_id": 10, "val": "test", "nested": []}]}],
        msg="Uncorrelated inner with no matches returns empty array",
    ),
]


# =============================================================================
# Section C: Correlated → Correlated Lookup
# =============================================================================

CORRELATED_TO_CORRELATED_TESTS: list[LookupTestCase] = [
    # C1: Two-Level Correlated - Basic
    LookupTestCase(
        "corr_corr_two_level_basic",
        docs=[{"_id": 1, "outerVal": "outer"}],
        foreign_docs=[{"_id": 10, "middleVal": "middle"}],
        pipeline=[
            {
                "$lookup": {
                    "from": FOREIGN,
                    "let": {"outerVar": "$outerVal"},
                    "pipeline": [
                        {"$project": {"middleVal": 1}},
                        {
                            "$lookup": {
                                "from": FOREIGN,
                                "let": {"innerVar": "$middleVal"},
                                "pipeline": [
                                    {"$project": {"outer": "$$outerVar", "inner": "$$innerVar"}}
                                ],
                                "as": "nested",
                            }
                        },
                    ],
                    "as": "joined",
                }
            }
        ],
        expected=[
            {
                "_id": 1,
                "outerVal": "outer",
                "joined": [
                    {
                        "_id": 10,
                        "middleVal": "middle",
                        "nested": [{"_id": 10, "outer": "outer", "inner": "middle"}],
                    }
                ],
            }
        ],
        msg="Two-level correlated - inner pipeline accesses both outer and inner variables",
    ),
    LookupTestCase(
        "corr_corr_match_both_levels",
        docs=[{"_id": 1, "minVal": 5}],
        foreign_docs=[{"_id": 10, "score": 10}, {"_id": 11, "score": 3}],
        pipeline=[
            {
                "$lookup": {
                    "from": FOREIGN,
                    "let": {"min": "$minVal"},
                    "pipeline": [
                        {"$match": {"$expr": {"$gte": ["$score", "$$min"]}}},
                        {
                            "$lookup": {
                                "from": FOREIGN,
                                "let": {"max": {"$literal": 15}},
                                "pipeline": [{"$match": {"$expr": {"$lte": ["$score", "$$max"]}}}],
                                "as": "nested",
                            }
                        },
                    ],
                    "as": "joined",
                }
            }
        ],
        expected=[
            {
                "_id": 1,
                "minVal": 5,
                "joined": [
                    {
                        "_id": 10,
                        "score": 10,
                        "nested": [{"_id": 10, "score": 10}, {"_id": 11, "score": 3}],
                    }
                ],
            }
        ],
        msg="$match at both outer and inner levels with different variables",
    ),
    LookupTestCase(
        "corr_corr_match_using_both_vars",
        docs=[{"_id": 1, "outerMin": 5}],
        foreign_docs=[
            {"_id": 10, "middleMax": 15, "val": 8},
            {"_id": 11, "middleMax": 12, "val": 20},
        ],
        pipeline=[
            {
                "$lookup": {
                    "from": FOREIGN,
                    "let": {"min": "$outerMin"},
                    "pipeline": [
                        {
                            "$lookup": {
                                "from": FOREIGN,
                                "let": {"max": "$middleMax"},
                                "pipeline": [
                                    {
                                        "$match": {
                                            "$expr": {
                                                "$and": [
                                                    {"$gte": ["$val", "$$min"]},
                                                    {"$lte": ["$val", "$$max"]},
                                                ]
                                            }
                                        }
                                    }
                                ],
                                "as": "nested",
                            }
                        }
                    ],
                    "as": "joined",
                }
            }
        ],
        expected=[
            {
                "_id": 1,
                "outerMin": 5,
                "joined": [
                    {
                        "_id": 10,
                        "middleMax": 15,
                        "val": 8,
                        "nested": [{"_id": 10, "middleMax": 15, "val": 8}],
                    },
                    {
                        "_id": 11,
                        "middleMax": 12,
                        "val": 20,
                        "nested": [{"_id": 10, "middleMax": 15, "val": 8}],
                    },
                ],
            }
        ],
        msg="Inner $match uses both outer and inner variables",
    ),
    LookupTestCase(
        "corr_corr_project_using_both_vars",
        docs=[{"_id": 1, "a": 10}],
        foreign_docs=[{"_id": 10, "b": 5}],
        pipeline=[
            {
                "$lookup": {
                    "from": FOREIGN,
                    "let": {"outerA": "$a"},
                    "pipeline": [
                        {
                            "$lookup": {
                                "from": FOREIGN,
                                "let": {"innerB": "$b"},
                                "pipeline": [
                                    {
                                        "$project": {
                                            "sum": {"$add": ["$$outerA", "$$innerB"]},
                                            "product": {"$multiply": ["$$outerA", "$$innerB"]},
                                        }
                                    }
                                ],
                                "as": "nested",
                            }
                        }
                    ],
                    "as": "joined",
                }
            }
        ],
        expected=[
            {
                "_id": 1,
                "a": 10,
                "joined": [{"_id": 10, "b": 5, "nested": [{"_id": 10, "sum": 15, "product": 50}]}],
            }
        ],
        msg="Inner $project computes expressions using both outer and inner variables",
    ),
    LookupTestCase(
        "corr_corr_multiple_vars_each_level",
        docs=[{"_id": 1, "x": 1, "y": 2}],
        foreign_docs=[{"_id": 10, "a": 3, "b": 4}],
        pipeline=[
            {
                "$lookup": {
                    "from": FOREIGN,
                    "let": {"outerX": "$x", "outerY": "$y"},
                    "pipeline": [
                        {
                            "$lookup": {
                                "from": FOREIGN,
                                "let": {"innerA": "$a", "innerB": "$b"},
                                "pipeline": [
                                    {
                                        "$project": {
                                            "x": "$$outerX",
                                            "y": "$$outerY",
                                            "a": "$$innerA",
                                            "b": "$$innerB",
                                        }
                                    }
                                ],
                                "as": "nested",
                            }
                        }
                    ],
                    "as": "joined",
                }
            }
        ],
        expected=[
            {
                "_id": 1,
                "x": 1,
                "y": 2,
                "joined": [
                    {
                        "_id": 10,
                        "a": 3,
                        "b": 4,
                        "nested": [{"_id": 10, "x": 1, "y": 2, "a": 3, "b": 4}],
                    }
                ],
            }
        ],
        msg="Multiple variables at each level - all accessible at deepest level",
    ),
    # C2: Variable Shadowing
    LookupTestCase(
        "corr_corr_shadowing_same_name",
        docs=[{"_id": 1, "val": "outer"}],
        foreign_docs=[{"_id": 10, "val": "middle"}],
        pipeline=[
            {
                "$lookup": {
                    "from": FOREIGN,
                    "let": {"x": "$val"},
                    "pipeline": [
                        {
                            "$lookup": {
                                "from": FOREIGN,
                                "let": {"x": "$val"},
                                "pipeline": [{"$project": {"x": "$$x"}}],
                                "as": "nested",
                            }
                        }
                    ],
                    "as": "joined",
                }
            }
        ],
        expected=[
            {
                "_id": 1,
                "val": "outer",
                "joined": [{"_id": 10, "val": "middle", "nested": [{"_id": 10, "x": "middle"}]}],
            }
        ],
        msg="Inner let shadows outer let of same name",
    ),
    LookupTestCase(
        "corr_corr_shadowing_outer_still_before_inner",
        docs=[{"_id": 1, "val": "outer"}],
        foreign_docs=[{"_id": 10, "val": "middle"}],
        pipeline=[
            {
                "$lookup": {
                    "from": FOREIGN,
                    "let": {"x": "$val"},
                    "pipeline": [
                        {"$project": {"outerX": "$$x", "val": 1}},
                        {
                            "$lookup": {
                                "from": FOREIGN,
                                "let": {"x": "$val"},
                                "pipeline": [{"$project": {"innerX": "$$x"}}],
                                "as": "nested",
                            }
                        },
                    ],
                    "as": "joined",
                }
            }
        ],
        expected=[
            {
                "_id": 1,
                "val": "outer",
                "joined": [
                    {
                        "_id": 10,
                        "val": "middle",
                        "outerX": "outer",
                        "nested": [{"_id": 10, "innerX": "middle"}],
                    }
                ],
            }
        ],
        msg="Outer variable accessible before shadowing inner lookup",
    ),
    LookupTestCase(
        "corr_corr_partial_shadowing",
        docs=[{"_id": 1, "a": 1, "b": 2}],
        foreign_docs=[{"_id": 10, "a": 10}],
        pipeline=[
            {
                "$lookup": {
                    "from": FOREIGN,
                    "let": {"varA": "$a", "varB": "$b"},
                    "pipeline": [
                        {
                            "$lookup": {
                                "from": FOREIGN,
                                "let": {"varA": "$a"},
                                "pipeline": [{"$project": {"a": "$$varA", "b": "$$varB"}}],
                                "as": "nested",
                            }
                        }
                    ],
                    "as": "joined",
                }
            }
        ],
        expected=[
            {
                "_id": 1,
                "a": 1,
                "b": 2,
                "joined": [{"_id": 10, "a": 10, "nested": [{"_id": 10, "a": 10, "b": 2}]}],
            }
        ],
        msg="Inner let shadows only one outer variable, other remains accessible",
    ),
    # C3: Three-Level Correlated
    LookupTestCase(
        "corr_corr_three_level_basic",
        docs=[{"_id": 1, "l1": "level1"}],
        foreign_docs=[{"_id": 10, "l2": "level2"}],
        pipeline=[
            {
                "$lookup": {
                    "from": FOREIGN,
                    "let": {"v1": "$l1"},
                    "pipeline": [
                        {"$project": {"l2": 1}},
                        {
                            "$lookup": {
                                "from": FOREIGN,
                                "let": {"v2": "$l2"},
                                "pipeline": [
                                    {"$project": {"l2": 1}},
                                    {
                                        "$lookup": {
                                            "from": FOREIGN,
                                            "let": {"v3": "$l2"},
                                            "pipeline": [
                                                {
                                                    "$project": {
                                                        "lev1": "$$v1",
                                                        "lev2": "$$v2",
                                                        "lev3": "$$v3",
                                                    }
                                                }
                                            ],
                                            "as": "level3",
                                        }
                                    },
                                ],
                                "as": "level2",
                            }
                        },
                    ],
                    "as": "level1",
                }
            }
        ],
        expected=[
            {
                "_id": 1,
                "l1": "level1",
                "level1": [
                    {
                        "_id": 10,
                        "l2": "level2",
                        "level2": [
                            {
                                "_id": 10,
                                "l2": "level2",
                                "level3": [
                                    {
                                        "_id": 10,
                                        "lev1": "level1",
                                        "lev2": "level2",
                                        "lev3": "level2",
                                    }
                                ],
                            }
                        ],
                    }
                ],
            }
        ],
        msg="Three-level nesting - deepest level accesses all variables",
    ),
    LookupTestCase(
        "corr_corr_three_level_match_all",
        docs=[{"_id": 1, "min": 5}],
        foreign_docs=[{"_id": 10, "score": 10}, {"_id": 11, "score": 3}],
        pipeline=[
            {
                "$lookup": {
                    "from": FOREIGN,
                    "let": {"min": "$min"},
                    "pipeline": [
                        {"$match": {"$expr": {"$gte": ["$score", "$$min"]}}},
                        {
                            "$lookup": {
                                "from": FOREIGN,
                                "let": {"mid": {"$literal": 8}},
                                "pipeline": [
                                    {
                                        "$lookup": {
                                            "from": FOREIGN,
                                            "let": {"max": {"$literal": 15}},
                                            "pipeline": [
                                                {
                                                    "$match": {
                                                        "$expr": {
                                                            "$and": [
                                                                {"$gte": ["$score", "$$min"]},
                                                                {"$gte": ["$score", "$$mid"]},
                                                                {"$lte": ["$score", "$$max"]},
                                                            ]
                                                        }
                                                    }
                                                }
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
        expected=[
            {
                "_id": 1,
                "min": 5,
                "level1": [
                    {
                        "_id": 10,
                        "score": 10,
                        "level2": [
                            {"_id": 10, "score": 10, "level3": [{"_id": 10, "score": 10}]},
                            {"_id": 11, "score": 3, "level3": [{"_id": 10, "score": 10}]},
                        ],
                    }
                ],
            }
        ],
        msg="Three-level with $match using variables from all levels",
    ),
    LookupTestCase(
        "corr_corr_three_level_shadowing",
        docs=[{"_id": 1, "val": "L1"}],
        foreign_docs=[{"_id": 10, "val": "L2"}],
        pipeline=[
            {
                "$lookup": {
                    "from": FOREIGN,
                    "let": {"x": "$val"},
                    "pipeline": [
                        {
                            "$lookup": {
                                "from": FOREIGN,
                                "let": {"x": "$val"},
                                "pipeline": [
                                    {
                                        "$lookup": {
                                            "from": FOREIGN,
                                            "let": {"x": "$val"},
                                            "pipeline": [{"$project": {"x": "$$x"}}],
                                            "as": "level3",
                                        }
                                    }
                                ],
                                "as": "level2",
                            }
                        }
                    ],
                    "as": "level1",
                }
            }
        ],
        expected=[
            {
                "_id": 1,
                "val": "L1",
                "level1": [
                    {
                        "_id": 10,
                        "val": "L2",
                        "level2": [{"_id": 10, "val": "L2", "level3": [{"_id": 10, "x": "L2"}]}],
                    }
                ],
            }
        ],
        msg="Three-level with shadowing at each level - innermost sees closest definition",
    ),
]


# =============================================================================
# Section D: let Variable Forms Across Nesting
# =============================================================================

LET_FORMS_ACROSS_NESTING_TESTS: list[LookupTestCase] = [
    # D1: Constants Through Nesting
    LookupTestCase(
        "let_forms_constants_two_levels",
        docs=[{"_id": 1}],
        foreign_docs=[{"_id": 10}],
        pipeline=[
            {
                "$lookup": {
                    "from": FOREIGN,
                    "let": {"c1": 100, "c2": "outer"},
                    "pipeline": [
                        {
                            "$lookup": {
                                "from": FOREIGN,
                                "let": {"c3": 200, "c4": "inner"},
                                "pipeline": [
                                    {
                                        "$project": {
                                            "r1": "$$c1",
                                            "r2": "$$c2",
                                            "r3": "$$c3",
                                            "r4": "$$c4",
                                        }
                                    }
                                ],
                                "as": "nested",
                            }
                        }
                    ],
                    "as": "joined",
                }
            }
        ],
        expected=[
            {
                "_id": 1,
                "joined": [
                    {
                        "_id": 10,
                        "nested": [{"_id": 10, "r1": 100, "r2": "outer", "r3": 200, "r4": "inner"}],
                    }
                ],
            }
        ],
        msg="Constants from both levels accessible at deepest level",
    ),
    # D2: Field References Through Nesting
    LookupTestCase(
        "let_forms_field_refs_simple",
        docs=[{"_id": 1, "outerField": "outer"}],
        foreign_docs=[{"_id": 10, "middleField": "middle"}],
        pipeline=[
            {
                "$lookup": {
                    "from": FOREIGN,
                    "let": {"outerRef": "$outerField"},
                    "pipeline": [
                        {
                            "$lookup": {
                                "from": FOREIGN,
                                "let": {"innerRef": "$middleField"},
                                "pipeline": [
                                    {"$project": {"outer": "$$outerRef", "inner": "$$innerRef"}}
                                ],
                                "as": "nested",
                            }
                        }
                    ],
                    "as": "joined",
                }
            }
        ],
        expected=[
            {
                "_id": 1,
                "outerField": "outer",
                "joined": [
                    {
                        "_id": 10,
                        "middleField": "middle",
                        "nested": [{"_id": 10, "outer": "outer", "inner": "middle"}],
                    }
                ],
            }
        ],
        msg="Simple field references from both levels",
    ),
    LookupTestCase(
        "let_forms_nested_field_paths",
        docs=[{"_id": 1, "obj": {"nested": "outerVal"}}],
        foreign_docs=[{"_id": 10, "data": {"value": "middleVal"}}],
        pipeline=[
            {
                "$lookup": {
                    "from": FOREIGN,
                    "let": {"outerNested": "$obj.nested"},
                    "pipeline": [
                        {
                            "$lookup": {
                                "from": FOREIGN,
                                "let": {"innerNested": "$data.value"},
                                "pipeline": [
                                    {
                                        "$project": {
                                            "outer": "$$outerNested",
                                            "inner": "$$innerNested",
                                        }
                                    }
                                ],
                                "as": "nested",
                            }
                        }
                    ],
                    "as": "joined",
                }
            }
        ],
        expected=[
            {
                "_id": 1,
                "obj": {"nested": "outerVal"},
                "joined": [
                    {
                        "_id": 10,
                        "data": {"value": "middleVal"},
                        "nested": [{"_id": 10, "outer": "outerVal", "inner": "middleVal"}],
                    }
                ],
            }
        ],
        msg="Nested field paths at both levels",
    ),
    LookupTestCase(
        "let_forms_composite_array_fields",
        docs=[{"_id": 1, "items": [{"val": 1}, {"val": 2}]}],
        foreign_docs=[{"_id": 10, "records": [{"num": 10}, {"num": 20}]}],
        pipeline=[
            {
                "$lookup": {
                    "from": FOREIGN,
                    "let": {"outerVals": "$items.val"},
                    "pipeline": [
                        {
                            "$lookup": {
                                "from": FOREIGN,
                                "let": {"innerNums": "$records.num"},
                                "pipeline": [
                                    {"$project": {"outer": "$$outerVals", "inner": "$$innerNums"}}
                                ],
                                "as": "nested",
                            }
                        }
                    ],
                    "as": "joined",
                }
            }
        ],
        expected=[
            {
                "_id": 1,
                "items": [{"val": 1}, {"val": 2}],
                "joined": [
                    {
                        "_id": 10,
                        "records": [{"num": 10}, {"num": 20}],
                        "nested": [{"_id": 10, "outer": [1, 2], "inner": [10, 20]}],
                    }
                ],
            }
        ],
        msg="Composite array field references at both levels",
    ),
    # D3: Expressions Through Nesting
    LookupTestCase(
        "let_forms_expression_using_outer_var",
        docs=[{"_id": 1, "val": 10}],
        foreign_docs=[{"_id": 10}],
        pipeline=[
            {
                "$lookup": {
                    "from": FOREIGN,
                    "let": {"outerVal": "$val"},
                    "pipeline": [
                        {
                            "$lookup": {
                                "from": FOREIGN,
                                "let": {"doubled": {"$multiply": ["$$outerVal", 2]}},
                                "pipeline": [{"$project": {"result": "$$doubled"}}],
                                "as": "nested",
                            }
                        }
                    ],
                    "as": "joined",
                }
            }
        ],
        expected=[
            {"_id": 1, "val": 10, "joined": [{"_id": 10, "nested": [{"_id": 10, "result": 20}]}]}
        ],
        msg="Inner let expression uses outer let variable",
    ),
    LookupTestCase(
        "let_forms_expression_using_both_vars",
        docs=[{"_id": 1, "a": 5}],
        foreign_docs=[{"_id": 10, "b": 3}],
        pipeline=[
            {
                "$lookup": {
                    "from": FOREIGN,
                    "let": {"outerA": "$a"},
                    "pipeline": [
                        {
                            "$lookup": {
                                "from": FOREIGN,
                                "let": {"innerB": "$b", "sum": {"$add": ["$$outerA", "$b"]}},
                                "pipeline": [
                                    {"$project": {"sum": "$$sum", "a": "$$outerA", "b": "$$innerB"}}
                                ],
                                "as": "nested",
                            }
                        }
                    ],
                    "as": "joined",
                }
            }
        ],
        expected=[
            {
                "_id": 1,
                "a": 5,
                "joined": [{"_id": 10, "b": 3, "nested": [{"_id": 10, "sum": 8, "a": 5, "b": 3}]}],
            }
        ],
        msg="Inner let expression uses outer variable and current field",
    ),
    LookupTestCase(
        "let_forms_complex_expressions_nested",
        docs=[{"_id": 1, "x": 10}],
        foreign_docs=[{"_id": 10, "y": 5}],
        pipeline=[
            {
                "$lookup": {
                    "from": FOREIGN,
                    "let": {"outerX": "$x", "outerSquared": {"$multiply": ["$x", "$x"]}},
                    "pipeline": [
                        {
                            "$lookup": {
                                "from": FOREIGN,
                                "let": {
                                    "innerY": "$y",
                                    "combined": {"$add": ["$$outerSquared", "$y"]},
                                },
                                "pipeline": [
                                    {
                                        "$project": {
                                            "x": "$$outerX",
                                            "xSq": "$$outerSquared",
                                            "y": "$$innerY",
                                            "result": "$$combined",
                                        }
                                    }
                                ],
                                "as": "nested",
                            }
                        }
                    ],
                    "as": "joined",
                }
            }
        ],
        expected=[
            {
                "_id": 1,
                "x": 10,
                "joined": [
                    {
                        "_id": 10,
                        "y": 5,
                        "nested": [{"_id": 10, "x": 10, "xSq": 100, "y": 5, "result": 105}],
                    }
                ],
            }
        ],
        msg="Complex expressions at both levels",
    ),
    # D4: Mixed Forms at Each Level
    LookupTestCase(
        "let_forms_mixed_all_types",
        docs=[{"_id": 1, "field": "fromDoc", "num": 7}],
        foreign_docs=[{"_id": 10, "midField": "middle", "midNum": 3}],
        pipeline=[
            {
                "$lookup": {
                    "from": FOREIGN,
                    "let": {
                        "outerConst": "constant",
                        "outerField": "$field",
                        "outerExpr": {"$add": ["$num", 10]},
                    },
                    "pipeline": [
                        {
                            "$lookup": {
                                "from": FOREIGN,
                                "let": {
                                    "innerConst": 42,
                                    "innerField": "$midField",
                                    "innerExpr": {"$multiply": ["$$outerExpr", "$midNum"]},
                                },
                                "pipeline": [
                                    {
                                        "$project": {
                                            "oc": "$$outerConst",
                                            "of": "$$outerField",
                                            "oe": "$$outerExpr",
                                            "ic": "$$innerConst",
                                            "if": "$$innerField",
                                            "ie": "$$innerExpr",
                                        }
                                    }
                                ],
                                "as": "nested",
                            }
                        }
                    ],
                    "as": "joined",
                }
            }
        ],
        expected=[
            {
                "_id": 1,
                "field": "fromDoc",
                "num": 7,
                "joined": [
                    {
                        "_id": 10,
                        "midField": "middle",
                        "midNum": 3,
                        "nested": [
                            {
                                "_id": 10,
                                "oc": "constant",
                                "of": "fromDoc",
                                "oe": 17,
                                "ic": 42,
                                "if": "middle",
                                "ie": 51,
                            }
                        ],
                    }
                ],
            }
        ],
        msg="Mixed constant, field ref, and expression at each level - all accessible",
    ),
]


# =============================================================================
# Section E: Data Type Coverage Through Nesting
# =============================================================================

DATA_TYPE_PRESERVATION_TESTS: list[LookupTestCase] = [
    LookupTestCase(
        "types_numeric_preservation",
        docs=[{"_id": 1, "i32": 42, "i64": Int64(999), "dec": Decimal128("123.45")}],
        foreign_docs=[{"_id": 10}],
        pipeline=[
            {
                "$lookup": {
                    "from": FOREIGN,
                    "let": {"v1": "$i32", "v2": "$i64", "v3": "$dec"},
                    "pipeline": [
                        {
                            "$lookup": {
                                "from": FOREIGN,
                                "let": {},
                                "pipeline": [
                                    {
                                        "$project": {
                                            "t1": {"$type": "$$v1"},
                                            "t2": {"$type": "$$v2"},
                                            "t3": {"$type": "$$v3"},
                                            "v1": "$$v1",
                                            "v2": "$$v2",
                                            "v3": "$$v3",
                                        }
                                    }
                                ],
                                "as": "nested",
                            }
                        }
                    ],
                    "as": "joined",
                }
            }
        ],
        expected=[
            {
                "_id": 1,
                "i32": 42,
                "i64": Int64(999),
                "dec": Decimal128("123.45"),
                "joined": [
                    {
                        "_id": 10,
                        "nested": [
                            {
                                "_id": 10,
                                "t1": "int",
                                "t2": "long",
                                "t3": "decimal",
                                "v1": 42,
                                "v2": Int64(999),
                                "v3": Decimal128("123.45"),
                            }
                        ],
                    }
                ],
            }
        ],
        msg="Numeric types preserved through two nesting levels",
    ),
    LookupTestCase(
        "types_special_numeric_values",
        docs=[
            {
                "_id": 1,
                "nan": float("nan"),
                "inf": float("inf"),
                "negZero": DECIMAL128_NEGATIVE_ZERO,
            }
        ],
        foreign_docs=[{"_id": 10}],
        pipeline=[
            {
                "$lookup": {
                    "from": FOREIGN,
                    "let": {"vNan": "$nan", "vInf": "$inf", "vNegZero": "$negZero"},
                    "pipeline": [
                        {
                            "$lookup": {
                                "from": FOREIGN,
                                "let": {},
                                "pipeline": [
                                    {
                                        "$project": {
                                            "nan": "$$vNan",
                                            "inf": "$$vInf",
                                            "negZero": "$$vNegZero",
                                        }
                                    }
                                ],
                                "as": "nested",
                            }
                        }
                    ],
                    "as": "joined",
                }
            }
        ],
        expected=[
            {
                "_id": 1,
                "nan": pytest.approx(float("nan"), nan_ok=True),
                "inf": float("inf"),
                "negZero": DECIMAL128_NEGATIVE_ZERO,
                "joined": [
                    {
                        "_id": 10,
                        "nested": [
                            {
                                "_id": 10,
                                "nan": pytest.approx(float("nan"), nan_ok=True),
                                "inf": float("inf"),
                                "negZero": DECIMAL128_NEGATIVE_ZERO,
                            }
                        ],
                    }
                ],
            }
        ],
        msg="Special numeric values (NaN, Infinity, negative zero) preserved through nesting",
    ),
    LookupTestCase(
        "types_bson_special_types",
        docs=[
            {
                "_id": 1,
                "oid": ObjectId("507f1f77bcf86cd799439011"),
                "date": datetime(2024, 1, 15, tzinfo=timezone.utc),
                "ts": Timestamp(1234567890, 1),
            }
        ],
        foreign_docs=[{"_id": 10}],
        pipeline=[
            {
                "$lookup": {
                    "from": FOREIGN,
                    "let": {"vOid": "$oid", "vDate": "$date", "vTs": "$ts"},
                    "pipeline": [
                        {
                            "$lookup": {
                                "from": FOREIGN,
                                "let": {},
                                "pipeline": [
                                    {
                                        "$project": {
                                            "oid": "$$vOid",
                                            "date": "$$vDate",
                                            "ts": "$$vTs",
                                        }
                                    }
                                ],
                                "as": "nested",
                            }
                        }
                    ],
                    "as": "joined",
                }
            }
        ],
        expected=[
            {
                "_id": 1,
                "oid": ObjectId("507f1f77bcf86cd799439011"),
                "date": datetime(2024, 1, 15, tzinfo=timezone.utc),
                "ts": Timestamp(1234567890, 1),
                "joined": [
                    {
                        "_id": 10,
                        "nested": [
                            {
                                "_id": 10,
                                "oid": ObjectId("507f1f77bcf86cd799439011"),
                                "date": datetime(2024, 1, 15, tzinfo=timezone.utc),
                                "ts": Timestamp(1234567890, 1),
                            }
                        ],
                    }
                ],
            }
        ],
        msg="BSON special types (ObjectId, Date, Timestamp) preserved through nesting",
    ),
    LookupTestCase(
        "types_collection_types",
        docs=[{"_id": 1, "arr": [1, 2, 3], "obj": {"nested": "value"}}],
        foreign_docs=[{"_id": 10}],
        pipeline=[
            {
                "$lookup": {
                    "from": FOREIGN,
                    "let": {"vArr": "$arr", "vObj": "$obj"},
                    "pipeline": [
                        {
                            "$lookup": {
                                "from": FOREIGN,
                                "let": {},
                                "pipeline": [{"$project": {"arr": "$$vArr", "obj": "$$vObj"}}],
                                "as": "nested",
                            }
                        }
                    ],
                    "as": "joined",
                }
            }
        ],
        expected=[
            {
                "_id": 1,
                "arr": [1, 2, 3],
                "obj": {"nested": "value"},
                "joined": [
                    {
                        "_id": 10,
                        "nested": [{"_id": 10, "arr": [1, 2, 3], "obj": {"nested": "value"}}],
                    }
                ],
            }
        ],
        msg="Arrays and objects preserved through nesting",
    ),
    LookupTestCase(
        "types_boundary_values",
        docs=[
            {
                "_id": 1,
                "maxInt32": INT32_MAX,
                "maxInt64": INT64_MAX,
                "maxDec": DECIMAL128_MAX,
                "minDec": DECIMAL128_MIN,
            }
        ],
        foreign_docs=[{"_id": 10}],
        pipeline=[
            {
                "$lookup": {
                    "from": FOREIGN,
                    "let": {"v1": "$maxInt32", "v2": "$maxInt64", "v3": "$maxDec", "v4": "$minDec"},
                    "pipeline": [
                        {
                            "$lookup": {
                                "from": FOREIGN,
                                "let": {},
                                "pipeline": [
                                    {
                                        "$project": {
                                            "maxInt32": "$$v1",
                                            "maxInt64": "$$v2",
                                            "maxDec": "$$v3",
                                            "minDec": "$$v4",
                                        }
                                    }
                                ],
                                "as": "nested",
                            }
                        }
                    ],
                    "as": "joined",
                }
            }
        ],
        expected=[
            {
                "_id": 1,
                "maxInt32": INT32_MAX,
                "maxInt64": INT64_MAX,
                "maxDec": DECIMAL128_MAX,
                "minDec": DECIMAL128_MIN,
                "joined": [
                    {
                        "_id": 10,
                        "nested": [
                            {
                                "_id": 10,
                                "maxInt32": INT32_MAX,
                                "maxInt64": INT64_MAX,
                                "maxDec": DECIMAL128_MAX,
                                "minDec": DECIMAL128_MIN,
                            }
                        ],
                    }
                ],
            }
        ],
        msg="Boundary values preserved through nesting",
    ),
]


# =============================================================================
# Section F: Complex Scenarios
# =============================================================================

COMPLEX_SCENARIOS_TESTS: list[LookupTestCase] = [
    # LookupTestCase(
    #     "complex_alternating_corr_uncorr_corr",
    #     docs=[{"_id": 1, "v1": "L1"}],
    #     foreign_docs=[{"_id": 10, "v2": "L2"}],
    #     pipeline=[{
    #         "$lookup": {
    #             "from": FOREIGN,
    #             "let": {"var1": "$v1"},
    #             "pipeline": [
    #                 {
    #                     "$lookup": {
    #                         "from": FOREIGN,
    #                         "pipeline": [
    #                             {
    #                                 "$lookup": {
    #                                     "from": FOREIGN,
    #                                     "let": {"var3": "$v2"},
    #                                     "pipeline": [
    #                                         {"$project": {
    #                                             "var1": "$$var1",
    #                                             "var3": "$$var3"
    #                                         }}
    #                                     ],
    #                                     "as": "level3"
    #                                 }
    #                             }
    #                         ],
    #                         "as": "level2"
    #                     }
    #                 }
    #             ],
    #             "as": "level1"
    #         }
    #     }],
    #     expected=[{
    #         "_id": 1,
    #         "v1": "L1",
    #         "level1": [{
    #             "_id": 10,
    #             "v2": "L2",
    #             "level2": [{
    #                 "_id": 10,
    #                 "v2": "L2",
    #                 "level3": [{
    #                     "_id": 10,
    #                     "var1": "L1",
    #                     "var3": "L2"
    #                 }]
    #             }]
    #         }]
    #     }],
    #     msg=(
    #         "Nested lookup without explicit let still accesses outer variables - "
    #         "variable scope maintained across all levels"
    #     ),
    # ),
    LookupTestCase(
        "complex_empty_intermediate_result",
        docs=[{"_id": 1, "val": "test"}],
        foreign_docs=[{"_id": 10, "val": "nomatch"}],
        pipeline=[
            {
                "$lookup": {
                    "from": FOREIGN,
                    "let": {"outerVar": "$val"},
                    "pipeline": [
                        {"$match": {"$expr": {"$eq": ["$val", "$$outerVar"]}}},
                        {
                            "$lookup": {
                                "from": FOREIGN,
                                "let": {"innerVar": "$val"},
                                "pipeline": [{"$project": {"inner": "$$innerVar"}}],
                                "as": "nested",
                            }
                        },
                    ],
                    "as": "joined",
                }
            }
        ],
        expected=[{"_id": 1, "val": "test", "joined": []}],
        msg="Empty intermediate result - inner lookup not executed",
    ),
    LookupTestCase(
        "complex_multiple_nested_siblings",
        docs=[{"_id": 1, "x": 10}],
        foreign_docs=[{"_id": 10, "a": 1}, {"_id": 11, "b": 2}],
        pipeline=[
            {
                "$lookup": {
                    "from": FOREIGN,
                    "let": {"outerX": "$x"},
                    "pipeline": [
                        {
                            "$lookup": {
                                "from": FOREIGN,
                                "let": {"inner1": "$a"},
                                "pipeline": [
                                    {"$project": {"outer": "$$outerX", "inner": "$$inner1"}}
                                ],
                                "as": "nested1",
                            }
                        },
                        {
                            "$lookup": {
                                "from": FOREIGN,
                                "let": {"inner2": "$b"},
                                "pipeline": [
                                    {"$project": {"outer": "$$outerX", "inner": "$$inner2"}}
                                ],
                                "as": "nested2",
                            }
                        },
                    ],
                    "as": "joined",
                }
            }
        ],
        expected=[
            {
                "_id": 1,
                "x": 10,
                "joined": [
                    {
                        "_id": 10,
                        "a": 1,
                        "nested1": [
                            {"_id": 10, "outer": 10, "inner": 1},
                            {"_id": 11, "outer": 10, "inner": 1},
                        ],
                        "nested2": [{"_id": 10, "outer": 10}, {"_id": 11, "outer": 10}],
                    },
                    {
                        "_id": 11,
                        "b": 2,
                        "nested1": [{"_id": 10, "outer": 10}, {"_id": 11, "outer": 10}],
                        "nested2": [
                            {"_id": 10, "outer": 10, "inner": 2},
                            {"_id": 11, "outer": 10, "inner": 2},
                        ],
                    },
                ],
            }
        ],
        msg="Multiple nested lookups at same level - both have own let variables",
    ),
    LookupTestCase(
        "complex_self_join_nested",
        docs=[{"_id": 1, "managerId": 10}],
        foreign_docs=[
            {"_id": 10, "managerId": 20, "name": "Manager"},
            {"_id": 20, "name": "Director"},
        ],
        pipeline=[
            {
                "$lookup": {
                    "from": FOREIGN,
                    "let": {"mgr": "$managerId"},
                    "pipeline": [
                        {"$match": {"$expr": {"$eq": ["$_id", "$$mgr"]}}},
                        {
                            "$lookup": {
                                "from": FOREIGN,
                                "let": {"mgr2": "$managerId"},
                                "pipeline": [{"$match": {"$expr": {"$eq": ["$_id", "$$mgr2"]}}}],
                                "as": "manager",
                            }
                        },
                    ],
                    "as": "employee",
                }
            }
        ],
        expected=[
            {
                "_id": 1,
                "managerId": 10,
                "employee": [
                    {
                        "_id": 10,
                        "managerId": 20,
                        "name": "Manager",
                        "manager": [{"_id": 20, "name": "Director"}],
                    }
                ],
            }
        ],
        msg="Self-join with nested lookup using outer variable for filtering",
    ),
]

# =============================================================================
# Section G: Null/Missing Through Nesting
# =============================================================================

NULL_MISSING_NESTING_TESTS: list[LookupTestCase] = [
    LookupTestCase(
        "null_missing_null_propagation",
        docs=[{"_id": 1, "val": None}],
        foreign_docs=[{"_id": 10}],
        pipeline=[
            {
                "$lookup": {
                    "from": FOREIGN,
                    "let": {"nullVar": "$val"},
                    "pipeline": [
                        {
                            "$lookup": {
                                "from": FOREIGN,
                                "let": {},
                                "pipeline": [
                                    {
                                        "$project": {
                                            "result": "$$nullVar",
                                            "type": {"$type": "$$nullVar"},
                                        }
                                    }
                                ],
                                "as": "nested",
                            }
                        }
                    ],
                    "as": "joined",
                }
            }
        ],
        expected=[
            {
                "_id": 1,
                "val": None,
                "joined": [{"_id": 10, "nested": [{"_id": 10, "result": None, "type": "null"}]}],
            }
        ],
        msg="Null variable propagates through nesting levels",
    ),
    # LookupTestCase(
    #     "null_missing_missing_field",
    #     docs=[{"_id": 1}],
    #     foreign_docs=[{"_id": 10}],
    #     pipeline=[{
    #         "$lookup": {
    #             "from": FOREIGN,
    #             "let": {"missingVar": "$nonexistent"},
    #             "pipeline": [
    #                 {
    #                     "$lookup": {
    #                         "from": FOREIGN,
    #                         "let": {},
    #                         "pipeline": [
    #                             {"$project": {
    #                                 "result": "$$missingVar",
    #                                 "type": {"$type": "$$missingVar"}
    #                             }}
    #                         ],
    #                         "as": "nested"
    #                     }
    #                 }
    #             ],
    #             "as": "joined"
    #         }
    #     }],
    #     expected=[{
    #         "_id": 1,
    #         "joined": [{
    #             "_id": 10,
    #             "nested": [{"_id": 10, "type": "missing"}]
    #         }]
    #     }],
    #     msg="Missing field bound to variable - missing type propagates",
    # ),
    # LookupTestCase(
    #     "null_missing_null_path_traversal",
    #     docs=[{"_id": 1, "obj": None}],
    #     foreign_docs=[{"_id": 10}],
    #     pipeline=[{
    #         "$lookup": {
    #             "from": FOREIGN,
    #             "let": {"nullPath": "$obj.field"},
    #             "pipeline": [
    #                 {
    #                     "$lookup": {
    #                         "from": FOREIGN,
    #                         "let": {},
    #                         "pipeline": [
    #                             {"$project": {
    #                                 "result": "$$nullPath",
    #                                 "type": {"$type": "$$nullPath"}
    #                             }}
    #                         ],
    #                         "as": "nested"
    #                     }
    #                 }
    #             ],
    #             "as": "joined"
    #         }
    #     }],
    #     expected=[{
    #         "_id": 1,
    #         "obj": None,
    #         "joined": [{
    #             "_id": 10,
    #             "nested": [{"_id": 10, "type": "missing"}]
    #         }]
    #     }],
    #     msg="Path on null value returns missing, propagates through nesting",
    # ),
]

# =============================================================================
# Section H: Error Cases
# =============================================================================

NESTED_LOOKUP_ERROR_TESTS: list[LookupTestCase] = [
    LookupTestCase(
        "error_undefined_variable_nested",
        docs=[{"_id": 1}],
        foreign_docs=[{"_id": 10}],
        pipeline=[
            {
                "$lookup": {
                    "from": FOREIGN,
                    "let": {"outerVar": "$val"},
                    "pipeline": [
                        {
                            "$lookup": {
                                "from": FOREIGN,
                                "let": {},
                                "pipeline": [{"$project": {"result": "$$undefined"}}],
                                "as": "nested",
                            }
                        }
                    ],
                    "as": "joined",
                }
            }
        ],
        error_code=LET_UNDEFINED_VARIABLE_ERROR,
        msg="Undefined variable at nested level should error",
    ),
    LookupTestCase(
        "error_division_by_zero_in_nested_let",
        docs=[{"_id": 1, "val": 10}],
        foreign_docs=[{"_id": 10}],
        pipeline=[
            {
                "$lookup": {
                    "from": FOREIGN,
                    "let": {"outerVal": "$val"},
                    "pipeline": [
                        {
                            "$lookup": {
                                "from": FOREIGN,
                                "let": {"result": {"$divide": ["$$outerVal", 0]}},
                                "pipeline": [{"$project": {"result": "$$result"}}],
                                "as": "nested",
                            }
                        }
                    ],
                    "as": "joined",
                }
            }
        ],
        error_code=BAD_VALUE_ERROR,
        msg="Division by zero in nested let expression should error",
    ),
    LookupTestCase(
        "error_type_mismatch_in_nested_expr",
        docs=[{"_id": 1, "val": "string"}],
        foreign_docs=[{"_id": 10}],
        pipeline=[
            {
                "$lookup": {
                    "from": FOREIGN,
                    "let": {"outerVal": "$val"},
                    "pipeline": [
                        {
                            "$lookup": {
                                "from": FOREIGN,
                                "let": {"result": {"$add": ["$$outerVal", 10]}},
                                "pipeline": [{"$project": {"result": "$$result"}}],
                                "as": "nested",
                            }
                        }
                    ],
                    "as": "joined",
                }
            }
        ],
        error_code=TYPE_MISMATCH_ERROR,
        msg="Type error in nested let expression using outer variable",
    ),
]


# =============================================================================
# Aggregate All Tests
# =============================================================================

ALL_NESTED_LOOKUP_TESTS = (
    CORRELATED_TO_STANDARD_TESTS
    + CORRELATED_TO_UNCORRELATED_TESTS
    + CORRELATED_TO_CORRELATED_TESTS
    + LET_FORMS_ACROSS_NESTING_TESTS
    + DATA_TYPE_PRESERVATION_TESTS
    + COMPLEX_SCENARIOS_TESTS
    + NULL_MISSING_NESTING_TESTS
    + NESTED_LOOKUP_ERROR_TESTS
)


@pytest.mark.aggregate
@pytest.mark.parametrize("test_case", pytest_params(ALL_NESTED_LOOKUP_TESTS))
def test_lookup_correlated_nested_lookup(collection, test_case: LookupTestCase):
    """Test nested $lookup stages in correlated $lookup pipelines."""
    with setup_lookup(collection, test_case) as foreign_name:
        command = build_lookup_command(collection, test_case, foreign_name)
        result = execute_command(collection, command)
        assertResult(
            result,
            expected=test_case.expected,
            error_code=test_case.error_code,
            msg=test_case.msg,
        )
