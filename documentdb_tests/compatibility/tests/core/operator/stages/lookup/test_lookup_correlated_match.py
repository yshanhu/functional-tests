"""Tests for $match in correlated $lookup pipeline with let variables."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest
from bson import Binary, Decimal128, Int64, MaxKey, MinKey, ObjectId, Regex, Timestamp

from documentdb_tests.compatibility.tests.core.operator.stages.lookup.utils.lookup_common import (
    LookupTestCase,
    build_correlated_lookup,
    build_lookup_command,
    setup_lookup,
)
from documentdb_tests.framework.assertions import assertResult
from documentdb_tests.framework.error_codes import (
    BAD_VALUE_ERROR,
    FAILED_TO_PARSE_ERROR,
    LET_UNDEFINED_VARIABLE_ERROR,
)
from documentdb_tests.framework.executor import execute_command
from documentdb_tests.framework.parametrize import pytest_params
from documentdb_tests.framework.test_constants import (
    DECIMAL128_MAX,
    DECIMAL128_MIN,
    INT32_MAX,
    INT64_MAX,
)

# =============================================================================
# SECTION A: let Variable Value Forms - Constants (All BSON Types)
# =============================================================================

LET_CONSTANT_BSON_TYPES_TESTS: list[LookupTestCase] = [
    LookupTestCase(
        "let_constant_int32",
        docs=[{"_id": 1}],
        foreign_docs=[{"_id": 10, "val": 42}],
        pipeline=build_correlated_lookup(
            let_vars={"myVar": 42},
            sub_pipeline=[{"$match": {"$expr": {"$eq": ["$val", "$$myVar"]}}}],
        ),
        expected=[{"_id": 1, "joined": [{"_id": 10, "val": 42}]}],
        msg="let with int32 constant should match",
    ),
    LookupTestCase(
        "let_constant_int64",
        docs=[{"_id": 1}],
        foreign_docs=[{"_id": 10, "val": Int64(9223372036854775807)}],
        pipeline=build_correlated_lookup(
            let_vars={"myVar": Int64(9223372036854775807)},
            sub_pipeline=[{"$match": {"$expr": {"$eq": ["$val", "$$myVar"]}}}],
        ),
        expected=[{"_id": 1, "joined": [{"_id": 10, "val": Int64(9223372036854775807)}]}],
        msg="let with int64 constant should match",
    ),
    LookupTestCase(
        "let_constant_double",
        docs=[{"_id": 1}],
        foreign_docs=[{"_id": 10, "val": 3.14}],
        pipeline=build_correlated_lookup(
            let_vars={"myVar": 3.14},
            sub_pipeline=[{"$match": {"$expr": {"$eq": ["$val", "$$myVar"]}}}],
        ),
        expected=[{"_id": 1, "joined": [{"_id": 10, "val": 3.14}]}],
        msg="let with double constant should match",
    ),
    LookupTestCase(
        "let_constant_decimal128",
        docs=[{"_id": 1}],
        foreign_docs=[{"_id": 10, "val": Decimal128("123.456")}],
        pipeline=build_correlated_lookup(
            let_vars={"myVar": Decimal128("123.456")},
            sub_pipeline=[{"$match": {"$expr": {"$eq": ["$val", "$$myVar"]}}}],
        ),
        expected=[{"_id": 1, "joined": [{"_id": 10, "val": Decimal128("123.456")}]}],
        msg="let with decimal128 constant should match",
    ),
    LookupTestCase(
        "let_constant_string",
        docs=[{"_id": 1}],
        foreign_docs=[{"_id": 10, "val": "hello"}],
        pipeline=build_correlated_lookup(
            let_vars={"myVar": "hello"},
            sub_pipeline=[{"$match": {"$expr": {"$eq": ["$val", "$$myVar"]}}}],
        ),
        expected=[{"_id": 1, "joined": [{"_id": 10, "val": "hello"}]}],
        msg="let with string constant should match",
    ),
    LookupTestCase(
        "let_constant_bool_true",
        docs=[{"_id": 1}],
        foreign_docs=[{"_id": 10, "val": True}],
        pipeline=build_correlated_lookup(
            let_vars={"myVar": True},
            sub_pipeline=[{"$match": {"$expr": {"$eq": ["$val", "$$myVar"]}}}],
        ),
        expected=[{"_id": 1, "joined": [{"_id": 10, "val": True}]}],
        msg="let with bool true constant should match",
    ),
    LookupTestCase(
        "let_constant_bool_false",
        docs=[{"_id": 1}],
        foreign_docs=[{"_id": 10, "val": False}],
        pipeline=build_correlated_lookup(
            let_vars={"myVar": False},
            sub_pipeline=[{"$match": {"$expr": {"$eq": ["$val", "$$myVar"]}}}],
        ),
        expected=[{"_id": 1, "joined": [{"_id": 10, "val": False}]}],
        msg="let with bool false constant should match",
    ),
    LookupTestCase(
        "let_constant_date",
        docs=[{"_id": 1}],
        foreign_docs=[{"_id": 10, "val": datetime(2024, 1, 1, tzinfo=timezone.utc)}],
        pipeline=build_correlated_lookup(
            let_vars={"myVar": datetime(2024, 1, 1, tzinfo=timezone.utc)},
            sub_pipeline=[{"$match": {"$expr": {"$eq": ["$val", "$$myVar"]}}}],
        ),
        expected=[
            {"_id": 1, "joined": [{"_id": 10, "val": datetime(2024, 1, 1, tzinfo=timezone.utc)}]}
        ],
        msg="let with date constant should match",
    ),
    LookupTestCase(
        "let_constant_null",
        docs=[{"_id": 1}],
        foreign_docs=[{"_id": 10, "val": None}],
        pipeline=build_correlated_lookup(
            let_vars={"myVar": None},
            sub_pipeline=[{"$match": {"$expr": {"$eq": ["$val", "$$myVar"]}}}],
        ),
        expected=[{"_id": 1, "joined": [{"_id": 10, "val": None}]}],
        msg="let with null constant should match",
    ),
    LookupTestCase(
        "let_constant_object",
        docs=[{"_id": 1}],
        foreign_docs=[{"_id": 10, "val": {"nested": "value"}}],
        pipeline=build_correlated_lookup(
            let_vars={"myVar": {"nested": "value"}},
            sub_pipeline=[{"$match": {"$expr": {"$eq": ["$val", "$$myVar"]}}}],
        ),
        expected=[{"_id": 1, "joined": [{"_id": 10, "val": {"nested": "value"}}]}],
        msg="let with object constant should match",
    ),
    LookupTestCase(
        "let_constant_array",
        docs=[{"_id": 1}],
        foreign_docs=[{"_id": 10, "val": [1, 2, 3]}],
        pipeline=build_correlated_lookup(
            let_vars={"myVar": [1, 2, 3]},
            sub_pipeline=[{"$match": {"$expr": {"$eq": ["$val", "$$myVar"]}}}],
        ),
        expected=[{"_id": 1, "joined": [{"_id": 10, "val": [1, 2, 3]}]}],
        msg="let with array constant should match",
    ),
    LookupTestCase(
        "let_constant_binary",
        docs=[{"_id": 1}],
        foreign_docs=[{"_id": 10, "val": Binary(b"test")}],
        pipeline=build_correlated_lookup(
            let_vars={"myVar": Binary(b"test")},
            sub_pipeline=[{"$match": {"$expr": {"$eq": ["$val", "$$myVar"]}}}],
        ),
        expected=[{"_id": 1, "joined": [{"_id": 10, "val": b"test"}]}],
        msg="let with binary constant should match",
    ),
    LookupTestCase(
        "let_constant_objectid",
        docs=[{"_id": 1}],
        foreign_docs=[{"_id": 10, "val": ObjectId("507f1f77bcf86cd799439011")}],
        pipeline=build_correlated_lookup(
            let_vars={"myVar": ObjectId("507f1f77bcf86cd799439011")},
            sub_pipeline=[{"$match": {"$expr": {"$eq": ["$val", "$$myVar"]}}}],
        ),
        expected=[{"_id": 1, "joined": [{"_id": 10, "val": ObjectId("507f1f77bcf86cd799439011")}]}],
        msg="let with ObjectId constant should match",
    ),
    LookupTestCase(
        "let_constant_regex",
        docs=[{"_id": 1}],
        foreign_docs=[{"_id": 10, "val": Regex("test", "i")}],
        pipeline=build_correlated_lookup(
            let_vars={"myVar": Regex("test", "i")},
            sub_pipeline=[{"$match": {"$expr": {"$eq": ["$val", "$$myVar"]}}}],
        ),
        expected=[{"_id": 1, "joined": [{"_id": 10, "val": Regex("test", "i")}]}],
        msg="let with regex constant should match",
    ),
    LookupTestCase(
        "let_constant_timestamp",
        docs=[{"_id": 1}],
        foreign_docs=[{"_id": 10, "val": Timestamp(1234567890, 1)}],
        pipeline=build_correlated_lookup(
            let_vars={"myVar": Timestamp(1234567890, 1)},
            sub_pipeline=[{"$match": {"$expr": {"$eq": ["$val", "$$myVar"]}}}],
        ),
        expected=[{"_id": 1, "joined": [{"_id": 10, "val": Timestamp(1234567890, 1)}]}],
        msg="let with timestamp constant should match",
    ),
    LookupTestCase(
        "let_constant_minkey",
        docs=[{"_id": 1}],
        foreign_docs=[{"_id": 10, "val": MinKey()}],
        pipeline=build_correlated_lookup(
            let_vars={"myVar": MinKey()},
            sub_pipeline=[{"$match": {"$expr": {"$eq": ["$val", "$$myVar"]}}}],
        ),
        expected=[{"_id": 1, "joined": [{"_id": 10, "val": MinKey()}]}],
        msg="let with MinKey constant should match",
    ),
    LookupTestCase(
        "let_constant_maxkey",
        docs=[{"_id": 1}],
        foreign_docs=[{"_id": 10, "val": MaxKey()}],
        pipeline=build_correlated_lookup(
            let_vars={"myVar": MaxKey()},
            sub_pipeline=[{"$match": {"$expr": {"$eq": ["$val", "$$myVar"]}}}],
        ),
        expected=[{"_id": 1, "joined": [{"_id": 10, "val": MaxKey()}]}],
        msg="let with MaxKey constant should match",
    ),
    LookupTestCase(
        "let_constant_empty_string",
        docs=[{"_id": 1}],
        foreign_docs=[{"_id": 10, "val": ""}],
        pipeline=build_correlated_lookup(
            let_vars={"myVar": ""},
            sub_pipeline=[{"$match": {"$expr": {"$eq": ["$val", "$$myVar"]}}}],
        ),
        expected=[{"_id": 1, "joined": [{"_id": 10, "val": ""}]}],
        msg="let with empty string constant should match",
    ),
    LookupTestCase(
        "let_constant_empty_array",
        docs=[{"_id": 1}],
        foreign_docs=[{"_id": 10, "val": []}],
        pipeline=build_correlated_lookup(
            let_vars={"myVar": []},
            sub_pipeline=[{"$match": {"$expr": {"$eq": ["$val", "$$myVar"]}}}],
        ),
        expected=[{"_id": 1, "joined": [{"_id": 10, "val": []}]}],
        msg="let with empty array constant should match",
    ),
    LookupTestCase(
        "let_constant_empty_object",
        docs=[{"_id": 1}],
        foreign_docs=[{"_id": 10, "val": {}}],
        pipeline=build_correlated_lookup(
            let_vars={"myVar": {}},
            sub_pipeline=[{"$match": {"$expr": {"$eq": ["$val", "$$myVar"]}}}],
        ),
        expected=[{"_id": 1, "joined": [{"_id": 10, "val": {}}]}],
        msg="let with empty object constant should match",
    ),
]

# =============================================================================
# SECTION B: let Variable Value Forms - Field References
# =============================================================================

LET_FIELD_REF_TESTS: list[LookupTestCase] = [
    LookupTestCase(
        "let_field_ref_simple",
        docs=[{"_id": 1, "localVal": "test"}],
        foreign_docs=[{"_id": 10, "fval": "test"}],
        pipeline=build_correlated_lookup(
            let_vars={"myVar": "$localVal"},
            sub_pipeline=[{"$match": {"$expr": {"$eq": ["$fval", "$$myVar"]}}}],
        ),
        expected=[{"_id": 1, "localVal": "test", "joined": [{"_id": 10, "fval": "test"}]}],
        msg="let with simple field reference should work",
    ),
    LookupTestCase(
        "let_field_ref_nested_two_levels",
        docs=[{"_id": 1, "obj": {"nested": "value"}}],
        foreign_docs=[{"_id": 10, "fval": "value"}],
        pipeline=build_correlated_lookup(
            let_vars={"myVar": "$obj.nested"},
            sub_pipeline=[{"$match": {"$expr": {"$eq": ["$fval", "$$myVar"]}}}],
        ),
        expected=[{"_id": 1, "obj": {"nested": "value"}, "joined": [{"_id": 10, "fval": "value"}]}],
        msg="let with two-level nested field path should extract value",
    ),
    LookupTestCase(
        "let_field_ref_nested_deep",
        docs=[{"_id": 1, "a": {"b": {"c": {"d": "deep"}}}}],
        foreign_docs=[{"_id": 10, "fval": "deep"}],
        pipeline=build_correlated_lookup(
            let_vars={"myVar": "$a.b.c.d"},
            sub_pipeline=[{"$match": {"$expr": {"$eq": ["$fval", "$$myVar"]}}}],
        ),
        expected=[
            {"_id": 1, "a": {"b": {"c": {"d": "deep"}}}, "joined": [{"_id": 10, "fval": "deep"}]}
        ],
        msg="let with deep nested field path should extract value",
    ),
    LookupTestCase(
        "let_field_ref_composite_array",
        docs=[{"_id": 1, "items": [{"name": "a"}, {"name": "b"}]}],
        foreign_docs=[{"_id": 10}],
        pipeline=build_correlated_lookup(
            let_vars={"names": "$items.name"}, sub_pipeline=[{"$project": {"result": "$$names"}}]
        ),
        expected=[
            {
                "_id": 1,
                "items": [{"name": "a"}, {"name": "b"}],
                "joined": [{"_id": 10, "result": ["a", "b"]}],
            }
        ],
        msg="let with composite array field path should return array of values",
    ),
    LookupTestCase(
        "let_field_ref_missing_field",
        docs=[{"_id": 1}],  # no 'val' field
        foreign_docs=[{"_id": 10}, {"_id": 11, "fval": None}],
        pipeline=build_correlated_lookup(
            let_vars={"myVar": "$val"},  # missing
            sub_pipeline=[{"$match": {"$expr": {"$eq": ["$fval", "$$myVar"]}}}],
        ),
        expected=[{"_id": 1, "joined": [{"_id": 10}]}],  # Only matches missing
        msg="let bound to missing field should match only missing fields",
    ),
    LookupTestCase(
        "let_field_ref_nested_missing",
        docs=[{"_id": 1, "obj": {}}],  # obj exists but obj.nested missing
        foreign_docs=[{"_id": 10}],
        pipeline=build_correlated_lookup(
            let_vars={"myVar": "$obj.nested"},  # missing
            sub_pipeline=[{"$project": {"type": {"$type": "$$myVar"}}}],
        ),
        expected=[{"_id": 1, "obj": {}, "joined": [{"_id": 10, "type": "missing"}]}],
        msg="let with nested missing field path should have missing type",
    ),
]

# # COMMENTED OUT: Chimera bug - accessing nested path on missing variable
# causes Internal Server Error
# LET_FIELD_REF_MISSING_NESTED_PATH_BUG: list[LookupTestCase] = [
#     LookupTestCase(
#         "let_missing_field_then_nested_path_access",
#         docs=[{"_id": 1}],  # no 'val' field
#         foreign_docs=[{"_id": 10}],
#         pipeline=build_correlated_lookup(
#             let_vars={"myVar": "$val"},  # missing field
#             sub_pipeline=[{"$project": {
#                 "result": "$$myVar.nested",  # Accessing .nested ON missing variable
#                 "resultType": {"$type": "$$myVar.nested"}
#             }}]
#         ),
#         expected=[{"_id": 1, "joined": [{"_id": 10, "resultType": "missing"}]}],
#         msg=(
#             "Accessing nested path on variable bound to missing field "
#             "should return missing - Chimera Internal Server Error (code 42)"
#         )
#     ),
# ]

# =============================================================================
# SECTION C: let Variable Value Forms - Expressions
# =============================================================================

LET_EXPRESSION_TESTS: list[LookupTestCase] = [
    # Arithmetic
    LookupTestCase(
        "let_expr_add",
        docs=[{"_id": 1, "a": 5, "b": 3}],
        foreign_docs=[{"_id": 10, "val": 8}],
        pipeline=build_correlated_lookup(
            let_vars={"sum": {"$add": ["$a", "$b"]}},
            sub_pipeline=[{"$match": {"$expr": {"$eq": ["$val", "$$sum"]}}}],
        ),
        expected=[{"_id": 1, "a": 5, "b": 3, "joined": [{"_id": 10, "val": 8}]}],
        msg="let with $add expression should compute and match",
    ),
    LookupTestCase(
        "let_expr_multiply",
        docs=[{"_id": 1, "val": 10}],
        foreign_docs=[{"_id": 10, "fval": 20}],
        pipeline=build_correlated_lookup(
            let_vars={"doubled": {"$multiply": ["$val", 2]}},
            sub_pipeline=[{"$match": {"$expr": {"$eq": ["$fval", "$$doubled"]}}}],
        ),
        expected=[{"_id": 1, "val": 10, "joined": [{"_id": 10, "fval": 20}]}],
        msg="let with $multiply expression should compute and match",
    ),
    # String ops
    LookupTestCase(
        "let_expr_concat",
        docs=[{"_id": 1, "first": "hello", "last": "world"}],
        foreign_docs=[{"_id": 10, "val": "hello world"}],
        pipeline=build_correlated_lookup(
            let_vars={"full": {"$concat": ["$first", " ", "$last"]}},
            sub_pipeline=[{"$match": {"$expr": {"$eq": ["$val", "$$full"]}}}],
        ),
        expected=[
            {
                "_id": 1,
                "first": "hello",
                "last": "world",
                "joined": [{"_id": 10, "val": "hello world"}],
            }
        ],
        msg="let with $concat expression should compute and match",
    ),
    # Conditional
    LookupTestCase(
        "let_expr_cond",
        docs=[{"_id": 1, "score": 85}],
        foreign_docs=[{"_id": 10, "grade": "pass"}],
        pipeline=build_correlated_lookup(
            let_vars={"grade": {"$cond": [{"$gte": ["$score", 60]}, "pass", "fail"]}},
            sub_pipeline=[{"$match": {"$expr": {"$eq": ["$grade", "$$grade"]}}}],
        ),
        expected=[{"_id": 1, "score": 85, "joined": [{"_id": 10, "grade": "pass"}]}],
        msg="let with $cond expression should evaluate and match",
    ),
    # Nested expression
    LookupTestCase(
        "let_expr_nested",
        docs=[{"_id": 1, "x": 5}],
        foreign_docs=[{"_id": 10, "val": 12}],
        pipeline=build_correlated_lookup(
            let_vars={"result": {"$multiply": [{"$add": ["$x", 1]}, 2]}},
            sub_pipeline=[{"$match": {"$expr": {"$eq": ["$val", "$$result"]}}}],
        ),
        expected=[{"_id": 1, "x": 5, "joined": [{"_id": 10, "val": 12}]}],
        msg="let with nested expressions should compute correctly",
    ),
    # Date arithmetic
    LookupTestCase(
        "let_expr_date_add_int",
        docs=[{"_id": 1, "dt": datetime(2024, 1, 1, tzinfo=timezone.utc)}],
        foreign_docs=[{"_id": 10, "dt": datetime(2024, 1, 2, tzinfo=timezone.utc)}],
        pipeline=build_correlated_lookup(
            let_vars={"nextDay": {"$add": ["$dt", 86400000]}},  # +1 day in ms
            sub_pipeline=[{"$match": {"$expr": {"$eq": ["$dt", "$$nextDay"]}}}],
        ),
        expected=[
            {
                "_id": 1,
                "dt": datetime(2024, 1, 1, tzinfo=timezone.utc),
                "joined": [{"_id": 10, "dt": datetime(2024, 1, 2, tzinfo=timezone.utc)}],
            }
        ],
        msg="let with date arithmetic should compute new date",
    ),
    # NaN and Infinity literals
    LookupTestCase(
        "let_expr_nan_literal",
        docs=[{"_id": 1}],
        foreign_docs=[{"_id": 10}],
        pipeline=build_correlated_lookup(
            let_vars={"nanVal": float("nan")},
            sub_pipeline=[{"$project": {"type": {"$type": "$$nanVal"}}}],
        ),
        expected=[{"_id": 1, "joined": [{"_id": 10, "type": "double"}]}],
        msg="let with NaN literal should have double type",
    ),
    LookupTestCase(
        "let_expr_infinity_literal",
        docs=[{"_id": 1}],
        foreign_docs=[{"_id": 10}],
        pipeline=build_correlated_lookup(
            let_vars={"infVal": float("inf")},
            sub_pipeline=[{"$project": {"type": {"$type": "$$infVal"}}}],
        ),
        expected=[{"_id": 1, "joined": [{"_id": 10, "type": "double"}]}],
        msg="let with Infinity literal should have double type",
    ),
    LookupTestCase(
        "let_expr_nan_arithmetic",
        docs=[{"_id": 1}],
        foreign_docs=[{"_id": 10}],
        pipeline=build_correlated_lookup(
            let_vars={"nanResult": {"$add": [float("nan"), 1]}},
            sub_pipeline=[{"$project": {"type": {"$type": "$$nanResult"}}}],
        ),
        expected=[{"_id": 1, "joined": [{"_id": 10, "type": "double"}]}],
        msg="let with NaN + 1 should produce NaN of type double",
    ),
    LookupTestCase(
        "let_expr_infinity_arithmetic",
        docs=[{"_id": 1}],
        foreign_docs=[{"_id": 10}],
        pipeline=build_correlated_lookup(
            let_vars={"infResult": {"$add": [float("inf"), 1]}},
            sub_pipeline=[{"$project": {"type": {"$type": "$$infResult"}}}],
        ),
        expected=[{"_id": 1, "joined": [{"_id": 10, "type": "double"}]}],
        msg="let with Infinity + 1 should produce Infinity of type double",
    ),
    # Overflow
    LookupTestCase(
        "let_expr_int32_overflow",
        docs=[{"_id": 1}],
        foreign_docs=[{"_id": 10}],
        pipeline=build_correlated_lookup(
            let_vars={"overflowed": {"$add": [INT32_MAX, 1]}},
            sub_pipeline=[{"$project": {"val": "$$overflowed", "type": {"$type": "$$overflowed"}}}],
        ),
        expected=[{"_id": 1, "joined": [{"_id": 10, "val": Int64(2147483648), "type": "long"}]}],
        msg="let with INT32_MAX + 1 should promote to long",
    ),
    LookupTestCase(
        "let_expr_int64_overflow",
        docs=[{"_id": 1}],
        foreign_docs=[{"_id": 10}],
        pipeline=build_correlated_lookup(
            let_vars={"overflowed": {"$add": [INT64_MAX, 1]}},
            sub_pipeline=[{"$project": {"type": {"$type": "$$overflowed"}}}],
        ),
        expected=[{"_id": 1, "joined": [{"_id": 10, "type": "double"}]}],
        msg="let with INT64_MAX + 1 should promote to double",
    ),
    # Decimal128 special values
    LookupTestCase(
        "let_expr_decimal128_negative_zero",
        docs=[{"_id": 1}],
        foreign_docs=[{"_id": 10}],
        pipeline=build_correlated_lookup(
            let_vars={"negZero": Decimal128("-0")},
            sub_pipeline=[
                {
                    "$project": {
                        "val": "$$negZero",
                        "equals": {"$eq": ["$$negZero", Decimal128("0")]},
                    }
                }
            ],
        ),
        expected=[{"_id": 1, "joined": [{"_id": 10, "val": Decimal128("-0"), "equals": True}]}],
        msg="Decimal128 negative zero should preserve representation but equal positive zero",
    ),
    LookupTestCase(
        "let_expr_decimal128_max",
        docs=[{"_id": 1}],
        foreign_docs=[{"_id": 10, "val": DECIMAL128_MAX}],
        pipeline=build_correlated_lookup(
            let_vars={"myVar": DECIMAL128_MAX},
            sub_pipeline=[{"$match": {"$expr": {"$eq": ["$val", "$$myVar"]}}}],
        ),
        expected=[{"_id": 1, "joined": [{"_id": 10, "val": DECIMAL128_MAX}]}],
        msg="let with DECIMAL128_MAX should match",
    ),
    LookupTestCase(
        "let_expr_decimal128_min",
        docs=[{"_id": 1}],
        foreign_docs=[{"_id": 10, "val": DECIMAL128_MIN}],
        pipeline=build_correlated_lookup(
            let_vars={"myVar": DECIMAL128_MIN},
            sub_pipeline=[{"$match": {"$expr": {"$eq": ["$val", "$$myVar"]}}}],
        ),
        expected=[{"_id": 1, "joined": [{"_id": 10, "val": DECIMAL128_MIN}]}],
        msg="let with DECIMAL128_MIN should match",
    ),
]

# =============================================================================
# SECTION D: let Variable Value Forms - Mixed Forms
# =============================================================================

LET_MIXED_FORMS_TESTS: list[LookupTestCase] = [
    LookupTestCase(
        "let_mixed_constant_field_expr",
        docs=[{"_id": 1, "val": 10}],
        foreign_docs=[{"_id": 10}],
        pipeline=build_correlated_lookup(
            let_vars={"const": 100, "field": "$val", "expr": {"$multiply": ["$val", 2]}},
            sub_pipeline=[{"$project": {"c": "$$const", "f": "$$field", "e": "$$expr"}}],
        ),
        expected=[{"_id": 1, "val": 10, "joined": [{"_id": 10, "c": 100, "f": 10, "e": 20}]}],
        msg="let with all three forms should work together",
    ),
]

# =============================================================================
# SECTION E: $match with $expr - Comparison Operators
# =============================================================================

MATCH_COMPARISON_TESTS: list[LookupTestCase] = [
    LookupTestCase(
        "match_eq",
        docs=[{"_id": 1, "val": 5}],
        foreign_docs=[{"_id": 10, "fval": 5}, {"_id": 11, "fval": 10}],
        pipeline=build_correlated_lookup(
            let_vars={"localVal": "$val"},
            sub_pipeline=[{"$match": {"$expr": {"$eq": ["$fval", "$$localVal"]}}}],
        ),
        expected=[{"_id": 1, "val": 5, "joined": [{"_id": 10, "fval": 5}]}],
        msg="$eq with variable should match correctly",
    ),
    LookupTestCase(
        "match_ne",
        docs=[{"_id": 1, "val": 5}],
        foreign_docs=[{"_id": 10, "fval": 5}, {"_id": 11, "fval": 10}],
        pipeline=build_correlated_lookup(
            let_vars={"localVal": "$val"},
            sub_pipeline=[{"$match": {"$expr": {"$ne": ["$fval", "$$localVal"]}}}],
        ),
        expected=[{"_id": 1, "val": 5, "joined": [{"_id": 11, "fval": 10}]}],
        msg="$ne with variable should match non-equal values",
    ),
    LookupTestCase(
        "match_gt",
        docs=[{"_id": 1, "val": 5}],
        foreign_docs=[{"_id": 10, "fval": 3}, {"_id": 11, "fval": 7}],
        pipeline=build_correlated_lookup(
            let_vars={"localVal": "$val"},
            sub_pipeline=[{"$match": {"$expr": {"$gt": ["$fval", "$$localVal"]}}}],
        ),
        expected=[{"_id": 1, "val": 5, "joined": [{"_id": 11, "fval": 7}]}],
        msg="$gt with variable should match greater values",
    ),
    LookupTestCase(
        "match_gte",
        docs=[{"_id": 1, "val": 5}],
        foreign_docs=[{"_id": 10, "fval": 5}, {"_id": 11, "fval": 7}],
        pipeline=build_correlated_lookup(
            let_vars={"localVal": "$val"},
            sub_pipeline=[{"$match": {"$expr": {"$gte": ["$fval", "$$localVal"]}}}],
        ),
        expected=[{"_id": 1, "val": 5, "joined": [{"_id": 10, "fval": 5}, {"_id": 11, "fval": 7}]}],
        msg="$gte with variable should match equal or greater values",
    ),
    LookupTestCase(
        "match_lt",
        docs=[{"_id": 1, "val": 5}],
        foreign_docs=[{"_id": 10, "fval": 3}, {"_id": 11, "fval": 7}],
        pipeline=build_correlated_lookup(
            let_vars={"localVal": "$val"},
            sub_pipeline=[{"$match": {"$expr": {"$lt": ["$fval", "$$localVal"]}}}],
        ),
        expected=[{"_id": 1, "val": 5, "joined": [{"_id": 10, "fval": 3}]}],
        msg="$lt with variable should match lesser values",
    ),
    LookupTestCase(
        "match_lte",
        docs=[{"_id": 1, "val": 5}],
        foreign_docs=[{"_id": 10, "fval": 3}, {"_id": 11, "fval": 5}],
        pipeline=build_correlated_lookup(
            let_vars={"localVal": "$val"},
            sub_pipeline=[{"$match": {"$expr": {"$lte": ["$fval", "$$localVal"]}}}],
        ),
        expected=[{"_id": 1, "val": 5, "joined": [{"_id": 10, "fval": 3}, {"_id": 11, "fval": 5}]}],
        msg="$lte with variable should match equal or lesser values",
    ),
]

# =============================================================================
# SECTION F: $match with $expr - Logical Operators
# =============================================================================

MATCH_LOGICAL_TESTS: list[LookupTestCase] = [
    LookupTestCase(
        "match_and_with_variables",
        docs=[{"_id": 1, "min": 5, "max": 10}],
        foreign_docs=[{"_id": 10, "val": 7}, {"_id": 11, "val": 3}, {"_id": 12, "val": 12}],
        pipeline=build_correlated_lookup(
            let_vars={"minVal": "$min", "maxVal": "$max"},
            sub_pipeline=[
                {
                    "$match": {
                        "$expr": {
                            "$and": [{"$gte": ["$val", "$$minVal"]}, {"$lte": ["$val", "$$maxVal"]}]
                        }
                    }
                }
            ],
        ),
        expected=[{"_id": 1, "min": 5, "max": 10, "joined": [{"_id": 10, "val": 7}]}],
        msg="$and with multiple variables should match values in range",
    ),
    LookupTestCase(
        "match_or_with_variables",
        docs=[{"_id": 1, "val1": 5, "val2": 10}],
        foreign_docs=[{"_id": 10, "fval": 5}, {"_id": 11, "fval": 10}, {"_id": 12, "fval": 7}],
        pipeline=build_correlated_lookup(
            let_vars={"v1": "$val1", "v2": "$val2"},
            sub_pipeline=[
                {
                    "$match": {
                        "$expr": {"$or": [{"$eq": ["$fval", "$$v1"]}, {"$eq": ["$fval", "$$v2"]}]}
                    }
                }
            ],
        ),
        expected=[
            {
                "_id": 1,
                "val1": 5,
                "val2": 10,
                "joined": [{"_id": 10, "fval": 5}, {"_id": 11, "fval": 10}],
            }
        ],
        msg="$or with multiple variables should match either value",
    ),
    LookupTestCase(
        "match_not_with_variable",
        docs=[{"_id": 1, "val": 5}],
        foreign_docs=[{"_id": 10, "fval": 5}, {"_id": 11, "fval": 10}],
        pipeline=build_correlated_lookup(
            let_vars={"localVal": "$val"},
            sub_pipeline=[{"$match": {"$expr": {"$not": {"$eq": ["$fval", "$$localVal"]}}}}],
        ),
        expected=[{"_id": 1, "val": 5, "joined": [{"_id": 11, "fval": 10}]}],
        msg="$not with variable should match non-equal values",
    ),
]

# =============================================================================
# SECTION G: $match with $expr - Array and Type Operators
# =============================================================================

MATCH_ARRAY_TYPE_TESTS: list[LookupTestCase] = [
    LookupTestCase(
        "match_in_variable_as_value",
        docs=[{"_id": 1, "val": 5}],
        foreign_docs=[{"_id": 10, "arr": [1, 5, 10]}, {"_id": 11, "arr": [2, 3]}],
        pipeline=build_correlated_lookup(
            let_vars={"localVal": "$val"},
            sub_pipeline=[{"$match": {"$expr": {"$in": ["$$localVal", "$arr"]}}}],
        ),
        expected=[{"_id": 1, "val": 5, "joined": [{"_id": 10, "arr": [1, 5, 10]}]}],
        msg="$in with variable as value should check if value in array",
    ),
    LookupTestCase(
        "match_in_variable_as_array",
        docs=[{"_id": 1, "arr": [1, 5, 10]}],
        foreign_docs=[{"_id": 10, "val": 5}, {"_id": 11, "val": 3}],
        pipeline=build_correlated_lookup(
            let_vars={"localArr": "$arr"},
            sub_pipeline=[{"$match": {"$expr": {"$in": ["$val", "$$localArr"]}}}],
        ),
        expected=[{"_id": 1, "arr": [1, 5, 10], "joined": [{"_id": 10, "val": 5}]}],
        msg="$in with variable as array should check if foreign value in array",
    ),
    LookupTestCase(
        "match_type_on_variable",
        docs=[{"_id": 1, "val": "test"}],
        foreign_docs=[{"_id": 10, "type": "string"}, {"_id": 11, "type": "number"}],
        pipeline=build_correlated_lookup(
            let_vars={"localVal": "$val"},
            sub_pipeline=[{"$match": {"$expr": {"$eq": [{"$type": "$$localVal"}, "$type"]}}}],
        ),
        expected=[{"_id": 1, "val": "test", "joined": [{"_id": 10, "type": "string"}]}],
        msg="$type on variable should return correct type",
    ),
]

# =============================================================================
# SECTION H: Numeric Equivalence and BSON Type Distinction
# =============================================================================

MATCH_NUMERIC_EQUIV_TESTS: list[LookupTestCase] = [
    LookupTestCase(
        "match_numeric_equivalence_all_types",
        docs=[{"_id": 1, "val": 1}],  # int32
        foreign_docs=[
            {"_id": 10, "fval": 1},  # int32
            {"_id": 11, "fval": Int64(1)},  # int64
            {"_id": 12, "fval": 1.0},  # double
            {"_id": 13, "fval": Decimal128("1")},  # decimal128
            {"_id": 14, "fval": 2},
        ],
        pipeline=build_correlated_lookup(
            let_vars={"localVal": "$val"},
            sub_pipeline=[{"$match": {"$expr": {"$eq": ["$fval", "$$localVal"]}}}],
        ),
        expected=[
            {
                "_id": 1,
                "val": 1,
                "joined": [
                    {"_id": 10, "fval": 1},
                    {"_id": 11, "fval": Int64(1)},
                    {"_id": 12, "fval": 1.0},
                    {"_id": 13, "fval": Decimal128("1")},
                ],
            }
        ],
        msg="Numerically equivalent values across types should match in $expr",
    ),
]

MATCH_BSON_DISTINCTION_TESTS: list[LookupTestCase] = [
    LookupTestCase(
        "match_false_not_equal_zero",
        docs=[{"_id": 1, "val": False}],
        foreign_docs=[{"_id": 10, "fval": False}, {"_id": 11, "fval": 0}, {"_id": 12, "fval": 0.0}],
        pipeline=build_correlated_lookup(
            let_vars={"localVal": "$val"},
            sub_pipeline=[{"$match": {"$expr": {"$eq": ["$fval", "$$localVal"]}}}],
        ),
        expected=[{"_id": 1, "val": False, "joined": [{"_id": 10, "fval": False}]}],
        msg="false should not match 0 - BSON type distinction",
    ),
    LookupTestCase(
        "match_true_not_equal_one",
        docs=[{"_id": 1, "val": True}],
        foreign_docs=[{"_id": 10, "fval": True}, {"_id": 11, "fval": 1}, {"_id": 12, "fval": 1.0}],
        pipeline=build_correlated_lookup(
            let_vars={"localVal": "$val"},
            sub_pipeline=[{"$match": {"$expr": {"$eq": ["$fval", "$$localVal"]}}}],
        ),
        expected=[{"_id": 1, "val": True, "joined": [{"_id": 10, "fval": True}]}],
        msg="true should not match 1 - BSON type distinction",
    ),
    LookupTestCase(
        "match_empty_string_not_equal_null",
        docs=[{"_id": 1, "val": ""}],
        foreign_docs=[{"_id": 10, "fval": ""}, {"_id": 11, "fval": None}],
        pipeline=build_correlated_lookup(
            let_vars={"localVal": "$val"},
            sub_pipeline=[{"$match": {"$expr": {"$eq": ["$fval", "$$localVal"]}}}],
        ),
        expected=[{"_id": 1, "val": "", "joined": [{"_id": 10, "fval": ""}]}],
        msg="empty string should not match null - BSON type distinction",
    ),
]

MATCH_NULL_MISSING_TESTS: list[LookupTestCase] = [
    LookupTestCase(
        "match_missing_field_equals_missing_only",
        docs=[{"_id": 1}],  # no val field
        foreign_docs=[{"_id": 10, "fval": None}, {"_id": 11}, {"_id": 12, "fval": "exists"}],
        pipeline=build_correlated_lookup(
            let_vars={"localVal": "$val"},  # missing
            sub_pipeline=[{"$match": {"$expr": {"$eq": ["$fval", "$$localVal"]}}}],
        ),
        expected=[{"_id": 1, "joined": [{"_id": 11}]}],
        msg="Missing field should match only missing, not null",
    ),
    LookupTestCase(
        "match_null_equals_null_only",
        docs=[{"_id": 1, "val": None}],
        foreign_docs=[{"_id": 10, "fval": None}, {"_id": 11}, {"_id": 12, "fval": "exists"}],
        pipeline=build_correlated_lookup(
            let_vars={"localVal": "$val"},
            sub_pipeline=[{"$match": {"$expr": {"$eq": ["$fval", "$$localVal"]}}}],
        ),
        expected=[{"_id": 1, "val": None, "joined": [{"_id": 10, "fval": None}]}],
        msg="Null should match only null, not missing",
    ),
]

# =============================================================================
# SECTION I: Regular $match (no $expr) in Correlated Context
# =============================================================================

MATCH_NO_EXPR_TESTS: list[LookupTestCase] = [
    LookupTestCase(
        "match_no_expr_variable_as_literal",
        docs=[{"_id": 1, "val": "test"}],
        foreign_docs=[
            {"_id": 10, "fval": "test"},
            {"_id": 11, "fval": "$$localVal"},
            {"_id": 12, "fval": "other"},
        ],
        pipeline=build_correlated_lookup(
            let_vars={"localVal": "$val"},
            sub_pipeline=[{"$match": {"fval": "$$localVal"}}],  # NO $expr
        ),
        expected=[{"_id": 1, "val": "test", "joined": [{"_id": 11, "fval": "$$localVal"}]}],
        msg="Variable without $expr should be treated as literal string",
    ),
    LookupTestCase(
        "match_no_expr_normal_behavior",
        docs=[{"_id": 1, "val": 5}],
        foreign_docs=[{"_id": 10, "fval": 5}, {"_id": 11, "fval": 10}],
        pipeline=build_correlated_lookup(
            let_vars={"localVal": "$val"},  # Variable present but not used
            sub_pipeline=[{"$match": {"fval": 5}}],  # Regular match, no variable
        ),
        expected=[{"_id": 1, "val": 5, "joined": [{"_id": 10, "fval": 5}]}],
        msg="Regular $match should work normally when let is present but unused",
    ),
]

# =============================================================================
# SECTION J: Error Cases
# =============================================================================

MATCH_ERROR_TESTS: list[LookupTestCase] = [
    LookupTestCase(
        "match_undefined_variable",
        docs=[{"_id": 1}],
        foreign_docs=[{"_id": 10}],
        pipeline=build_correlated_lookup(
            let_vars={}, sub_pipeline=[{"$match": {"$expr": {"$eq": ["$val", "$$undefined"]}}}]
        ),
        error_code=LET_UNDEFINED_VARIABLE_ERROR,
        msg="Undefined variable should error",
    ),
    LookupTestCase(
        "match_expression_error_in_let",
        docs=[{"_id": 1}],
        foreign_docs=[{"_id": 10}],
        pipeline=build_correlated_lookup(
            let_vars={"bad": {"$divide": [1, 0]}},  # Division by zero
            sub_pipeline=[{"$project": {"result": "$$bad"}}],
        ),
        error_code=BAD_VALUE_ERROR,
        msg="Expression error in let should propagate",
    ),
    # Variable name validation tests
    LookupTestCase(
        "let_variable_empty_name",
        docs=[{"_id": 1}],
        foreign_docs=[{"_id": 10}],
        pipeline=build_correlated_lookup(
            let_vars={"": "$val"}, sub_pipeline=[{"$match": {"val": 1}}]  # Empty variable name
        ),
        error_code=FAILED_TO_PARSE_ERROR,
        msg="Empty variable name should error",
    ),
    LookupTestCase(
        "let_variable_starts_with_uppercase",
        docs=[{"_id": 1}],
        foreign_docs=[{"_id": 10}],
        pipeline=build_correlated_lookup(
            let_vars={"MyVar": "$val"},  # Starts with uppercase
            sub_pipeline=[{"$match": {"val": 1}}],
        ),
        error_code=FAILED_TO_PARSE_ERROR,
        msg="Variable name starting with uppercase should error",
    ),
    LookupTestCase(
        "let_variable_starts_with_digit",
        docs=[{"_id": 1}],
        foreign_docs=[{"_id": 10}],
        pipeline=build_correlated_lookup(
            let_vars={"1var": "$val"}, sub_pipeline=[{"$match": {"val": 1}}]  # Starts with digit
        ),
        error_code=FAILED_TO_PARSE_ERROR,
        msg="Variable name starting with digit should error",
    ),
    LookupTestCase(
        "let_variable_starts_with_underscore",
        docs=[{"_id": 1}],
        foreign_docs=[{"_id": 10}],
        pipeline=build_correlated_lookup(
            let_vars={"_myVar": "$val"},  # Starts with underscore
            sub_pipeline=[{"$match": {"val": 1}}],
        ),
        error_code=FAILED_TO_PARSE_ERROR,
        msg="Variable name starting with underscore should error",
    ),
    LookupTestCase(
        "let_variable_contains_hyphen",
        docs=[{"_id": 1}],
        foreign_docs=[{"_id": 10}],
        pipeline=build_correlated_lookup(
            let_vars={"my-var": "$val"}, sub_pipeline=[{"$match": {"val": 1}}]  # Contains hyphen
        ),
        error_code=FAILED_TO_PARSE_ERROR,
        msg="Variable name containing hyphen should error",
    ),
    LookupTestCase(
        "let_variable_contains_dot",
        docs=[{"_id": 1}],
        foreign_docs=[{"_id": 10}],
        pipeline=build_correlated_lookup(
            let_vars={"my.var": "$val"}, sub_pipeline=[{"$match": {"val": 1}}]  # Contains dot
        ),
        error_code=FAILED_TO_PARSE_ERROR,
        msg="Variable name containing dot should error",
    ),
    LookupTestCase(
        "let_variable_contains_dollar",
        docs=[{"_id": 1}],
        foreign_docs=[{"_id": 10}],
        pipeline=build_correlated_lookup(
            let_vars={"my$var": "$val"},  # Contains dollar sign
            sub_pipeline=[{"$match": {"val": 1}}],
        ),
        error_code=FAILED_TO_PARSE_ERROR,
        msg="Variable name containing dollar sign should error",
    ),
    LookupTestCase(
        "let_variable_contains_space",
        docs=[{"_id": 1}],
        foreign_docs=[{"_id": 10}],
        pipeline=build_correlated_lookup(
            let_vars={"my var": "$val"}, sub_pipeline=[{"$match": {"val": 1}}]  # Contains space
        ),
        error_code=FAILED_TO_PARSE_ERROR,
        msg="Variable name containing space should error",
    ),
    LookupTestCase(
        "let_variable_valid_lowercase_start",
        docs=[{"_id": 1, "val": 5}],
        foreign_docs=[{"_id": 10, "x": 5}],
        pipeline=build_correlated_lookup(
            let_vars={"myVar123": "$val"},  # Valid: lowercase start, alphanumeric
            sub_pipeline=[{"$match": {"$expr": {"$eq": ["$x", "$$myVar123"]}}}],
        ),
        expected=[{"_id": 1, "val": 5, "joined": [{"_id": 10, "x": 5}]}],
        msg="Valid variable name with lowercase start and alphanumeric should succeed",
    ),
    LookupTestCase(
        "let_variable_valid_with_underscores",
        docs=[{"_id": 1, "val": 5}],
        foreign_docs=[{"_id": 10, "x": 5}],
        pipeline=build_correlated_lookup(
            let_vars={"my_var_123": "$val"},  # Valid: lowercase start, underscores allowed
            sub_pipeline=[{"$match": {"$expr": {"$eq": ["$x", "$$my_var_123"]}}}],
        ),
        expected=[{"_id": 1, "val": 5, "joined": [{"_id": 10, "x": 5}]}],
        msg="Valid variable name with underscores in middle should succeed",
    ),
]

# # COMMENTED OUT: Chimera bug - $sort after $match causes "undefined variable" error
# MATCH_WITH_SORT_TESTS: list[LookupTestCase] = [
#     LookupTestCase(
#         "match_followed_by_sort",
#         docs=[{"_id": 1, "val": 1}],
#         foreign_docs=[
#             {"_id": 10, "fval": 1},
#             {"_id": 11, "fval": Int64(1)},
#         ],
#         pipeline=build_correlated_lookup(
#             let_vars={"localVal": "$val"},
#             sub_pipeline=[
#                 {"$match": {"$expr": {"$eq": ["$fval", "$$localVal"]}}},
#                 {"$sort": {"_id": 1}}  # Causes error in Chimera
#             ]
#         ),
#         expected=[{
#             "_id": 1,
#             "val": 1,
#             "joined": [
#                 {"_id": 10, "fval": 1},
#                 {"_id": 11, "fval": Int64(1)},
#             ]
#         }],
#         msg=(
#             "$match with let variable should work with $sort - "
#             "Chimera bug: 'undefined variable' error"
#         )
#     ),
# ]

# =============================================================================
# Aggregate All Tests
# =============================================================================

ALL_MATCH_TESTS = (
    LET_CONSTANT_BSON_TYPES_TESTS
    + LET_FIELD_REF_TESTS
    + LET_EXPRESSION_TESTS
    + LET_MIXED_FORMS_TESTS
    + MATCH_COMPARISON_TESTS
    + MATCH_LOGICAL_TESTS
    + MATCH_ARRAY_TYPE_TESTS
    + MATCH_NUMERIC_EQUIV_TESTS
    + MATCH_BSON_DISTINCTION_TESTS
    + MATCH_NULL_MISSING_TESTS
    + MATCH_NO_EXPR_TESTS
    + MATCH_ERROR_TESTS
)


@pytest.mark.aggregate
@pytest.mark.parametrize("test_case", pytest_params(ALL_MATCH_TESTS))
def test_lookup_correlated_match(collection, test_case: LookupTestCase):
    """Test $match in correlated $lookup pipeline."""
    with setup_lookup(collection, test_case) as foreign_name:
        command = build_lookup_command(collection, test_case, foreign_name)
        result = execute_command(collection, command)
        assertResult(
            result,
            expected=test_case.expected,
            error_code=test_case.error_code,
            msg=test_case.msg,
        )
