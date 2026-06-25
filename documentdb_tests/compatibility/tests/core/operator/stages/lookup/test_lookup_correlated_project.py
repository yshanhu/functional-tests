"""Tests for $project in correlated $lookup pipeline with let variables."""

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
    LET_UNDEFINED_VARIABLE_ERROR,
)
from documentdb_tests.framework.executor import execute_command
from documentdb_tests.framework.parametrize import pytest_params

# =============================================================================
# SECTION A: let Variable Value Forms in $project Context
# =============================================================================

# A1. Constants - All BSON Types Projected
LET_CONSTANT_PROJECTED_TESTS: list[LookupTestCase] = [
    LookupTestCase(
        "project_constant_int32",
        docs=[{"_id": 1}],
        foreign_docs=[{"_id": 10}],
        pipeline=build_correlated_lookup(
            let_vars={"myVar": 42}, sub_pipeline=[{"$project": {"result": "$$myVar"}}]
        ),
        expected=[{"_id": 1, "joined": [{"_id": 10, "result": 42}]}],
        msg="Project int32 constant from let variable",
    ),
    LookupTestCase(
        "project_constant_int64",
        docs=[{"_id": 1}],
        foreign_docs=[{"_id": 10}],
        pipeline=build_correlated_lookup(
            let_vars={"myVar": Int64(9223372036854775807)},
            sub_pipeline=[{"$project": {"result": "$$myVar"}}],
        ),
        expected=[{"_id": 1, "joined": [{"_id": 10, "result": Int64(9223372036854775807)}]}],
        msg="Project int64 constant from let variable",
    ),
    LookupTestCase(
        "project_constant_double",
        docs=[{"_id": 1}],
        foreign_docs=[{"_id": 10}],
        pipeline=build_correlated_lookup(
            let_vars={"myVar": 3.14}, sub_pipeline=[{"$project": {"result": "$$myVar"}}]
        ),
        expected=[{"_id": 1, "joined": [{"_id": 10, "result": 3.14}]}],
        msg="Project double constant from let variable",
    ),
    LookupTestCase(
        "project_constant_decimal128",
        docs=[{"_id": 1}],
        foreign_docs=[{"_id": 10}],
        pipeline=build_correlated_lookup(
            let_vars={"myVar": Decimal128("123.456")},
            sub_pipeline=[{"$project": {"result": "$$myVar"}}],
        ),
        expected=[{"_id": 1, "joined": [{"_id": 10, "result": Decimal128("123.456")}]}],
        msg="Project decimal128 constant from let variable",
    ),
    LookupTestCase(
        "project_constant_string",
        docs=[{"_id": 1}],
        foreign_docs=[{"_id": 10}],
        pipeline=build_correlated_lookup(
            let_vars={"myVar": "hello"}, sub_pipeline=[{"$project": {"result": "$$myVar"}}]
        ),
        expected=[{"_id": 1, "joined": [{"_id": 10, "result": "hello"}]}],
        msg="Project string constant from let variable",
    ),
    LookupTestCase(
        "project_constant_bool_true",
        docs=[{"_id": 1}],
        foreign_docs=[{"_id": 10}],
        pipeline=build_correlated_lookup(
            let_vars={"myVar": True}, sub_pipeline=[{"$project": {"result": "$$myVar"}}]
        ),
        expected=[{"_id": 1, "joined": [{"_id": 10, "result": True}]}],
        msg="Project bool true constant from let variable",
    ),
    LookupTestCase(
        "project_constant_bool_false",
        docs=[{"_id": 1}],
        foreign_docs=[{"_id": 10}],
        pipeline=build_correlated_lookup(
            let_vars={"myVar": False}, sub_pipeline=[{"$project": {"result": "$$myVar"}}]
        ),
        expected=[{"_id": 1, "joined": [{"_id": 10, "result": False}]}],
        msg="Project bool false constant from let variable",
    ),
    LookupTestCase(
        "project_constant_date",
        docs=[{"_id": 1}],
        foreign_docs=[{"_id": 10}],
        pipeline=build_correlated_lookup(
            let_vars={"myVar": datetime(2024, 1, 1, tzinfo=timezone.utc)},
            sub_pipeline=[{"$project": {"result": "$$myVar"}}],
        ),
        expected=[
            {"_id": 1, "joined": [{"_id": 10, "result": datetime(2024, 1, 1, tzinfo=timezone.utc)}]}
        ],
        msg="Project date constant from let variable",
    ),
    LookupTestCase(
        "project_constant_null",
        docs=[{"_id": 1}],
        foreign_docs=[{"_id": 10}],
        pipeline=build_correlated_lookup(
            let_vars={"myVar": None}, sub_pipeline=[{"$project": {"result": "$$myVar"}}]
        ),
        expected=[{"_id": 1, "joined": [{"_id": 10, "result": None}]}],
        msg="Project null constant from let variable",
    ),
    LookupTestCase(
        "project_constant_object",
        docs=[{"_id": 1}],
        foreign_docs=[{"_id": 10}],
        pipeline=build_correlated_lookup(
            let_vars={"myVar": {"nested": "value"}},
            sub_pipeline=[{"$project": {"result": "$$myVar"}}],
        ),
        expected=[{"_id": 1, "joined": [{"_id": 10, "result": {"nested": "value"}}]}],
        msg="Project object constant from let variable",
    ),
    LookupTestCase(
        "project_constant_array",
        docs=[{"_id": 1}],
        foreign_docs=[{"_id": 10}],
        pipeline=build_correlated_lookup(
            let_vars={"myVar": [1, 2, 3]}, sub_pipeline=[{"$project": {"result": "$$myVar"}}]
        ),
        expected=[{"_id": 1, "joined": [{"_id": 10, "result": [1, 2, 3]}]}],
        msg="Project array constant from let variable",
    ),
    LookupTestCase(
        "project_constant_binary",
        docs=[{"_id": 1}],
        foreign_docs=[{"_id": 10}],
        pipeline=build_correlated_lookup(
            let_vars={"myVar": Binary(b"test")}, sub_pipeline=[{"$project": {"result": "$$myVar"}}]
        ),
        expected=[{"_id": 1, "joined": [{"_id": 10, "result": b"test"}]}],
        msg="Project binary constant from let variable",
    ),
    LookupTestCase(
        "project_constant_objectid",
        docs=[{"_id": 1}],
        foreign_docs=[{"_id": 10}],
        pipeline=build_correlated_lookup(
            let_vars={"myVar": ObjectId("507f1f77bcf86cd799439011")},
            sub_pipeline=[{"$project": {"result": "$$myVar"}}],
        ),
        expected=[
            {"_id": 1, "joined": [{"_id": 10, "result": ObjectId("507f1f77bcf86cd799439011")}]}
        ],
        msg="Project ObjectId constant from let variable",
    ),
    LookupTestCase(
        "project_constant_regex",
        docs=[{"_id": 1}],
        foreign_docs=[{"_id": 10}],
        pipeline=build_correlated_lookup(
            let_vars={"myVar": Regex("test", "i")},
            sub_pipeline=[{"$project": {"result": "$$myVar"}}],
        ),
        expected=[{"_id": 1, "joined": [{"_id": 10, "result": Regex("test", "i")}]}],
        msg="Project regex constant from let variable",
    ),
    LookupTestCase(
        "project_constant_timestamp",
        docs=[{"_id": 1}],
        foreign_docs=[{"_id": 10}],
        pipeline=build_correlated_lookup(
            let_vars={"myVar": Timestamp(1234567890, 1)},
            sub_pipeline=[{"$project": {"result": "$$myVar"}}],
        ),
        expected=[{"_id": 1, "joined": [{"_id": 10, "result": Timestamp(1234567890, 1)}]}],
        msg="Project timestamp constant from let variable",
    ),
    LookupTestCase(
        "project_constant_minkey",
        docs=[{"_id": 1}],
        foreign_docs=[{"_id": 10}],
        pipeline=build_correlated_lookup(
            let_vars={"myVar": MinKey()}, sub_pipeline=[{"$project": {"result": "$$myVar"}}]
        ),
        expected=[{"_id": 1, "joined": [{"_id": 10, "result": MinKey()}]}],
        msg="Project MinKey constant from let variable",
    ),
    LookupTestCase(
        "project_constant_maxkey",
        docs=[{"_id": 1}],
        foreign_docs=[{"_id": 10}],
        pipeline=build_correlated_lookup(
            let_vars={"myVar": MaxKey()}, sub_pipeline=[{"$project": {"result": "$$myVar"}}]
        ),
        expected=[{"_id": 1, "joined": [{"_id": 10, "result": MaxKey()}]}],
        msg="Project MaxKey constant from let variable",
    ),
    LookupTestCase(
        "project_constant_empty_string",
        docs=[{"_id": 1}],
        foreign_docs=[{"_id": 10}],
        pipeline=build_correlated_lookup(
            let_vars={"myVar": ""}, sub_pipeline=[{"$project": {"result": "$$myVar"}}]
        ),
        expected=[{"_id": 1, "joined": [{"_id": 10, "result": ""}]}],
        msg="Project empty string constant from let variable",
    ),
    LookupTestCase(
        "project_constant_empty_array",
        docs=[{"_id": 1}],
        foreign_docs=[{"_id": 10}],
        pipeline=build_correlated_lookup(
            let_vars={"myVar": []}, sub_pipeline=[{"$project": {"result": "$$myVar"}}]
        ),
        expected=[{"_id": 1, "joined": [{"_id": 10, "result": []}]}],
        msg="Project empty array constant from let variable",
    ),
    LookupTestCase(
        "project_constant_empty_object",
        docs=[{"_id": 1}],
        foreign_docs=[{"_id": 10}],
        pipeline=build_correlated_lookup(
            let_vars={"myVar": {}}, sub_pipeline=[{"$project": {"result": "$$myVar"}}]
        ),
        expected=[{"_id": 1, "joined": [{"_id": 10, "result": {}}]}],
        msg="Project empty object constant from let variable",
    ),
]

# A2. Field References Projected
LET_FIELD_REF_PROJECTED_TESTS: list[LookupTestCase] = [
    LookupTestCase(
        "project_field_ref_simple",
        docs=[{"_id": 1, "localVal": "test"}],
        foreign_docs=[{"_id": 10}],
        pipeline=build_correlated_lookup(
            let_vars={"myVar": "$localVal"}, sub_pipeline=[{"$project": {"result": "$$myVar"}}]
        ),
        expected=[{"_id": 1, "localVal": "test", "joined": [{"_id": 10, "result": "test"}]}],
        msg="Project simple field reference from let variable",
    ),
    LookupTestCase(
        "project_field_ref_nested",
        docs=[{"_id": 1, "obj": {"nested": {"deep": "value"}}}],
        foreign_docs=[{"_id": 10}],
        pipeline=build_correlated_lookup(
            let_vars={"myVar": "$obj.nested.deep"},
            sub_pipeline=[{"$project": {"result": "$$myVar"}}],
        ),
        expected=[
            {
                "_id": 1,
                "obj": {"nested": {"deep": "value"}},
                "joined": [{"_id": 10, "result": "value"}],
            }
        ],
        msg="Project nested field reference from let variable",
    ),
    LookupTestCase(
        "project_field_ref_composite_array",
        docs=[{"_id": 1, "items": [{"name": "a", "qty": 1}, {"name": "b", "qty": 2}]}],
        foreign_docs=[{"_id": 10}],
        pipeline=build_correlated_lookup(
            let_vars={"names": "$items.name"}, sub_pipeline=[{"$project": {"result": "$$names"}}]
        ),
        expected=[
            {
                "_id": 1,
                "items": [{"name": "a", "qty": 1}, {"name": "b", "qty": 2}],
                "joined": [{"_id": 10, "result": ["a", "b"]}],
            }
        ],
        msg="Project composite array field reference from let variable",
    ),
    LookupTestCase(
        "project_field_ref_missing",
        docs=[{"_id": 1}],  # no val field
        foreign_docs=[{"_id": 10}],
        pipeline=build_correlated_lookup(
            let_vars={"myVar": "$val"},
            sub_pipeline=[{"$project": {"result": "$$myVar", "type": {"$type": "$$myVar"}}}],
        ),
        expected=[{"_id": 1, "joined": [{"_id": 10, "type": "missing"}]}],  # result omitted
        msg="Project missing field reference from let variable should omit field",
    ),
]

# A3. Expressions Projected
LET_EXPRESSION_PROJECTED_TESTS: list[LookupTestCase] = [
    LookupTestCase(
        "project_expr_add",
        docs=[{"_id": 1, "a": 5, "b": 3}],
        foreign_docs=[{"_id": 10}],
        pipeline=build_correlated_lookup(
            let_vars={"sum": {"$add": ["$a", "$b"]}},
            sub_pipeline=[{"$project": {"result": "$$sum"}}],
        ),
        expected=[{"_id": 1, "a": 5, "b": 3, "joined": [{"_id": 10, "result": 8}]}],
        msg="Project arithmetic expression result from let variable",
    ),
    LookupTestCase(
        "project_expr_concat",
        docs=[{"_id": 1, "first": "hello", "last": "world"}],
        foreign_docs=[{"_id": 10}],
        pipeline=build_correlated_lookup(
            let_vars={"full": {"$concat": ["$first", " ", "$last"]}},
            sub_pipeline=[{"$project": {"result": "$$full"}}],
        ),
        expected=[
            {
                "_id": 1,
                "first": "hello",
                "last": "world",
                "joined": [{"_id": 10, "result": "hello world"}],
            }
        ],
        msg="Project string expression result from let variable",
    ),
    LookupTestCase(
        "project_expr_cond",
        docs=[{"_id": 1, "score": 85}],
        foreign_docs=[{"_id": 10}],
        pipeline=build_correlated_lookup(
            let_vars={"grade": {"$cond": [{"$gte": ["$score", 60]}, "pass", "fail"]}},
            sub_pipeline=[{"$project": {"result": "$$grade"}}],
        ),
        expected=[{"_id": 1, "score": 85, "joined": [{"_id": 10, "result": "pass"}]}],
        msg="Project conditional expression result from let variable",
    ),
    LookupTestCase(
        "project_expr_nested",
        docs=[{"_id": 1, "x": 5}],
        foreign_docs=[{"_id": 10}],
        pipeline=build_correlated_lookup(
            let_vars={"result": {"$multiply": [{"$add": ["$x", 1]}, 2]}},
            sub_pipeline=[{"$project": {"result": "$$result"}}],
        ),
        expected=[{"_id": 1, "x": 5, "joined": [{"_id": 10, "result": 12}]}],
        msg="Project nested expression result from let variable",
    ),
    LookupTestCase(
        "project_expr_date_arithmetic",
        docs=[{"_id": 1, "dt": datetime(2024, 1, 1, tzinfo=timezone.utc)}],
        foreign_docs=[{"_id": 10}],
        pipeline=build_correlated_lookup(
            let_vars={"nextDay": {"$add": ["$dt", 86400000]}},
            sub_pipeline=[{"$project": {"result": "$$nextDay"}}],
        ),
        expected=[
            {
                "_id": 1,
                "dt": datetime(2024, 1, 1, tzinfo=timezone.utc),
                "joined": [{"_id": 10, "result": datetime(2024, 1, 2, tzinfo=timezone.utc)}],
            }
        ],
        msg="Project date arithmetic expression result from let variable",
    ),
]

# =============================================================================
# SECTION B: Basic Projection Operations
# =============================================================================

BASIC_PROJECTION_TESTS: list[LookupTestCase] = [
    LookupTestCase(
        "project_include_fields_with_variable",
        docs=[{"_id": 1, "val": "test"}],
        foreign_docs=[{"_id": 10, "fval": "foreign"}],
        pipeline=build_correlated_lookup(
            let_vars={"localVal": "$val"},
            sub_pipeline=[{"$project": {"fval": 1, "computed": "$$localVal"}}],
        ),
        expected=[
            {
                "_id": 1,
                "val": "test",
                "joined": [{"_id": 10, "fval": "foreign", "computed": "test"}],
            }
        ],
        msg="Include foreign fields and add computed field from variable",
    ),
    LookupTestCase(
        "project_rename_with_variable",
        docs=[{"_id": 1, "val": "test"}],
        foreign_docs=[{"_id": 10}],
        pipeline=build_correlated_lookup(
            let_vars={"localVal": "$val"},
            sub_pipeline=[{"$project": {"renamedField": "$$localVal"}}],
        ),
        expected=[{"_id": 1, "val": "test", "joined": [{"_id": 10, "renamedField": "test"}]}],
        msg="Rename field using variable value",
    ),
    LookupTestCase(
        "project_computed_field_simple",
        docs=[{"_id": 1, "val": 10}],
        foreign_docs=[{"_id": 10}],
        pipeline=build_correlated_lookup(
            let_vars={"myVar": "$val"}, sub_pipeline=[{"$project": {"result": "$$myVar"}}]
        ),
        expected=[{"_id": 1, "val": 10, "joined": [{"_id": 10, "result": 10}]}],
        msg="Direct projection of variable as computed field",
    ),
    LookupTestCase(
        "project_computed_field_nested_expression",
        docs=[{"_id": 1, "val": 5}],
        foreign_docs=[{"_id": 10}],
        pipeline=build_correlated_lookup(
            let_vars={"myVar": "$val"},
            sub_pipeline=[{"$project": {"result": {"$add": [{"$multiply": ["$$myVar", 2]}, 1]}}}],
        ),
        expected=[{"_id": 1, "val": 5, "joined": [{"_id": 10, "result": 11}]}],
        msg="Computed field with nested expressions using variable",
    ),
    LookupTestCase(
        "project_id_inclusion_with_variable",
        docs=[{"_id": 1, "val": "test"}],
        foreign_docs=[{"_id": 10}],
        pipeline=build_correlated_lookup(
            let_vars={"localVal": "$val"},
            sub_pipeline=[{"$project": {"_id": 1, "result": "$$localVal"}}],
        ),
        expected=[{"_id": 1, "val": "test", "joined": [{"_id": 10, "result": "test"}]}],
        msg="Include _id with variable projection",
    ),
    LookupTestCase(
        "project_id_exclusion_with_variable",
        docs=[{"_id": 1, "val": "test"}],
        foreign_docs=[{"_id": 10}],
        pipeline=build_correlated_lookup(
            let_vars={"localVal": "$val"},
            sub_pipeline=[{"$project": {"_id": 0, "result": "$$localVal"}}],
        ),
        expected=[{"_id": 1, "val": "test", "joined": [{"result": "test"}]}],
        msg="Exclude _id with variable projection",
    ),
    LookupTestCase(
        "project_computed_id_from_variable",
        docs=[{"_id": 1, "val": 99}],
        foreign_docs=[{"_id": 10}],
        pipeline=build_correlated_lookup(
            let_vars={"localVal": "$val"}, sub_pipeline=[{"$project": {"_id": "$$localVal"}}]
        ),
        expected=[{"_id": 1, "val": 99, "joined": [{"_id": 99}]}],
        msg="Computed _id from variable value",
    ),
    LookupTestCase(
        "project_multiple_variables",
        docs=[{"_id": 1, "val1": "a", "val2": "b", "val3": "c"}],
        foreign_docs=[{"_id": 10}],
        pipeline=build_correlated_lookup(
            let_vars={"v1": "$val1", "v2": "$val2", "v3": "$val3"},
            sub_pipeline=[{"$project": {"r1": "$$v1", "r2": "$$v2", "r3": "$$v3"}}],
        ),
        expected=[
            {
                "_id": 1,
                "val1": "a",
                "val2": "b",
                "val3": "c",
                "joined": [{"_id": 10, "r1": "a", "r2": "b", "r3": "c"}],
            }
        ],
        msg="Project multiple variables in single projection",
    ),
]

# =============================================================================
# SECTION C: Variable Path Traversal
# =============================================================================

VAR_PATH_TRAVERSAL_TESTS: list[LookupTestCase] = [
    LookupTestCase(
        "project_var_nested_object_access",
        docs=[{"_id": 1, "obj": {"a": {"b": "value"}}}],
        foreign_docs=[{"_id": 10}],
        pipeline=build_correlated_lookup(
            let_vars={"myVar": "$obj"}, sub_pipeline=[{"$project": {"result": "$$myVar.a.b"}}]
        ),
        expected=[
            {"_id": 1, "obj": {"a": {"b": "value"}}, "joined": [{"_id": 10, "result": "value"}]}
        ],
        msg="Access nested field on variable",
    ),
    LookupTestCase(
        "project_var_deep_nested_path",
        docs=[{"_id": 1, "obj": {"a": {"b": {"c": {"d": "deep"}}}}}],
        foreign_docs=[{"_id": 10}],
        pipeline=build_correlated_lookup(
            let_vars={"myVar": "$obj"}, sub_pipeline=[{"$project": {"result": "$$myVar.a.b.c.d"}}]
        ),
        expected=[
            {
                "_id": 1,
                "obj": {"a": {"b": {"c": {"d": "deep"}}}},
                "joined": [{"_id": 10, "result": "deep"}],
            }
        ],
        msg="Access deep nested path on variable",
    ),
    LookupTestCase(
        "project_var_missing_nested_path",
        docs=[{"_id": 1, "obj": {"a": {"b": "value"}}}],
        foreign_docs=[{"_id": 10}],
        pipeline=build_correlated_lookup(
            let_vars={"myVar": "$obj"},
            sub_pipeline=[
                {"$project": {"result": "$$myVar.missing", "type": {"$type": "$$myVar.missing"}}}
            ],
        ),
        expected=[
            {"_id": 1, "obj": {"a": {"b": "value"}}, "joined": [{"_id": 10, "type": "missing"}]}
        ],
        msg="Access missing nested path on variable should omit field",
    ),
    LookupTestCase(
        "project_var_array_of_objects_field",
        docs=[{"_id": 1, "arr": [{"name": "a", "val": 1}, {"name": "b", "val": 2}]}],
        foreign_docs=[{"_id": 10}],
        pipeline=build_correlated_lookup(
            let_vars={"myVar": "$arr"}, sub_pipeline=[{"$project": {"names": "$$myVar.name"}}]
        ),
        expected=[
            {
                "_id": 1,
                "arr": [{"name": "a", "val": 1}, {"name": "b", "val": 2}],
                "joined": [{"_id": 10, "names": ["a", "b"]}],
            }
        ],
        msg="Access field on array-of-objects variable should return array of values",
    ),
    LookupTestCase(
        "project_var_null_nested_access",
        docs=[{"_id": 1, "val": None}],
        foreign_docs=[{"_id": 10}],
        pipeline=build_correlated_lookup(
            let_vars={"myVar": "$val"},
            sub_pipeline=[
                {"$project": {"result": "$$myVar.nested", "type": {"$type": "$$myVar.nested"}}}
            ],
        ),
        expected=[{"_id": 1, "val": None, "joined": [{"_id": 10, "type": "missing"}]}],
        msg="Access nested path on null variable should return missing",
    ),
    LookupTestCase(
        "project_var_multiple_nested_accesses",
        docs=[{"_id": 1, "obj": {"a": 1, "b": {"c": 2}, "d": {"e": {"f": 3}}}}],
        foreign_docs=[{"_id": 10}],
        pipeline=build_correlated_lookup(
            let_vars={"myVar": "$obj"},
            sub_pipeline=[
                {"$project": {"r1": "$$myVar.a", "r2": "$$myVar.b.c", "r3": "$$myVar.d.e.f"}}
            ],
        ),
        expected=[
            {
                "_id": 1,
                "obj": {"a": 1, "b": {"c": 2}, "d": {"e": {"f": 3}}},
                "joined": [{"_id": 10, "r1": 1, "r2": 2, "r3": 3}],
            }
        ],
        msg="Multiple nested path accesses on same variable",
    ),
]

# =============================================================================
# SECTION D: Expression Types in $project
# =============================================================================

EXPRESSION_TYPES_TESTS: list[LookupTestCase] = [
    LookupTestCase(
        "project_literal_expression",
        docs=[{"_id": 1, "val": "test"}],
        foreign_docs=[{"_id": 10}],
        pipeline=build_correlated_lookup(
            let_vars={"myVar": "$val"},
            sub_pipeline=[{"$project": {"result": "$$myVar"}}],  # Literal variable reference
        ),
        expected=[{"_id": 1, "val": "test", "joined": [{"_id": 10, "result": "test"}]}],
        msg="Project literal variable reference",
    ),
    LookupTestCase(
        "project_field_plus_variable",
        docs=[{"_id": 1, "val": " world"}],
        foreign_docs=[{"_id": 10, "fval": "hello"}],
        pipeline=build_correlated_lookup(
            let_vars={"localVal": "$val"},
            sub_pipeline=[{"$project": {"result": {"$concat": ["$fval", "$$localVal"]}}}],
        ),
        expected=[{"_id": 1, "val": " world", "joined": [{"_id": 10, "result": "hello world"}]}],
        msg="Project expression combining foreign field and variable",
    ),
    LookupTestCase(
        "project_object_expression",
        docs=[{"_id": 1, "v1": "a", "v2": "b"}],
        foreign_docs=[{"_id": 10}],
        pipeline=build_correlated_lookup(
            let_vars={"var1": "$v1", "var2": "$v2"},
            sub_pipeline=[{"$project": {"result": {"field1": "$$var1", "field2": "$$var2"}}}],
        ),
        expected=[
            {
                "_id": 1,
                "v1": "a",
                "v2": "b",
                "joined": [{"_id": 10, "result": {"field1": "a", "field2": "b"}}],
            }
        ],
        msg="Project object expression with variables",
    ),
    LookupTestCase(
        "project_array_expression",
        docs=[{"_id": 1, "val": "b"}],
        foreign_docs=[{"_id": 10, "fval": "a"}],
        pipeline=build_correlated_lookup(
            let_vars={"localVal": "$val"},
            sub_pipeline=[{"$project": {"result": ["$fval", "$$localVal"]}}],
        ),
        expected=[{"_id": 1, "val": "b", "joined": [{"_id": 10, "result": ["a", "b"]}]}],
        msg="Project array expression with variable and field",
    ),
    LookupTestCase(
        "project_system_variable_with_let_var",
        docs=[{"_id": 1, "val": 1}],
        foreign_docs=[{"_id": 10}],
        pipeline=build_correlated_lookup(
            let_vars={"localVal": "$val"},
            sub_pipeline=[
                {
                    "$project": {
                        "result": {"$eq": ["$$ROOT._id", "$$localVal"]},
                        "rootId": "$$ROOT._id",
                    }
                }
            ],
        ),
        expected=[{"_id": 1, "val": 1, "joined": [{"_id": 10, "result": False, "rootId": 10}]}],
        msg="Project expression using system variable $$ROOT with let variable",
    ),
]

# =============================================================================
# SECTION E: Conditional Operators with Variables
# =============================================================================

CONDITIONAL_TESTS: list[LookupTestCase] = [
    LookupTestCase(
        "project_cond_with_variable",
        docs=[{"_id": 1, "val": 5}],
        foreign_docs=[{"_id": 10}],
        pipeline=build_correlated_lookup(
            let_vars={"threshold": "$val"},
            sub_pipeline=[
                {"$project": {"result": {"$cond": [{"$gte": ["$$threshold", 5]}, "high", "low"]}}}
            ],
        ),
        expected=[{"_id": 1, "val": 5, "joined": [{"_id": 10, "result": "high"}]}],
        msg="Project $cond result using variable",
    ),
    LookupTestCase(
        "project_ifnull_with_variable_null",
        docs=[{"_id": 1, "val": None}],
        foreign_docs=[{"_id": 10}],
        pipeline=build_correlated_lookup(
            let_vars={"myVar": "$val"},
            sub_pipeline=[{"$project": {"result": {"$ifNull": ["$$myVar", "default"]}}}],
        ),
        expected=[{"_id": 1, "val": None, "joined": [{"_id": 10, "result": "default"}]}],
        msg="Project $ifNull with null variable should use default",
    ),
    LookupTestCase(
        "project_ifnull_with_variable_not_null",
        docs=[{"_id": 1, "val": "value"}],
        foreign_docs=[{"_id": 10}],
        pipeline=build_correlated_lookup(
            let_vars={"myVar": "$val"},
            sub_pipeline=[{"$project": {"result": {"$ifNull": ["$$myVar", "default"]}}}],
        ),
        expected=[{"_id": 1, "val": "value", "joined": [{"_id": 10, "result": "value"}]}],
        msg="Project $ifNull with non-null variable should use variable value",
    ),
    LookupTestCase(
        "project_ifnull_with_variable_missing",
        docs=[{"_id": 1}],  # no val field
        foreign_docs=[{"_id": 10}],
        pipeline=build_correlated_lookup(
            let_vars={"myVar": "$val"},  # missing
            sub_pipeline=[{"$project": {"result": {"$ifNull": ["$$myVar", "default"]}}}],
        ),
        expected=[{"_id": 1, "joined": [{"_id": 10, "result": "default"}]}],
        msg="Project $ifNull with missing variable should use default",
    ),
]

# =============================================================================
# SECTION F: Numeric Equivalence and BSON Type Distinction
# =============================================================================

TYPE_PRESERVATION_TESTS: list[LookupTestCase] = [
    LookupTestCase(
        "project_type_preservation_int32",
        docs=[{"_id": 1, "val": 42}],
        foreign_docs=[{"_id": 10}],
        pipeline=build_correlated_lookup(
            let_vars={"myVar": "$val"},
            sub_pipeline=[{"$project": {"result": "$$myVar", "type": {"$type": "$$myVar"}}}],
        ),
        expected=[{"_id": 1, "val": 42, "joined": [{"_id": 10, "result": 42, "type": "int"}]}],
        msg="int32 type should be preserved in projection",
    ),
    LookupTestCase(
        "project_type_preservation_int64",
        docs=[{"_id": 1, "val": Int64(9223372036854775807)}],
        foreign_docs=[{"_id": 10}],
        pipeline=build_correlated_lookup(
            let_vars={"myVar": "$val"},
            sub_pipeline=[{"$project": {"result": "$$myVar", "type": {"$type": "$$myVar"}}}],
        ),
        expected=[
            {
                "_id": 1,
                "val": Int64(9223372036854775807),
                "joined": [{"_id": 10, "result": Int64(9223372036854775807), "type": "long"}],
            }
        ],
        msg="int64 type should be preserved in projection",
    ),
    LookupTestCase(
        "project_false_vs_zero_distinct",
        docs=[{"_id": 1, "boolVal": False, "intVal": 0}],
        foreign_docs=[{"_id": 10}],
        pipeline=build_correlated_lookup(
            let_vars={"b": "$boolVal", "i": "$intVal"},
            sub_pipeline=[
                {
                    "$project": {
                        "boolResult": "$$b",
                        "intResult": "$$i",
                        "equal": {"$eq": ["$$b", "$$i"]},
                    }
                }
            ],
        ),
        expected=[
            {
                "_id": 1,
                "boolVal": False,
                "intVal": 0,
                "joined": [{"_id": 10, "boolResult": False, "intResult": 0, "equal": False}],
            }
        ],
        msg="false and 0 should remain distinct in projection",
    ),
    LookupTestCase(
        "project_decimal128_negative_zero",
        docs=[{"_id": 1}],
        foreign_docs=[{"_id": 10}],
        pipeline=build_correlated_lookup(
            let_vars={"negZero": Decimal128("-0")},
            sub_pipeline=[
                {
                    "$project": {
                        "result": "$$negZero",
                        "equals": {"$eq": ["$$negZero", Decimal128("0")]},
                    }
                }
            ],
        ),
        expected=[{"_id": 1, "joined": [{"_id": 10, "result": Decimal128("-0"), "equals": True}]}],
        msg="Decimal128 negative zero representation should be preserved",
    ),
]

# =============================================================================
# SECTION G: Special Cases
# =============================================================================

SPECIAL_CASES_TESTS: list[LookupTestCase] = [
    LookupTestCase(
        "project_nested_field_syntax",
        docs=[{"_id": 1, "val": "test"}],
        foreign_docs=[{"_id": 10}],
        pipeline=build_correlated_lookup(
            let_vars={"myVar": "$val"}, sub_pipeline=[{"$project": {"result.nested": "$$myVar"}}]
        ),
        expected=[{"_id": 1, "val": "test", "joined": [{"_id": 10, "result": {"nested": "test"}}]}],
        msg="Project into nested object using dot notation",
    ),
    LookupTestCase(
        "project_deep_nested_syntax",
        docs=[{"_id": 1, "val": "test"}],
        foreign_docs=[{"_id": 10}],
        pipeline=build_correlated_lookup(
            let_vars={"myVar": "$val"}, sub_pipeline=[{"$project": {"a.b.c": "$$myVar"}}]
        ),
        expected=[{"_id": 1, "val": "test", "joined": [{"_id": 10, "a": {"b": {"c": "test"}}}]}],
        msg="Project into deep nested object using dot notation",
    ),
    LookupTestCase(
        "project_mixed_forms_in_let",
        docs=[{"_id": 1, "val": 10}],
        foreign_docs=[{"_id": 10}],
        pipeline=build_correlated_lookup(
            let_vars={"const": 100, "field": "$val", "expr": {"$multiply": ["$val", 2]}},
            sub_pipeline=[{"$project": {"c": "$$const", "f": "$$field", "e": "$$expr"}}],
        ),
        expected=[{"_id": 1, "val": 10, "joined": [{"_id": 10, "c": 100, "f": 10, "e": 20}]}],
        msg="Project all three let value forms together",
    ),
]

# =============================================================================
# SECTION H: Error Cases
# =============================================================================

ERROR_TESTS: list[LookupTestCase] = [
    LookupTestCase(
        "project_undefined_variable",
        docs=[{"_id": 1}],
        foreign_docs=[{"_id": 10}],
        pipeline=build_correlated_lookup(
            let_vars={}, sub_pipeline=[{"$project": {"result": "$$undefined"}}]
        ),
        error_code=LET_UNDEFINED_VARIABLE_ERROR,
        msg="Reference to undefined variable in projection should error",
    ),
    LookupTestCase(
        "project_expression_error_in_let",
        docs=[{"_id": 1}],
        foreign_docs=[{"_id": 10}],
        pipeline=build_correlated_lookup(
            let_vars={"bad": {"$divide": [1, 0]}}, sub_pipeline=[{"$project": {"result": "$$bad"}}]
        ),
        error_code=BAD_VALUE_ERROR,
        msg="Expression error in let should propagate to projection",
    ),
]

# # COMMENTED OUT: $$REMOVE behavior needs validation
# REMOVE_TESTS: list[LookupTestCase] = [
#     LookupTestCase(
#         "project_remove_as_let_value",
#         docs=[{"_id": 1}],
#         foreign_docs=[{"_id": 10}],
#         pipeline=build_correlated_lookup(
#             let_vars={"removed": "$$REMOVE"},
#             sub_pipeline=[{"$project": {
#                 "normalField": "test",
#                 "removedField": "$$removed",
#                 "hasRemoved": {"$type": "$$removed"}
#             }}]
#         ),
#         expected=[
#             {
#                 "_id": 1,
#                 "joined": [
#                     {"_id": 10, "normalField": "test", "hasRemoved": "missing"}
#                 ],
#             }
#         ],
#         msg="$$REMOVE as let value should omit field in projection"
#     ),
# ]

# =============================================================================
# Aggregate All Tests
# =============================================================================

ALL_PROJECT_TESTS = (
    LET_CONSTANT_PROJECTED_TESTS
    + LET_FIELD_REF_PROJECTED_TESTS
    + LET_EXPRESSION_PROJECTED_TESTS
    + BASIC_PROJECTION_TESTS
    + VAR_PATH_TRAVERSAL_TESTS
    + EXPRESSION_TYPES_TESTS
    + CONDITIONAL_TESTS
    + TYPE_PRESERVATION_TESTS
    + SPECIAL_CASES_TESTS
    + ERROR_TESTS
)


@pytest.mark.aggregate
@pytest.mark.parametrize("test_case", pytest_params(ALL_PROJECT_TESTS))
def test_lookup_correlated_project(collection, test_case: LookupTestCase):
    """Test $project in correlated $lookup pipeline."""
    with setup_lookup(collection, test_case) as foreign_name:
        command = build_lookup_command(collection, test_case, foreign_name)
        result = execute_command(collection, command)
        assertResult(
            result,
            expected=test_case.expected,
            error_code=test_case.error_code,
            msg=test_case.msg,
        )
