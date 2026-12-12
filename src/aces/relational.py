"""Identity-preserving, YAML-defined event queries for MEDS cohorts.

Unlike count windows, these queries retain event columns until linked events have been selected. Expressions
are parsed into Polars expressions; Python is never executed. The original window-query engine remains
available unchanged.
"""

from __future__ import annotations

import ast
import operator
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import cached_property
from pathlib import Path
from typing import Any

import polars as pl
import ruamel.yaml

from .config import PlainPredicateConfig
from .utils import parse_timedelta


def expression(source: str, columns: set[str]) -> pl.Expr:
    """Compile a restricted expression language, checking every column reference."""
    binary = {ast.Add: operator.add, ast.Sub: operator.sub}
    comparisons = {
        ast.Eq: operator.eq,
        ast.NotEq: operator.ne,
        ast.Lt: operator.lt,
        ast.LtE: operator.le,
        ast.Gt: operator.gt,
        ast.GtE: operator.ge,
    }

    def visit(node):
        if isinstance(node, ast.Constant):
            return pl.lit(node.value)
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            name = f"{node.value.id}__{node.attr}"
            if name not in columns:
                raise ValueError(f"Unknown event field: {node.value.id}.{node.attr}")
            return pl.col(name)
        if isinstance(node, ast.BoolOp):
            values = [visit(value) for value in node.values]
            return pl.all_horizontal(values) if isinstance(node.op, ast.And) else pl.any_horizontal(values)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            return ~visit(node.operand)
        if (
            isinstance(node, ast.UnaryOp)
            and isinstance(node.op, (ast.USub, ast.UAdd))
            and isinstance(node.operand, ast.Constant)
            and type(node.operand.value) in (int, float)
        ):
            value = node.operand.value
            return pl.lit(-value if isinstance(node.op, ast.USub) else value)
        if isinstance(node, ast.BinOp) and type(node.op) in binary:
            return binary[type(node.op)](visit(node.left), visit(node.right))
        if isinstance(node, ast.Compare):
            parts = []
            left = node.left
            for op, right in zip(node.ops, node.comparators, strict=True):
                if type(op) not in comparisons:
                    raise ValueError("Use is_null()/is_not_null() for null checks")
                parts.append(comparisons[type(op)](visit(left), visit(right)))
                left = right
            return pl.all_horizontal(parts)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
            name = node.func.id
            if name == "duration" and len(node.args) == 1 and isinstance(node.args[0], ast.Constant):
                value = node.args[0].value
                if not isinstance(value, str) or not value.strip():
                    raise ValueError("duration() requires a nonempty duration string")
                return pl.lit(parse_timedelta(value))
            args = [visit(arg) for arg in node.args]
            if name == "is_null" and len(args) == 1:
                return args[0].is_null()
            if name == "is_not_null" and len(args) == 1:
                return args[0].is_not_null()
            if name == "coalesce" and args:
                return pl.coalesce(args)
            if name == "min_time" and args:
                return pl.min_horizontal(args)
            if name == "max_time" and args:
                return pl.max_horizontal(args)
        raise ValueError(f"Unsupported expression syntax: {ast.dump(node)}")

    if not isinstance(source, str):
        raise ValueError("Expressions must be strings")
    try:
        return visit(ast.parse(source, mode="eval").body)
    except SyntaxError as error:
        raise ValueError(f"Invalid expression: {source!r}") from error


def column_condition(column: str, condition: Any) -> pl.Expr:
    """Literal equality plus explicit, null-safe column operators."""
    value = pl.col(column)
    if condition is None:
        return value.is_null()
    if not isinstance(condition, dict):
        return value == condition
    if len(condition) != 1:
        raise ValueError(f"Expected one operator for {column!r}")
    op, target = next(iter(condition.items()))
    if op in {"is_null", "is_not_null"}:
        if target is not True:
            raise ValueError(f"{op} requires true")
        return value.is_null() if op == "is_null" else value.is_not_null()
    operators = {
        "eq": operator.eq,
        "ne": operator.ne,
        "lt": operator.lt,
        "le": operator.le,
        "gt": operator.gt,
        "ge": operator.ge,
    }
    if op in operators and target is not None:
        return operators[op](value, target)
    if op == "in" and isinstance(target, list):
        return value.is_in(target)
    raise ValueError(f"Unsupported column operator: {op!r}")


@dataclass
class RelationalTaskConfig:
    """Opt-in event-query configuration; shared definitions can be supplied separately."""

    definitions: dict
    task: dict
    label_window: str = "label"
    index_timestamp_window: str = "index_timestamp"

    @classmethod
    def from_dict(cls, data: dict, predicates_path: Path | str | None = None):
        data = dict(data)
        if data.pop("engine", None) != "relational" or data.pop("schema_version", None) != 1:
            raise ValueError("Relational queries require engine: relational and schema_version: 1")
        shared = {}
        if predicates_path:
            shared = ruamel.yaml.YAML(typ="safe", pure=True).load(Path(predicates_path).read_text())
        definitions = {}
        for key in ("predicates", "identifiers", "event_sets"):
            definitions[key] = {**shared.pop(key, {}), **data.pop(key, {})}
        shared.pop("description", None)
        shared.pop("metadata", None)
        if shared:
            raise ValueError(f"Unknown shared definition keys: {sorted(shared)}")
        data.pop("description", None)
        data.pop("metadata", None)
        allowed = {"trigger", "relations", "include", "index_timestamp", "label", "output", "distinct_by"}
        if set(data) - allowed:
            raise ValueError(f"Unknown relational task keys: {sorted(set(data) - allowed)}")
        for key in ("trigger", "index_timestamp", "label"):
            if key not in data:
                raise ValueError("Task requires a label and an index_timestamp, and a trigger")
        return cls(definitions, data)


class RelationalSource:
    """A MEDS shard with a reusable, subject-local last-event table."""

    def __init__(self, source: pl.DataFrame | pl.LazyFrame):
        self.events = source.lazy()
        schema = self.events.collect_schema()
        if missing := {"subject_id", "time", "code"} - set(schema.names()):
            raise ValueError(f"Missing MEDS columns: {sorted(missing)}")
        if not isinstance(schema["time"], pl.Datetime):
            raise ValueError("MEDS time must be a Datetime column")
        timestamp = pl.col("time")
        if schema["time"].time_zone is not None:
            timestamp = timestamp.dt.convert_time_zone("UTC").dt.replace_time_zone(None)
        self.events = self.events.with_row_index("_event_id").with_columns(timestamp.cast(pl.Datetime("us")))

    @cached_property
    def last_events(self) -> pl.LazyFrame:
        events = self.events.filter(pl.col("time").is_not_null())
        # Select the last source row at the latest timestamp, matching relation tie breaking.
        keys = events.group_by("subject_id").agg(pl.struct("time", "_event_id").max().alias("last"))
        return (
            events.join(keys.select(pl.col("last").struct.field("_event_id")), on="_event_id", how="semi")
            .collect()
            .lazy()
        )


def _subject_last(link):
    return (
        link.get("predicate") == "_ANY_EVENT"
        and link.get("select", "first") == "last"
        and not link.get("match")
        and link.get("where", "True") == "True"
    )


def _utc_naive(value):
    if value is None:
        return None
    if not isinstance(value, datetime):
        raise TypeError("Index bounds must be datetime values")
    return value.astimezone(UTC).replace(tzinfo=None) if value.tzinfo is not None else value


def extract(
    cfg: RelationalTaskConfig,
    source: pl.LazyFrame | pl.DataFrame | RelationalSource,
    *,
    include_audit: bool = True,
    index_start: datetime | None = None,
    index_end: datetime | None = None,
) -> pl.DataFrame:
    """Extract labels with episode identity, temporal links, and explicit censoring.

    Matching is always subject-local and null identifiers never match. Each relation selects one first/last
    event, leaving missing links null. All temporal and eligibility policies are expressions in the
    configuration. Set include_audit=False for only the three canonical label columns; the default retains the
    public audit schema and custom outputs.
    """
    index_start, index_end = _utc_naive(index_start), _utc_naive(index_end)
    if index_start is not None and index_end is not None and index_start >= index_end:
        raise ValueError("index_start must precede index_end")
    shard = source if isinstance(source, RelationalSource) else RelationalSource(source)
    source = shard.events
    schema = source.collect_schema()
    # Project before materializing histories. Large MEDS payload columns that
    # neither predicates nor queries consume must not enter the event tables.
    fields = {"subject_id", "time", "code"}
    for raw in cfg.definitions["identifiers"].values():
        fields.update(raw if isinstance(raw, list) else [raw])
    for definition in cfg.definitions["predicates"].values():
        if "value_min" in definition or "value_max" in definition:
            fields.add("numeric_value")
        fields.update(definition.get("other_cols", {}))
        fields.update(set(definition) - set(PlainPredicateConfig.__dataclass_fields__) - {"expr"})
    for spec in [cfg.task, *cfg.definitions["event_sets"].values()]:
        identity_roles = [
            *spec.get("distinct_by", []),
            *[role for link in spec.get("relations", {}).values() for role in link.get("match", [])],
        ]
        for role in identity_roles:
            raw = cfg.definitions["identifiers"].get(role, role)
            fields.update(raw if isinstance(raw, list) else [raw])
        expressions = [
            spec.get("include", "True"),
            spec.get("label", "True"),
            spec.get("index_timestamp", "trigger.time"),
            *spec.get("output", {}).values(),
            *[link.get("where", "True") for link in spec.get("relations", {}).values()],
        ]
        for value in expressions:
            for node in ast.walk(ast.parse(value, mode="eval")):
                if isinstance(node, ast.Attribute):
                    raw = cfg.definitions["identifiers"].get(node.attr, node.attr)
                    fields.update(raw if isinstance(raw, list) else [raw])
    source = source.select("_event_id", *sorted(fields & set(schema.names()) - {"_event_id"}))
    if not include_audit:
        # Validate custom outputs against the complete audit schema without loading
        # their columns. They must remain valid even when the CLI only writes labels.
        full_schema = source.collect_schema()
        output_schema = {}
        for prefix in ["trigger", *cfg.task.get("relations", {})]:
            output_schema.update({f"{prefix}__{name}": dtype for name, dtype in full_schema.items()})
            for role, raw in cfg.definitions["identifiers"].items():
                if isinstance(raw, str) and raw in full_schema and role not in full_schema:
                    output_schema[f"{prefix}__{role}"] = full_schema[raw]
        checks = [
            expression(value, set(output_schema)).alias(key)
            for key, value in cfg.task.get("output", {}).items()
        ]
        pl.LazyFrame(schema=output_schema).select(checks).collect_schema()
        fields = _label_fields(cfg, source)
        source = source.select("_event_id", *sorted(fields & set(schema.names())))
    # Retain only events consumed by reachable queries. Assign row IDs above this
    # filter so audit identity and first/last tie breaking retain source positions.
    query = _Query(cfg, source, shard)
    predicates = _required_event_predicates(cfg)
    event_filter = pl.any_horizontal([query.predicate(name) for name in predicates])
    query.events = source.filter(pl.col("time").is_not_null() & event_filter).collect().lazy()

    result = query.query(cfg.task, index_start=index_start, index_end=index_end)
    fields = set(result.collect_schema().names())
    output = {
        "subject_id": pl.col("subject_id").cast(pl.Int64),
        "index_timestamp": expression(cfg.task["index_timestamp"], fields).cast(pl.Datetime("us")),
        "label": expression(cfg.task["label"], fields).fill_null(False).cast(pl.Boolean),
        "trigger_event_id": pl.col("trigger___event_id").cast(pl.Int64),
    }
    if include_audit:
        output.update(
            trigger_time=pl.col("trigger__time"),
            trigger_data=pl.struct(pl.col(f"trigger__{field}").alias(field) for field in query.names),
        )
        output.update({key: expression(value, fields) for key, value in cfg.task.get("output", {}).items()})
    if set(cfg.task.get("output", {})) & {
        "subject_id",
        "index_timestamp",
        "label",
        "trigger_event_id",
        "trigger_time",
        "trigger_data",
    }:
        raise ValueError("Output cannot replace reserved label columns")
    result = result.select(value.alias(key) for key, value in output.items()).sort(
        ["subject_id", "index_timestamp", "trigger_event_id"]
    )
    if not include_audit:
        result = result.select("subject_id", "index_timestamp", "label")
    result = result.collect()
    if result["index_timestamp"].null_count():
        raise ValueError("Prediction timestamps must not be null")
    return result


def _label_fields(cfg, source):
    """Resolve columns consumed by labels, matching, and event-set membership."""
    fields = {"subject_id", "time", "code"}
    query = _Query(cfg, source)
    for name in _required_event_predicates(cfg):
        fields.update(query.predicate(name).meta.root_names())
    specs = [cfg.task]
    visited = set()
    for spec in specs:
        roles = list(spec.get("distinct_by", []))
        expressions = [spec.get("include", "True")]
        names = [spec["trigger"]]
        for link in spec.get("relations", {}).values():
            names.append(link["predicate"])
            roles.extend(link.get("match", []))
            expressions.append(link.get("where", "True"))
        if spec is cfg.task:
            expressions.extend([spec["label"], spec["index_timestamp"]])
        # Match/distinct keys always resolve identifier roles to their mapped
        # columns, even when a physical column has the same name as the role.
        for role in roles:
            raw = cfg.definitions["identifiers"].get(role, role)
            fields.update(raw if isinstance(raw, list) else [raw])
        for value in expressions:
            for node in ast.walk(ast.parse(value, mode="eval")):
                if isinstance(node, ast.Attribute):
                    # Expressions follow _Query.alias: existing physical fields
                    # take precedence over aliases synthesized from identifiers.
                    if node.attr in query.names:
                        fields.add(node.attr)
                    else:
                        raw = cfg.definitions["identifiers"].get(node.attr, node.attr)
                        fields.update(raw if isinstance(raw, list) else [raw])
        for name in names:
            if name in cfg.definitions["event_sets"] and name not in visited:
                visited.add(name)
                specs.append(cfg.definitions["event_sets"][name])
    return fields


def _required_event_predicates(cfg):
    """Resolve event-set dependencies without reading event data."""
    predicates = set()
    visited = set()
    building = set()

    def visit(name):
        if name in building:
            raise ValueError(f"Cyclic event-set dependency: {name}")
        if name in visited:
            return
        visited.add(name)
        if name not in cfg.definitions["event_sets"]:
            predicates.add(name)
            return
        building.add(name)
        spec = cfg.definitions["event_sets"][name]
        visit(spec["trigger"])
        for link in spec.get("relations", {}).values():
            if not _subject_last(link):
                visit(link["predicate"])
        building.remove(name)

    visit(cfg.task["trigger"])
    for link in cfg.task.get("relations", {}).values():
        if not _subject_last(link):
            visit(link["predicate"])
    return sorted(predicates)


def _conjuncts(node):
    """Split only conjunctions; disjunctions and null semantics remain intact."""
    if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.And):
        return [term for value in node.values for term in _conjuncts(value)]
    if isinstance(node, ast.Compare) and len(node.ops) > 1:
        values = [node.left, *node.comparators]
        return [
            ast.Compare(left=a, ops=[op], comparators=[b])
            for a, op, b in zip(values[:-1], node.ops, values[1:], strict=True)
        ]
    return [node]


def _references(node):
    return {
        n.value.id for n in ast.walk(node) if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name)
    }


def _filter_available(frame, terms, available):
    """Apply eligibility conjuncts as soon as their event aliases are bound."""
    ready = [term for term in terms if _references(term) <= available]
    pending = [term for term in terms if not _references(term) <= available]
    if ready:
        columns = set(frame.collect_schema().names())
        frame = frame.filter(
            pl.all_horizontal([expression(ast.unparse(term), columns) for term in ready]).fill_null(False)
        )
    return frame, pending


def _asof_relation(anchor, candidates, left_keys, right_keys, condition, selection):
    """Select nearest temporal links without a patient-history Cartesian product.

    Optimize a single driving time bound plus opposite bounds/anchor-only conditions. Other predicates retain
    the general relational implementation. Timestamp ties use original event order, exactly like the general
    sort-and-first/last selection.
    """

    def event_time(node):
        return (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id == "event"
            and node.attr == "time"
        )

    driving = []
    candidate_filters = []
    forward = selection == "first"
    for term in _conjuncts(ast.parse(condition, mode="eval").body):
        references = _references(term)
        if references <= {"event"}:
            candidate_filters.append(expression(ast.unparse(term), set(candidates.collect_schema().names())))
            continue
        if "event" not in references:
            continue
        if not isinstance(term, ast.Compare) or len(term.ops) != 1:
            return None
        left, right, op = term.left, term.comparators[0], type(term.ops[0])
        if event_time(right):
            left, right = right, left
            op = {
                ast.Gt: ast.Lt,
                ast.GtE: ast.LtE,
                ast.Lt: ast.Gt,
                ast.LtE: ast.GtE,
                ast.Eq: ast.Eq,
            }.get(op)
        if not event_time(left) or "event" in _references(right):
            return None
        if op not in {ast.Gt, ast.GtE, ast.Lt, ast.LtE, ast.Eq}:
            return None
        if op == ast.Eq or op in ({ast.Gt, ast.GtE} if forward else {ast.Lt, ast.LtE}):
            driving.append((right, op))
    if len(driving) != 1:
        return None
    bound, op = driving[0]
    # Validate the complete expression even if inputs contain no matching events.
    columns = set(anchor.collect_schema().names()) | set(candidates.collect_schema().names())
    predicate = expression(condition, columns)
    bound_expr = expression(ast.unparse(bound), set(anchor.collect_schema().names()))
    # Projection keeps already resolved relation payloads out of the join unless referenced.
    fields = set(left_keys) | {"_sample_id"}
    fields.update(name for name in predicate.meta.root_names() if not name.startswith("event__"))
    fields.update(bound_expr.meta.root_names())
    left = anchor.select(sorted(fields)).with_columns(bound_expr.alias("_asof_bound"))
    if left.collect_schema()["_asof_bound"] != pl.Datetime("us") or "event__time" in right_keys:
        return None
    right = (
        candidates.filter(
            pl.all_horizontal([pl.col(key).is_not_null() for key in right_keys] + candidate_filters)
        )
        .sort(["event__time", "event___event_id"])
        .unique(subset=[*right_keys, "event__time"], keep=selection, maintain_order=True)
    )
    matched = left.sort("_asof_bound").join_asof(
        right,
        left_on="_asof_bound",
        right_on="event__time",
        by_left=left_keys,
        by_right=right_keys,
        strategy="forward" if forward else "backward",
        allow_exact_matches=op not in {ast.Gt, ast.Lt},
        coalesce=False,
        # Both inputs were explicitly sorted above; grouped joins cannot verify this.
        check_sortedness=False,
    )
    # If the nearest event fails an opposite time bound, no later/earlier event can
    # satisfy the interval either. The caller's left join restores an unmatched row.
    # Polars drops right-hand grouping keys even with coalesce=False. Every
    # surviving match has equal non-null keys, so restore the candidate payload.
    matched = matched.with_columns(
        pl.col(left).alias(right) for left, right in zip(left_keys, right_keys, strict=True)
    )
    return matched.filter(predicate)


class _Query:
    """Per-extraction state with no recursive closures retaining native event buffers."""

    def __init__(self, cfg, events, shard=None):
        self.shard = shard
        self.cfg = cfg
        self.events = events
        self.names = events.collect_schema().names()
        self.roles = cfg.definitions["identifiers"]
        self.cache = {}
        self.building = set()

    def role_columns(self, role):
        columns = self.roles.get(role, role)
        columns = columns if isinstance(columns, list) else [columns]
        if not columns or any(column not in self.names for column in columns):
            raise ValueError(f"Missing identifier columns for {role!r}: {columns}")
        return columns

    def alias(self, frame, prefix):
        fields = frame.collect_schema().names()
        result = frame.select(pl.col(field).alias(f"{prefix}__{field}") for field in fields)
        for role, raw in self.roles.items():
            if isinstance(raw, str) and raw in fields and role not in fields:
                result = result.with_columns(pl.col(f"{prefix}__{raw}").alias(f"{prefix}__{role}"))
        return result

    def predicate(self, name):
        if name == "_ANY_EVENT":
            return pl.lit(True)
        definition = self.cfg.definitions["predicates"].get(name)
        if definition is None:
            raise ValueError(f"Unknown predicate: {name!r}")
        if "expr" in definition:
            # Preserve the existing ACES derived-predicate syntax.
            from .config import DerivedPredicateConfig

            derived = DerivedPredicateConfig(**definition)
            children = [self.predicate(child) for child in derived.input_predicates]
            return pl.all_horizontal(children) if derived.is_and else pl.any_horizontal(children)
        plain_fields = set(PlainPredicateConfig.__dataclass_fields__) - {"other_cols"}
        plain = {key: value for key, value in definition.items() if key in plain_fields}
        other = {
            **definition.get("other_cols", {}),
            **{
                key: value
                for key, value in definition.items()
                if key not in plain_fields and key != "other_cols"
            },
        }
        return pl.all_horizontal(
            PlainPredicateConfig(**plain).MEDS_eval_expr(),
            *[column_condition(key, value) for key, value in other.items()],
        ).fill_null(False)

    def event_set(self, name):
        if name in self.cache:
            return self.cache[name]
        if name in self.building:
            raise ValueError(f"Cyclic event-set dependency: {name}")
        self.building.add(name)
        if name in self.cfg.definitions["event_sets"]:
            spec = self.cfg.definitions["event_sets"][name]
            selected = self.query(spec)
            result = selected.select(pl.col(f"trigger__{field}").alias(field) for field in self.names)
        else:
            result = self.events.filter(self.predicate(name))
        self.building.remove(name)
        # Reused event sets are small clinical boundary tables, not the full history.
        self.cache[name] = result.collect().lazy()
        return self.cache[name]

    def query(self, spec, *, index_start=None, index_end=None):
        if unknown := set(spec) - {
            "trigger",
            "relations",
            "include",
            "index_timestamp",
            "label",
            "output",
            "distinct_by",
        }:
            raise ValueError(f"Unknown query keys: {sorted(unknown)}")
        triggers = self.event_set(spec["trigger"])
        if spec.get("distinct_by"):
            keys = ["subject_id", "time"]
            for role in spec["distinct_by"]:
                keys.extend(self.role_columns(role))
            triggers = triggers.unique(subset=list(dict.fromkeys(keys)), maintain_order=True)
        anchor = self.alias(triggers, "trigger").with_row_index("_sample_id")
        anchor = anchor.with_columns(pl.col("trigger__subject_id").alias("subject_id"))
        pending = _conjuncts(ast.parse(spec.get("include", "True"), mode="eval").body)
        available = {"trigger"}
        index_fields = (
            _references(ast.parse(spec["index_timestamp"], mode="eval").body)
            if index_start is not None or index_end is not None
            else None
        )

        def filter_anchor(rows):
            nonlocal pending, index_fields
            rows, pending = _filter_available(rows, pending, available)
            if index_fields is not None and index_fields <= available:
                index = expression(spec["index_timestamp"], set(rows.collect_schema().names())).cast(
                    pl.Datetime("us")
                )
                # Invalid null indices must still reach the result's existing validation.
                if index_start is not None:
                    rows = rows.filter(index.is_null() | (index >= index_start))
                if index_end is not None:
                    rows = rows.filter(index.is_null() | (index < index_end))
                index_fields = None
            return rows

        anchor = filter_anchor(anchor)
        for relation, link in spec.get("relations", {}).items():
            if not relation.isidentifier() or relation in {"trigger", "event"}:
                raise ValueError(f"Invalid relation name: {relation}")
            if unknown := set(link) - {"predicate", "match", "where", "select"}:
                raise ValueError(f"Unknown relation keys: {sorted(unknown)}")
            selection = link.get("select", "first")
            if selection not in {"first", "last"}:
                raise ValueError("Relation select must be first or last")
            if _subject_last(link):
                last = self.alias(self.shard.last_events.select(self.names), relation)
                anchor = anchor.join(
                    last, left_on="subject_id", right_on=f"{relation}__subject_id", how="left", coalesce=False
                )
                available.add(relation)
                anchor = filter_anchor(anchor).collect().lazy()
                continue
            candidates = self.alias(self.event_set(link["predicate"]), "event")
            left_keys = ["subject_id"]
            right_keys = ["event__subject_id"]
            for role in link.get("match", []):
                for field in self.role_columns(role):
                    if f"event__{field}" not in right_keys:
                        left_keys.append(f"trigger__{field}")
                        right_keys.append(f"event__{field}")
            # Aggregate anchor-independent relations before joining, avoiding a
            # history x anchor expansion for observation-end and other global links.
            condition = link.get("where", "True")
            references = {
                node.value.id
                for node in ast.walk(ast.parse(condition, mode="eval"))
                if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name)
            }
            if references <= {"event"}:
                selected = candidates.filter(expression(condition, set(candidates.collect_schema().names())))
                selected = selected.sort(["event__time", "event___event_id"])
                selected = selected.group_by(right_keys).agg(getattr(pl.all(), selection)())
                right_subject = "event__subject_id" not in right_keys[1:]
                if right_subject:
                    selected = selected.with_columns(pl.col("event__subject_id").alias("_join_subject"))
                    right_keys = ["_join_subject", *right_keys[1:]]
                projected = selected.rename(
                    {
                        field: field.replace("event__", f"{relation}__", 1)
                        for field in selected.collect_schema().names()
                        if field.startswith("event__")
                    }
                )
                right_keys = [key.replace("event__", f"{relation}__", 1) for key in right_keys]
                anchor = anchor.join(
                    projected, left_on=left_keys, right_on=right_keys, how="left", coalesce=False
                ).drop("_join_subject", strict=False)
            else:
                temporal = _asof_relation(anchor, candidates, left_keys, right_keys, condition, selection)
                if temporal is not None:
                    fields = candidates.collect_schema().names()
                    selected = temporal.select(
                        "_sample_id",
                        *[
                            pl.col(field).alias(field.replace("event__", f"{relation}__", 1))
                            for field in fields
                        ],
                    )
                    anchor = anchor.join(selected, on="_sample_id", how="left")
                    available.add(relation)
                    anchor = filter_anchor(anchor).collect().lazy()
                    continue
                predicate = expression(
                    condition, set(anchor.collect_schema().names()) | set(candidates.collect_schema().names())
                )
                anchor_fields = set(left_keys) | {"_sample_id"}
                anchor_fields.update(
                    name for name in predicate.meta.root_names() if not name.startswith("event__")
                )
                selected = (
                    anchor.select(sorted(anchor_fields))
                    .join(candidates, left_on=left_keys, right_on=right_keys, how="inner", coalesce=False)
                    .filter(predicate)
                )
                selected = selected.sort(["_sample_id", "event__time", "event___event_id"])
                fields = candidates.collect_schema().names()
                selected = selected.group_by("_sample_id").agg(
                    getattr(pl.col(field), selection)().alias(field.replace("event__", f"{relation}__", 1))
                    for field in fields
                )
                anchor = anchor.join(selected, on="_sample_id", how="left")
            # A relation returns at most one row per trigger. Materialize this compact
            # table to avoid replaying all earlier relation plans in both join branches.
            available.add(relation)
            anchor = filter_anchor(anchor).collect().lazy()
        if pending:
            # Compile unresolved references too, so invalid queries still fail even
            # when an earlier eligibility condition removed every trigger.
            anchor = anchor.filter(
                expression(spec["include"], set(anchor.collect_schema().names())).fill_null(False)
            )
        return anchor
