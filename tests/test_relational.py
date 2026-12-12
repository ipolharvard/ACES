"""Identity-preserving event queries and backward-compatible column predicates."""

from datetime import datetime, timedelta

import polars as pl
import pytest
from hydra import compose, initialize_config_dir

from aces.config import PlainPredicateConfig, TaskExtractorConfig
from aces.relational import RelationalTaskConfig, expression, extract
from aces.run import config_yaml, main

START = datetime(2020, 1, 1)


def frame(rows):
    return pl.DataFrame(
        {
            "subject_id": [row[0] for row in rows],
            "time": [START + timedelta(hours=row[1]) for row in rows],
            "code": [row[2] for row in rows],
            "hadm_id": pl.Series([row[3] for row in rows], dtype=pl.Int64),
            "stay_id": pl.Series([row[4] for row in rows], dtype=pl.Int64),
        }
    )


def config(**task):
    return RelationalTaskConfig.from_dict(
        {
            "engine": "relational",
            "schema_version": 1,
            "predicates": {
                "ed": {"code": "ED"},
                "adm": {"code": "ADM"},
                "dc": {"code": "DC"},
                "death": {"code": "DEATH"},
            },
            "identifiers": {"hospitalization": "hadm_id", "ed_visit": "stay_id"},
            "trigger": "ed",
            "index_timestamp": "trigger.time",
            "label": "is_not_null(trigger.hadm_id)",
            **task,
        }
    )


def test_null_predicates_are_explicit_and_legacy_null_literal_is_fixed():
    df = pl.DataFrame({"code": ["ED", "ED", "OTHER"], "hadm_id": [None, 2**63 - 1, None]})
    assert df.select(
        PlainPredicateConfig("ED", other_cols={"hadm_id": None}).MEDS_eval_expr()
    ).to_series().to_list() == [True, False, False]
    assert df.select(
        PlainPredicateConfig("ED", other_cols={"hadm_id": {"is_not_null": True}}).MEDS_eval_expr()
    ).to_series().to_list() == [False, True, False]


def test_subject_and_hospital_id_linking_does_not_match_next_unrelated_admission():
    data = frame(
        [
            (1, 0, "ED", 101, 501),
            (1, 1, "ADM", 102, None),
            (1, 2, "ADM", 101, None),
            (2, 0.5, "ADM", 101, None),
        ]
    )
    cfg = config(
        relations={
            "admission": {
                "predicate": "adm",
                "match": ["hospitalization"],
                "where": "event.time > trigger.time",
            }
        },
        label='admission.time == trigger.time + duration("2h")',
    )
    assert extract(cfg, data)["label"].to_list() == [True]


def test_null_identifiers_never_link_even_with_same_subject():
    data = frame([(1, 0, "ED", None, 501), (1, 1, "ADM", None, None)])
    cfg = config(
        relations={"admission": {"predicate": "adm", "match": ["hospitalization"]}},
        label="is_not_null(admission.time)",
    )
    assert extract(cfg, data)["label"].to_list() == [False]


def test_same_timestamp_different_encounters_keep_distinct_triggers():
    data = frame([(1, 0, "ED", None, 501), (1, 0, "ED", 101, 502)])
    result = extract(config(), data)
    assert result["label"].to_list() == [False, True]
    assert result["trigger_event_id"].n_unique() == 2


def test_missing_link_stays_null_and_first_and_last_have_defined_order():
    data = frame(
        [(1, 0, "ED", 101, 501), (1, 1, "ADM", 101, None), (1, 2, "ADM", 101, None), (2, 0, "ED", 201, 601)]
    )
    cfg = config(
        relations={
            "first": {"predicate": "adm", "match": ["hospitalization"], "where": "event.time > trigger.time"},
            "last": {"predicate": "adm", "match": ["hospitalization"], "select": "last"},
        },
        label="last.time - first.time == duration('1h')",
    )
    assert extract(cfg, data)["label"].to_list() == [True, False]


def test_early_positive_and_negative_followup_are_separate_eligibility_paths():
    data = frame(
        [
            (1, 0, "ED", None, 501),
            (1, 1, "ADM", 101, None),
            (2, 0, "ED", None, 601),
            (2, 2, "OBS", None, None),
            (3, 0, "ED", None, 701),
            (3, 72, "OBS", None, None),
        ]
    )
    cfg = config(
        relations={
            "admission": {"predicate": "adm", "where": "event.time > trigger.time"},
            "end": {"predicate": "_ANY_EVENT", "select": "last"},
        },
        include='is_not_null(admission.time) or end.time >= trigger.time + duration("72h")',
        label='is_not_null(admission.time) and admission.time <= trigger.time + duration("72h")',
    )
    result = extract(cfg, data)
    assert result["subject_id"].to_list() == [1, 3]
    assert result["label"].to_list() == [True, False]


def test_event_sets_can_pair_composite_identity_and_filter_zero_duration():
    data = frame(
        [(1, 0, "ADM", 101, 501), (1, 0, "DC", 101, 501), (1, 1, "ADM", 101, 502), (1, 2, "DC", 101, 502)]
    )
    cfg = config(trigger="valid", label="True")
    cfg.definitions["identifiers"]["episode"] = ["hadm_id", "stay_id"]
    cfg.definitions["event_sets"]["valid"] = {
        "trigger": "adm",
        "relations": {"dc": {"predicate": "dc", "match": ["episode"], "where": "event.time >= trigger.time"}},
        "include": "dc.time > trigger.time",
    }
    result = extract(cfg, data)
    assert result["index_timestamp"].to_list() == [START + timedelta(hours=1)]


@pytest.mark.parametrize("include_audit", [False, True])
def test_empty_cohort_has_typed_label_schema(include_audit):
    result = extract(config(include="False"), frame([(1, 0, "ED", None, 501)]), include_audit=include_audit)
    assert result.is_empty()
    assert result.schema["label"] == pl.Boolean
    assert result.schema["index_timestamp"] == pl.Datetime("us")


@pytest.mark.parametrize(
    "source",
    [
        "__import__('os').system('true')",
        "event.time.year",
        "unknown.time",
        "[x for x in []]",
        "trigger.time is None",
    ],
)
def test_expression_language_rejects_python_execution_and_unknown_fields(source):
    with pytest.raises(ValueError):
        expression(source, {"trigger__time"})


@pytest.mark.parametrize(
    ("threshold", "expected"),
    [
        ("-1", [True, True, False, False, False, False]),
        ("+1", [True, True, True, False, False, False]),
        ("-1.5", [True, False, False, False, False, False]),
        ("+1.5", [True, True, True, True, False, False]),
    ],
)
def test_signed_numeric_thresholds(threshold, expected):
    data = frame([(i, 0, "ED", 101, 501) for i in range(6)]).with_columns(
        pl.Series("numeric_value", [-2.0, -1.25, 0.0, 1.25, 2.0, None])
    )
    cfg = config(label=f"trigger.numeric_value < {threshold}")
    assert extract(cfg, data)["label"].to_list() == expected


def test_load_dispatch_preserves_native_window_configs(tmp_path):
    path = tmp_path / "task.yaml"
    path.write_text(
        "engine: relational\nschema_version: 1\ntrigger: ed\nlabel: 'True'\nindex_timestamp: trigger.time\n"
    )
    assert isinstance(TaskExtractorConfig.load(path), RelationalTaskConfig)
    path.write_text("predicates:\n  ed:\n    code: ED\ntrigger: ed\nwindows: {}\n")
    assert isinstance(TaskExtractorConfig.load(path), TaskExtractorConfig)


def test_empty_task_still_validates_missing_predicates_path(tmp_path):
    path = tmp_path / "task.yaml"
    path.write_text("")
    with pytest.raises(FileNotFoundError, match="Cannot load missing predicates file"):
        TaskExtractorConfig.load(path, tmp_path / "missing.yaml")


@pytest.mark.parametrize("nested", [False, True], ids=["task", "event_set"])
@pytest.mark.parametrize("operation", ["match", "distinct_by"])
def test_physical_identity_fields_are_projected(operation, nested):
    data = frame([(1, 0, "ED", 101, 501), (1, 0, "ED", 102, 502), (1, 1, "ADM", 102, 502)])
    cfg = config(label="True")
    cfg.definitions["identifiers"] = {}
    spec = {"trigger": "ed"}
    if operation == "match":
        spec.update(
            relations={"admission": {"predicate": "adm", "match": ["hadm_id"]}},
            include="is_not_null(admission.time)",
        )
    else:
        spec["distinct_by"] = ["hadm_id"]
    if nested:
        cfg.definitions["event_sets"]["selected"] = spec
        cfg.task["trigger"] = "selected"
    else:
        cfg.task.update(spec)
    result = extract(cfg, data)
    assert result["trigger_event_id"].to_list() == ([1] if operation == "match" else [0, 1])


@pytest.mark.parametrize("condition", ["True", "event.time > trigger.time"])
@pytest.mark.parametrize("subject_in_episode", [False, True])
def test_overlapping_composite_match_keys(condition, subject_in_episode):
    data = frame(
        [
            (1, 0, "ED", 101, 501),
            (1, 1, "ADM", 101, 502),
            (2, 1, "ADM", 101, 501),
            (1, 2, "ADM", 101, 501),
        ]
    )
    cfg = config(
        relations={
            "admission": {
                "predicate": "adm",
                "match": ["hospitalization", "episode"],
                "where": condition,
            }
        },
        label="admission.time == trigger.time + duration('2h')",
    )
    cfg.definitions["identifiers"]["episode"] = (
        ["subject_id", "hadm_id", "stay_id"] if subject_in_episode else ["hadm_id", "stay_id"]
    )
    assert extract(cfg, data)["label"].to_list() == [True]


@pytest.mark.parametrize("reference", ["trigger", "admission"])
@pytest.mark.parametrize("field", ["{ref}.time", "{ref} .time", "({ref}).time"])
def test_relation_dependencies_accept_equivalent_expression_spacing(reference, field):
    data = frame(
        [(1, 0, "DC", 101, 501), (1, 1, "ED", 101, 501), (1, 2, "ADM", 101, 501), (1, 3, "DC", 101, 501)]
    )
    cfg = config(
        relations={
            "admission": {"predicate": "adm"},
            "discharge": {"predicate": "dc", "where": f"event.time > {field.format(ref=reference)}"},
        },
        label="discharge.time == trigger.time + duration('2h')",
    )
    assert extract(cfg, data)["label"].to_list() == [True]


@pytest.mark.parametrize("shared_directory", [False, True])
@pytest.mark.parametrize("write_audit", [False, True])
def test_relational_run_creates_audit_output_directory(tmp_path, shared_directory, write_audit):
    data_path = tmp_path / "events.parquet"
    frame([(1, 0, "ED", 101, 501)]).write_parquet(data_path)
    config_path = tmp_path / "task.yaml"
    config_path.write_text(
        "engine: relational\nschema_version: 1\ntrigger: _ANY_EVENT\n"
        "label: 'True'\nindex_timestamp: trigger.time\n"
        "output:\n  prediction_time: trigger.time + duration('1h')\n  boolean_value: 'False'\n"
    )
    audit_path = tmp_path / "audit" / "nested" / "audit.parquet"
    output_path = (audit_path.parent if shared_directory else tmp_path / "labels") / "labels.parquet"
    with initialize_config_dir(version_base=None, config_dir=str(config_yaml.parent.resolve())):
        assert compose(config_name=config_yaml.stem).audit_filepath is None
        cfg = compose(
            config_name=config_yaml.stem,
            overrides=[
                f"config_path={config_path}",
                "data.standard=meds",
                f"data.path={data_path}",
                f"audit_filepath={audit_path if write_audit else 'null'}",
                f"output_filepath={output_path}",
            ],
        )
    main.__wrapped__(cfg)
    labels = pl.read_parquet(output_path)
    assert labels["boolean_value"].to_list() == [True]
    assert "trigger_data" not in labels.columns
    assert labels["prediction_time"].to_list() == [START]
    if write_audit:
        audit = pl.read_parquet(audit_path)
        assert audit["label"].to_list() == [True]
        assert "trigger_data" in audit.columns
        assert audit["prediction_time"].to_list() == [START + timedelta(hours=1)]
        assert audit["boolean_value"].to_list() == [False]
    else:
        assert not audit_path.exists()


@pytest.mark.parametrize("selection", ["first", "last"])
@pytest.mark.parametrize(
    "condition, accepts",
    [
        ("event.time > trigger.time", lambda e, t: e > t),
        ("event.time >= trigger.time", lambda e, t: e >= t),
        ("event.time < trigger.time", lambda e, t: e < t),
        ("event.time <= trigger.time", lambda e, t: e <= t),
        ("event.time == trigger.time", lambda e, t: e == t),
        ("trigger.time < event.time", lambda e, t: e > t),
        (
            "trigger.time <= event.time <= trigger.time + duration('2h')",
            lambda e, t: t <= e <= t + timedelta(hours=2),
        ),
        (
            "event.time > trigger.time and event.time < trigger.time + duration('2h')",
            lambda e, t: t < e < t + timedelta(hours=2),
        ),
    ],
)
def test_temporal_selection_matches_exhaustive_reference(selection, condition, accepts):
    rows = [
        (subject, hour, code, episode, None)
        for subject in [1, 2]
        for hour in [3, 0, 2, 2, 1, 4]
        for code in ["ED", "ADM"]
        for episode in [None, 100, 200]
    ]
    data = frame(rows)
    cfg = config(
        relations={
            "chosen": {
                "predicate": "adm",
                "match": ["hospitalization"],
                "where": condition,
                "select": selection,
            }
        },
        label="is_not_null(chosen.time)",
        output={"chosen_id": "chosen._event_id"},
    )
    actual = extract(cfg, data)
    expected = {}
    for i, (subject, hour, code, episode, _) in enumerate(rows):
        if code != "ED":
            continue
        candidates = [
            (h, j)
            for j, (s, h, c, ep, _) in enumerate(rows)
            if c == "ADM"
            and s == subject
            and ep == episode
            and ep is not None
            and accepts(START + timedelta(hours=h), START + timedelta(hours=hour))
        ]
        ordered = sorted(candidates)
        expected[i] = ordered[0 if selection == "first" else -1][1] if ordered else None
    assert dict(zip(actual["trigger_event_id"], actual["chosen_id"], strict=True)) == expected


def test_temporal_relation_with_null_previous_bound_keeps_unmatched_trigger():
    data = frame([(1, 0, "ED", 100, None), (1, 1, "ADM", 100, None), (2, 0, "ED", 200, None)])
    cfg = config(
        relations={
            "admission": {"predicate": "adm", "where": "event.time > trigger.time"},
            "discharge": {"predicate": "dc", "where": "event.time > admission.time"},
        },
        label="is_not_null(discharge.time)",
    )
    assert extract(cfg, data)["label"].to_list() == [False, False]


def test_query_state_releases_without_cyclic_garbage_collection(monkeypatch):
    import gc
    import weakref

    import aces.relational as relational

    refs = []
    initialize = relational._Query.__init__

    def track(self, *args):
        initialize(self, *args)
        refs.append(weakref.ref(self))
        refs.append(weakref.ref(self.events))

    monkeypatch.setattr(relational._Query, "__init__", track)
    enabled = gc.isenabled()
    gc.disable()
    try:
        data = frame([(1, 0, "ED", 101, 501), (1, 1, "ADM", 101, None)])
        for _ in range(3):
            extract(
                config(relations={"adm": {"predicate": "adm", "where": "event.time > trigger.time"}}), data
            )
            assert all(ref() is None for ref in refs)
    finally:
        if enabled:
            gc.enable()


@pytest.mark.parametrize("selection, expected", [("first", 2), ("last", 3)])
@pytest.mark.parametrize(
    "candidate_condition",
    ["event.numeric_value > 1", "event.numeric_value > 1 or event.code == 'OTHER'"],
)
def test_temporal_candidate_filters_precede_tie_selection(selection, expected, candidate_condition):
    data = frame(
        [
            (1, 0, "ED", 101, 501),
            (1, 1, "ADM", 101, 501),
            (1, 1, "ADM", 101, 501),
            (1, 2, "ADM", 101, 501),
            (1, 2, "ADM", 101, 501),
        ]
    ).with_columns(pl.Series("numeric_value", [None, 0.0, 2.0, 3.0, None]))
    cfg = config(
        relations={
            "chosen": {
                "predicate": "adm",
                "select": selection,
                "where": (
                    f"trigger.time < event.time < trigger.time + duration('3h') and ({candidate_condition})"
                ),
            }
        },
        output={"chosen_id": "chosen._event_id"},
    )
    assert extract(cfg, data)["chosen_id"].to_list() == [expected]


def test_reachable_event_filter_preserves_identity_and_audit_schema():
    data = frame([(1, 0, "OTHER", 100, 1), (1, 1, "ED", 101, 2), (1, 2, "ADM", 101, 2)])
    cfg = config(trigger="selected", label="True")
    cfg.definitions["event_sets"]["selected"] = {"trigger": "ed"}
    cfg.definitions["event_sets"]["unused"] = {"trigger": "undefined"}
    result = extract(cfg, data)
    assert result["trigger_event_id"].to_list() == [1]
    assert result["trigger_data"].to_list() == [
        {
            "_event_id": 1,
            "code": "ED",
            "hadm_id": 101,
            "stay_id": 2,
            "subject_id": 1,
            "time": START + timedelta(hours=1),
        }
    ]


@pytest.mark.parametrize(
    "include, expected",
    [
        ("is_not_null(trigger.hadm_id) and is_not_null(admission.time)", [1]),
        ("is_null(trigger.hadm_id) or is_not_null(admission.time)", [0, 1]),
        ("trigger.hadm_id > 0 and is_null(admission.time)", [2]),
    ],
)
def test_early_eligibility_preserves_null_and_disjunction_semantics(include, expected):
    data = frame(
        [
            (1, 0, "ED", None, 501),
            (2, 0, "ED", 101, 502),
            (3, 0, "ED", 102, 503),
            (2, 1, "ADM", 101, 502),
        ]
    )
    cfg = config(
        include=include,
        relations={
            "admission": {
                "predicate": "adm",
                "where": "event.time > trigger.time",
            }
        },
    )
    assert extract(cfg, data)["trigger_event_id"].to_list() == expected


def test_early_eligibility_still_validates_unknown_fields_for_empty_cohort():
    cfg = config(include="False and missing.time > trigger.time")
    with pytest.raises(ValueError, match="Unknown event field"):
        extract(cfg, frame([(1, 0, "ED", 101, 501)]))


@pytest.mark.parametrize("nested", [False, True])
def test_label_only_matches_audit_labels(nested):
    from polars.testing import assert_frame_equal

    data = frame([(1, 0, "ED", 101, 501), (1, 1, "ADM", 101, 501)]).with_columns(
        pl.lit("audit payload").alias("text_value")
    )
    cfg = config(
        relations={"admission": {"predicate": "adm", "match": ["hospitalization"]}},
        output={"payload": "trigger.text_value", "prediction_time": "admission.time"},
        label="is_not_null(admission.time)",
    )
    if nested:
        cfg.definitions["event_sets"]["selected"] = {
            "trigger": "ed",
            "distinct_by": ["stay_id"],
            "include": "trigger.stay_id > 0",
        }
        cfg.task["trigger"] = "selected"
    expected = extract(cfg, data).select("subject_id", "index_timestamp", "label")
    assert_frame_equal(extract(cfg, data, include_audit=False), expected)


def test_label_only_validates_unused_audit_output():
    cfg = config(output={"payload": "trigger.missing"})
    with pytest.raises(ValueError, match="Unknown event field"):
        extract(cfg, frame([(1, 0, "ED", 101, 501)]), include_audit=False)


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("composite", [False, True])
def test_label_only_preserves_physical_fields_and_mapped_identity_keys(nested, composite):
    from polars.testing import assert_frame_equal

    data = frame(
        [
            (1, 0, "ED", 2, 20),
            (1, 0, "ED", 3, 30),
            (1, 1, "ADM", 99, 99),
            (1, 2, "ADM", 2, 20),
            (1, 2, "ADM", 3, 30),
        ]
    ).with_columns(pl.Series("hospitalization", [1, 1, 1, 7, 7]))
    cfg = config(
        distinct_by=["hospitalization"],
        relations={
            "admission": {
                "predicate": "adm",
                "match": ["hospitalization"],
                "where": "event.hospitalization == 7",
            }
        },
        label="trigger.hospitalization == 1 and admission.hospitalization == 7",
    )
    if composite:
        cfg.definitions["identifiers"]["hospitalization"] = ["hadm_id", "stay_id"]
    # An unused definition can retain a physical column that shadows a role alias
    # in the audit schema. Label-only projection must preserve that resolution.
    cfg.definitions["predicates"]["unused"] = {"code": "OTHER", "hospitalization": 1}
    if nested:
        cfg.definitions["event_sets"]["selected"] = {
            "trigger": "ed",
            "distinct_by": ["hospitalization"],
            "include": "trigger.hospitalization == 1",
        }
        cfg.task["trigger"] = "selected"
    expected = extract(cfg, data).select("subject_id", "index_timestamp", "label")
    assert expected["label"].to_list() == [True, True]
    assert_frame_equal(extract(cfg, data, include_audit=False), expected)


@pytest.mark.parametrize("retain_physical", [False, True])
def test_label_only_resolves_role_aliases_against_audit_schema(retain_physical):
    from polars.testing import assert_frame_equal

    data = frame([(1, 0, "ED", 2, 20)]).with_columns(pl.lit(1).alias("hospitalization"))
    cfg = config(label="trigger.hospitalization == 1")
    if retain_physical:
        cfg.definitions["predicates"]["unused"] = {"code": "OTHER", "hospitalization": 1}
    expected = extract(cfg, data).select("subject_id", "index_timestamp", "label")
    assert expected["label"].to_list() == [retain_physical]
    assert_frame_equal(extract(cfg, data, include_audit=False), expected)


@pytest.mark.parametrize("audit", [True, False])
@pytest.mark.parametrize("clock", ["trigger.time", 'trigger.time + duration("1h")', "admission.time"])
def test_index_bounds_match_filtering_the_final_index(clock, audit):
    from aces.relational import RelationalSource

    data = frame([(1, i, code, 1, 1) for i, code in enumerate(["ED", "ADM", "ED", "ADM", "DC"])])
    cfg = config(
        index_timestamp=clock,
        relations={
            "admission": {"predicate": "adm", "where": "event.time > trigger.time"},
            "terminal": {"predicate": "_ANY_EVENT", "select": "last"},
        },
        output={"terminal_code": "terminal.code"},
    )
    shard = RelationalSource(data)
    expected = extract(cfg, shard, include_audit=audit)
    start, end = START + timedelta(hours=1), START + timedelta(hours=3)
    actual = extract(cfg, shard, include_audit=audit, index_start=start, index_end=end)
    assert actual.equals(expected.filter(pl.col("index_timestamp").is_between(start, end, closed="left")))
    assert shard.last_events is shard.last_events


def test_last_event_cache_preserves_timestamp_ties_and_unrestricted_history():
    from aces.relational import RelationalSource

    data = frame([(1, 0, "ED", 1, 1), (1, 12, "ADM", 2, 1), (1, 12, "DC", 3, 1)])
    shard = RelationalSource(data)
    cfg = config(
        relations={"terminal": {"predicate": "_ANY_EVENT", "select": "last"}},
        output={"terminal_code": "terminal.code", "terminal_id": "terminal.hospitalization"},
    )
    result = extract(cfg, shard, index_end=START + timedelta(hours=1))
    assert result.select("terminal_code", "terminal_id").rows() == [("DC", 3)]
    with pytest.raises(ValueError, match="index_start"):
        extract(cfg, shard, index_start=START, index_end=START)
