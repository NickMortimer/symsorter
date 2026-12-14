import json

import pytest

from symsorter.marks import register as R, schema as S


def row(ref="t1.jpg", **kw):
    base = dict(survey="SITE_A", image="IMG_1", shape="point", points=[[5, 6]],
                label="turtle", certainty="checked", by="observer",
                source_kind="sorted_thumb", source_ref=ref,
                time="2026-12-14T10:00:00+00:00")
    return S.make_row(**{**base, **kw})


def test_missing_file_reads_as_empty(tmp_path):
    header, rows = R.read_register(tmp_path / S.FILE_NAME)
    assert rows == [] and header["schema"] == S.SCHEMA


def test_register_path(tmp_path):
    assert R.register_path(tmp_path) == tmp_path / S.FILE_NAME


def test_append_writes_header_then_rows(tmp_path):
    p = tmp_path / S.FILE_NAME
    assert R.append_rows(p, "SITE_A", [row()]) == 1
    lines = p.read_text().splitlines()
    assert json.loads(lines[0]) == {"schema": S.SCHEMA, "survey": "SITE_A"}
    assert len(lines) == 2


def test_read_returns_header_and_rows(tmp_path):
    p = tmp_path / S.FILE_NAME
    r = row()
    R.append_rows(p, "SITE_A", [r])
    header, rows = R.read_register(p)
    assert header["survey"] == "SITE_A"
    assert rows == [r]


def test_same_decision_twice_adds_nothing(tmp_path):
    p = tmp_path / S.FILE_NAME
    R.append_rows(p, "SITE_A", [row()])
    assert R.append_rows(p, "SITE_A", [row()]) == 0


def test_duplicate_within_one_call_is_written_once(tmp_path):
    p = tmp_path / S.FILE_NAME
    assert R.append_rows(p, "SITE_A", [row(), row()]) == 1


def test_changed_decision_from_same_source_is_added(tmp_path):
    p = tmp_path / S.FILE_NAME
    R.append_rows(p, "SITE_A", [row()])
    assert R.append_rows(p, "SITE_A", [row(label="waves", false_positive=True)]) == 1


def test_earlier_lines_are_never_changed(tmp_path):
    p = tmp_path / S.FILE_NAME
    R.append_rows(p, "SITE_A", [row()])
    before = p.read_text()
    R.append_rows(p, "SITE_A", [row(ref="t2.jpg")])
    assert p.read_text().startswith(before)


def test_cut_off_last_line_is_an_error_naming_the_line(tmp_path):
    p = tmp_path / S.FILE_NAME
    R.append_rows(p, "SITE_A", [row()])
    with p.open("a") as f:
        f.write('{"row_id": "abc", "ima')
    with pytest.raises(R.RegisterError, match="line 3"):
        R.read_register(p)


def test_line_missing_required_keys_is_an_error(tmp_path):
    p = tmp_path / S.FILE_NAME
    R.append_rows(p, "SITE_A", [row()])
    with p.open("a") as f:
        f.write('{"row_id": "abc"}\n')
    with pytest.raises(R.RegisterError, match="line 3"):
        R.read_register(p)


def test_line_that_is_not_an_object_is_an_error(tmp_path):
    p = tmp_path / S.FILE_NAME
    R.append_rows(p, "SITE_A", [row()])
    with p.open("a") as f:
        f.write('[1, 2]\n')
    with pytest.raises(R.RegisterError, match="line 3: not a JSON object"):
        R.read_register(p)


def test_header_without_survey_is_an_error(tmp_path):
    p = tmp_path / S.FILE_NAME
    for header in ({"schema": S.SCHEMA}, {"schema": S.SCHEMA, "survey": None},
                   {"schema": S.SCHEMA, "survey": ""}):
        p.write_text(json.dumps(header) + "\n")
        with pytest.raises(R.RegisterError, match="line 1"):
            R.read_register(p)
        before = p.read_bytes()
        with pytest.raises(R.RegisterError, match="line 1"):
            R.append_rows(p, "SITE_A", [row()])
        assert p.read_bytes() == before


def test_empty_file_gets_a_header_on_first_append(tmp_path):
    p = tmp_path / S.FILE_NAME
    p.write_bytes(b"")
    assert R.read_register(p) == ({"schema": S.SCHEMA, "survey": None}, [])
    assert R.append_rows(p, "SITE_A", [row()]) == 1
    lines = p.read_text().splitlines()
    assert json.loads(lines[0]) == {"schema": S.SCHEMA, "survey": "SITE_A"}
    assert len(lines) == 2


def test_append_refuses_file_without_trailing_newline(tmp_path):
    p = tmp_path / S.FILE_NAME
    R.append_rows(p, "SITE_A", [row()])
    p.write_bytes(p.read_bytes().rstrip(b"\n"))
    before = p.read_bytes()
    with pytest.raises(R.RegisterError, match="line 2"):
        R.append_rows(p, "SITE_A", [row(ref="t2.jpg")])
    assert p.read_bytes() == before


def test_append_refuses_file_with_cut_off_tail(tmp_path):
    p = tmp_path / S.FILE_NAME
    R.append_rows(p, "SITE_A", [row()])
    with p.open("a") as f:
        f.write('{"row_id": "abc", "ima')
    before = p.read_bytes()
    with pytest.raises(R.RegisterError):
        R.append_rows(p, "SITE_A", [row(ref="t2.jpg")])
    assert p.read_bytes() == before


def test_wrong_schema_string_is_an_error(tmp_path):
    p = tmp_path / S.FILE_NAME
    p.write_text(json.dumps({"schema": "other/9", "survey": "SITE_A"}) + "\n")
    with pytest.raises(R.RegisterError, match="line 1"):
        R.read_register(p)


def test_wrong_survey_is_refused(tmp_path):
    p = tmp_path / S.FILE_NAME
    R.append_rows(p, "SITE_A", [row()])
    with pytest.raises(R.RegisterError, match="SITE_A"):
        R.append_rows(p, "SITE_B", [row(ref="t9.jpg", survey="SITE_B")])


def test_invalid_row_writes_nothing(tmp_path):
    p = tmp_path / S.FILE_NAME
    with pytest.raises(S.RowError):
        R.append_rows(p, "SITE_A", [row(), row(ref="bad", certainty="sure")])
    assert not p.exists()


def test_row_with_new_source_label_is_added_once(tmp_path):
    p = tmp_path / S.FILE_NAME
    old = row()
    del old["source_label"]
    R.append_rows(p, "SITE_A", [old])
    assert R.append_rows(p, "SITE_A", [row(source_label="turtle_jbs")]) == 1
    assert R.append_rows(p, "SITE_A", [row(source_label="turtle_jbs")]) == 0
    assert R.append_rows(p, "SITE_A", [row()]) == 0


def test_append_rows_dedup_false_keeps_an_equal_decision(tmp_path):
    from symsorter.marks.register import append_rows
    import symsorter.marks.schema as sc
    r = sc.make_row(survey="ZZZB_20200101T0900", image="I", shape="point",
                    points=[[1, 1]], label="turtle", certainty="original",
                    by="o", source_kind="k", source_ref="r",
                    time="2026-01-01T00:00:00Z", entry_id="e-1")
    p = tmp_path / "r.jsonl"
    assert append_rows(p, "ZZZB_20200101T0900", [r]) == 1
    r2 = dict(r, row_id="x2")
    assert append_rows(p, "ZZZB_20200101T0900", [r2]) == 0
    assert append_rows(p, "ZZZB_20200101T0900", [r2], dedup=False) == 1
