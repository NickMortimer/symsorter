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
    with p.open("a") as f:
        f.write('[1, 2]\n')
    with pytest.raises(R.RegisterError, match="line 3"):
        R.read_register(p)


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
