import pytest

from symsorter.marks.sealed import Seal, SealedError, open_rows


@pytest.fixture
def seal(tmp_path):
    p = tmp_path / "sealed.txt"
    p.write_text("# held out\nAU/ZZZA/ZZZA_20200101T0900\n")
    return Seal.load(p)


def test_flight_on_the_list_is_sealed(seal):
    assert seal.is_sealed_flight("ZZZA_20200101T0900")
    assert not seal.is_sealed_flight("ZZZB_20200101T0900")


def test_stem_from_the_same_site_and_day_is_sealed(seal):
    assert seal.is_sealed_stem("DJIP4_RGB_AU_ZZZA_20200101T093015_0042")
    assert not seal.is_sealed_stem("DJIP4_RGB_AU_ZZZA_20200102T093015_0042")
    assert not seal.is_sealed_stem("DJIP4_RGB_AU_ZZZB_20200101T093015_0042")


def test_unparseable_stem_counts_as_sealed(seal):
    assert seal.is_sealed_stem("not_an_image_stem")
    assert seal.is_sealed_stem("")


def test_refuse_does_not_echo_a_path(seal):
    with pytest.raises(SealedError) as e:
        seal.refuse("ZZZA_20200101T0900")
    assert "/" not in str(e.value)


def test_refuse_passes_an_open_flight(seal):
    assert seal.refuse("ZZZB_20200101T0900") is None


def test_sealed_rows_are_dropped_reading_only_the_flight(seal):
    class Row(dict):
        def __getitem__(self, k):
            if dict.__getitem__(self, "flight").startswith("ZZZA") and k != "flight":
                raise AssertionError("read a sealed field")
            return dict.__getitem__(self, k)

        get = None

    rows = [
        Row(flight="ZZZA_20200101T0900", x1="1"),
        Row(flight="ZZZB_20200101T0900", x1="2"),
    ]
    out = list(open_rows(rows, seal, flight_key="flight", stem_key=None))
    assert [dict.__getitem__(r, "x1") for r in out] == ["2"]


def test_row_without_a_flight_is_dropped(seal):
    assert list(open_rows([{"flight": ""}], seal, flight_key="flight", stem_key=None)) == []
    assert list(open_rows([{}], seal, flight_key="flight", stem_key=None)) == []


def test_unparseable_flight_row_is_dropped(seal):
    rows = [{"flight": "garbage"}, {"flight": "ZZZB_20200101T0900"}]
    out = list(open_rows(rows, seal, flight_key="flight", stem_key=None))
    assert out == [{"flight": "ZZZB_20200101T0900"}]


def test_stem_key_used_when_flight_empty(seal):
    rows = [
        {"flight": "", "stem": "DJIP4_RGB_AU_ZZZA_20200101T093015_0042"},
        {"flight": "", "stem": "DJIP4_RGB_AU_ZZZB_20200101T093015_0042"},
        {"flight": "ZZZB_20200101T0900", "stem": "DJIP4_RGB_AU_ZZZA_20200101T093015_0042"},
    ]
    out = list(open_rows(rows, seal, flight_key="flight", stem_key="stem"))
    assert out == [rows[1], rows[2]]
    only_stem = list(open_rows(rows[:2], seal, flight_key=None, stem_key="stem"))
    assert only_stem == [rows[1]]


def _seal_from(tmp_path, text, **kw):
    p = tmp_path / "list.txt"
    p.write_text(text)
    return Seal.load(p, **kw)


def test_windows_separators_in_the_list_still_seal(tmp_path):
    s = _seal_from(tmp_path, "AU\\ZZZA\\ZZZA_20200101T0900\n")
    assert s.is_sealed_flight("ZZZA_20200101T0900")
    assert s.is_sealed_stem("DJIP4_RGB_AU_ZZZA_20200101T093015_0042")


def test_unparseable_list_entry_is_an_error(tmp_path):
    with pytest.raises(SealedError) as e:
        _seal_from(
            tmp_path,
            "AU/ZZZA/ZZZA_2020-01-01T0900\nAU/ZZZB/ZZZB_20200101T0900\nbadentry\n",
        )
    msg = str(e.value)
    assert "2" in msg
    assert "ZZZA" not in msg and "badentry" not in msg


def test_case_differences_do_not_open_a_sealed_flight(seal):
    assert seal.is_sealed_flight("zzza_20200101T0900")
    assert list(open_rows([{"flight": "zzza_20200101T0900"}], seal, "flight", None)) == []
    with pytest.raises(SealedError):
        seal.refuse("zzza_20200101T0900")


def test_case_differences_do_not_open_a_sealed_stem(seal):
    assert seal.is_sealed_stem("DJIP4_RGB_AU_zzza_20200101T093015_0042")


def test_lower_case_list_still_seals(tmp_path):
    s = _seal_from(tmp_path, "au/zzza/zzza_20200101T0900\n")
    assert s.is_sealed_flight("ZZZA_20200101T0900")
    assert s.is_sealed_stem("DJIP4_RGB_AU_ZZZA_20200101T093015_0042")


def test_empty_list_is_an_error_unless_allowed(tmp_path):
    for text in ("", "# only a comment\n"):
        with pytest.raises(SealedError, match="no entries"):
            _seal_from(tmp_path, text)
        s = _seal_from(tmp_path, text, allow_empty=True)
        assert not s.is_sealed_flight("ZZZA_20200101T0900")


def test_stem_sealed_row_is_read_only_through_the_stem_key(seal):
    class Row(dict):
        def __getitem__(self, k):
            stem = dict.__getitem__(self, "stem")
            if "_ZZZA_" in stem and k != "stem":
                raise AssertionError("read a sealed field")
            return dict.__getitem__(self, k)

        get = None

    rows = [
        Row(stem="DJIP4_RGB_AU_ZZZA_20200101T093015_0042", x1="1"),
        Row(stem="DJIP4_RGB_AU_ZZZB_20200101T093015_0042", x1="2"),
    ]
    out = list(open_rows(rows, seal, flight_key=None, stem_key="stem"))
    assert [dict.__getitem__(r, "x1") for r in out] == ["2"]


def test_other_flight_on_a_sealed_site_and_day_is_sealed(seal):
    assert seal.is_sealed_flight("ZZZA_20200101T1100")
    assert seal.is_sealed_flight("zzza_20200101T1100")
    assert not seal.is_sealed_flight("ZZZA_20200102T0900")
    with pytest.raises(SealedError):
        seal.refuse("ZZZA_20200101T1100")


def test_unparseable_flight_name_counts_as_sealed(seal):
    assert seal.is_sealed_flight("nonsense")
    assert seal.is_sealed_flight("")


def test_site_day_parsers_are_public():
    from symsorter.marks.sealed import site_day_of_flight, site_day_of_stem
    assert site_day_of_flight("zzzb_20200101T0900") == ("ZZZB", "20200101")
    assert site_day_of_flight("bad") is None
    assert site_day_of_stem("DJIP4_RGB_AU_ZZZB_20200101T093015_0042") == (
        "ZZZB", "20200101")
    assert site_day_of_stem("bad") is None


def test_refuse_says_when_the_name_is_not_a_flight_name(seal):
    with pytest.raises(SealedError) as e:
        seal.refuse("")
    msg = str(e.value)
    assert "not a valid flight name" in msg
    assert "is sealed" not in msg
    assert "<SITE>_<YYYYMMDD>T<HHMM>" in msg
