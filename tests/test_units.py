import pytest

from catalog_enrich import units as U


@pytest.mark.parametrize("text,gb", [("128GB", 128), ("1 TB", 1000), ("2TB", 2000), ("512 mb", 0.512), ("64 gb stick", 64)])
def test_storage(text, gb):
    assert U.parse_storage(text) == pytest.approx(gb)


def test_storage_ignores_transfer_speed():
    assert U.parse_storage("up to 1050 MB/s, 256GB") == 256


@pytest.mark.parametrize("text,ml", [("1.7L", 1700), ("1500 ml", 1500), ("57.5 fl oz", 1700.5), ("2-litre jug", 2000)])
def test_volume(text, ml):
    assert U.parse_volume(text) == pytest.approx(ml, rel=1e-3)


@pytest.mark.parametrize("text,w", [("1500W", 1500), ("1.2kW", 1200), ("30 Watts", 30), ("1800-watt", 1800)])
def test_power(text, w):
    assert U.parse_power(text) == pytest.approx(w)


def test_mass_lb_and_ignores_fluid_ounces():
    assert U.parse_mass("11 lb bag") == pytest.approx(4.99, abs=0.01)
    assert U.parse_mass("57.5 fl oz") is None


def test_length_inch_to_cm():
    assert U.to_cm(11, "inch") == pytest.approx(27.94)
    assert U.parse_length('12" skillet') == pytest.approx(30.48)


def test_dimensions_metric_and_imperial():
    assert U.parse_dimensions("18 x 7 x 7 cm") == (18.0, 7.0, 7.0)
    assert U.parse_dimensions("7.1 x 2.8 x 2.8 in") == (18.0, 7.1, 7.1)
    assert U.parse_dimensions("21 x 14.8 cm") == (21.0, 14.8)


def test_unknown_unit_raises():
    with pytest.raises(U.UnitError):
        U.to_kg(1, "stone")


def test_us_to_eu_shoe():
    assert U.eu_from_us_shoe(9) == 42
    with pytest.raises(U.UnitError):
        U.eu_from_us_shoe(3)


def test_close_tolerance_for_round_trips():
    assert U.close(1700.5, 1700)
    assert U.close((18.0, 7.1), (18, 7.0))
    assert not U.close(128, 64)
    assert not U.close((20.0,), (20.0, 10.0))
    assert U.close("Black", "black")
