import pytest

from lte.config import PROCESSED, ROOT

APP = str(ROOT / "src" / "lte" / "dashboard" / "app.py")


def test_describe_features():
    from lte.dashboard.build import describe
    assert describe("erab_drop__trend") == "E-RAB drop: 7- vs 28-day trend"
    assert describe("twin__rrc_sr__cnt7").startswith("sector twin: RRC setup SR")
    assert describe("holiday_next7") == "holiday in the next 7 days"


@pytest.mark.skipif(not (PROCESSED / "dashboard" / "meta.json").exists(), reason="dashboard bundle not built")
@pytest.mark.parametrize("evaluation", [False, True])
def test_app_renders_without_errors(evaluation):
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(APP, default_timeout=120).run()
    assert not at.exception, at.exception
    at.toggle[0].set_value(evaluation).run()
    assert not at.exception, at.exception
    # switch list, ranking and move the date back to the first replay day
    at.radio[0].set_value("All cells").run()
    at.radio[1].set_value("Impact (P × traffic at risk)").run()
    at.select_slider[0].set_value(at.select_slider[0].options[0]).run()
    assert not at.exception, at.exception
    assert len(at.dataframe) >= 3
