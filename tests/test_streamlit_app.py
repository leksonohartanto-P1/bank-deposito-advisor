"""Uji antarmuka Streamlit tanpa jaringan (halaman asisten tidak dibuka)."""

from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = str(Path(__file__).resolve().parents[1] / "streamlit_app" / "app.py")


def test_dasbor_memakai_data_contoh():
    app = AppTest.from_file(APP, default_timeout=60).run()
    assert not app.exception
    values = {metric.label: metric.value for metric in app.metric}
    assert values["Jumlah nasabah"] == "7.881"
    assert values["Prioritas dihubungi"] == "1.482"
