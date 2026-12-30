"""Antarmuka Streamlit untuk Bank Deposito Advisor.

Memakai modul yang sama dengan versi FastAPI (src/bank_deposito): pembersih
data, model champion, agregat dasbor, dan agent. Data unggahan dan riwayat
hanya hidup di sesi browser pengguna, tidak disimpan ke database atau berkas.
"""

from __future__ import annotations

import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

st.set_page_config(page_title="Bank Deposito Advisor", page_icon="🏦", layout="wide")

LLM_KEYS = ("LLM_PROVIDER", "LLM_MODEL", "LLM_API_KEY", "LLM_BASE_URL", "LLM_TEMPERATURE")
try:
    for _key in LLM_KEYS:
        if _key in st.secrets:
            os.environ[_key] = str(st.secrets[_key])
except FileNotFoundError:
    pass  # Tanpa secrets, asisten memakai jawaban kutipan dokumen.

from bank_deposito import dashboard as dash  # noqa: E402
from bank_deposito.agent import BankDepositAgent  # noqa: E402
from bank_deposito.api_schemas import PredictRequest  # noqa: E402
from bank_deposito.cleaning import BankDepositCleaner  # noqa: E402
from bank_deposito.model_service import ModelService  # noqa: E402
from bank_deposito.rag import HybridRetriever, ingest_sources, load_retriever  # noqa: E402
from bank_deposito.schema import CATEGORIES, FEATURE_COLUMNS  # noqa: E402

ASSETS = ROOT / "streamlit_app" / "assets"
RAG_DIR = ROOT / "data" / "rag"
EXAMPLE = PredictRequest.model_config["json_schema_extra"]["examples"][0]
PRIORITY = "berpeluang_ambil_deposito"
WIB = timezone(timedelta(hours=7))
GREEN = "#4F7A28"

VALUE_LABELS = {
    "job": dash.JOB_LABELS,
    "marital": dash.MARITAL_LABELS,
    "education": dash.EDUCATION_LABELS,
    "default": dash.YES_NO_LABELS,
    "housing": dash.YES_NO_LABELS,
    "loan": dash.YES_NO_LABELS,
    "contact": dash.CONTACT_LABELS,
    "month": dash.MONTH_LABELS,
    "day_of_week": dash.DAY_LABELS,
    "poutcome": dash.POUTCOME_LABELS,
}


def percent(value: float) -> str:
    return f"{value * 100:.1f}".replace(".", ",") + "%"


def number(value: float) -> str:
    return f"{value:,.0f}".replace(",", ".")


@st.cache_resource(show_spinner="Memuat model...")
def get_model() -> ModelService:
    return ModelService(ASSETS / "champion.joblib")


@st.cache_data(show_spinner="Menyiapkan data contoh...")
def example_dashboard() -> dict[str, Any]:
    frame = pd.read_csv(ASSETS / "contoh_nasabah.csv")
    return dash.aggregate_dashboard(
        frame, get_model().predict_frame(frame), example_ids=True
    )


@st.cache_resource(
    show_spinner="Mengunduh dokumen resmi BCA, CIMB Niaga, dan LPS (sekitar 1 menit, hanya pertama kali)...",
    ttl=24 * 60 * 60,
)
def get_agent() -> tuple[BankDepositAgent, list[str]]:
    """Bangun agent dan kembalikan juga sumber yang gagal diunduh."""
    index = RAG_DIR / "index.joblib"
    try:
        report = ingest_sources(
            ROOT / "docs" / "sources.json",
            index,
            RAG_DIR / "ingest_report.json",
            embedding_cache_dir=RAG_DIR / "model-cache",
        )
        retriever = load_retriever(index)
        failed = [s["title"] for s in report["sources"] if s["status"] != "ok"]
    except Exception:
        retriever = HybridRetriever(documents=[])
        failed = ["Semua dokumen resmi"]
    return BankDepositAgent(get_model(), retriever), failed


def add_history(source: str, results: list[dict[str, Any]]) -> None:
    now = datetime.now(WIB).strftime("%d-%m-%Y %H:%M WIB")
    st.session_state.history = [
        {
            "Waktu": now,
            "Sumber": source,
            "Nasabah": r.get("customer_id") or f"Baris {r.get('row_number') or '-'}",
            "Peluang": percent(r["probability"]),
            "Status": "Prioritas" if r["label"] == PRIORITY else "Belum prioritas",
        }
        for r in results
    ] + st.session_state.history
    del st.session_state.history[500:]


def bar_chart(rows: list[dict[str, Any]], field: str, title: str, as_percent: bool, sort: Any) -> None:
    frame = pd.DataFrame(rows)
    axis = alt.Axis(format="%") if as_percent else alt.Axis(format=",d")
    st.altair_chart(
        alt.Chart(frame)
        .mark_bar(color=GREEN, cornerRadiusEnd=3)
        .encode(
            x=alt.X(f"{field}:Q", title=title, axis=axis),
            y=alt.Y("label:N", title=None, sort=sort, axis=alt.Axis(labelLimit=260)),
            tooltip=[
                alt.Tooltip("label:N", title="Kelompok"),
                alt.Tooltip("customers:Q", title="Jumlah nasabah", format=",d"),
                alt.Tooltip(f"{field}:Q", title=title, format=".1%" if as_percent else ",d"),
            ],
        ),
        width="stretch",
    )


def show_detail(detail: dict[str, Any]) -> None:
    st.write(detail["recommendation"])
    for note in detail["follow_up_notes"]:
        st.caption(f"• {note}")
    left, right = st.columns(2)
    for column, title, items in (
        (left, "Profil dan riwayat kontak", detail["profile"]),
        (right, "Kondisi ekonomi", detail["economic_context"]),
    ):
        table = pd.DataFrame(items).rename(columns={"label": "Data", "value": "Isi"})
        column.markdown(f"**{title}**")
        column.dataframe(table, hide_index=True, width="stretch")


def active_dashboard() -> dict[str, Any]:
    upload = st.session_state.upload
    return upload["dashboard"] if upload else example_dashboard()


def source_banner() -> None:
    upload = st.session_state.upload
    if upload:
        left, right = st.columns([4, 1])
        left.success(f"Sumber data: berkas CSV Anda ({upload['filename']})")
        if right.button("Kembali ke data contoh", width="stretch"):
            st.session_state.upload = None
            st.rerun()
    else:
        st.info("Sumber data: data contoh (7.881 baris uji dataset Bank Marketing UCI).")


def page_dashboard() -> None:
    st.title("Dasbor nasabah deposito")
    source_banner()
    data = active_dashboard()
    if not data["total_customers"]:
        st.warning("Belum ada baris yang bisa diperiksa. Lihat alasannya di menu Unggah CSV.")
        return
    cards = [
        ("Jumlah nasabah", number(data["total_customers"])),
        ("Prioritas dihubungi", number(data["priority_customers"])),
        ("Belum prioritas", number(data["not_priority_customers"])),
        ("Porsi prioritas", percent(data["priority_percent"])),
        ("Rata-rata peluang", percent(data["average_probability"])),
        ("Nilai tengah peluang", percent(data["median_probability"])),
        ("Perkiraan berminat", number(data["expected_customers"])),
        ("Peluang tertinggi", percent(data["highest_probability"])),
    ]
    for start in (0, 4):
        for column, (label, value) in zip(st.columns(4), cards[start : start + 4]):
            column.metric(label, value, border=True)

    left, right = st.columns(2)
    with left:
        st.subheader("Sebaran peluang")
        bar_chart(data["distribution"], "customers", "Jumlah nasabah", False, None)
        st.subheader("Menurut status perkawinan")
        bar_chart(data["by_marital"], "average_probability", "Rata-rata peluang", True, "-x")
    with right:
        st.subheader("Menurut pekerjaan")
        bar_chart(data["by_job"], "average_probability", "Rata-rata peluang", True, "-x")
        st.subheader("Menurut hasil penawaran sebelumnya")
        bar_chart(data["by_previous_offer"], "average_probability", "Rata-rata peluang", True, "-x")
    st.caption(
        "Peluang adalah alat bantu menentukan urutan tindak lanjut, bukan kepastian. "
        f"Nasabah menjadi prioritas bila peluangnya minimal {percent(get_model().threshold)}."
    )


def page_customers() -> None:
    st.title("Daftar nasabah")
    source_banner()
    data = active_dashboard()
    if not data["records"]:
        st.warning("Belum ada nasabah yang bisa ditampilkan.")
        return
    choice = st.radio(
        "Tampilkan", ["Semua", "Prioritas", "Belum prioritas"], horizontal=True
    )
    frame = pd.DataFrame(data["records"])
    if choice != "Semua":
        frame = frame[frame["is_priority"] == (choice == "Prioritas")]
    table = pd.DataFrame(
        {
            "No": range(1, len(frame) + 1),
            "Nasabah": frame["customer_id"].to_numpy(),
            "Peluang (%)": (frame["probability"] * 100).round(1).to_numpy(),
            "Status": frame["is_priority"].map({True: "Prioritas", False: "Belum prioritas"}).to_numpy(),
            "Pekerjaan": frame["job"].to_numpy(),
            "Status perkawinan": frame["marital"].to_numpy(),
            "Penawaran sebelumnya": frame["previous_offer"].to_numpy(),
        }
    )
    st.dataframe(table, hide_index=True, width="stretch", height=420)
    st.download_button(
        "Unduh daftar ini (CSV)",
        table.to_csv(index=False).encode("utf-8-sig"),
        "daftar-tindak-lanjut.csv",
        "text/csv",
    )
    st.subheader("Detail nasabah")
    groups = data["customers"]
    details = {
        "Semua": groups["priority"] + groups["not_priority"],
        "Prioritas": groups["priority"],
        "Belum prioritas": groups["not_priority"],
    }[choice]
    if details:
        st.caption("Detail tersedia untuk 100 nasabah teratas pada tiap kelompok.")
        picked = st.selectbox(
            "Pilih nasabah",
            details,
            format_func=lambda d: f"{d['customer_id']} | {percent(d['probability'])} | {d['priority_status']}",
        )
        show_detail(picked)


def page_upload() -> None:
    st.title("Unggah CSV nasabah")
    st.write("1. Unduh contoh berkas. 2. Isi data nasabah. 3. Unggah kembali di sini.")
    template = pd.DataFrame([EXAMPLE])[["customer_id", *FEATURE_COLUMNS]]
    st.download_button(
        "Unduh contoh berkas CSV",
        template.to_csv(index=False).encode("utf-8"),
        "template-bank-deposito.csv",
        "text/csv",
    )
    st.warning(
        "Aplikasi ini publik untuk keperluan belajar. Jangan unggah data nasabah asli. "
        "Berkas hanya diproses selama sesi ini dan tidak disimpan."
    )
    uploaded = st.file_uploader("Berkas CSV, maksimum 10 MB", type=["csv"])
    if uploaded and st.button("Periksa berkas", type="primary"):
        try:
            with st.spinner("Membersihkan data dan menghitung peluang..."):
                cleaning = BankDepositCleaner.from_bytes(
                    uploaded.getvalue(), require_target=False
                ).clean()
                results = get_model().predict_frame(cleaning.clean)
                dashboard = dash.aggregate_dashboard(cleaning.clean, results)
        except ValueError as exc:
            st.error(str(exc))
            return
        except Exception:
            st.error("Berkas belum dapat dibaca. Pastikan berkas berformat CSV, lalu coba lagi.")
            return
        st.session_state.upload = {
            "filename": uploaded.name,
            "dashboard": dashboard,
            "report": cleaning.report,
            "rejected": cleaning.rejected.head(20),
        }
        add_history(f"CSV: {uploaded.name}", results)

    upload = st.session_state.upload
    if upload:
        report = upload["report"]
        st.subheader(f"Hasil pemeriksaan {upload['filename']}")
        values = [
            ("Baris masuk", report["rows_in"]),
            ("Berhasil diperiksa", report["rows_clean"]),
            ("Perlu diperbaiki", report["rows_rejected"]),
            ("Prioritas dihubungi", upload["dashboard"]["priority_customers"]),
        ]
        for column, (label, value) in zip(st.columns(4), values):
            column.metric(label, number(value), border=True)
        for warning in report["warnings"]:
            st.info(warning)
        if not upload["rejected"].empty:
            st.markdown("**Baris yang perlu diperbaiki (maksimal 20 ditampilkan)**")
            st.dataframe(
                upload["rejected"][["_row_number", "rejection_reason"]].rename(
                    columns={"_row_number": "Baris di berkas", "rejection_reason": "Alasan"}
                ),
                hide_index=True,
                width="stretch",
            )
        st.success("Dasbor dan Daftar nasabah sekarang memakai berkas ini.")


def page_single() -> None:
    st.title("Cek satu nasabah")
    st.write("Isi data nasabah, lalu tekan **Hitung peluang**.")

    def choice(column: Any, label: str, name: str) -> str:
        options = [key for key in VALUE_LABELS[name] if key in CATEGORIES[name]]
        return column.selectbox(
            label,
            options,
            index=options.index(EXAMPLE[name]),
            format_func=lambda key: VALUE_LABELS[name].get(key, key),
        )

    with st.form("form_single"):
        payload: dict[str, Any] = {}
        a, b, c = st.columns(3)
        payload["customer_id"] = a.text_input("Kode nasabah (bebas)", "contoh-001", max_chars=128)
        payload["age"] = a.number_input("Usia", 10, 120, EXAMPLE["age"])
        payload["job"] = choice(a, "Pekerjaan", "job")
        payload["marital"] = choice(a, "Status perkawinan", "marital")
        payload["education"] = choice(a, "Pendidikan", "education")
        payload["default"] = choice(b, "Riwayat gagal bayar", "default")
        payload["housing"] = choice(b, "Memiliki kredit rumah", "housing")
        payload["loan"] = choice(b, "Memiliki pinjaman lain", "loan")
        payload["contact"] = choice(b, "Cara menghubungi", "contact")
        payload["month"] = choice(b, "Bulan kontak", "month")
        payload["day_of_week"] = choice(c, "Hari kontak", "day_of_week")
        payload["campaign"] = c.number_input("Jumlah kontak pada penawaran ini", 1, 100, 1)
        payload["pdays"] = c.number_input(
            "Hari sejak kontak sebelumnya", 0, 999, 999, help="999 berarti belum pernah dihubungi."
        )
        payload["previous"] = c.number_input("Jumlah kontak sebelumnya", 0, 100, 0)
        payload["poutcome"] = choice(c, "Hasil penawaran sebelumnya", "poutcome")
        with st.expander("Kondisi ekonomi (boleh dibiarkan)"):
            d, e = st.columns(2)
            payload["emp.var.rate"] = d.number_input("Perubahan tingkat pekerjaan", -10.0, 10.0, EXAMPLE["emp.var.rate"])
            payload["cons.price.idx"] = d.number_input("Indeks harga konsumen", 80.0, 110.0, EXAMPLE["cons.price.idx"], format="%.3f")
            payload["cons.conf.idx"] = d.number_input("Indeks kepercayaan konsumen", -80.0, 20.0, EXAMPLE["cons.conf.idx"])
            payload["euribor3m"] = e.number_input("Suku bunga Euribor 3 bulan", 0.0, 10.0, EXAMPLE["euribor3m"], format="%.3f")
            payload["nr.employed"] = e.number_input("Jumlah pekerja (ribu)", 4000.0, 6000.0, float(EXAMPLE["nr.employed"]))
        submitted = st.form_submit_button("Hitung peluang", type="primary")
    if submitted:
        try:
            result = get_model().predict_payload(payload)
        except ValueError as exc:
            st.error(str(exc))
            return
        st.session_state.single = {"payload": payload, "result": result}
        add_history("Formulir", [result])

    single = st.session_state.single
    if single:
        result = single["result"]
        detail = dash.build_customer_detail(single["payload"], result, rank=1)
        left, right = st.columns(2)
        left.metric("Peluang mengambil deposito", percent(result["probability"]), border=True)
        right.metric("Status", detail["priority_status"], border=True)
        show_detail(detail)


def page_assistant() -> None:
    st.title("Asisten deposito")
    st.caption(
        "Tanyakan syarat deposito BCA dan CIMB Niaga atau penjaminan LPS. "
        "Jawaban diambil dari dokumen resmi dan menampilkan sumbernya."
    )
    agent, failed = get_agent()
    if failed:
        st.warning("Dokumen berikut belum berhasil diunduh: " + "; ".join(failed))
        if st.button("Coba unduh lagi"):
            get_agent.clear()
            st.rerun()
    single = st.session_state.single
    use_customer = bool(single) and st.checkbox(
        "Sertakan nasabah terakhir dari menu Cek satu nasabah"
    )

    for message in st.session_state.chat:
        with st.chat_message(message["role"]):
            st.write(message["text"])
            if message.get("confidence") is not None:
                st.caption(
                    f"Kekuatan bukti dokumen: {message['confidence_label']} "
                    f"({percent(message['confidence'])})"
                )
            if message.get("sources"):
                with st.expander("Sumber resmi"):
                    for source in message["sources"]:
                        page = f", halaman {source['page']}" if source.get("page") else ""
                        st.markdown(f"- {source['publisher']}: [{source['title']}]({source['url']}){page}")

    question = st.chat_input("Contoh: Apa penalti jika deposito BCA dicairkan sebelum jatuh tempo?", max_chars=2000)
    if question:
        st.session_state.chat.append({"role": "user", "text": question})
        with st.spinner("Mencari di dokumen resmi..."):
            try:
                answer = agent.ask(question, single["payload"] if use_customer else None)
            except Exception:
                answer = {"answer": "Maaf, asisten sedang bermasalah. Silakan coba lagi."}
        st.session_state.chat.append(
            {
                "role": "assistant",
                "text": answer["answer"],
                "sources": answer.get("sources"),
                "confidence": answer.get("confidence_level"),
                "confidence_label": answer.get("confidence_label"),
            }
        )
        st.rerun()


def page_history() -> None:
    st.title("Riwayat pemeriksaan")
    st.caption("Riwayat hanya ada selama halaman ini terbuka dan hilang saat dimuat ulang.")
    if not st.session_state.history:
        st.info("Belum ada pemeriksaan pada sesi ini.")
        return
    st.dataframe(pd.DataFrame(st.session_state.history), hide_index=True, width="stretch")
    if st.button("Hapus riwayat"):
        st.session_state.history = []
        st.rerun()


for name, default in (("upload", None), ("single", None), ("history", []), ("chat", [])):
    st.session_state.setdefault(name, default)

navigation = st.navigation(
    [
        st.Page(page_dashboard, title="Dasbor", icon="📊", default=True),
        st.Page(page_customers, title="Daftar nasabah", icon="👥", url_path="daftar"),
        st.Page(page_upload, title="Unggah CSV", icon="📤", url_path="unggah"),
        st.Page(page_single, title="Cek satu nasabah", icon="🔎", url_path="cek"),
        st.Page(page_assistant, title="Asisten deposito", icon="💬", url_path="asisten"),
        st.Page(page_history, title="Riwayat pemeriksaan", icon="🕘", url_path="riwayat"),
    ]
)
with st.sidebar:
    st.markdown("### 🏦 Bank Deposito Advisor")
    st.caption("Final Project Kelompok 1. Alat bantu belajar, bukan nasihat keuangan.")
navigation.run()
