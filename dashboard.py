from __future__ import annotations

from datetime import date, timedelta
from typing import Any

import pandas as pd
import plotly.express as px
import streamlit as st

from smart_forecast import SmartForecaster


LEVEL_LABELS = {
    "daily": "Günlük",
    "weekly": "Haftalık",
    "monthly": "Aylık",
}

LEVEL_HELP = {
    "daily": "Tek bir gün için tahmin üretir.",
    "weekly": "Seçilen tarih aralığını haftalık dönemlere toplar.",
    "monthly": "Seçilen tarih aralığını aylık dönemlere toplar.",
}


st.set_page_config(
    page_title="Türkiye Enerji Tahmin Dashboard",
    layout="wide",
)


@st.cache_resource(show_spinner=False)
def load_forecaster() -> SmartForecaster:
    return SmartForecaster(model_dir="models")


def format_number(value: float, suffix: str = "") -> str:
    return f"{value:,.2f}{suffix}".replace(",", "X").replace(".", ",").replace("X", ".")


def to_display_frame(frame: pd.DataFrame) -> pd.DataFrame:
    display = frame.copy()
    display["date"] = pd.to_datetime(display["date"]).dt.strftime("%Y-%m-%d")
    rename_map = {
        "date": "Tarih",
        "predicted_energy_consumption": "Tahmini Tüketim",
        "predicted_renewable_share_percent": "Yenilenebilir Pay (%)",
        "predicted_renewable_energy": "Yenilenebilir Enerji",
        "predicted_nonrenewable_energy": "Yenilenebilir Olmayan Enerji",
        "horizon": "Ufuk",
        "energy_model": "Tüketim Modeli",
        "renewable_model": "Yenilenebilir Modeli",
    }
    return display.rename(columns=rename_map)


def normalize_daily_result(result: dict[str, Any]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "date": result["date"],
                "predicted_energy_consumption": result["predicted_energy_consumption"],
                "predicted_renewable_share_percent": result[
                    "predicted_renewable_share_percent"
                ],
                "predicted_renewable_energy": result["predicted_renewable_energy"],
                "predicted_nonrenewable_energy": result[
                    "predicted_nonrenewable_energy"
                ],
                "horizon": result["routing"]["horizon_periods"],
                "energy_model": result["routing"]["energy_consumption"]["model"],
                "renewable_model": result["routing"]["renewable_share"]["model"],
            }
        ]
    )


def show_kpis(frame: pd.DataFrame) -> None:
    latest = frame.iloc[-1]
    total_energy = frame["predicted_energy_consumption"].sum()
    renewable_energy = frame["predicted_renewable_energy"].sum()
    nonrenewable_energy = frame["predicted_nonrenewable_energy"].sum()
    avg_share = frame["predicted_renewable_share_percent"].mean()

    cards = st.columns(4)
    cards[0].metric("Toplam tahmini tüketim", format_number(total_energy))
    cards[1].metric("Ortalama yenilenebilir pay", format_number(avg_share, "%"))
    cards[2].metric("Yenilenebilir enerji", format_number(renewable_energy))
    cards[3].metric("Yenilenebilir olmayan enerji", format_number(nonrenewable_energy))

    if len(frame) > 1:
        st.caption(
            "Kartlar seçilen aralığın toplam/ortalama değerlerini gösterir. "
            f"Son dönem tahmini: {format_number(latest['predicted_energy_consumption'])}."
        )


def show_routing(routing: dict[str, Any]) -> None:
    st.subheader("Model yönlendirme")
    st.caption(
        f"Seviye: {LEVEL_LABELS.get(routing['level'], routing['level'])} | "
        f"Ufuk: {routing['horizon_periods']} dönem"
    )

    cols = st.columns(2)
    targets = [
        ("energy_consumption", "Tüketim modeli"),
        ("renewable_share", "Yenilenebilir pay modeli"),
    ]
    for col, (target, title) in zip(cols, targets):
        info = routing[target]
        with col:
            st.info(
                f"**{title}:** `{info['model']}`\n\n"
                f"**Güvenilirlik:** `{info['reliability']}`\n\n"
                f"{info['reason']}"
            )


def show_charts(frame: pd.DataFrame) -> None:
    chart_data = frame.copy()
    chart_data["date"] = pd.to_datetime(chart_data["date"])

    energy_chart = px.line(
        chart_data,
        x="date",
        y="predicted_energy_consumption",
        markers=True,
        labels={
            "date": "Tarih",
            "predicted_energy_consumption": "Tahmini tüketim",
        },
        title="Tahmini enerji tüketimi",
    )
    energy_chart.update_layout(margin=dict(l=10, r=10, t=50, b=10))
    st.plotly_chart(energy_chart, use_container_width=True)

    left, right = st.columns(2)
    share_chart = px.line(
        chart_data,
        x="date",
        y="predicted_renewable_share_percent",
        markers=True,
        labels={
            "date": "Tarih",
            "predicted_renewable_share_percent": "Yenilenebilir pay (%)",
        },
        title="Yenilenebilir pay",
    )
    share_chart.update_layout(margin=dict(l=10, r=10, t=50, b=10))
    left.plotly_chart(share_chart, use_container_width=True)

    stacked = chart_data.melt(
        id_vars="date",
        value_vars=[
            "predicted_renewable_energy",
            "predicted_nonrenewable_energy",
        ],
        var_name="Kaynak",
        value_name="Tahmini enerji",
    )
    stacked["Kaynak"] = stacked["Kaynak"].map(
        {
            "predicted_renewable_energy": "Yenilenebilir",
            "predicted_nonrenewable_energy": "Yenilenebilir olmayan",
        }
    )
    source_chart = px.bar(
        stacked,
        x="date",
        y="Tahmini enerji",
        color="Kaynak",
        labels={"date": "Tarih"},
        title="Enerji kaynağı kırılımı",
    )
    source_chart.update_layout(margin=dict(l=10, r=10, t=50, b=10))
    right.plotly_chart(source_chart, use_container_width=True)


def forecast_daily(sf: SmartForecaster, target_date: date) -> tuple[pd.DataFrame, dict[str, Any]]:
    result = sf.predict_daily(target_date.isoformat())
    return normalize_daily_result(result), result["routing"]


def forecast_period(
    sf: SmartForecaster,
    level: str,
    start_date: date,
    end_date: date,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    if end_date < start_date:
        raise ValueError("Bitiş tarihi başlangıç tarihinden önce olamaz.")

    frame = sf.predict_period(
        start_date.isoformat(),
        end_date.isoformat(),
        level=level,
    )
    horizon = int(frame["horizon"].max())
    return frame, sf.route(level, horizon)


def main() -> None:
    st.title("Türkiye Elektrik Tüketimi Tahmin Dashboard")
    st.caption(
        "Akıllı yönlendirici, tahmin seviyesine ve ufka göre takvim veya lag modelini "
        "otomatik seçer."
    )

    try:
        sf = load_forecaster()
    except Exception as exc:
        st.error(
            "Modeller yüklenemedi. `models/` klasörünün ve bağımlılıkların hazır "
            f"olduğundan emin olun. Hata: {exc}"
        )
        st.stop()

    with st.sidebar:
        st.header("Tahmin ayarları")
        level = st.radio(
            "Tahmin seviyesi",
            options=list(LEVEL_LABELS.keys()),
            format_func=lambda value: LEVEL_LABELS[value],
            help="Günlük tek tarih, haftalık/aylık ise tarih aralığı kullanır.",
        )
        st.caption(LEVEL_HELP[level])

        default_start = date(2025, 3, 1)
        default_end = date(2025, 4, 15)

        if level == "daily":
            target_date = st.date_input("Tahmin tarihi", value=date(2025, 3, 12))
            run = st.button("Tahmin üret", type="primary", use_container_width=True)
        else:
            start_date = st.date_input("Başlangıç tarihi", value=default_start)
            end_default = default_end if level == "weekly" else date(2025, 12, 31)
            end_date = st.date_input("Bitiş tarihi", value=end_default)
            run = st.button("Tahmin üret", type="primary", use_container_width=True)

    if "forecast_frame" not in st.session_state or run:
        try:
            if level == "daily":
                frame, routing = forecast_daily(sf, target_date)
            else:
                frame, routing = forecast_period(sf, level, start_date, end_date)
        except ValueError as exc:
            st.warning(f"Tahmin üretilemedi: {exc}")
            st.stop()
        except Exception as exc:
            st.error(f"Beklenmeyen bir hata oluştu: {exc}")
            st.stop()

        st.session_state.forecast_frame = frame
        st.session_state.routing = routing
        st.session_state.level = level

    frame = st.session_state.forecast_frame
    routing = st.session_state.routing

    show_kpis(frame)
    show_routing(routing)
    show_charts(frame)

    st.subheader("Tahmin tablosu")
    display_frame = to_display_frame(frame)
    st.dataframe(display_frame, use_container_width=True, hide_index=True)

    csv = frame.to_csv(index=False).encode("utf-8")
    st.download_button(
        "CSV indir",
        data=csv,
        file_name=f"{st.session_state.level}_energy_forecast.csv",
        mime="text/csv",
        use_container_width=False,
    )


if __name__ == "__main__":
    main()
