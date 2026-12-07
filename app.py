"""Streamlit interface for estimating project effort."""
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "artifacts" / "best_model.joblib"

st.set_page_config(page_title="Project Effort Estimator", page_icon="📊")
st.title("Прогноз трудоёмкости проекта")
st.write(
    "Учебный прототип для поддержки планирования ресурсов проектов "
    "по запуску новых продуктовых линеек."
)
st.caption(
    "Прогноз основан на учебных имитационных данных и не является "
    "нормативом или фактической оценкой конкретной компании."
)

if not MODEL_PATH.exists():
    st.error("Сохранённая модель не найдена. Сначала выполните: python src/train.py")
    st.stop()

model = joblib.load(MODEL_PATH)

with st.form("project_form"):
    left, right = st.columns(2)
    with left:
        work_packages = st.number_input("Количество пакетов работ", 8, 60, 25)
        complexity = st.selectbox("Сложность проекта (1–5)", [1, 2, 3, 4, 5], index=2)
        integrations = st.number_input("Количество интеграций", 1, 7, 3)
        departments = st.number_input("Количество подразделений", 2, 7, 4)
        team_size = st.number_input("Количество специалистов", 3, 15, 8)
    with right:
        resource_availability = st.slider(
            "Доступность ресурсов", 0.45, 1.0, 0.80, 0.01
        )
        test_scenarios = st.number_input(
            "Количество сценариев тестирования", 10, 120, 45
        )
        change_requests = st.number_input(
            "Ожидаемое количество изменений", 0, 15, 3
        )
        data_quality = st.selectbox(
            "Качество исходных данных (1–5)", [1, 2, 3, 4, 5], index=3
        )
    submitted = st.form_submit_button("Рассчитать трудоёмкость")

if submitted:
    input_data = pd.DataFrame(
        [
            {
                "work_packages": work_packages,
                "complexity": complexity,
                "integrations": integrations,
                "departments": departments,
                "team_size": team_size,
                "resource_availability": resource_availability,
                "test_scenarios": test_scenarios,
                "change_requests": change_requests,
                "data_quality": data_quality,
            }
        ]
    )
    predicted_hours = float(model.predict(input_data)[0])
    st.success(
        "Прогнозируемая трудоёмкость: "
        f"{predicted_hours:,.0f} человеко-часов".replace(",", " ")
    )
    st.markdown(
        "**Как использовать результат:** сопоставить прогноз с доступной "
        "трудоёмкостью команды. Если доступных человеко-часов недостаточно, "
        "можно пересмотреть распределение работ, состав команды или план."
    )
    st.warning(
        "Это вспомогательная оценка. Модель не прогнозирует вероятность "
        "срыва срока и не заменяет решение руководителя проекта."
    )
