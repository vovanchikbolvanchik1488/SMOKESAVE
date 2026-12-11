
"""
SMOKESAFE
Система моніторингу якості повітря та аналізу PM2.5 / PM10.

Освітній дослідницький прототип.
Не є офіційною системою оцінювання якості повітря.
"""

import io
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st




st.set_page_config(
    page_title="SMOKESAFE",
    page_icon="🌫️",
    layout="wide"
)

st.title("🌫️ SMOKESAFE")
st.subheader(
    "Моніторинг якості повітря та аналіз забруднення димом"
)

st.markdown(
    """
    Програма аналізує концентрацію дрібнодисперсних частинок
    PM2.5 і PM10, відображає динаміку вимірювань
    та формує попередження за заданими користувачем порогами.
    """
)




def generate_demo_data():
    """
    Створює умовні вимірювання для перевірки програми.

    Ці дані є штучними, а не реальними вимірюваннями.
    """

    rng = np.random.default_rng(42)

    count = 96

    timestamps = pd.date_range(
        end=pd.Timestamp.now().floor("h"),
        periods=count,
        freq="h"
    )

    # Умовна зміна концентрації частинок.
    base = 12 + 5 * np.sin(
        np.linspace(0, 4 * np.pi, count)
    )

    # Умовний епізод підвищеного забруднення.
    smoke_event = np.zeros(count)
    smoke_event[55:78] = np.linspace(5, 65, 23)
    smoke_event[78:90] = np.linspace(65, 8, 12)

    pm25 = np.maximum(
        0,
        base + smoke_event + rng.normal(0, 2, count)
    )

    pm10 = np.maximum(
        pm25,
        pm25 * 1.7 + rng.normal(0, 3, count)
    )

    temperature = (
        25
        + 7 * np.sin(np.linspace(0, 2 * np.pi, count))
        + rng.normal(0, 1, count)
    )

    humidity = np.clip(
        55 - 0.5 * (temperature - 25)
        + rng.normal(0, 3, count),
        20,
        90
    )

    return pd.DataFrame({
        "timestamp": timestamps,
        "pm25": pm25,
        "pm10": pm10,
        "temperature": temperature,
        "humidity": humidity
    })




def prepare_data(data):
    """
    Перевіряє структуру таблиці та готує дані
    до математичного аналізу.
    """

    required_columns = ["timestamp", "pm25"]

    for column in required_columns:
        if column not in data.columns:
            raise ValueError(
                f"Відсутня обов'язкова колонка: {column}"
            )

    data = data.copy()

    data["timestamp"] = pd.to_datetime(
        data["timestamp"],
        errors="coerce"
    )

    numeric_columns = [
        "pm25",
        "pm10",
        "temperature",
        "humidity"
    ]

    for column in numeric_columns:
        if column in data.columns:
            data[column] = pd.to_numeric(
                data[column],
                errors="coerce"
            )

            data[column] = data[column].replace(
                [np.inf, -np.inf],
                np.nan
            )

    # Видаляємо записи без часу або PM2.5.
    data = data.dropna(
        subset=["timestamp", "pm25"]
    )

    # Концентрація частинок не може бути від'ємною.
    data = data[data["pm25"] >= 0]

    if "pm10" in data.columns:
        data = data[
            (data["pm10"].isna()) |
            (data["pm10"] >= 0)
        ]

    if "temperature" in data.columns:
        data = data[
            (data["temperature"].isna()) |
            (
                (data["temperature"] >= -80) &
                (data["temperature"] <= 80)
            )
        ]

    if "humidity" in data.columns:
        data = data[
            (data["humidity"].isna()) |
            (
                (data["humidity"] >= 0) &
                (data["humidity"] <= 100)
            )
        ]

    data = data.sort_values("timestamp")

    data = data.drop_duplicates(
        subset=["timestamp"],
        keep="last"
    )

    if data.empty:
        raise ValueError(
            "Після перевірки не залишилося коректних даних."
        )

    return data.reset_index(drop=True)




def calculate_statistics(values):
    """
    Розраховує статистичні характеристики.
    """

    values = pd.to_numeric(
        values,
        errors="coerce"
    ).dropna().to_numpy(dtype=float)

    if len(values) == 0:
        return None

    return {
        "count": len(values),
        "mean": float(np.mean(values)),
        "variance": float(np.var(values)),
        "std": float(np.std(values)),
        "minimum": float(np.min(values)),
        "maximum": float(np.max(values))
    }


def add_moving_average(data, window):
    """
    Розраховує ковзне середнє PM2.5.
    """

    result = data.copy()

    result["pm25_average"] = (
        result["pm25"]
        .rolling(window=window, min_periods=1)
        .mean()
    )

    if "pm10" in result.columns:
        result["pm10_average"] = (
            result["pm10"]
            .rolling(window=window, min_periods=1)
            .mean()
        )

    return result




st.sidebar.header("⚙️ Налаштування")

data_source = st.sidebar.radio(
    "Джерело даних",
    [
        "Демонстраційні дані",
        "Завантажити CSV-файл"
    ]
)

is_demo = data_source == "Демонстраційні дані"

try:
    if is_demo:
        raw_data = generate_demo_data()

        st.info(
            "Демонстраційний режим: показані штучно "
            "згенеровані дані, а не реальні вимірювання."
        )

    else:
        uploaded_file = st.sidebar.file_uploader(
            "Оберіть CSV-файл",
            type=["csv"]
        )

        if uploaded_file is None:
            st.warning(
                "Завантажте CSV-файл, щоб розпочати аналіз."
            )
            st.stop()

        raw_data = pd.read_csv(uploaded_file)

    data = prepare_data(raw_data)

except (ValueError, pd.errors.ParserError, UnicodeDecodeError) as error:
    st.error(f"Помилка обробки даних: {error}")
    st.stop()




st.sidebar.header("Параметри аналізу")

threshold = st.sidebar.number_input(
    "Порогове значення PM2.5, мкг/м³",
    min_value=1.0,
    max_value=1000.0,
    value=35.0,
    step=1.0
)

window = st.sidebar.slider(
    "Кількість вимірювань для ковзного середнього",
    min_value=1,
    max_value=24,
    value=6
)

data = add_moving_average(data, window)




last_value = float(data["pm25"].iloc[-1])
last_average = float(data["pm25_average"].iloc[-1])

st.header("📊 Поточний стан моніторингу")

col1, col2, col3 = st.columns(3)

col1.metric(
    "Останнє PM2.5",
    f"{last_value:.1f} мкг/м³"
)

col2.metric(
    "Ковзне середнє PM2.5",
    f"{last_average:.1f} мкг/м³"
)

col3.metric(
    "Кількість вимірювань",
    len(data)
)

if last_value >= threshold:
    st.error(
        "⚠️ УВАГА: останнє значення PM2.5 "
        "досягло або перевищило заданий поріг."
    )
else:
    st.success(
        "Останнє значення PM2.5 нижче "
        "заданого порога програми."
    )

if last_average >= threshold:
    st.warning(
        "Ковзне середнє також досягло або "
        "перевищило заданий поріг."
    )




st.header("📈 Статистичний аналіз")

statistics = calculate_statistics(data["pm25"])

if statistics is not None:

    a, b, c, d = st.columns(4)

    a.metric(
        "Середнє",
        f"{statistics['mean']:.2f}"
    )

    b.metric(
        "Дисперсія",
        f"{statistics['variance']:.2f}"
    )

    c.metric(
        "Стандартне відхилення",
        f"{statistics['std']:.2f}"
    )

    d.metric(
        "Максимум",
        f"{statistics['maximum']:.2f}"
    )




st.header("Графік концентрації PM2.5")

fig, ax = plt.subplots(figsize=(12, 5))

ax.plot(
    data["timestamp"],
    data["pm25"],
    label="PM2.5",
    color="darkorange",
    alpha=0.65
)

ax.plot(
    data["timestamp"],
    data["pm25_average"],
    label="Ковзне середнє",
    color="darkred",
    linewidth=2
)

ax.axhline(
    threshold,
    color="red",
    linestyle="--",
    label="Заданий поріг"
)

ax.set_xlabel("Час")
ax.set_ylabel("Концентрація, мкг/м³")
ax.set_title("Зміна концентрації PM2.5")
ax.grid(alpha=0.3)
ax.legend()

fig.autofmt_xdate()

st.pyplot(fig)
plt.close(fig)




if "pm10" in data.columns:

    st.header("Графік концентрації PM10")

    fig, ax = plt.subplots(figsize=(12, 4))

    ax.plot(
        data["timestamp"],
        data["pm10"],
        color="royalblue",
        label="PM10"
    )

    if "pm10_average" in data.columns:
        ax.plot(
            data["timestamp"],
            data["pm10_average"],
            color="navy",
            linewidth=2,
            label="Ковзне середнє PM10"
        )

    ax.set_xlabel("Час")
    ax.set_ylabel("Концентрація, мкг/м³")
    ax.set_title("Зміна концентрації PM10")
    ax.grid(alpha=0.3)
    ax.legend()

    fig.autofmt_xdate()

    st.pyplot(fig)
    plt.close(fig)




if "temperature" in data.columns:

    st.header("Температура повітря")

    fig, ax = plt.subplots(figsize=(12, 4))

    ax.plot(
        data["timestamp"],
        data["temperature"],
        color="orangered"
    )

    ax.set_xlabel("Час")
    ax.set_ylabel("Температура, °C")
    ax.grid(alpha=0.3)

    fig.autofmt_xdate()

    st.pyplot(fig)
    plt.close(fig)


if "humidity" in data.columns:

    st.header("Відносна вологість")

    fig, ax = plt.subplots(figsize=(12, 4))

    ax.plot(
        data["timestamp"],
        data["humidity"],
        color="teal"
    )

    ax.set_xlabel("Час")
    ax.set_ylabel("Вологість, %")
    ax.set_ylim(0, 100)
    ax.grid(alpha=0.3)

    fig.autofmt_xdate()

    st.pyplot(fig)
    plt.close(fig)




st.header("Гістограма розподілу PM2.5")

fig, ax = plt.subplots(figsize=(9, 4))

ax.hist(
    data["pm25"],
    bins=15,
    color="orange",
    edgecolor="black",
    alpha=0.8
)

ax.set_xlabel("PM2.5, мкг/м³")
ax.set_ylabel("Кількість вимірювань")
ax.set_title("Розподіл значень PM2.5")
ax.grid(axis="y", alpha=0.3)

st.pyplot(fig)
plt.close(fig)




st.header("📋 Таблиця вимірювань")

st.dataframe(
    data,
    use_container_width=True
)




st.header("📥 Експорт результатів")

csv_buffer = io.BytesIO()

data.to_csv(
    csv_buffer,
    index=False,
    encoding="utf-8-sig"
)

st.download_button(
    label="Завантажити результати CSV",
    data=csv_buffer.getvalue(),
    file_name="smokesafe_results.csv",
    mime="text/csv"
)

report = f"""
SMOKESAFE — ЗВІТ АНАЛІЗУ

Кількість вимірювань: {statistics['count']}

Останнє PM2.5: {last_value:.2f} мкг/м³

Ковзне середнє PM2.5: {last_average:.2f} мкг/м³

Середнє PM2.5: {statistics['mean']:.2f} мкг/м³

Дисперсія: {statistics['variance']:.2f}

Стандартне відхилення: {statistics['std']:.2f}

Мінімум: {statistics['minimum']:.2f}

Максимум: {statistics['maximum']:.2f}

Заданий поріг: {threshold:.2f} мкг/м³

Примітка:
Це освітній дослідницький аналіз.
Порогове значення встановлюється користувачем.
Результати не є офіційною оцінкою якості повітря.
"""

st.download_button(
    label="Завантажити текстовий звіт",
    data=report,
    file_name="smokesafe_report.txt",
    mime="text/plain"
)



st.divider()

st.caption(
    """
    SMOKESAFE | GENIUS Olympiad Ukraine 2027

    Програмний дослідницький прототип для аналізу
    концентрації дрібнодисперсних частинок у повітрі.

    Програма не замінює офіційні джерела інформації
    про якість повітря та надзвичайні ситуації.
    """
)