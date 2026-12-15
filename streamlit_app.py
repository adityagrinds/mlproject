import base64
import base64
from html import escape
from pathlib import Path

import kagglehub
import numpy as np
import pandas as pd
import shap
import streamlit as st
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


FEATURES = [
    "est_diameter_min",
    "relative_velocity",
    "miss_distance",
    "absolute_magnitude",
]
REQUIRED_COLUMNS = ["id", "name", *FEATURES, "hazardous"]
DATASET_HANDLE = "sameepvani/nasa-nearest-earth-objects"
FEATURE_LABELS = {
    "est_diameter_min": "Estimated minimum diameter (km)",
    "relative_velocity": "Relative velocity (km/s)",
    "miss_distance": "Miss distance (km)",
    "absolute_magnitude": "Absolute magnitude",
}

st.set_page_config(page_title="Near-Earth Object Observatory", layout="wide")

@st.cache_data(show_spinner="Loading asteroid dataset...")
def load_data() -> pd.DataFrame:
    dataset_dir = Path(kagglehub.dataset_download(DATASET_HANDLE))
    csv_path = dataset_dir / "neo.csv"
    if not csv_path.is_file():
        raise FileNotFoundError(f"Expected dataset file was not found: {csv_path}")

    data = pd.read_csv(csv_path)
    missing_columns = [column for column in REQUIRED_COLUMNS if column not in data.columns]
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {missing_columns}")
    return data.dropna(subset=REQUIRED_COLUMNS).reset_index(drop=True)


@st.cache_resource(show_spinner="Training the hazardous-label classifier...")
def train_model() -> tuple[Pipeline, float, float]:
    data = load_data()
    features = data[FEATURES]
    target = data["hazardous"].astype(int)
    x_train, x_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=0.2,
        random_state=42,
        stratify=target,
    )

    model = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("smote", SMOTE(random_state=42)),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=100,
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)
    return (
        model,
        accuracy_score(y_test, predictions),
        f1_score(y_test, predictions),
    )


def class_one_shap_values(explainer: shap.TreeExplainer, row: np.ndarray) -> np.ndarray:
    values = explainer.shap_values(row)
    if isinstance(values, list):
        class_values = values[1] if len(values) > 1 else values[0]
    else:
        class_values = np.asarray(values)
        if class_values.ndim == 3:
            class_values = class_values[:, :, 1]
    return np.asarray(class_values).reshape(-1, len(FEATURES))[0]


def render_space_scene() -> None:
    project_dir = Path(__file__).parent
    earth_image = project_dir / "assets" / "earth-blue-marble.png"
    scene_file = project_dir / "assets" / "space_scene.html"
    if not earth_image.is_file():
        raise FileNotFoundError(f"NASA Earth texture was not found: {earth_image}")
    if not scene_file.is_file():
        raise FileNotFoundError(f"Three.js scene file was not found: {scene_file}")

    earth_texture = base64.b64encode(earth_image.read_bytes()).decode("ascii")
    scene_html = scene_file.read_text(encoding="utf-8").replace(
        "__EARTH_TEXTURE__",
        earth_texture,
    )
    st.html(scene_html, unsafe_allow_javascript=True)


def render_landing_page() -> None:
    landing_file = Path(__file__).parent / "landing_page.html"
    if not landing_file.is_file():
        raise FileNotFoundError(f"Landing page file was not found: {landing_file}")
    st.html(landing_file.read_text(encoding="utf-8"), unsafe_allow_javascript=True)


if st.query_params.get("view") != "dashboard":
    render_landing_page()
    st.stop()


st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Montserrat:ital,wght@0,100..900;1,100..900&family=Playfair+Display:ital,wght@0,400..900;1,400..900&family=Poppins:ital,wght@0,100;0,200;0,300;0,400;0,500;0,600;0,700;0,800;0,900;1,100;1,200;1,300;1,400;1,500;1,600;1,700;1,800;1,900&display=swap');

    :root {
        color-scheme: dark;
        --canvas: #050914;
        --panel: rgba(13, 23, 43, 0.78);
        --panel-strong: #0c172b;
        --line: rgba(151, 183, 226, 0.16);
        --text: #eef4ff;
        --muted: #98a9c5;
        --cyan: #83eaff;
        --blue: #9c9bff;
        --amber: #ffbc79;
        --rose: #ff8ba5;
    }

    body, .stApp, button, input {
        font-family: "Montserrat", "Poppins", sans-serif;
    }

    .stApp {
        position: static;
        color: var(--text);
        background:
            radial-gradient(ellipse at 82% 4%, rgba(61, 93, 198, 0.16), transparent 34rem),
            radial-gradient(ellipse at 8% 30%, rgba(28, 161, 181, 0.1), transparent 32rem),
            linear-gradient(rgba(5, 9, 20, 0.83), rgba(5, 9, 20, 0.9));
    }
    #root {
        position: relative;
        z-index: 1;
        min-height: 100vh;
        background: transparent !important;
    }
    [data-testid="stAppViewContainer"] { background: transparent; }
    [data-testid="stHeader"] { position: relative; z-index: 3; background: transparent; }
    [data-testid="stMain"] { position: relative; z-index: 2; background: transparent; }
    [data-testid="stSidebar"] {
        position: relative;
        z-index: 2;
        background: rgba(5, 10, 23, 0.72);
        backdrop-filter: blur(18px);
    }
    .block-container {
        position: relative;
        z-index: 2;
        max-width: 1240px;
        padding: 2rem 2rem 4rem;
    }
    #MainMenu, footer { visibility: hidden; }

    .dashboard-header {
        display: flex;
        align-items: flex-end;
        justify-content: space-between;
        gap: 2rem;
        margin: 0 0 1.5rem;
        padding: 0.6rem 0 1.5rem;
        border-bottom: 1px solid var(--line);
    }
    .dashboard-heading { max-width: 58rem; }
    .dashboard-eyebrow {
        margin: 0 0 0.7rem;
        color: var(--cyan);
        font-size: 0.7rem;
        font-weight: 700;
        letter-spacing: 0.18em;
        text-transform: uppercase;
    }
    .page-title {
        margin: 0;
        color: var(--text);
        font-family: "Playfair Display", Georgia, serif;
        font-size: clamp(2.15rem, 4.2vw, 3.65rem);
        font-weight: 500;
        letter-spacing: -0.045em;
        line-height: 1.08;
    }
    .page-subtitle {
        max-width: 45rem;
        margin: 0.8rem 0 0;
        color: #a9bad0;
        font-size: 0.98rem;
        line-height: 1.65;
    }
    .catalog-status {
        flex: none;
        padding-bottom: 0.25rem;
        color: var(--muted);
        font-size: 0.68rem;
        font-weight: 650;
        letter-spacing: 0.12em;
        text-align: right;
        text-transform: uppercase;
    }
    .catalog-status strong {
        display: block;
        margin-top: 0.35rem;
        color: var(--text);
        font-size: 1rem;
        letter-spacing: 0.02em;
    }
    .stMainBlockContainer > .stVerticalBlock > div:has(> .st-key-object_search) {
        position: sticky;
        top: 0.65rem;
        z-index: 20;
        margin: 0 0 1.5rem;
        padding: 1rem 1.2rem 1.15rem;
        border: 1px solid rgba(131, 234, 255, 0.2);
        border-radius: 1rem;
        background: rgba(7, 15, 28, 0.94);
        box-shadow: 0 14px 40px rgba(0, 0, 0, 0.24);
        -webkit-backdrop-filter: blur(18px);
        backdrop-filter: blur(18px);
    }
    .st-key-object_search {
        margin: 0;
        padding: 0;
        border: 0;
        background: transparent;
        box-shadow: none;
        -webkit-backdrop-filter: none;
        backdrop-filter: none;
    }
    .search-intro {
        display: flex;
        align-items: center;
        gap: 0.85rem;
    }
    .search-step {
        display: grid;
        width: 2rem;
        height: 2rem;
        flex: none;
        place-items: center;
        border: 1px solid rgba(131, 234, 255, 0.25);
        border-radius: 50%;
        color: var(--cyan);
        font-size: 0.7rem;
        font-weight: 700;
        letter-spacing: 0.04em;
    }
    .search-title {
        margin: 0;
        color: var(--text);
        font-size: 1rem;
        font-weight: 650;
        letter-spacing: -0.01em;
    }
    .search-help {
        margin: 0.15rem 0 0;
        color: var(--muted);
        font-size: 0.78rem;
    }
    .st-key-object_search [data-testid="stSelectbox"] {
        margin-top: 0.75rem;
    }
    .section-kicker {
        margin: 2rem 0 0.8rem;
        color: var(--muted);
        font-size: 0.7rem;
        font-weight: 700;
        letter-spacing: 0.14em;
        text-transform: uppercase;
    }
    .notice {
        margin: 1.2rem 0 1.5rem;
        padding: 0.95rem 1.1rem;
        border: 1px solid rgba(255, 203, 118, 0.25);
        border-radius: 0.9rem;
        color: #e7d4ae;
        background: rgba(109, 75, 28, 0.16);
        font-size: 0.88rem;
        line-height: 1.6;
    }
    .result-head {
        display: flex;
        align-items: end;
        justify-content: space-between;
        gap: 1rem;
        margin: 1.3rem 0 1.1rem;
    }
    .result-name {
        margin: 0;
        color: var(--text);
        font-family: "Playfair Display", Georgia, serif;
        font-size: clamp(1.6rem, 3vw, 2.3rem);
        font-weight: 680;
        letter-spacing: -0.04em;
    }
    .result-id {
        color: var(--muted);
        font-size: 0.82rem;
    }
    .status-card {
        min-height: 9.5rem;
        padding: 1.2rem 1.3rem;
        border: 1px solid var(--line);
        border-radius: 1rem;
        background: var(--panel);
    }
    .status-card.danger {
        border-color: rgba(255, 140, 156, 0.34);
        background: linear-gradient(145deg, rgba(87, 38, 55, 0.38), rgba(15, 29, 48, 0.72));
    }
    .status-card.safe {
        border-color: rgba(102, 227, 210, 0.25);
        background: linear-gradient(145deg, rgba(21, 76, 77, 0.32), rgba(15, 29, 48, 0.72));
    }
    .status-label {
        margin-bottom: 0.8rem;
        color: var(--muted);
        font-size: 0.68rem;
        font-weight: 700;
        letter-spacing: 0.12em;
        text-transform: uppercase;
    }
    .status-value {
        color: var(--text);
        font-size: 1.22rem;
        font-weight: 680;
    }
    .status-note {
        margin-top: 0.55rem;
        color: #9eafc5;
        font-size: 0.8rem;
        line-height: 1.5;
    }
    .factor {
        margin: 1rem 0 1.25rem;
    }
    .factor-top {
        display: flex;
        justify-content: space-between;
        gap: 1rem;
        margin-bottom: 0.45rem;
        color: #dce8f7;
        font-size: 0.84rem;
    }
    .factor-effect {
        color: var(--muted);
        font-size: 0.74rem;
    }
    .factor-track {
        height: 0.38rem;
        overflow: hidden;
        border-radius: 999px;
        background: rgba(142, 161, 187, 0.15);
    }
    .factor-fill {
        height: 100%;
        border-radius: inherit;
    }
    .factor-fill.positive {
        background: linear-gradient(90deg, #39bfae, var(--cyan));
    }
    .factor-fill.negative {
        background: linear-gradient(90deg, #6388dc, #9bb9ff);
    }
    [data-testid="stMetric"] {
        min-height: 7rem;
        padding: 1rem 1.1rem;
        border: 1px solid var(--line);
        border-radius: 1rem;
        background: linear-gradient(145deg, rgba(17, 34, 54, 0.92), rgba(12, 24, 40, 0.85));
    }
    [data-testid="stMetricLabel"] p {
        color: var(--muted);
        font-size: 0.76rem;
    }
    [data-testid="stMetricValue"] {
        color: var(--text);
        font-size: 1.45rem;
    }
    [data-testid="stTextInput"] input,
    [data-testid="stSelectbox"] [data-baseweb="select"] > div {
        min-height: 3rem;
        border-color: rgba(145, 162, 186, 0.24);
        border-radius: 0.8rem;
        color: var(--text);
        background: rgba(8, 18, 31, 0.78);
    }
    [data-testid="stDataFrame"] {
        overflow: hidden;
        border: 1px solid var(--line);
        border-radius: 0.9rem;
    }
    .stCaption, [data-testid="stCaptionContainer"] {
        color: var(--muted);
    }
    @media (max-width: 700px) {
        .block-container { padding: 1.2rem 1rem 2.5rem; }
        .dashboard-header {
            align-items: flex-start;
            flex-direction: column;
            gap: 1rem;
            margin-bottom: 1rem;
        }
        .catalog-status { text-align: left; }
        .catalog-status strong { display: inline; margin-left: 0.4rem; }
        .stMainBlockContainer > .stVerticalBlock > div:has(> .st-key-object_search) {
            top: 0.4rem;
            padding: 0.85rem 0.9rem 0.95rem;
        }
        .search-help { font-size: 0.72rem; }
        .result-head { align-items: flex-start; flex-direction: column; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

render_space_scene()

data = load_data()
model, test_accuracy, test_f1 = train_model()
hazardous_count = int(data["hazardous"].astype(bool).sum())


def render_earth_intro() -> None:
    if st.session_state.get("earth_intro_shown", False):
        return

    earth_image = Path(__file__).parent / "assets" / "earth-blue-marble.png"
    if not earth_image.is_file():
        raise FileNotFoundError(f"NASA Earth texture was not found: {earth_image}")
    earth_texture = base64.b64encode(earth_image.read_bytes()).decode("ascii")
    st.markdown(
        f"""
        <style>
        .earth-intro {{
            position: fixed;
            z-index: 1000000;
            inset: 0;
            display: grid;
            overflow: hidden;
            place-items: center;
            color: #eef6ff;
            background:
                radial-gradient(ellipse at 50% 45%, rgba(19, 62, 93, 0.38), transparent 38rem),
                radial-gradient(circle at 12% 18%, #d7efff 0 1px, transparent 1.5px),
                radial-gradient(circle at 76% 32%, #d7efff 0 1px, transparent 1.5px),
                radial-gradient(circle at 27% 74%, #d7efff 0 1px, transparent 1.5px),
                radial-gradient(circle at 84% 82%, #d7efff 0 1px, transparent 1.5px),
                #030812;
            animation: intro-dissolve 5.2s ease-in-out forwards;
            pointer-events: none;
        }}
        .earth-stage {{
            position: relative;
            display: grid;
            width: 100%;
            height: 100%;
            place-items: center;
            perspective: 1100px;
        }}
        .earth-orbit {{
            position: absolute;
            width: min(78vw, 35rem);
            aspect-ratio: 1;
            border: 1px solid rgba(119, 190, 235, 0.19);
            border-radius: 50%;
            box-shadow: 0 0 0 2.2rem rgba(119, 190, 235, 0.025);
            transform: rotateX(68deg) rotateZ(-18deg);
            animation: orbit-drift 5.2s ease-in-out forwards;
        }}
        .earth-globe {{
            position: relative;
            width: min(62vw, 25rem);
            aspect-ratio: 1;
            border: 1px solid rgba(160, 220, 255, 0.42);
            border-radius: 50%;
            background-image:
                linear-gradient(90deg, rgba(1, 7, 18, 0.78), transparent 46%, rgba(1, 7, 18, 0.55)),
                radial-gradient(circle at 33% 28%, transparent 35%, rgba(0, 0, 0, 0.62) 100%),
                url("data:image/png;base64,{earth_texture}");
            background-size: 100% 100%, 100% 100%, 200% 100%;
            background-position: center, center, 0% 50%;
            background-repeat: no-repeat;
            box-shadow:
                inset -2.5rem -0.5rem 4rem rgba(0, 0, 0, 0.72),
                inset 0 0 1.2rem rgba(167, 223, 255, 0.46),
                0 0 3rem rgba(68, 166, 255, 0.36),
                0 0 9rem rgba(46, 136, 217, 0.2);
            animation:
                earth-spin 11s linear infinite,
                earth-recede 4.7s cubic-bezier(0.18, 0.72, 0.25, 1) forwards;
        }}
        .earth-globe::after {{
            position: absolute;
            inset: -0.45rem;
            border: 1px solid rgba(122, 202, 255, 0.28);
            border-radius: inherit;
            box-shadow: 0 0 1.6rem rgba(70, 165, 255, 0.3);
            content: "";
        }}
        .earth-intro-copy {{
            position: absolute;
            bottom: 13vh;
            width: 100%;
            text-align: center;
            animation: copy-dissolve 3.2s ease-in forwards;
        }}
        .earth-intro-title {{
            color: #eaf5ff;
            font-size: clamp(0.72rem, 1.2vw, 0.9rem);
            font-weight: 700;
            letter-spacing: 0.25em;
        }}
        .earth-intro-subtitle {{
            margin-top: 0.7rem;
            color: #8ca9c5;
            font-size: 0.84rem;
            letter-spacing: 0.04em;
        }}
        .earth-credit {{
            position: absolute;
            right: 1.4rem;
            bottom: 1rem;
            color: rgba(159, 181, 204, 0.65);
            font-size: 0.62rem;
            letter-spacing: 0.04em;
        }}
        @keyframes earth-spin {{
            from {{ background-position: center, center, 0% 50%; }}
            to {{ background-position: center, center, 100% 50%; }}
        }}
        @keyframes earth-recede {{
            0% {{ transform: translateZ(0) scale(1); filter: brightness(1); }}
            58% {{ transform: translateZ(-260px) scale(0.72); filter: brightness(0.82); }}
            100% {{ transform: translateZ(-1300px) scale(0.1); filter: brightness(0.5); }}
        }}
        @keyframes orbit-drift {{
            0% {{ transform: rotateX(68deg) rotateZ(-18deg) scale(1); opacity: 0.8; }}
            100% {{ transform: rotateX(68deg) rotateZ(18deg) scale(0.28); opacity: 0; }}
        }}
        @keyframes copy-dissolve {{
            0%, 48% {{ opacity: 1; transform: translateY(0); }}
            100% {{ opacity: 0; transform: translateY(0.8rem); }}
        }}
        @keyframes intro-dissolve {{
            0%, 72% {{ opacity: 1; visibility: visible; }}
            100% {{ opacity: 0; visibility: hidden; }}
        }}
        @media (prefers-reduced-motion: reduce) {{
            .earth-intro {{ animation-duration: 0.4s; }}
            .earth-globe {{ animation-duration: 0.4s, 0.4s; }}
            .earth-orbit {{ animation-duration: 0.4s; }}
            .earth-intro-copy {{ animation-duration: 0.2s; }}
        }}
        </style>
        <div class="earth-intro">
            <div class="earth-stage">
                <div class="earth-orbit"></div>
                <div class="earth-globe"></div>
                <div class="earth-intro-copy">
                    <div class="earth-intro-title">NEO OBSERVATORY / SYSTEMS ONLINE</div>
                    <div class="earth-intro-subtitle">Mapping the near-Earth neighborhood</div>
                </div>
                <div class="earth-credit">Earth texture: NASA / GSFC Scientific Visualization Studio</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.session_state["earth_intro_shown"] = True


render_earth_intro()

st.markdown(
    f"""
    <header class="dashboard-header">
        <div class="dashboard-heading">
            <p class="dashboard-eyebrow">MISSION CONTROL / NEAR-EARTH OBJECTS</p>
            <h1 class="page-title">Near-Earth Object Observatory</h1>
            <p class="page-subtitle">
                Explore the asteroid catalog, review object measurements, and understand
                the factors behind each model classification.
            </p>
        </div>
        <div class="catalog-status">LOCAL CATALOG<strong>{len(data):,} objects</strong></div>
    </header>
    """,
    unsafe_allow_html=True,
)

object_indices = {
    f"{name} · ID {identifier}": index
    for index, name, identifier in zip(
        data.index,
        data["name"].astype(str),
        data["id"].astype(str),
    )
}
with st.container(key="object_search"):
    st.markdown(
        """
        <div class="search-intro">
            <span class="search-step">01</span>
            <div>
                <p class="search-title">Find an object</p>
                <p class="search-help">Search by asteroid name or catalog ID, then select a result.</p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    selected_object = st.selectbox(
        "Search and select an asteroid",
        options=list(object_indices),
        index=None,
        placeholder="Try “433 Eros” or a catalog ID",
        help="Searches all asteroid records included in this dataset.",
        key="asteroid_selection",
        label_visibility="collapsed",
    )

selected_index = object_indices[selected_object] if selected_object is not None else None

overview_columns = st.columns(4)
overview_columns[0].metric("Objects in dataset", f"{len(data):,}")
overview_columns[1].metric("Hazardous labels", f"{hazardous_count:,}")
overview_columns[2].metric("Holdout F1 score", f"{test_f1:.1%}")
overview_columns[3].metric("Holdout accuracy", f"{test_accuracy:.1%}")

st.markdown(
    """
    <div class="notice">
        <strong>Important:</strong> “Potentially hazardous” is a dataset classification,
        not a prediction that an asteroid will hit Earth. The model score is not an
        impact probability.
    </div>
    """,
    unsafe_allow_html=True,
)

if selected_index is None:
    st.caption("Choose an asteroid above to inspect its record and model explanation.")
    st.markdown('<p class="section-kicker">Dataset preview</p>', unsafe_allow_html=True)
    st.dataframe(
        data[["name", "id", "est_diameter_min", "relative_velocity", "miss_distance", "hazardous"]]
        .head(8)
        .rename(
            columns={
                "name": "Asteroid",
                "id": "Catalog ID",
                "est_diameter_min": "Min. diameter (km)",
                "relative_velocity": "Velocity (km/s)",
                "miss_distance": "Miss distance (km)",
                "hazardous": "Dataset label",
            }
        ),
        width="stretch",
        hide_index=True,
    )
else:
    asteroid = data.loc[selected_index]
    input_features = asteroid[FEATURES].to_frame().T.astype(float)
    predicted_label = int(model.predict(input_features)[0])
    hazardous_score = float(model.predict_proba(input_features)[0, 1])
    dataset_hazardous = bool(asteroid["hazardous"])
    dataset_label = "Potentially hazardous" if dataset_hazardous else "Not labeled hazardous"
    predicted_text = "Potentially hazardous" if predicted_label else "Not labeled hazardous"
    status_class = "danger" if predicted_label else "safe"
    asteroid_name = escape(str(asteroid["name"]))
    asteroid_id = escape(str(asteroid["id"]))

    st.markdown(
        f"""
        <div class="result-head">
            <div>
                <p class="section-kicker">02 &nbsp; Object profile</p>
                <h2 class="result-name">{asteroid_name}</h2>
            </div>
            <div class="result-id">CATALOG ID&nbsp; {asteroid_id}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    result_columns = st.columns([1, 1, 0.8])
    with result_columns[0]:
        st.markdown(
            f"""
            <div class="status-card {'danger' if dataset_hazardous else 'safe'}">
                <div class="status-label">Dataset record</div>
                <div class="status-value">{dataset_label}</div>
                <div class="status-note">Label stored with this asteroid in the source dataset.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with result_columns[1]:
        st.markdown(
            f"""
            <div class="status-card {status_class}">
                <div class="status-label">Model classification</div>
                <div class="status-value">{predicted_text}</div>
                <div class="status-note">Prediction from the notebook's Random Forest pipeline.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with result_columns[2]:
        st.metric("Hazardous-class score", f"{hazardous_score:.1%}")
        st.caption("Model score only — not impact probability.")

    st.markdown('<p class="section-kicker">03 &nbsp; Measured properties</p>', unsafe_allow_html=True)
    feature_columns = st.columns(4)
    feature_formats = {
        "est_diameter_min": "{:.4f} km",
        "relative_velocity": "{:,.2f} km/s",
        "miss_distance": "{:,.0f} km",
        "absolute_magnitude": "{:.2f}",
    }
    for column, feature in zip(feature_columns, FEATURES):
        column.metric(
            FEATURE_LABELS[feature],
            feature_formats[feature].format(float(asteroid[feature])),
        )

    st.markdown('<p class="section-kicker">04 &nbsp; What influenced the model?</p>', unsafe_allow_html=True)
    classifier = model.named_steps["classifier"]
    explainer = shap.TreeExplainer(classifier)
    scaled_features = model.named_steps["scaler"].transform(input_features)
    contributions = class_one_shap_values(explainer, scaled_features)
    explanations = pd.DataFrame(
        {
            "Feature": [FEATURE_LABELS[feature] for feature in FEATURES],
            "Asteroid value": [float(asteroid[feature]) for feature in FEATURES],
            "Contribution": contributions,
        }
    ).sort_values("Contribution", key=lambda values: values.abs(), ascending=False)

    max_contribution = float(explanations["Contribution"].abs().max()) or 1.0
    for explanation in explanations.itertuples(index=False):
        positive = explanation.Contribution >= 0
        direction = "supports hazardous label" if positive else "supports non-hazardous label"
        fill_class = "positive" if positive else "negative"
        width = max(5.0, abs(float(explanation.Contribution)) / max_contribution * 100)
        st.markdown(
            f"""
            <div class="factor">
                <div class="factor-top">
                    <span>{escape(explanation.Feature)}</span>
                    <span>{direction}</span>
                </div>
                <div class="factor-track">
                    <div class="factor-fill {fill_class}" style="width: {width:.1f}%"></div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    st.caption(
        "Feature contributions explain the classifier's decision; they are not physical "
        "causes of an impact. The hazardous label does not mean a collision is expected."
    )

with st.expander("About the model and its limits"):
    st.write(
        "The classifier is a Random Forest trained on asteroid diameter, relative velocity, "
        "miss distance, and absolute magnitude. Holdout metrics measure how well it reproduces "
        "the dataset's hazardous label; they do not measure real-world impact forecasting."
    )
    st.markdown(
        "[For current close-approach and impact-risk information, visit NASA/JPL CNEOS.](https://cneos.jpl.nasa.gov/)"
    )
