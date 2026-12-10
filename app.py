import os
import io
import tempfile
from pathlib import Path
from datetime import datetime

import streamlit as st
from dotenv import load_dotenv
from groq import Groq
from faster_whisper import WhisperModel

from reportlab.lib.pagesizes import A4
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    HRFlowable
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont


# =====================================================
# 1. CONFIGURATION
# =====================================================

load_dotenv()

APP_NAME = "VOXAI 26"
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = "openai/gpt-oss-20b"
GROQ_STT_MODEL = "whisper-large-v3"

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "uploads"
REPORT_DIR = BASE_DIR / "reports"

UPLOAD_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)

SUPPORTED_LANGUAGES = [
    "English",
    "Tamil",
    "Hindi",
    "Telugu",
    "Malayalam",
    "Kannada",
    "Bengali",
    "Marathi",
    "French",
    "Spanish"
]

LANGUAGE_CODES = {
    "English": "en",
    "Tamil": "ta",
    "Hindi": "hi",
    "Telugu": "te",
    "Malayalam": "ml",
    "Kannada": "kn",
    "Bengali": "bn",
    "Marathi": "mr",
    "French": "fr",
    "Spanish": "es"
}

SUPPORTED_FORMATS = [
    "mp3", "wav", "m4a", "mp4", "ogg", "flac"
]


# =====================================================
# 2. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="VOXAI 26 | AI Voice Studio",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# =====================================================
# 3. CUSTOM UI DESIGN
# =====================================================

st.markdown("""
<style>

.stApp {
    background:
        radial-gradient(circle at 10% 5%,
        #142b64 0%, transparent 35%),
        radial-gradient(circle at 90% 10%,
        #152b70 0%, transparent 35%),
        #070f29;
    color: #ffffff;
}

header[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    max-width: 1250px;
    padding-top: 1.5rem;
    padding-bottom: 3rem;
}

.main-title {
    text-align: center;
    font-size: 55px;
    font-weight: 900;
    letter-spacing: 3px;
    color: #ffffff;
    text-shadow: 0 0 25px #00d9ff;
    margin-bottom: 0;
}

.sub-title {
    text-align: center;
    color: #8deaff;
    font-size: 17px;
    letter-spacing: 2px;
    margin-bottom: 30px;
}

.section-card {
    background: rgba(18, 39, 91, 0.78);
    border: 1px solid rgba(85, 164, 255, 0.35);
    border-radius: 20px;
    padding: 24px;
    box-shadow: 0 8px 30px rgba(0, 0, 0, 0.2);
    margin-bottom: 18px;
}

.section-heading {
    font-size: 23px;
    font-weight: 800;
    color: #ffffff;
    margin-bottom: 12px;
}

.small-info {
    color: #9db8e9;
    font-size: 13px;
}

.stFileUploader {
    background: rgba(15, 31, 76, 0.7);
    border: 2px dashed #278aff;
    border-radius: 15px;
    padding: 12px;
}

.stSelectbox label,
.stFileUploader label {
    color: #ffffff !important;
}

.stSelectbox div[data-baseweb="select"] {
    background-color: #ffffff;
    border-radius: 10px;
}

.stSelectbox div[data-baseweb="select"] * {
    color: #10234b;
}

.stButton > button {
    background: linear-gradient(110deg,
        #00d9e8, #247bff, #a34bff);
    color: white;
    border: none;
    border-radius: 14px;
    min-height: 52px;
    font-size: 17px;
    font-weight: 800;
    width: 100%;
    transition: 0.3s;
}

.stButton > button:hover {
    box-shadow: 0 0 25px #00cfff;
    transform: translateY(-2px);
    color: white;
}

/* Tabs: make labels bright and bold on dark background */
[data-baseweb="tab"],
[data-baseweb="tab"] *,
[role="tab"],
[role="tab"] *,
[data-testid="stTab"],
[data-testid="stTab"] *,
.stTabs button,
.stTabs button * {
    color: #e6f0ff !important;
    font-weight: 800 !important;
    font-size: 16px !important;
    opacity: 1 !important;
}

[data-baseweb="tab"][aria-selected="true"],
[data-baseweb="tab"][aria-selected="true"] *,
[role="tab"][aria-selected="true"],
[role="tab"][aria-selected="true"] *,
[data-testid="stTab"][aria-selected="true"],
[data-testid="stTab"][aria-selected="true"] *,
.stTabs button[aria-selected="true"],
.stTabs button[aria-selected="true"] * {
    color: #00e0ff !important;
}

[data-baseweb="tab-highlight"] {
    background-color: #00e0ff !important;
}

/* Download buttons */
.stDownloadButton button,
[data-testid="stDownloadButton"] button {
    background: linear-gradient(110deg,
        #00d9e8, #247bff, #a34bff) !important;
    border: none !important;
    border-radius: 14px !important;
    min-height: 48px;
}

.stDownloadButton button *,
[data-testid="stDownloadButton"] button * {
    color: #ffffff !important;
    font-weight: 800 !important;
}

/* Expander header: dark box, bright text */
[data-testid="stExpander"] details summary {
    background: rgba(12, 30, 72, 0.9) !important;
    border-radius: 10px;
}

[data-testid="stExpander"] details summary,
[data-testid="stExpander"] details summary * {
    color: #e6f0ff !important;
    font-weight: 700 !important;
    opacity: 1 !important;
}

/* Result box (st.container with border=True) */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background: rgba(12, 30, 72, 0.9);
    border: 1px solid #2879d8;
    border-radius: 18px;
    padding: 12px;
    min-height: 180px;
}

.footer {
    text-align: center;
    color: #6f91c9;
    font-size: 12px;
    padding: 30px 0 10px;
}

hr {
    border-color: #244c8a;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# 4. AI MODEL
# =====================================================

@st.cache_resource(show_spinner="Loading AI speech model...")
def load_whisper_model():

    return WhisperModel(
        "small",
        device="cpu",
        compute_type="int8"
    )


def get_groq_client():

    if not GROQ_API_KEY:
        raise ValueError(
            "GROQ_API_KEY is missing. Please check your .env file."
        )

    return Groq(api_key=GROQ_API_KEY)


# =====================================================
# 5. AUDIO TRANSCRIPTION
# =====================================================

def normalize_language(value):

    """Groq may return 'tamil' or 'ta'. Always give back a code."""

    if not value:
        return "unknown"

    value = str(value).strip().lower()

    name_to_code = {
        name.lower(): code
        for name, code in LANGUAGE_CODES.items()
    }

    return name_to_code.get(value, value)


def transcribe_with_groq(uploaded_file, language_code):

    audio_bytes = uploaded_file.getvalue()

    if len(audio_bytes) > 24 * 1024 * 1024:
        raise ValueError("File is too large for Groq (25 MB limit).")

    client = get_groq_client()

    request = {
        "file": (uploaded_file.name, audio_bytes),
        "model": GROQ_STT_MODEL,
        "response_format": "verbose_json",
        "temperature": 0.0
    }

    if language_code:
        request["language"] = language_code

    response = client.audio.transcriptions.create(**request)

    transcript = (getattr(response, "text", "") or "").strip()

    if not transcript:
        raise ValueError(
            "No speech detected. Please upload another audio file."
        )

    timestamps = []

    for seg in (getattr(response, "segments", None) or []):

        get = seg.get if isinstance(seg, dict) else (
            lambda key, default=None: getattr(seg, key, default)
        )

        timestamps.append({
            "start": get("start", 0),
            "end": get("end", 0),
            "text": str(get("text", "")).strip()
        })

    return {
        "text": transcript,
        "detected_language": normalize_language(
            language_code or getattr(response, "language", "")
        ),
        "language_probability": None,
        "duration": float(getattr(response, "duration", 0) or 0),
        "timestamps": timestamps,
        "engine": f"Groq {GROQ_STT_MODEL}"
    }


def transcribe_locally(uploaded_file, language_code):

    suffix = Path(uploaded_file.name).suffix.lower()

    model = load_whisper_model()

    temp_path = None

    try:

        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=suffix
        ) as temp_file:

            temp_file.write(uploaded_file.getvalue())
            temp_path = temp_file.name

        segments, info = model.transcribe(
            temp_path,
            language=language_code,
            beam_size=5,
            vad_filter=True
        )

        transcript_parts = []
        timestamps = []

        for segment in segments:

            text = segment.text.strip()

            if text:

                transcript_parts.append(text)

                timestamps.append({
                    "start": segment.start,
                    "end": segment.end,
                    "text": text
                })

        transcript = " ".join(transcript_parts)

        if not transcript:
            raise ValueError(
                "No speech detected. Please upload another audio file."
            )

        return {
            "text": transcript,
            "detected_language": info.language,
            "language_probability": info.language_probability,
            "duration": info.duration,
            "timestamps": timestamps,
            "engine": "Local Whisper (small)"
        }

    finally:

        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)


def transcribe_audio(uploaded_file, source_language):

    suffix = Path(uploaded_file.name).suffix.lower()

    if suffix.replace(".", "") not in SUPPORTED_FORMATS:
        raise ValueError("Unsupported audio format.")

    language_code = None

    if source_language != "Auto Detect":
        language_code = LANGUAGE_CODES[source_language]

    # 1st choice: Groq Whisper Large V3 (most accurate)
    try:
        return transcribe_with_groq(uploaded_file, language_code)

    except Exception as groq_error:

        st.warning(
            f"Groq speech model not available ({groq_error}). "
            "Using local model instead."
        )

        return transcribe_locally(uploaded_file, language_code)


# =====================================================
# 6. TRANSLATION
# =====================================================

def translate_text(text, target_language):

    client = get_groq_client()

    response = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a professional multilingual translator. "
                    "Translate the supplied speech transcript accurately. "
                    "Preserve its meaning, tone, names and numbers. "
                    "Return only the translated text."
                )
            },
            {
                "role": "user",
                "content": (
                    f"Translate the following text into "
                    f"{target_language}:\n\n{text}"
                )
            }
        ],
        temperature=0.2
    )

    return response.choices[0].message.content.strip()


# =====================================================
# 7. AI SUMMARY
# =====================================================

def generate_summary(text, language_name):

    client = get_groq_client()

    response = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are an expert meeting and audio summarizer. "
                    "Create a clear, concise summary in the same language "
                    "as the original transcript. Include key points and "
                    "important information. Do not invent facts."
                )
            },
            {
                "role": "user",
                "content": text
            }
        ],
        temperature=0.3
    )

    return response.choices[0].message.content.strip()


# =====================================================
# 8. PDF GENERATOR
# =====================================================

def generate_pdf(title, content):

    buffer = io.BytesIO()

    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=45,
        leftMargin=45,
        topMargin=50,
        bottomMargin=45
    )

    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "CustomTitle",
        parent=styles["Title"],
        fontSize=23,
        textColor=colors.HexColor("#173E83"),
        alignment=TA_CENTER,
        spaceAfter=18
    )

    body_style = ParagraphStyle(
        "CustomBody",
        parent=styles["BodyText"],
        fontSize=10,
        leading=16,
        textColor=colors.HexColor("#202B45"),
        spaceAfter=8,
        wordWrap="CJK"
    )

    story = [
        Paragraph("VOXAI 26", title_style),
        Paragraph(title, styles["Heading2"]),
        Spacer(1, 8),
        HRFlowable(
            width="100%",
            color=colors.HexColor("#258BE8")
        ),
        Spacer(1, 18)
    ]

    # Use an available Windows Unicode font when possible.
    font_candidates = [
        Path("C:/Windows/Fonts/Nirmala.ttf"),
        Path("C:/Windows/Fonts/latha.ttf"),
        Path("C:/Windows/Fonts/arial.ttf")
    ]

    font_name = "Helvetica"

    for font_path in font_candidates:

        if font_path.exists():

            try:
                pdfmetrics.registerFont(
                    TTFont("VoxaiUnicode", str(font_path))
                )
                font_name = "VoxaiUnicode"
                break

            except Exception:
                continue

    body_style.fontName = font_name

    safe_content = (
        content.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace("\n", "<br/>")
    )

    story.append(Paragraph(safe_content, body_style))

    story.append(Spacer(1, 25))

    story.append(
        Paragraph(
            "Generated by VOXAI 26 | AI Voice Studio",
            styles["Italic"]
        )
    )

    doc.build(story)

    buffer.seek(0)

    return buffer.getvalue()


# =====================================================
# 9. TXT GENERATOR
# =====================================================

def generate_txt(title, content):

    report = f"""
VOXAI 26
AI VOICE STUDIO
========================================

{title}

Generated: {datetime.now().strftime("%d-%m-%Y %H:%M:%S")}

----------------------------------------

{content}

----------------------------------------
Generated by VOXAI 26
"""

    return report.encode("utf-8")


# =====================================================
# 9B. TEXT TO SPEECH (SPEAKER BUTTON)
# =====================================================

TTS_LANGUAGES = set(LANGUAGE_CODES.values())


@st.cache_data(show_spinner=False)
def text_to_speech(text, language_code):

    from gtts import gTTS

    audio_buffer = io.BytesIO()

    gTTS(text=text, lang=language_code).write_to_fp(audio_buffer)

    return audio_buffer.getvalue()


def result_box(text, language_code, key):

    """Result box with a speaker button in the top-right corner."""

    with st.container(border=True):

        text_col, speaker_col = st.columns([14, 1])

        speak = False

        with speaker_col:

            if language_code in TTS_LANGUAGES:
                speak = st.button(
                    "🔊",
                    key=f"speak_{key}",
                    help="Listen to this text"
                )

        with text_col:
            st.write(text)

        if speak:

            try:

                with st.spinner("Creating voice..."):
                    audio_bytes = text_to_speech(text, language_code)

                try:
                    st.audio(
                        audio_bytes,
                        format="audio/mp3",
                        autoplay=True
                    )
                except TypeError:
                    st.audio(audio_bytes, format="audio/mp3")

            except ImportError:

                st.error(
                    "Voice library missing. In terminal run: "
                    "pip install gTTS"
                )

            except Exception as error:

                st.error(
                    "Could not create voice. "
                    f"Please check your internet. ({error})"
                )


# =====================================================
# 10. APPLICATION HEADER
# =====================================================

st.markdown(
    '<div class="main-title">🎙️ VOXAI 26</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="sub-title">'
    'VOICE TO TEXT  •  TRANSLATE  •  TRANSCRIBE'
    '</div>',
    unsafe_allow_html=True
)


# =====================================================
# 11. MAIN INPUT SECTION
# =====================================================

upload_col, language_col = st.columns(
    [1.25, 1],
    gap="large"
)

with upload_col:

    st.markdown(
        '<div class="section-card">'
        '<div class="section-heading">📤 Upload Audio</div>'
        '<p class="small-info">'
        'Select one or multiple audio files'
        '</p></div>',
        unsafe_allow_html=True
    )

    uploaded_files = st.file_uploader(
        "Drag and drop audio here",
        type=SUPPORTED_FORMATS,
        accept_multiple_files=True,
        help="MP3, WAV, M4A, MP4, OGG and FLAC"
    )

    st.caption(
        "Supported: MP3 • WAV • M4A • MP4 • OGG • FLAC"
    )


with language_col:

    st.markdown(
        '<div class="section-card">'
        '<div class="section-heading">🌐 Select Languages</div>'
        '</div>',
        unsafe_allow_html=True
    )

    source_language = st.selectbox(
        "Source Language",
        ["Auto Detect"] + SUPPORTED_LANGUAGES,
        index=1
    )

    target_language = st.selectbox(
        "Target Language",
        ["All Languages"] + SUPPORTED_LANGUAGES,
        index=0
    )


# =====================================================
# 12. CONVERT BUTTON
# =====================================================

st.markdown("<br>", unsafe_allow_html=True)

convert_col1, convert_col2, convert_col3 = st.columns(
    [1, 2, 1]
)

with convert_col2:

    convert_button = st.button(
        "🚀 Convert & Transcribe",
        use_container_width=True
    )


# =====================================================
# 13. PROCESS AUDIO FILES
# =====================================================

if convert_button:

    if not uploaded_files:

        st.warning("Please upload at least one audio file.")

    elif not GROQ_API_KEY:

        st.error(
            "Groq API key is missing. "
            "Add GROQ_API_KEY to your .env file."
        )

    else:

        results = []

        progress_bar = st.progress(0)

        status_text = st.empty()

        for index, audio_file in enumerate(uploaded_files):

            try:

                status_text.info(
                    f"Transcribing {audio_file.name}..."
                )

                transcription_data = transcribe_audio(
                    audio_file,
                    source_language
                )

                original_text = transcription_data["text"]
                detected = transcription_data["detected_language"]

                if target_language == "All Languages":
                    target_list = [
                        lang for lang in SUPPORTED_LANGUAGES
                        if LANGUAGE_CODES[lang] != detected
                    ]
                else:
                    target_list = [target_language]

                translations = {}

                for lang in target_list:

                    status_text.info(
                        f"Translating to {lang}... "
                        f"({audio_file.name})"
                    )

                    try:
                        translations[lang] = translate_text(
                            original_text,
                            lang
                        )
                    except Exception as translate_error:
                        translations[lang] = (
                            f"Translation failed: {translate_error}"
                        )

                status_text.info("Creating summary...")

                summary_text = generate_summary(
                    original_text,
                    source_language
                    if source_language != "Auto Detect"
                    else "detected source language"
                )

                result = {
                    "filename": audio_file.name,
                    "transcription": original_text,
                    "translations": translations,
                    "summary": summary_text,
                    "detected_language": detected,
                    "duration": transcription_data["duration"],
                    "timestamps": transcription_data["timestamps"],
                    "engine": transcription_data.get("engine", "")
                }

                results.append(result)

                progress_bar.progress(
                    (index + 1) / len(uploaded_files)
                )

            except Exception as error:

                st.error(
                    f"Error processing {audio_file.name}: {error}"
                )

        if results:

            st.session_state["voxai_results"] = results
            st.success(
                f"Successfully processed {len(results)} audio file(s)."
            )

        status_text.empty()
        progress_bar.empty()


# =====================================================
# 14. RESULTS SECTION
# =====================================================

if "voxai_results" in st.session_state:

    results = st.session_state["voxai_results"]

    st.markdown("---")

    st.markdown(
        '<div class="section-heading">📄 Results</div>',
        unsafe_allow_html=True
    )

    if len(results) > 1:

        selected_index = st.selectbox(
            "Choose processed audio",
            range(len(results)),
            format_func=lambda i: results[i]["filename"]
        )

    else:

        selected_index = 0

    result = results[selected_index]

    st.caption(
        f"File: {result['filename']} | "
        f"Detected language: {result['detected_language']} | "
        f"Duration: {result['duration']:.1f} seconds | "
        f"Engine: {result.get('engine', '')}"
    )

    tab1, tab2, tab3 = st.tabs(
        ["📝 Transcription", "🌐 Translation", "✨ Summary"]
    )

    source_code = normalize_language(result["detected_language"])

    with tab1:
        result_box(
            result["transcription"],
            source_code,
            f"{selected_index}_transcription"
        )

    language_names = list(result["translations"].keys())

    with tab2:

        if len(language_names) > 1:

            # ---- Voice for ALL languages at once ----
            audio_key = (
                f"all_audio_{selected_index}_"
                f"{hash((result['filename'], tuple(result['translations'].items())))}"
            )

            if st.button(
                "🔊 Generate voice for ALL languages",
                key=f"all_voice_btn_{selected_index}"
            ):

                all_audio = {}

                voice_progress = st.progress(0)

                for i, lang_name in enumerate(language_names):

                    try:
                        all_audio[lang_name] = text_to_speech(
                            result["translations"][lang_name],
                            LANGUAGE_CODES[lang_name]
                        )
                    except Exception:
                        all_audio[lang_name] = None

                    voice_progress.progress(
                        (i + 1) / len(language_names)
                    )

                voice_progress.empty()

                st.session_state[audio_key] = all_audio

            if audio_key in st.session_state:

                for lang_name, audio_bytes in (
                    st.session_state[audio_key].items()
                ):

                    st.markdown(f"**🔊 {lang_name}**")

                    if audio_bytes:
                        st.audio(audio_bytes, format="audio/mp3")
                    else:
                        st.warning(
                            f"Voice could not be created for {lang_name}. "
                            "Check internet and try again."
                        )

            # ---- Text boxes (one tab per language) ----
            language_tabs = st.tabs(language_names)

            for lang_tab, lang_name in zip(language_tabs, language_names):

                with lang_tab:
                    result_box(
                        result["translations"][lang_name],
                        LANGUAGE_CODES[lang_name],
                        f"{selected_index}_{lang_name}"
                    )

        else:

            only_language = language_names[0]

            result_box(
                result["translations"][only_language],
                LANGUAGE_CODES[only_language],
                f"{selected_index}_{only_language}"
            )

    with tab3:
        result_box(
            result["summary"],
            source_code,
            f"{selected_index}_summary"
        )


    # =================================================
    # 15. DOWNLOAD SECTION
    # =================================================

    st.markdown("<br>", unsafe_allow_html=True)

    st.markdown(
        '<div class="section-heading">⬇️ Download Reports</div>',
        unsafe_allow_html=True
    )

    if len(language_names) > 1:
        chosen_language = st.selectbox(
            "Language to download",
            language_names,
            key=f"dl_lang_{selected_index}"
        )
    else:
        chosen_language = language_names[0]

    download_sections = [
        ("Transcription", result["transcription"]),
        (
            f"Translation ({chosen_language})",
            result["translations"][chosen_language]
        ),
        ("Summary", result["summary"])
    ]

    if len(language_names) > 1:

        all_translations_text = "\n\n".join(
            f"===== {lang} =====\n{text}"
            for lang, text in result["translations"].items()
        )

        download_sections.append(
            ("All Translations", all_translations_text)
        )

    download_tabs = st.tabs(
        [name for name, _ in download_sections]
    )

    for tab, (title, content) in zip(
        download_tabs,
        download_sections
    ):

        with tab:

            safe_name = (
                Path(result["filename"]).stem
                .replace(" ", "_")
            )

            safe_title = (
                title.lower()
                .replace(" ", "_")
                .replace("(", "")
                .replace(")", "")
            )

            txt_data = generate_txt(title, content)

            pdf_data = generate_pdf(title, content)

            col1, col2 = st.columns(2)

            with col1:

                st.download_button(
                    "📥 Download TXT",
                    data=txt_data,
                    file_name=f"{safe_name}_{safe_title}.txt",
                    mime="text/plain",
                    use_container_width=True,
                    key=f"txt_{selected_index}_{title}"
                )

            with col2:

                st.download_button(
                    "📄 Download PDF",
                    data=pdf_data,
                    file_name=f"{safe_name}_{safe_title}.pdf",
                    mime="application/pdf",
                    use_container_width=True,
                    key=f"pdf_{selected_index}_{title}"
                )


    # =================================================
    # 16. ALL RESULTS DOWNLOAD
    # =================================================

    with st.expander("📦 View all processed files"):

        for item in results:

            st.markdown(f"**{item['filename']}**")

            st.write(
                "Detected language:",
                item["detected_language"]
            )

            st.divider()


# =====================================================
# 17. FOOTER
# =====================================================

st.markdown(
    """
    <div class="footer">
        VOXAI 26 • AI VOICE STUDIO<br>
        Powered by Faster-Whisper + Groq AI<br>
        © 2026 VOXAI 26. All rights reserved.
    </div>
    """,
    unsafe_allow_html=True
)