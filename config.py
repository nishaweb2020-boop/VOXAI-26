
import os
from pathlib import Path
from dotenv import load_dotenv

# Project root
BASE_DIR = Path(__file__).resolve().parent

# Load environment variables
load_dotenv(BASE_DIR / ".env")

# Application settings
APP_NAME = "VOXAI"
APP_VERSION = "1.0.0"

# API Configuration
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")

# Speech Recognition Settings
WHISPER_MODEL = "tiny"
WHISPER_DEVICE = "cpu"
WHISPER_COMPUTE_TYPE = "int8"

# Supported audio formats
SUPPORTED_FORMATS = [
    "mp3",
    "wav",
    "m4a",
    "mp4",
    "ogg",
    "flac"
]

# Project folders
UPLOAD_DIR = BASE_DIR / "uploads"
REPORT_DIR = BASE_DIR / "reports"
DATABASE_DIR = BASE_DIR / "database"
ASSETS_DIR = BASE_DIR / "assets"

# Create folders if missing
for folder in [
    UPLOAD_DIR,
    REPORT_DIR,
    DATABASE_DIR,
    ASSETS_DIR
]:
    folder.mkdir(parents=True, exist_ok=True)

# Report settings
REPORT_FORMATS = ["PDF", "TXT", "JSON"]

# Language settings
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
