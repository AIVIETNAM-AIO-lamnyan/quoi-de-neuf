import argparse
import html
import re
import tomllib
import unicodedata
from pathlib import Path

import emoji
import pandas as pd
from lingua import LanguageDetectorBuilder

REPO_ROOT = Path(__file__).resolve().parents[2]


def resolve(path):
    """Relative paths in the config or on the command line are relative to the repo root."""
    path = Path(path)
    return path if path.is_absolute() else REPO_ROOT / path


parser = argparse.ArgumentParser(description="Clean the merged posts and keep Vietnamese ones.")
parser.add_argument("--config", default="config/CONFIG.toml", help="Config file (default: config/CONFIG.toml)")
parser.add_argument("--input", help="Merged CSV from concat.py (default: paths.combined_csv)")
parser.add_argument("--output", help="Cleaned CSV to write (default: paths.input_csv)")
parser.add_argument("--teencode", help="Tab-separated teencode dictionary (default: paths.teencode_file)")
args = parser.parse_args()

with open(resolve(args.config), "rb") as f:
    config = tomllib.load(f)

input_path = resolve(args.input or config["paths"]["combined_csv"])
output_path = resolve(args.output or config["paths"]["input_csv"])
teencode_path = resolve(args.teencode or config["paths"]["teencode_file"])
RAW_COL = config["data"]["raw_text_column"]
CLEAN_COL = config["data"]["text_column"]
LANG_COL = config["data"]["language_column"]
LANGUAGES = config["preprocessing"]["languages"]
MIN_WORDS = config["preprocessing"]["min_words"]
VI_THRESHOLD = config["preprocessing"]["vietnamese_threshold"]

df = pd.read_csv(input_path)

# Load teencode dictionary: {"ko": "không", "mik": "mình", ...}
teencode = {}
with open(teencode_path, encoding="utf-8") as f:
    for line in f:
        if "\t" in line:
            short, full = line.rstrip("\n").split("\t")
            teencode[unicodedata.normalize("NFKC", short.lower())] = full

# One regex for all keys, longest first so "hong kong" wins over "hong".
# (?<![\w'’]) / (?![\w'’]): whole words only, so "k" never matches inside "kem"
#   and "can't" is not split into "can" + "t".
# (?<!\d\s): skip tokens right after a number, e.g. "100 m" is not "100 mày".
keys = sorted(teencode, key=len, reverse=True)
TEENCODE_RE = re.compile(
    r"(?<![\w'’])(?<!\d\s)(" + "|".join(re.escape(k) for k in keys) + r")(?![\w'’])",
    re.IGNORECASE,
)

# Tone placement: new -> old on "oa", "oe", "uy" ("hòa" -> "hoà", "thủy" -> "thuỷ"), so both spellings
# become one word. PhoW2V was pre-trained on text normalized this way. Map from
# https://github.com/VinAIResearch/BARTpho/blob/main/VietnameseToneNormalization.md
TONE_MAP = {}
for new, old in {
    "òa": "oà", "óa": "oá", "ỏa": "oả", "õa": "oã", "ọa": "oạ",
    "òe": "oè", "óe": "oé", "ỏe": "oẻ", "õe": "oẽ", "ọe": "oẹ",
    "ùy": "uỳ", "úy": "uý", "ủy": "uỷ", "ũy": "uỹ", "ụy": "uỵ",
}.items():
    TONE_MAP[new] = old
    TONE_MAP[new.capitalize()] = old.capitalize()
    TONE_MAP[new.upper()] = old.upper()

# Letters that only appear in Vietnamese (with diacritics) + đ
VI_CHARS = set(
    "àáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵđ"
)


def clean_base(text):
    """Steps 2-6: cleaning that applies to every language."""
    # 2. HTML entities/tags + Threads' "Translate" button and "1 / 2" image counter
    text = html.unescape(text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"^Translate$", " ", text, flags=re.MULTILINE)
    text = re.sub(r"^\s*\d+\s*/\s*\d+\s*$", " ", text, flags=re.MULTILINE)

    # 3. Unicode NFKC + remove invisible characters
    text = unicodedata.normalize("NFKC", text)
    text = re.sub("[\u200b-\u200f\u00ad\ufeff]", "", text)
    text = text.replace("\u00a0", " ")

    # 4. URLs, emails, phone numbers, @mentions, hashtags (keep the word)
    text = re.sub(r"https?://\S+|www\.\S+|\b[\w-]+(\.[\w-]+)+/\S*", " ", text)
    text = re.sub(r"\S+@\S+\.\w+", " ", text)
    text = re.sub(r"(?<!\d)(\+84|0)\d{2,3}[\s.-]?\d{3}[\s.-]?\d{3,4}(?!\d)", " ", text)
    text = re.sub(r"@[\w.]+", " ", text)
    text = re.sub(r"#(\w+)", r"\1", text)

    # 5. Emoji and text emoticons like :)) =))) :v <3 ^^ T_T
    text = emoji.replace_emoji(text, " ")
    text = re.sub(r"(?<!\d)[:;=][-']?[)(\]\[dDpPvV3oO|/\\*]+(?!\w)", " ", text)
    text = re.sub(r"<3+|\^[_.-]?\^|T_T|-_-|-\.-", " ", text)

    # 6. Laughter first (so "kkk" doesn't become "k" -> "không"),
    #    then collapse 3+ repeated non-digit chars: "họcccc" -> "học"
    text = re.sub(r"\b(k{2,}|(ha){2,}h?|(hi|he|hj){2,})\b", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"(\D)\1{2,}", r"\1", text)
    return text


def normalize_vietnamese(text):
    """Step 7, Vietnamese only: money units, teencode, then tone placement ("hòa" -> "hoà").
    Not applied to English, where it would break text ("10k steps", "Apple vs Samsung" -> "với")."""
    text = re.sub(r"(\d+)\s?k\b", r"\1 nghìn", text, flags=re.IGNORECASE)
    text = re.sub(r"(\d+)\s?tr\b", r"\1 triệu", text, flags=re.IGNORECASE)
    text = TEENCODE_RE.sub(lambda m: teencode[m.group(0).lower()], text)
    for new, old in TONE_MAP.items():
        text = text.replace(new, old)
    return text


def tidy(text):
    """Step 8: tidy punctuation and whitespace."""
    text = re.sub(r"([!?.,])\1+", r"\1", text)
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"\s+([,.!?])", r"\1", text)
    return text.strip()


def is_vietnamese(text, threshold=VI_THRESHOLD):
    # Share of words that contain a Vietnamese-only letter.
    # Vietnamese text: usually > 0.5. English/Indonesian/Chinese: ~0.
    words = re.findall(r"[^\W\d_]+", text.lower())
    if not words:
        return False
    vi_words = sum(1 for w in words if any(c in VI_CHARS for c in w))
    return vi_words / len(words) >= threshold


# 1. Drop empty posts and exact duplicates
df = df.dropna(subset=[RAW_COL])
df = df[df[RAW_COL].str.strip() != ""]
df = df.drop_duplicates(subset=[RAW_COL])

# 2-6. Cleaning shared by all languages
base = df[RAW_COL].apply(clean_base)

# 7-9. Language: Vietnamese by its letters (after teencode, as before);
#      every other post goes to the language detector (ISO 639-1 code, e.g. "en", "id", "zh")
vi_text = base.apply(lambda t: tidy(normalize_vietnamese(t)))
other_text = base.apply(tidy)
is_vi = vi_text.apply(is_vietnamese)

detector = LanguageDetectorBuilder.from_all_languages().build()


def detect(text):
    language = detector.detect_language_of(text)
    return language.iso_code_639_1.name.lower() if language else None


df[LANG_COL] = "vi"
df.loc[~is_vi, LANG_COL] = other_text[~is_vi].apply(detect)
df[CLEAN_COL] = vi_text.where(is_vi, other_text)

# Keep only the configured languages
df = df[df[LANG_COL].isin(LANGUAGES)]

# 10. Drop short posts: too little text to have a topic ("Hơi thất vọng.", "spam ạ")
df = df[df[CLEAN_COL].str.split().str.len() >= MIN_WORDS]

output_path.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(output_path, index=False)

counts = ", ".join(f"{lang}={n}" for lang, n in df[LANG_COL].value_counts().items())
print(f"Preprocessing success! {len(df)} posts kept ({counts}) -> {output_path}")
