import html
import re
import unicodedata
from pathlib import Path

import emoji
import pandas as pd

# Paths relative to this file, so the script works from any working directory
SRC_DIR = Path(__file__).resolve().parent  # src/data/
INPUT = SRC_DIR / "combined.csv"
OUTPUT = SRC_DIR / "preprocessed.csv"
TEENCODE = SRC_DIR / "teencode.txt"

df = pd.read_csv(INPUT)

# Load teencode dictionary: {"ko": "không", "mik": "mình", ...}
teencode = {}
with open(TEENCODE, encoding="utf-8") as f:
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

# Letters that only appear in Vietnamese (with diacritics) + đ
VI_CHARS = set(
    "àáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵđ"
)


def clean(text):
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

    # 7. Money units, then teencode
    text = re.sub(r"(\d+)\s?k\b", r"\1 nghìn", text, flags=re.IGNORECASE)
    text = re.sub(r"(\d+)\s?tr\b", r"\1 triệu", text, flags=re.IGNORECASE)
    text = TEENCODE_RE.sub(lambda m: teencode[m.group(0).lower()], text)

    # 8. Tidy punctuation and whitespace
    text = re.sub(r"([!?.,])\1+", r"\1", text)
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"\s+([,.!?])", r"\1", text)
    return text.strip()


def is_vietnamese(text, threshold=0.2):
    # Share of words that contain a Vietnamese-only letter.
    # Vietnamese text: usually > 0.5. English/Indonesian/Chinese: ~0.
    words = re.findall(r"[^\W\d_]+", text.lower())
    if not words:
        return False
    vi_words = sum(1 for w in words if any(c in VI_CHARS for c in w))
    return vi_words / len(words) >= threshold


# 1. Drop empty posts and exact duplicates
df = df.dropna(subset=["text"])
df = df[df["text"].str.strip() != ""]
df = df.drop_duplicates(subset=["text"])

# 2-8. Clean text
df["clean_text"] = df["text"].apply(clean)

# 9. Keep only Vietnamese posts
df = df[df["clean_text"].apply(is_vietnamese)]

# 10. Drop short posts: too little text to have a topic ("Hơi thất vọng.", "spam ạ")
MIN_WORDS = 5
df = df[df["clean_text"].str.split().str.len() >= MIN_WORDS]

df.to_csv(OUTPUT, index=False)

print(f"Preprocessing success! {len(df)} posts kept -> {OUTPUT}")
