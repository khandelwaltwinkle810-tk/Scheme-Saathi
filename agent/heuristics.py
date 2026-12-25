"""Deterministic language detection + profile extraction (Hindi, Hinglish, English).

Used as a safety net alongside the LLM extractor: it runs first, and LLM facts
override it. This keeps the whole flow working offline / without quota.
"""
from __future__ import annotations

import re
import unicodedata
from typing import Any

DEV = "\u0900-\u097F"
B = rf"(?<![\w{DEV}])"  # word start that also works for Devanagari
E = rf"(?![\w{DEV}])"   # word end

OCCUPATIONS = [
    "farmer", "labourer", "contract_worker", "domestic_worker", "street_vendor", "govt_employee",
    "salaried", "self_employed", "homemaker", "student", "unemployed", "retired",
]
ENUMS: dict[str, set[str]] = {
    "gender": {"male", "female", "other"},
    "occupation": set(OCCUPATIONS),
    "category": {"general", "obc", "sc", "st"},
    "marital_status": {"married", "single", "widow", "divorced", "abandoned"},
}

INT_FIELDS = {"age", "income_annual", "family_size", "children_count"}
FLOAT_FIELDS = {"land_acres"}
BOOL_FIELDS = {
    "bpl", "has_jan_aadhaar", "is_income_tax_payer", "is_govt_employee",
    "disability", "caring_for_orphan",
}
STR_FIELDS = {"name", "state", "district"}
DOC_IDS = [
    "aadhaar", "jan_aadhaar", "ration_card", "bank_passbook", "land_record", "income_certificate",
    "death_certificate", "divorce_proof", "age_proof", "disability_certificate",
    "school_certificate", "mobile",
]
PROFILE_FIELDS = INT_FIELDS | FLOAT_FIELDS | BOOL_FIELDS | STR_FIELDS | set(ENUMS) | {"documents"}
ALL_DOCS = "*all*"


def _fix_devanagari(text: str) -> str:
    """Drop nukta and map chandrabindu -> anusvara so spelling variants match."""
    text = unicodedata.normalize("NFC", text)
    return text.replace("\u093C", "").replace("\u0901", "\u0902")


def normalize_text(text: str) -> str:
    text = _fix_devanagari(text or "")
    text = text.translate(str.maketrans("०१२३४५६७८९", "0123456789"))
    text = text.replace("\u2019", "'").replace("\u2018", "'")
    text = re.sub(r"(?<=\d),(?=\d)", "", text)
    return re.sub(r"\s+", " ", text).strip().lower()


def rx(pattern: str) -> re.Pattern[str]:
    return re.compile(_fix_devanagari(pattern), re.I)


# --- language ---
HINGLISH = {
    "main", "mera", "meri", "mere", "hai", "hain", "hoon", "hun", "hu", "nahi", "nahin", "haan", "kya",
    "saal", "kisan", "naam", "aur", "bacche", "paas", "bhi", "mein", "karti", "karta", "rehti", "rehta",
    "umar", "umra", "kamati", "kamata", "ji", "hum", "ho", "gaya", "gayi", "kaise", "kaun", "bhar", "do",
    "ka", "ki", "ke", "ko", "se", "par", "liye", "mujhe", "apna", "apni", "apne", "chahiye", "batao",
    "bataiye", "rupaye", "salana", "varshik", "gaon", "shahar", "jila", "zila", "rajya", "mahila",
    "purush", "shadi", "vidhwa", "beti", "beta", "parivar", "ghar", "zameen", "bigha", "khet", "naukri",
    "kaam", "majdoor", "aay", "hua", "hui", "hue", "kar", "raha", "rahi", "rahe", "sakta", "sakti",
    "namaste", "dhanyawad", "shukriya", "theek", "sahi", "galat",
}


def detect_language(text: str, previous: str = "en") -> str:
    lower = text.lower()
    if re.search(r"\b(in english|speak english|english please)\b", lower):
        return "en"
    if re.search(r"\b(in hindi|speak hindi|hindi me|hindi mein|hindi please)\b", lower):
        return "hi"
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return previous
    devanagari = sum(1 for c in letters if "\u0900" <= c <= "\u097F")
    if devanagari / len(letters) > 0.3:
        return "hi"
    words = re.findall(r"[a-z]+", lower)
    hits = sum(1 for w in words if w in HINGLISH)
    if hits >= 2 or (words and hits / len(words) >= 0.3):
        return "hi"
    if len(words) <= 2 and hits == 0 and previous == "hi":
        return previous
    return "en"


# --- intent helpers ---
NEG = rx(B + r"(?:नहीं|नही|नहि|ना|न|मत|nahi|nahin|nahee|nhi|na|not|no|nope|don'?t|doesn'?t|didn'?t|never|without|none)" + E)
AFF = rx(B + r"(?:हां|हा|जी|जरूर|ठीक|बिल्कुल|भर|भरें|भरिए|सही|बना|बनाओ|बनाइए|बनाएं|yes|yeah|yep|yup|haan|han|haa|ha|ji|sure|ok|okay|please|bilkul|zaroor|jaroor|theek|fill|bhar|bhardo|correct|right|prepare|sahi|bana|banao|banaiye)" + E)
QUESTION = rx(r"\?|" + B + r"(?:क्या|कैसे|कौन|कब|कहां|क्यों|कितना|कितनी|कितने|what|how|which|when|where|why|kya|kaise|kaun|kab|kahan|kyun|kitna|kitni|kitne)" + E)
ALL_WORDS = rx(B + r"(?:सब|सभी|सारे|all|sab|sabhi|everything|saare)" + E)


def _word_count(text: str) -> int:
    return len(text.split())


def is_affirmative(text: str) -> bool:
    t = normalize_text(text)
    return bool(AFF.search(t)) and not NEG.search(t) and _word_count(t) <= 8


def is_negative(text: str) -> bool:
    t = normalize_text(text)
    return bool(NEG.search(t)) and _word_count(t) <= 6


def is_question(text: str) -> bool:
    return bool(QUESTION.search(normalize_text(text)))


# --- number helpers ---
NUM_WORDS = {
    "एक": 1, "दो": 2, "तीन": 3, "चार": 4, "पांच": 5, "छह": 6, "सात": 7,
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
    "ek": 1, "do": 2, "teen": 3, "char": 4, "chaar": 4, "paanch": 5, "panch": 5,
}
CHILD_NOUN = r"(?:छोटे\s+)?(?:बच्चे|बच्चों|बच्चा|बच्ची|बच्चियां|बेटे|बेटियां|children|child|kids|bacche|bachche|bachhe|bacchon|baccha)"
PEOPLE_NOUN = r"(?:लोग|सदस्य|log|members|people)"
COUNT_NOUN = rf"(?:{CHILD_NOUN}|{PEOPLE_NOUN})"
NUM_WORD_RX = rx(B + "(" + "|".join(NUM_WORDS) + r")\s+(?=" + COUNT_NOUN + ")")
AMOUNT = rx(r"(\d+(?:\.\d+)?)\s*(लाख|lakhs?|lac|हजार|hazaa?r|hajaa?r|thousand|k" + E + r")?")
MONTHLY = rx(r"महीन|माह|मासिक|month|mahin|mahee?n|/\s*m" + E)
DAILY = rx(r"रोज|प्रतिदिन|दिहाड़ी|daily|per day|a day|roz|din ka")


def _words_to_digits(text: str) -> str:
    return NUM_WORD_RX.sub(lambda m: f"{NUM_WORDS[m.group(1).lower()]} ", text)


def parse_amount(text: str, require_unit: bool = True) -> int | None:
    """First money-like amount in text, scaled by lakh/thousand and period."""
    for m in AMOUNT.finditer(text):
        value, unit = float(m.group(1)), (m.group(2) or "").lower()
        if unit in {"लाख", "lakh", "lakhs", "lac"}:
            value *= 100000
        elif unit:
            value *= 1000
        if require_unit and not unit and value < 1000:
            continue
        if MONTHLY.search(text):
            value *= 12
        elif DAILY.search(text):
            value *= 300
        return int(value)
    return None


# --- field patterns ---
CLAUSE_SPLIT = rx(r"[.।;\n,]+|\s+(?:और|लेकिन|मगर|तथा|aur|lekin|magar|but|and)\s+")
CHILD_WORD = rx(CHILD_NOUN)
AGE_EXPLICIT = rx(B + r"(?:उम्र|आयु|age|umar|umr|aayu)\D{0,15}(\d{1,3})" + E)
AGE_IMPLICIT = rx(r"(?<![\d.])(\d{1,3})\s*(?:साल|वर्ष|बरस|years?|yrs?|saal|sal|baras|varsh)\s*(?:का|की|के|ka|ki|ke|old|हूं|hoon|hun|hu)?" + E)
AGE_IAM = rx(B + r"(?:i am|i'm|im|main|mai|मैं)\s+(\d{2,3})(?![\d%.])(?!\s*(?:%|rs|rupe|₹|bigha|बीघा|acre|एकड))")
INCOME_KW = rx(r"आय|आमदनी|कमाई|कमात|वेतन|तनख्वाह|सैलरी|रुपये|रुपए|income|kamai|kamat|kamaa?t|aamdani|amdani|salary|earn|rupees?|rs\.?|" + B + r"aay" + E)
LAND = rx(r"(\d+(?:\.\d+)?)\s*(बीघा|बिघा|bigha|beegha|एकड|acres?|ekad|ekar|हेक्टेयर|hectares?|ha" + E + ")")
NO_LAND = rx(r"(?:जमीन|zameen|zamin|jameen|jamin|land)\s+(?:\S+\s+){0,3}?(?:नहीं|nahi|nahin|nhi)|no land|landless|भूमिहीन|bhoomiheen|don'?t (?:own|have) (?:any )?land")
LAND_FACTORS = {
    "बीघा": 0.625, "बिघा": 0.625, "bigha": 0.625, "beegha": 0.625,
    "हेक्टेयर": 2.471, "hectare": 2.471, "hectares": 2.471, "ha": 2.471,
}
CHILDREN = rx(r"(\d{1,2})\s*" + CHILD_NOUN)
NO_CHILDREN = rx(r"no (?:young |small )?(?:children|kids)|none (?:are|is) under 18|grown[- ]up|बड़े हो|bade ho|koi baccha nahi|कोई बच्चा नहीं|bacche nahi|बच्चे नहीं")
FAMILY = rx(r"(?:family of|परिवार में|parivar mein)\s*(\d{1,2})|(\d{1,2})\s*" + PEOPLE_NOUN + E)
NAME = re.compile(r"(?:मेरा नाम|my name is|mera naam|name is)\s+([^\s,.।!?]+(?:\s+[^\s,.।!?]+)?)", re.I)
NAME_STOP = {"है", "hai", "h", "hoon", "hu", "हूं", "हूँ", "and", "aur", "और", "from", "se", "से"}

GENDER_FEMALE = rx(r"(?:ती|की|रही)\s+(?:हूं|हु)" + E + r"|(?:ti|ki|rahi)\s+(?:hoon|hun|hu|hoo)" + E + r"|" + B + r"(?:female|woman|lady|mahila|aurat)" + E + r"|महिला|औरत")
GENDER_MALE = rx(r"(?:ता|का|रहा)\s+(?:हूं|हु)" + E + r"|(?:ta|ka|raha)\s+(?:hoon|hun|hu|hoo)" + E + r"|" + B + r"(?:male|man|aadmi|purush)" + E + r"|पुरुष|आदमी")

MARITAL: list[tuple[str, str | None, re.Pattern[str]]] = [
    ("widow", "male", rx(r"विधुर|widower|vidhur|पत्नी (?:की|का) (?:मृत्यु|देहांत|निधन)|wife (?:died|passed|expired|is no more)|patni (?:ki|ka) (?:death|maut|dehant|mrityu)")),
    ("widow", "female", rx(r"विधवा|widow|vidhwa|vidhva|bewa|बेवा|पति (?:की|का) (?:मृत्यु|देहांत|निधन|मौत)|husband (?:died|passed|expired|is no more)|pati (?:ki|ka) (?:death|maut|dehant|mrityu)|पति नहीं रहे|pati nahi rahe")),
    ("divorced", None, rx(r"तलाक|talaa?q|talak|divorce")),
    ("abandoned", "female", rx(r"परित्यक्ता|छोड़ दिया|chhod diya|abandon|left me|deserted")),
    ("single", None, rx(B + r"(?:अविवाहित|कुंवारा|कुंवारी|unmarried|single|kunwara|kunwari)" + E)),
    ("married", None, rx(r"शादीशुदा|विवाहित|" + B + r"married|shaa?di ho|शादी हो")),
]
CATEGORY: list[tuple[str, re.Pattern[str]]] = [
    ("st", rx(r"अनुसूचित जनजाति|जनजाति|आदिवासी|एसटी|adivasi|janjati|scheduled tribe|" + B + r"st" + E)),
    ("sc", rx(r"अनुसूचित जाति|दलित|एससी|scheduled caste|dalit|" + B + r"sc" + E)),
    ("obc", rx(r"ओबीसी|पिछड़ा|" + B + r"obc" + E + r"|pichh?da|backward")),
    ("general", rx(r"सामान्य|जनरल|" + B + r"(?:general|samanya|gen)" + E)),
]
OCCUPATION: list[tuple[str, re.Pattern[str]]] = [
    ("unemployed", rx(r"बेरोजगार|berozgar|unemployed|no job|koi kaam nahi|कोई काम नहीं|not working")),
    ("govt_employee", rx(r"सरकारी (?:नौकरी|कर्मचारी)|government (?:job|employee|servant)|govt\.? (?:job|employee)|sarkari (?:naukri|karmchari)")),
    ("contract_worker", rx(r"ठेके पर|संविदा|contract|samvida|theke par")),
    ("farmer", rx(r"किसान|खेती|kisan|kheti|farmer|farming|agricultur")),
    ("labourer", rx(r"मजदूर|मजदूरी|दिहाड़ी|majdoor|mazdoor|majdoori|mazdoori|labou?r|daily wage|construction work")),
    ("domestic_worker", rx(r"घरेलू कामगार|घरों में काम|domestic worker|maid|gharon mein kaam")),
    ("street_vendor", rx(r"ठेला|रेहड़ी|vendor|hawker|thela|rehdi")),
    ("homemaker", rx(r"गृहिणी|गृहणी|housewife|homemaker|home maker|घर संभाल|घर का काम|ghar sambhal|ghar ka kaam|look after (?:the|my) (?:house|home)")),
    ("student", rx(r"छात्र|छात्रा|student|padhai karta|padhai karti")),
    ("retired", rx(r"सेवानिवृत्त|retired|रिटायर")),
    ("self_employed", rx(r"दुकान|व्यापार|dukaa?n|shop|business|vyapar")),
    ("salaried", rx(r"प्राइवेट नौकरी|private job|naukri karta|naukri karti|salaried")),
]
BOOLEANS: list[tuple[str, re.Pattern[str]]] = [
    ("has_jan_aadhaar", rx(r"जन[ ]?आधार|jan[ ]?aa?dhaa?r")),
    ("bpl", rx(r"बीपीएल|गरीबी रेखा|खाद्य सुरक्षा|अंत्योदय|" + B + r"(?:bpl|nfsa)" + E + r"|garibi rekha|food security|antyodaya")),
    ("is_income_tax_payer", rx(r"इनकम टैक्स|आयकर|income tax|income-tax|tax bhar|टैक्स")),
    ("is_govt_employee", rx(r"सरकारी (?:नौकरी|कर्मचारी)|government (?:job|employee|servant|service)|govt\.? (?:job|employee)|sarkari (?:naukri|karmchari)|pensioner|पेंशनर")),
    ("disability", rx(r"विकलांग|दिव्यांग|disab|handicap|viklang|divyang")),
    ("caring_for_orphan", rx(r"अनाथ|orphan|anath")),
]
DOCUMENTS: list[tuple[str, re.Pattern[str]]] = [
    ("jan_aadhaar", rx(r"जन[ ]?आधार|jan[ ]?aa?dhaa?r")),
    ("aadhaar", rx(r"(?<!जन )(?<!जन-)(?<!जन)" + B + r"आधार|(?<!jan )(?<!jan-)(?<!jan)" + B + r"aa?dhaa?r")),
    ("ration_card", rx(r"राशन कार्ड|ration card|rashan card")),
    ("bank_passbook", rx(r"बैंक|पासबुक|" + B + r"bank|passbook|bank khata")),
    ("land_record", rx(r"जमाबंदी|खतौनी|खसरा|जमीन के कागज|पट्टा|land record|jamabandi|khatauni|khasra|zameen ke kaa?gaz")),
    ("income_certificate", rx(r"आय प्रमाण|income certificate|aay praman")),
    ("death_certificate", rx(r"मृत्यु प्रमाण|death certificate|mrityu praman")),
    ("divorce_proof", rx(r"तलाक के कागज|divorce (?:papers|decree|certificate)|talaa?q ke kaa?gaz")),
    ("age_proof", rx(r"जन्म प्रमाण|आयु प्रमाण|वोटर|मतदाता|birth certificate|age proof|voter")),
    ("disability_certificate", rx(r"दिव्यांगता प्रमाण|विकलांगता प्रमाण|disability certificate|divyang praman")),
    ("school_certificate", rx(r"स्कूल|आंगनवाड़ी|school|anganwadi")),
    ("mobile", rx(r"मोबाइल|mobile|phone")),
]
RAJASTHAN_DISTRICTS: dict[str, list[str]] = {
    "jaipur": ["jaipur", "जयपुर"], "jodhpur": ["jodhpur", "जोधपुर"], "udaipur": ["udaipur", "उदयपुर"],
    "kota": ["kota", "कोटा"], "ajmer": ["ajmer", "अजमेर"], "bikaner": ["bikaner", "बीकानेर"],
    "alwar": ["alwar", "अलवर"], "bharatpur": ["bharatpur", "भरतपुर"], "sikar": ["sikar", "सीकर"],
    "barmer": ["barmer", "बाड़मेर"], "bhilwara": ["bhilwara", "भीलवाड़ा"], "nagaur": ["nagaur", "नागौर"],
    "pali": ["pali", "पाली"], "tonk": ["tonk", "टोंक"], "jhunjhunu": ["jhunjhunu", "झुंझुनू"],
    "churu": ["churu", "चूरू"], "sri ganganagar": ["ganganagar", "गंगानगर"],
    "hanumangarh": ["hanumangarh", "हनुमानगढ़"], "jaisalmer": ["jaisalmer", "जैसलमेर"],
    "chittorgarh": ["chittorgarh", "चित्तौड़गढ़"], "dungarpur": ["dungarpur", "डूंगरपुर"],
    "banswara": ["banswara", "बांसवाड़ा"], "bundi": ["bundi", "बूंदी"], "baran": ["baran", "बारां"],
    "jhalawar": ["jhalawar", "झालावाड़"], "dausa": ["dausa", "दौसा"],
    "sawai madhopur": ["sawai madhopur", "सवाई माधोपुर"], "karauli": ["karauli", "करौली"],
    "dholpur": ["dholpur", "धौलपुर"], "rajsamand": ["rajsamand", "राजसमंद"],
    "sirohi": ["sirohi", "सिरोही"], "jalore": ["jalore", "जालोर"], "pratapgarh": ["pratapgarh", "प्रतापगढ़"],
}
STATES: dict[str, list[str]] = {
    "rajasthan": ["rajasthan", "राजस्थान"], "uttar pradesh": ["uttar pradesh", "उत्तर प्रदेश"],
    "madhya pradesh": ["madhya pradesh", "मध्य प्रदेश"], "gujarat": ["gujarat", "गुजरात"],
    "delhi": ["delhi", "दिल्ली"], "bihar": ["bihar", "बिहार"],
    "maharashtra": ["maharashtra", "महाराष्ट्र"], "haryana": ["haryana", "हरियाणा"],
    "punjab": ["punjab", "पंजाब"],
}
DISTRICT_RX = {k: rx(B + "(?:" + "|".join(map(re.escape, v)) + ")" + E) for k, v in RAJASTHAN_DISTRICTS.items()}
STATE_RX = {k: rx(B + "(?:" + "|".join(map(re.escape, v)) + ")" + E) for k, v in STATES.items()}


def _clauses(text: str) -> list[str]:
    return [c.strip() for c in CLAUSE_SPLIT.split(text) if c and c.strip()]


def _extract_name(raw: str) -> str | None:
    m = NAME.search(unicodedata.normalize("NFC", raw))
    if not m:
        return None
    tokens = [t for t in m.group(1).split() if t.lower() not in NAME_STOP]
    if not tokens:
        return None
    name = " ".join(tokens)
    return name.title() if name.isascii() else name


def _extract_age(clauses: list[str]) -> int | None:
    for clause in clauses:
        if CHILD_WORD.search(clause):
            continue
        m = AGE_EXPLICIT.search(clause) or AGE_IMPLICIT.search(clause)
        if not m and not INCOME_KW.search(clause):
            m = AGE_IAM.search(clause)
        if m and 0 < int(m.group(1)) <= 120:
            return int(m.group(1))
    return None


def _extract_income(clauses: list[str]) -> int | None:
    for clause in clauses:
        if INCOME_KW.search(clause) and not LAND.search(clause):
            amount = parse_amount(clause)
            if amount is not None:
                return amount
    return None


def _extract_land(text: str) -> float | None:
    m = LAND.search(text)
    if m:
        factor = LAND_FACTORS.get(m.group(2).lower(), 1.0)
        return round(float(m.group(1)) * factor, 2)
    return 0.0 if NO_LAND.search(text) else None


def _extract_children(text: str) -> int | None:
    if NO_CHILDREN.search(text):
        return 0
    m = CHILDREN.search(text)
    return int(m.group(1)) if m else None


def _extract_family_size(text: str) -> int | None:
    m = FAMILY.search(text)
    if not m:
        return None
    value = m.group(1) or m.group(2)
    return int(value) if value else None


def _first_match(options: list[tuple[str, re.Pattern[str]]], clauses: list[str], skip_negated: bool = False) -> str | None:
    for value, pattern in options:
        for clause in clauses:
            if pattern.search(clause) and not (skip_negated and NEG.search(clause) and value != "unemployed"):
                return value
    return None


def _extract_marital(text: str) -> tuple[str | None, str | None]:
    for status, gender, pattern in MARITAL:
        if pattern.search(text):
            return status, gender
    return None, None


def _extract_gender(clauses: list[str]) -> str | None:
    text = " | ".join(clauses)
    female, male = bool(GENDER_FEMALE.search(text)), bool(GENDER_MALE.search(text))
    if female and not male:
        return "female"
    if male and not female:
        return "male"
    return None


def _extract_booleans(clauses: list[str]) -> dict[str, bool]:
    facts: dict[str, bool] = {}
    for field, pattern in BOOLEANS:
        for clause in clauses:
            if pattern.search(clause):
                facts[field] = not NEG.search(clause)
                break
    return facts


def _extract_documents(clauses: list[str]) -> list[str]:
    docs: list[str] = []
    for clause in clauses:
        if NEG.search(clause):
            continue
        for doc_id, pattern in DOCUMENTS:
            if pattern.search(clause) and doc_id not in docs:
                docs.append(doc_id)
    return docs


def _extract_location(text: str) -> dict[str, str]:
    facts: dict[str, str] = {}
    for district, pattern in DISTRICT_RX.items():
        if pattern.search(text):
            facts["district"], facts["state"] = district, "rajasthan"
            break
    for state, pattern in STATE_RX.items():
        if pattern.search(text):
            facts["state"] = state
            break
    return facts


def _answer_pending(text: str, pending: str | None, facts: dict[str, Any]) -> None:
    """Interpret short replies ("हाँ", "62", "no") as answers to the last question."""
    if not pending or pending in facts:
        return
    if pending in BOOL_FIELDS and not facts and _word_count(text) <= 6:
        if NEG.search(text):
            facts[pending] = False
        elif AFF.search(text):
            facts[pending] = True
    elif pending in {"age", "children_count", "family_size"}:
        if pending == "children_count" and NEG.search(text):
            facts[pending] = 0
        elif m := re.search(r"\d{1,3}", text):
            facts[pending] = int(m.group(0))
    elif pending == "income_annual":
        amount = parse_amount(text, require_unit=False)
        if amount is not None:
            facts[pending] = amount
    elif pending == "land_acres":
        if NEG.search(text):
            facts[pending] = 0.0
        elif m := re.search(r"\d+(?:\.\d+)?", text):
            facts[pending] = float(m.group(0))
    elif pending == "documents":
        if ALL_WORDS.search(text):
            facts["documents"] = [ALL_DOCS]
        elif NEG.search(text) and "documents" not in facts:
            facts["documents"] = []


def heuristic_extract(raw: str, pending: str | None = None) -> dict[str, Any]:
    """Extract profile facts from one user message without any LLM."""
    text = _words_to_digits(normalize_text(raw))
    clauses = _clauses(text)
    facts: dict[str, Any] = {}
    if name := _extract_name(raw):
        facts["name"] = name
    if (age := _extract_age(clauses)) is not None:
        facts["age"] = age
    if (income := _extract_income(clauses)) is not None:
        facts["income_annual"] = income
    if (land := _extract_land(text)) is not None:
        facts["land_acres"] = land
    if (children := _extract_children(text)) is not None:
        facts["children_count"] = children
    if (family := _extract_family_size(text)) is not None:
        facts["family_size"] = family
    marital, marital_gender = _extract_marital(text)
    if marital:
        facts["marital_status"] = marital
    if gender := (marital_gender or _extract_gender(clauses)):
        facts["gender"] = gender
    if category := _first_match(CATEGORY, clauses, skip_negated=True):
        facts["category"] = category
    if occupation := _first_match(OCCUPATION, clauses, skip_negated=True):
        facts["occupation"] = occupation
    facts.update(_extract_booleans(clauses))
    facts.update(_extract_location(text))
    if not is_question(raw) and (docs := _extract_documents(clauses)):
        facts["documents"] = docs
    _answer_pending(text, pending, facts)
    return facts


# --- LLM output normalisation ---
def _to_bool(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    s = str(value).strip().lower()
    if s in {"true", "yes", "y", "1", "haan", "हाँ", "हां"}:
        return True
    if s in {"false", "no", "n", "0", "nahi", "नहीं"}:
        return False
    return None


def _to_number(value: Any, kind: type) -> int | float | None:
    try:
        number = float(str(value).replace(",", "").replace("₹", "").strip())
    except (TypeError, ValueError):
        return None
    return int(number) if kind is int else round(number, 2)


def normalize_profile(raw: dict[str, Any]) -> dict[str, Any]:
    """Coerce/validate an LLM-produced profile dict; drop anything invalid."""
    out: dict[str, Any] = {}
    for key, value in (raw or {}).items():
        if key not in PROFILE_FIELDS or value in (None, "", [], "null", "unknown"):
            continue
        if key in INT_FIELDS or key in FLOAT_FIELDS:
            number = _to_number(value, int if key in INT_FIELDS else float)
            if number is not None and number >= 0:
                out[key] = number
        elif key in BOOL_FIELDS:
            if (b := _to_bool(value)) is not None:
                out[key] = b
        elif key in ENUMS:
            v = str(value).strip().lower().replace(" ", "_")
            if key == "marital_status" and v == "widower":
                out["marital_status"] = "widow"
                out["gender"] = "male"
            elif v in ENUMS[key]:
                out[key] = v
        elif key == "documents" and isinstance(value, list):
            out[key] = [d for d in value if d in DOC_IDS]
        elif key in STR_FIELDS:
            out[key] = str(value).strip().lower() if key in {"state", "district"} else str(value).strip()
    if out.get("age") is not None and not 0 < out["age"] <= 120:
        out.pop("age")
    return out


def merge_facts(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Override scalar facts; union document lists."""
    merged = dict(base)
    for key, value in override.items():
        if key == "documents":
            merged[key] = list(dict.fromkeys([*merged.get(key, []), *value]))
        else:
            merged[key] = value
    return merged
