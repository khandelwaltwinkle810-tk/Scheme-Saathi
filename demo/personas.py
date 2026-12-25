"""Three scripted demo personas with expected rules-engine outcomes."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Persona:
    key: str
    title: str
    turns: list[str]
    expected_status: dict[str, str]
    expected_missing: dict[str, list[str]] = field(default_factory=dict)
    expect_pack: bool = True


PERSONAS: list[Persona] = [
    Persona(
        key="farmer",
        title="Ramlal - Hindi-speaking small farmer, Jaipur",
        turns=[
            "नमस्ते, मेरा नाम रामलाल है। मैं जयपुर जिले का किसान हूँ और मेरी उम्र 45 साल है।",
            "मेरे पास 3 बीघा ज़मीन है और सालाना आय 80 हज़ार रुपये है।",
            "मेरे पास जन आधार कार्ड है। बीपीएल कार्ड नहीं है। मैं ओबीसी वर्ग से हूँ।",
            "मैं शादीशुदा हूँ, मेरे दो बच्चे हैं।",
            "मैं विकलांग नहीं हूँ और किसी अनाथ बच्चे की देखभाल नहीं करता।",
            "मेरे पास आधार कार्ड, जन आधार, बैंक पासबुक और मोबाइल है, जमाबंदी नहीं है।",
            "हाँ, मेरा पैक बना दीजिए",
            "हाँ, जानकारी सही है",
        ],
        expected_status={
            "pm_kisan": "eligible",
            "chiranjeevi": "eligible",
            "pm_jay": "not_eligible",
            "palanhar": "not_eligible",
            "jan_aadhaar_pension": "not_eligible",
        },
        expected_missing={"pm_kisan": ["land_record"]},
    ),
    Persona(
        key="widow",
        title="Kamla Devi - elderly widow, Jodhpur (English)",
        turns=[
            "Hello, my name is Kamla Devi. I am a 67 year old widow from Jodhpur.",
            "I am a homemaker. My family income is about 30,000 rupees a year.",
            "Yes, I have a Jan Aadhaar card and a BPL ration card.",
            "My children are grown up; none are under 18.",
            "I have Aadhaar card, Jan Aadhaar, ration card, bank passbook and my husband's death certificate.",
            "Yes, please prepare my pack.",
            "Yes, the details are correct.",
        ],
        expected_status={
            "jan_aadhaar_pension": "eligible",
            "pm_jay": "eligible",
            "chiranjeevi": "eligible",
            "palanhar": "not_eligible",
            "pm_kisan": "not_eligible",
        },
        expected_missing={"jan_aadhaar_pension": ["age_proof"]},
    ),
    Persona(
        key="family",
        title="Sunita - low-income single mother, Udaipur (Hinglish)",
        turns=[
            "Namaste, mera naam Sunita hai. Main Udaipur mein rehti hoon, meri umar 34 saal hai.",
            "Mera talaq ho gaya hai aur mere 2 bacche hain.",
            "Main majdoori karti hoon, mahine ka 5000 kamati hoon.",
            "Haan, mere paas Jan Aadhaar hai. BPL card nahi hai. Hum SC category se hain.",
            "Mere paas Aadhaar, Jan Aadhaar, bank passbook aur bacchon ka school certificate hai.",
            "Haan, pack bana do",
            "Haan, sahi hai",
        ],
        expected_status={
            "palanhar": "eligible",
            "pm_jay": "eligible",
            "jan_aadhaar_pension": "not_eligible",
            "chiranjeevi": "not_eligible",
            "pm_kisan": "not_eligible",
        },
        expected_missing={"palanhar": ["divorce_proof", "income_certificate"]},
    ),
]
