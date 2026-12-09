"""Regional-language output (idea from reeba212/ISL-to-Gujrati and PranavAngrish/DynamicIndianSignLanguageDetection).

Works offline with a fixed word list: each gesture's English output is looked up here. Words that
are not in the list (your own custom words, spelled words) stay as they are.
Please have a native speaker check the words before relying on them.
"""

LANGUAGES = {
    "en": {"name": "English", "speech": "en-IN", "stop": "."},
    "kn": {"name": "ಕನ್ನಡ (Kannada)", "speech": "kn-IN", "stop": "."},
    "hi": {"name": "हिन्दी (Hindi)", "speech": "hi-IN", "stop": "।"},
    "ta": {"name": "தமிழ் (Tamil)", "speech": "ta-IN", "stop": "."},
    "te": {"name": "తెలుగు (Telugu)", "speech": "te-IN", "stop": "."},
    "gu": {"name": "ગુજરાતી (Gujarati)", "speech": "gu-IN", "stop": "."},
}

# English (lower case) -> {language code: word}
WORDS = {
    "hello": {"kn": "ನಮಸ್ಕಾರ", "hi": "नमस्ते", "ta": "வணக்கம்", "te": "నమస్కారం", "gu": "નમસ્તે"},
    "yes": {"kn": "ಹೌದು", "hi": "हाँ", "ta": "ஆம்", "te": "అవును", "gu": "હા"},
    "no": {"kn": "ಇಲ್ಲ", "hi": "नहीं", "ta": "இல்லை", "te": "కాదు", "gu": "ના"},
    "thank you": {"kn": "ಧನ್ಯವಾದಗಳು", "hi": "धन्यवाद", "ta": "நன்றி", "te": "ధన్యవాదాలు", "gu": "આભાર"},
    "please": {"kn": "ದಯವಿಟ್ಟು", "hi": "कृपया", "ta": "தயவுசெய்து", "te": "దయచేసి", "gu": "કૃપા કરીને"},
    "help": {"kn": "ಸಹಾಯ", "hi": "मदद", "ta": "உதவி", "te": "సహాయం", "gu": "મદદ"},
    "okay": {"kn": "ಸರಿ", "hi": "ठीक है", "ta": "சரி", "te": "సరే", "gu": "ઠીક છે"},
    "call me": {"kn": "ನನಗೆ ಕರೆ ಮಾಡಿ", "hi": "मुझे फ़ोन करो", "ta": "என்னை அழையுங்கள்",
                "te": "నాకు ఫోన్ చేయండి", "gu": "મને ફોન કરો"},
    "i love you": {"kn": "ನಾನು ನಿನ್ನನ್ನು ಪ್ರೀತಿಸುತ್ತೇನೆ", "hi": "मुझे तुमसे प्यार है",
                   "ta": "நான் உன்னை நேசிக்கிறேன்", "te": "నేను నిన్ను ప్రేమిస్తున్నాను",
                   "gu": "હું તને પ્રેમ કરું છું"},
    # extra common words, for gestures you add yourself
    "water": {"kn": "ನೀರು", "hi": "पानी", "ta": "தண்ணீர்", "te": "నీళ్ళు", "gu": "પાણી"},
    "food": {"kn": "ಊಟ", "hi": "खाना", "ta": "உணவு", "te": "ఆహారం", "gu": "ખોરાક"},
    "sorry": {"kn": "ಕ್ಷಮಿಸಿ", "hi": "माफ़ कीजिए", "ta": "மன்னிக்கவும்", "te": "క్షమించండి", "gu": "માફ કરશો"},
    "good": {"kn": "ಒಳ್ಳೆಯದು", "hi": "अच्छा", "ta": "நல்லது", "te": "మంచిది", "gu": "સારું"},
    "stop": {"kn": "ನಿಲ್ಲಿಸಿ", "hi": "रुको", "ta": "நிறுத்து", "te": "ఆపు", "gu": "રોકો"},
    "come": {"kn": "ಬನ್ನಿ", "hi": "आओ", "ta": "வா", "te": "రా", "gu": "આવો"},
    "home": {"kn": "ಮನೆ", "hi": "घर", "ta": "வீடு", "te": "ఇల్లు", "gu": "ઘર"},
    "friend": {"kn": "ಸ್ನೇಹಿತ", "hi": "दोस्त", "ta": "நண்பன்", "te": "స్నేహితుడు", "gu": "મિત્ર"},
    "welcome": {"kn": "ಸ್ವಾಗತ", "hi": "स्वागत है", "ta": "நல்வரவு", "te": "స్వాగతం", "gu": "સ્વાગત છે"},
}


def lang_or_default(lang):
    return lang if lang in LANGUAGES else "en"


def word(text, lang):
    """Translate one gesture word (English) into the language; unknown words are returned unchanged."""
    lang = lang_or_default(lang)
    if lang == "en":
        return text
    return WORDS.get(text.strip().lower(), {}).get(lang, text)


def sentence_end(lang):
    return LANGUAGES[lang_or_default(lang)]["stop"]


def info():
    return {"languages": LANGUAGES, "words": WORDS}
