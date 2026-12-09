"""Document templates: a title and ordered sections. While a template is active the words you
gesture go into the current section; both hands pointing (or the Next section button) moves on.
Names are given in en, kn, hi, ta, te, gu. Please have a native speaker check them."""


def _t(en, kn, hi, ta, te, gu):
    return {"en": en, "kn": kn, "hi": hi, "ta": ta, "te": te, "gu": gu}


def _s(heading, hint):
    return {"heading": heading, "hint": hint}


TEMPLATES = [
    {"id": "meeting", "name": _t("Meeting notes", "ಸಭೆಯ ಟಿಪ್ಪಣಿಗಳು", "बैठक के नोट्स", "கூட்டக் குறிப்புகள்", "సమావేశ గమనికలు", "બેઠકની નોંધ"),
     "sections": [
         _s(_t("Attendees", "ಹಾಜರಿದ್ದವರು", "उपस्थित लोग", "கலந்துகொண்டவர்கள்", "హాజరైనవారు", "હાજર લોકો"), "who was there"),
         _s(_t("Agenda", "ಕಾರ್ಯಸೂಚಿ", "एजेंडा", "நிகழ்ச்சி நிரல்", "అజెండా", "એજન્ડા"), "what was discussed"),
         _s(_t("Decisions", "ನಿರ್ಧಾರಗಳು", "निर्णय", "முடிவுகள்", "నిర్ణయాలు", "નિર્ણયો"), "what was decided"),
         _s(_t("Action items", "ಮಾಡಬೇಕಾದ ಕೆಲಸಗಳು", "करने योग्य कार्य", "செய்ய வேண்டியவை", "చేయవలసిన పనులు", "કરવાના કામ"), "who does what"),
     ]},
    {"id": "help", "name": _t("Help request", "ಸಹಾಯದ ವಿನಂತಿ", "सहायता अनुरोध", "உதவி கோரிக்கை", "సహాయ అభ్యర్థన", "મદદની વિનંતી"),
     "sections": [
         _s(_t("Problem", "ಸಮಸ್ಯೆ", "समस्या", "பிரச்சனை", "సమస్య", "સમસ્યા"), "what is wrong"),
         _s(_t("What I need", "ನನಗೆ ಬೇಕಾದದ್ದು", "मुझे क्या चाहिए", "எனக்கு என்ன தேவை", "నాకు ఏమి కావాలి", "મને શું જોઈએ છે"), "what help is needed"),
         _s(_t("Place", "ಸ್ಥಳ", "स्थान", "இடம்", "స్థలం", "સ્થળ"), "where"),
     ]},
    {"id": "shopping", "name": _t("Shopping list", "ಖರೀದಿ ಪಟ್ಟಿ", "खरीदारी की सूची", "வாங்கும் பட்டியல்", "కొనుగోలు జాబితా", "ખરીદીની યાદી"),
     "sections": [
         _s(_t("Food", "ಆಹಾರ", "खाना", "உணவு", "ఆహారం", "ખોરાક"), "food and drink"),
         _s(_t("Home", "ಮನೆ", "घर", "வீடு", "ఇల్లు", "ઘર"), "things for the house"),
         _s(_t("Other", "ಇತರೆ", "अन्य", "மற்றவை", "ఇతరాలు", "અન્ય"), "anything else"),
     ]},
    {"id": "letter", "name": _t("Letter", "ಪತ್ರ", "पत्र", "கடிதம்", "లేఖ", "પત્ર"),
     "sections": [
         _s(_t("Greeting", "ನಮಸ್ಕಾರ", "नमस्ते", "வணக்கம்", "నమస్కారం", "નમસ્તે"), "who it is for"),
         _s(_t("Message", "ಸಂದೇಶ", "संदेश", "செய்தி", "సందేశం", "સંદેશ"), "what you want to say"),
         _s(_t("Closing", "ಧನ್ಯವಾದಗಳು", "धन्यवाद", "நன்றி", "ధన్యవాదాలు", "આભાર"), "how to end"),
     ]},
]
