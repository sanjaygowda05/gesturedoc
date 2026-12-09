"""Information organisation: turns a list of recognised gesture tokens into a structured document.

Token format: {"kind": "word", "text": "Hello"}, {"kind": "letter", "text": "A"} or
{"kind": "command", "name": "heading"}.
Rule-based NLP: de-duplicates jitter, joins spelled letters into words, translates words into the
chosen language, builds sentences, capitalises and punctuates.
"""
import re

from . import translate

DOC_COMMANDS = {"heading", "bullet", "newline", "space"}
END_MARKS = ".!?।"


def _sentence(words, lang):
    text = " ".join(words).strip()
    if lang == "en":
        text = re.sub(r"\bi\b", "I", text)
    if not text:
        return ""
    text = text[0].upper() + text[1:]
    if text[-1] not in END_MARKS:
        text += translate.sentence_end(lang)
    return text


def _heading(words):
    return " ".join(w[:1].upper() + w[1:] for w in " ".join(words).split())


def _spelled(letters):
    """Letters spelled one by one -> a word: ["R", "A", "V", "I"] -> "Ravi"."""
    word = "".join(letters)
    return word.capitalize() if word.isupper() and len(word) > 1 else word


def organize(tokens, lang="en"):
    lang = translate.lang_or_default(lang)
    blocks, mode, words, letters = [], "paragraph", [], []
    last = None

    def end_word():
        nonlocal letters
        if letters:
            words.append(_spelled(letters))
            letters = []

    def flush():
        nonlocal words
        end_word()
        if words:
            if mode == "heading":
                blocks.append({"type": "heading", "text": _heading(words)})
            elif mode == "bullet":
                blocks.append({"type": "bullet", "text": _sentence(words, lang)})
            else:
                blocks.append({"type": "paragraph", "text": _sentence(words, lang)})
        words = []

    for t in tokens:
        kind = t.get("kind")
        if kind == "letter":
            ch = (t.get("text") or "").strip()
            if ch:
                letters.append(ch)
                last = t
        elif kind == "word":
            w = (t.get("text") or "").strip()
            if not w or (last and last.get("kind") == "word" and last.get("text") == w):
                continue  # ignore empty and immediately repeated words
            end_word()
            words.append(translate.word(w, lang))
            last = t
        elif kind == "command" and t.get("name") in DOC_COMMANDS:
            name = t["name"]
            if name == "space":       # ends a spelled word, stays in the same sentence
                end_word()
            else:
                flush()
                mode = "paragraph" if name == "newline" else name
            last = t
    flush()
    return blocks


def plain_text(title, blocks):
    lines = [title]
    for b in blocks:
        lines.append(("- " if b["type"] == "bullet" else "") + b["text"])
    return "\n".join(lines)
