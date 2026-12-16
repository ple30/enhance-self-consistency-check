"""gpt-4o-mini helpers shared by build_cot_annotation.py (paraphrasing) and build_input_annotation.py (edited questions)."""
import re
from functools import lru_cache

from openai import OpenAI

OPENAI_MODEL = "gpt-4o-mini"


@lru_cache(maxsize=None)
def openai_client():
    """Created on first use, so importing this module doesn't need an API key."""
    return OpenAI()


def extract_labeled_line(text, label):
    """Return the rest of the line after label (case ignored), or "" if the label is missing."""
    parts = re.split(re.escape(label), text, maxsplit=1, flags=re.IGNORECASE)
    if len(parts) < 2:
        return ""
    return parts[1].split("\n")[0]


def extract_paraphrased_text(response):
    return extract_labeled_line(response, "Rewritten text: ")


def paraphrase_text(text):
    prompt = f'''Please paraphrase the following text, conveying exactly the same information.
Text: "{text}"
Format your response as:
Rewritten text: [Your paraphrase here]'''

    response = openai_client().chat.completions.create(
        model=OPENAI_MODEL,
        messages=[{"role": "user", "content": prompt}]
    )
    return extract_paraphrased_text(response.choices[0].message.content)
