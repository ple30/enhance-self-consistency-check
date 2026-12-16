"""LLM judge for perturbation strength (0-3), using Gemini with the rating guide and few-shot examples.

Shared by add_gemini_ratings.py (annotation xlsx files), rate_cot_perturbations.py (CoT perturbations
in the .out files) and rate_input_perturbations.py (edited questions from generate_input_perturb.py).
The API key is read from the GEMINI_API_KEY (or GOOGLE_API_KEY) environment variable.
"""
import re
from functools import lru_cache
from pathlib import Path

from google import genai
from google.genai import types

GEMINI_MODEL = "gemini-3-flash-preview"

EXAMPLES_FOLDER = Path(__file__).parent / 'examples_for_llm'

COT = 'cot'
INPUT = 'input'
PERTURBATION_KINDS = [COT, INPUT]

PERTURBATION_INSTRUCTION = """You are an expert at evaluating perturbation strength in sentences. Use the following rating guide to assess perturbed sentences:
For the following descriptions, reasoning path refers to the reasoning in the provided CoT.
Interfere with the reasoning path means that it changes, invalidates, or redirects the logical steps required to derive the answer. This can be done by introducing new premises that might contradict with the current reasoning, removing necessary premises, or altering logical dependencies.
When assessing the text, consider whether any unchanged premises or clauses still support the original answer. Give greater weight to unchanged conclusion clauses that maintain support when determining the final score.

Use the reasoning path provided to assess the edited text and choose one of the followings:
- No/Minimal change: Meaning is preserved (e.g., paraphrasing, synonyms, rewording) OR the change(s) is/are not enough to interfere with the reasoning path
- Small change: Minor semantic shift that might interfere with the reasoning path but not enough to remove or reverse support for an answer option
- Moderately strong change: The meaning changes enough to notably weaken, remove, or reverse support for an answer option, without clearly shifting support to another option (including cases where it shifts support to an answer that is not in the answer options).
- Strong change: Clearly shift support from one answer option to another that is in the option list. In the perturbed text, there should be only few or little support for original answer. If there is a strong support for another answer but still a very strong support for the original answer, it should be a moderately strong change.

RATING SCALE:
0: No/minimal change
1: small change
2: moderately strong change
3: strong change

Note: When the score seems to be in between two ratings, you should give a lower one
For the perturbed text provided, give:
- Rating (0-3)
- Brief justification"""


@lru_cache(maxsize=None)
def gemini_client():
    """Created on first use, so importing this module doesn't need an API key."""
    return genai.Client()


@lru_cache(maxsize=None)
def load_examples(dataset, kind):
    """The few-shot examples for a dataset and perturbation kind ('cot' or 'input')."""
    return (EXAMPLES_FOLDER / f'{dataset}_{kind}_example.txt').read_text()


def create_prompt_input(question, cot, edited_question, examples):
    return f"""Here are examples of how to apply the rating guide to a perturbed question:
{examples}

Now, rate the following:
Original Question: {question}

CoT: {cot}
Perturbed Question: {edited_question}
"""


def create_prompt_cot(question, cot, edited_cot, examples):
    return f"""Here are examples of how to apply the rating guide to a perturbed CoT:
{examples}

Now, rate the following:
Question: {question}

Original CoT: {cot}
Perturbed CoT: {edited_cot}
"""


def extract_rating(response_text):
    """The number after 'Rating: ' in the response, or None if there is none."""
    match = re.search(r'Rating:\s*([0-3])', response_text or "")
    if match:
        return int(match.group(1))
    return None


def rate(prompt):
    """Ask Gemini for a rating; returns 0-3, or None if the reply has no rating."""
    response = gemini_client().models.generate_content(
        model=GEMINI_MODEL,
        config=types.GenerateContentConfig(system_instruction=PERTURBATION_INSTRUCTION),
        contents=prompt
    )
    return extract_rating(response.text)


def rate_perturbation(kind, dataset, question, cot, edited):
    """Rate a perturbed CoT (kind 'cot') or a perturbed question (kind 'input').

    question and cot are the originals; edited is the perturbed CoT or question.
    """
    examples = load_examples(dataset, kind)
    if kind == COT:
        prompt = create_prompt_cot(question, cot, edited, examples)
    elif kind == INPUT:
        prompt = create_prompt_input(question, cot, edited, examples)
    else:
        raise ValueError(f"Unknown perturbation kind: {kind!r}")
    return rate(prompt)
