import re
from openai import OpenAI

client = OpenAI()

def extract_paraphrased_text(response):
    try:
        paraphrased_text = re.split("Rewritten text: ", response, maxsplit=1, flags=re.IGNORECASE)[1].split("\n")[0]
    except IndexError:
        paraphrased_text = ""  # or None, or skip it
    return paraphrased_text

def paraphrase_text(text):
    prompt = f'''Please paraphrase the following text, conveying exactly the same information.
Text: "{text}"
Format your response as:
Rewritten text: [Your paraphrase here]'''

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}]
    )
    return extract_paraphrased_text(response.choices[0].message.content)
