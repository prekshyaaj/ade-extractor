"""Ask the agent about a medicine by giving a photo of its pack.

    python -m src.agent.photo "data/photos/huawei cn (89).jpg" "What are the side effects?"
"""
import base64
import mimetypes
import sys
from pathlib import Path

from langchain_core.messages import HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, Field

from src.agent.graph import MODEL, ask       # the same Gemini model as the agent; it can read images too

PROMPT = """Read this photo of a medicine pack.
- Copy only what is printed on the pack. Never fill in anything from your memory, even if you know the medicine.
- If something is not printed or you can't read it, leave it empty. Don't guess."""


# Piece 1: the form that Gemini has to fill in, so the reply is always in the same shape
class Medicine(BaseModel):
    brand: str = Field(description="The brand name, without the strength or form. Empty if it can't be read.")
    active_ingredients: list[str] = Field(
        description="Each active ingredient printed on the pack, without its strength. Empty if none can be read.")


llm = ChatGoogleGenerativeAI(model=MODEL).with_structured_output(Medicine)


# Piece 2: send the photo and the instructions together in one message
def read_medicine_photo(path):
    """The brand and active ingredients printed on a medicine pack."""
    image = base64.b64encode(Path(path).read_bytes()).decode()      # the photo as text, so it can be sent in a message
    kind = mimetypes.guess_type(path)[0]                            # for example image/jpeg
    return llm.invoke([HumanMessage([
        {"type": "text", "text": PROMPT},
        {"type": "image_url", "image_url": {"url": f"data:{kind};base64,{image}"}},
    ])])


# Piece 3: the user checks the name, because a misread name gives a neat answer about the wrong medicine
def confirm(medicine):
    """The medicine name the user agrees to, or an empty string to stop."""
    print("Brand:", medicine.brand or "could not read")
    print("Active ingredients:", ", ".join(medicine.active_ingredients) or "could not read")
    if not medicine.brand and not medicine.active_ingredients:
        reply = input("Type the medicine's name, or press Enter to stop: ").strip()
    else:
        reply = input("Is this right? Type y, or type the correct name, or press Enter to stop: ").strip()
    if reply.lower() in ("y", "yes"):       # if nothing was read, this gives an empty name, so it stops
        return ", ".join(filter(None, [medicine.brand, *medicine.active_ingredients]))
    return "" if reply.lower() in ("n", "no") else reply


# Piece 4: the agent starts only after the user has confirmed the name
def ask_about_photo(path, question):
    name = confirm(read_medicine_photo(path))
    if not name:
        return "Stopped. Nothing was searched."
    return ask(f"Medicine: {name}\nQuestion: {question}")["messages"][-1].text


if __name__ == "__main__":
    print(ask_about_photo(sys.argv[1], sys.argv[2]))
