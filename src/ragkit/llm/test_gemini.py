import os

from ragkit.llm import GeminiLLM
from ragkit.schema import Chunk, Source

SOURCES = [Source(Chunk("The revenue in 2025 was 42 lakh rupees.", "a.pdf", "abc", "Revenue", 0), 1.0)]


def test_answer(llm: GeminiLLM):
    answer = llm.generate("What was the revenue in 2025?", SOURCES)
    print(answer)
    assert "42" in answer
    print("PASS: answered from the source")


def test_unknown(llm: GeminiLLM):
    answer = llm.generate("Who is the CEO?", SOURCES)
    print(answer)
    assert answer.strip()
    print("PASS: check above that it did not invent a name")


if __name__ == "__main__":
    llm = GeminiLLM(os.environ["GEMINI_API_KEY"])
    test_answer(llm)
    test_unknown(llm)
