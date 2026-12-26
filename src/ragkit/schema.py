from dataclasses import dataclass, field


@dataclass
class Chunk:
    text: str
    file: str
    doc_id: str
    heading: str
    position: int
    has_table: bool = False


@dataclass
class Source:
    chunk: Chunk
    score: float


@dataclass
class Answer:
    text: str
    sources: list[Source] = field(default_factory=list)
