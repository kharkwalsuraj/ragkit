import re

from semantic_text_splitter import MarkdownSplitter

from ragkit.schema import Chunk

HEADING = re.compile(r"^(#{1,6})\s+(.+)$")
IMAGE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
TABLE = re.compile(r"<table.*?</table>|(?:^\|.*\|[ \t]*\n?){2,}", re.DOTALL | re.MULTILINE)


class MarkdownChunker:
    def __init__(self, chunk_size: int = 1500):
        self.splitter = MarkdownSplitter(chunk_size)

    def chunk(self, markdown: str, file: str, doc_id: str) -> list[Chunk]:
        # MinerU often writes a whole table on one line, so add breaks to split big ones between rows
        markdown = IMAGE.sub("", markdown).replace("</tr>", "</tr>\n")
        headings = find_headings(markdown)
        tables = [match.span() for match in TABLE.finditer(markdown)]
        chunks = []

        for start, text in self.splitter.chunk_indices(markdown):
            end = start + len(text)
            has_table = any(start < table_end and end > table_start for table_start, table_end in tables)
            chunks.append(Chunk(text, file, doc_id, heading_at(headings, start, text), len(chunks), has_table))

        return chunks


def find_headings(markdown: str) -> list[tuple[int, int, str]]:
    headings = []
    offset = 0
    in_code = False

    for line in markdown.splitlines(keepends=True):
        if line.startswith("```"):
            in_code = not in_code
        elif not in_code and (match := HEADING.match(line.strip())):
            headings.append((offset, len(match[1]), match[2]))
        offset += len(line)

    return headings


def heading_at(headings: list[tuple[int, int, str]], start: int, text: str) -> str:
    """Heading path such as 'Results > Revenue' for the chunk beginning at `start`."""
    # headings at the very top of the chunk belong to it too
    for line in text.splitlines(keepends=True):
        if line.strip() and not HEADING.match(line.strip()):
            break
        start += len(line)

    path = {}
    for offset, level, title in headings:
        if offset < start:
            path = {key: value for key, value in path.items() if key < level}
            path[level] = title

    return " > ".join(path.values())
