from ragkit.chunker import MarkdownChunker


def test_headings():
    markdown = "# Report\n\n" + "Intro text. " * 20 + "\n\n## Revenue\n\n" + "Sales grew. " * 20
    chunks = MarkdownChunker(300).chunk(markdown, "report.pdf", "abc")
    for chunk in chunks:
        print(f"{chunk.position}: [{chunk.heading}] {len(chunk.text)} characters")
    assert chunks[0].heading == "Report"
    assert chunks[-1].heading == "Report > Revenue"
    print("PASS: headings are tracked")


def test_small_table_stays_whole():
    table = "<table><tr><td>Year</td><td>Sales</td></tr><tr><td>2025</td><td>10</td></tr></table>"
    chunks = MarkdownChunker(300).chunk("Some text. " * 25 + "\n\n" + table, "report.pdf", "abc")
    found = [chunk for chunk in chunks if chunk.has_table]
    print(found[0].text)
    assert len(found) == 1 and "</table>" in found[0].text
    print("PASS: table is in a single chunk")


def test_big_table_is_split():
    table = "<table>" + "<tr><td>item</td><td>100</td></tr>" * 40 + "</table>"
    chunks = MarkdownChunker(300).chunk(table, "report.pdf", "abc")
    print(f"big table became {len(chunks)} chunks")
    assert len(chunks) > 1 and all(chunk.has_table and len(chunk.text) <= 300 for chunk in chunks)
    print("PASS: big table is split and marked")


if __name__ == "__main__":
    test_headings()
    test_small_table_stays_whole()
    test_big_table_is_split()
