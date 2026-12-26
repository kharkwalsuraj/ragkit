import sys

from ragkit.parser import MinerUParser

SAMPLE = "https://cdn-mineru.openxlab.org.cn/demo/example.pdf"


def test_parse(parser: MinerUParser, source: str):
    markdown = parser.parse(source)
    print(markdown[:500])
    assert markdown.strip()
    print(f"PASS: parsed {len(markdown)} characters")


def test_missing_file(parser: MinerUParser):
    try:
        parser.parse("missing.pdf")
    except Exception as error:
        print(f"PASS: missing file raised {type(error).__name__}")
    else:
        raise AssertionError("a missing file should fail")


if __name__ == "__main__":
    parser = MinerUParser()
    test_parse(parser, sys.argv[1] if len(sys.argv) > 1 else SAMPLE)
    test_missing_file(parser)
