from mineru import MinerU


class MinerUParser:
    """Turns a document into Markdown using MinerU's no-token mode (max 10 MB, 20 pages)."""

    def __init__(self, language: str = "en", ocr: bool = False):
        self.client = MinerU()
        self.language = language
        self.ocr = ocr

    def parse(self, source: str) -> str:
        result = self.client.flash_extract(source, language=self.language, is_ocr=self.ocr)

        # a failed task is returned, not raised, by the SDK
        if result.state != "done" or not result.markdown:
            raise RuntimeError(f"MinerU could not parse {source}: {result.error or result.state}")

        return result.markdown

    def close(self):
        self.client.close()
