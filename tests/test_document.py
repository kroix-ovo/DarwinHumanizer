import pytest

from darwinwrite.document import Document, validate_source
from darwinwrite.search import diff_view


def test_protected_markdown_round_trip():
    source = (
        "\ufeff---\r\ntitle: Evidence\r\n---\r\n\r\n"
        "# Observations\r\n\r\nFirst use `score()` with $x^2$ and [paper](https://example.com/report).\r\n\r\n"
        "A second paragraph cites [@author] and https://example.org/again.\r\n\r\n"
        "> A short quote.\r\n\r\n- A list item.\r\n\r\n"
        "```python\r\nprint(100)\r\n```\r\n\r\n$$\r\nE = mc^2\r\n$$\r\n"
    )
    doc = validate_source(source)
    assert doc.render(doc.masked()).text == source
    edits = {key: val.replace("First use", "Start with").replace("A short quote", "A brief quote")
             for key, val in doc.masked().items()}
    edited = doc.render(edits).text
    assert edited == source.replace("First use", "Start with").replace("A short quote", "A brief quote")
    assert doc.skeleton() == Document(edited).skeleton()
    row = next(row for row in diff_view(source, edited) if row["kind"] == "replace")
    assert "".join(part["text"] for part in row["right"]) == row["after"]


@pytest.mark.parametrize("replacement", ["Changed claim 17.", "# New heading\n\nThe count is 12.",
                                        "A new [link](https://example.com) with 12."])
def test_structural_and_numeric_mutations_are_rejected(replacement):
    doc = validate_source("The count is 12.")
    with pytest.raises(ValueError):
        doc.render({"p1": replacement})


def test_marker_identity_and_citation_bytes_are_preserved():
    doc = validate_source("Use `x` and see [note][target].\n\n[target]: https://example.org/x\n")
    with pytest.raises(ValueError, match="Protected spans"):
        doc.render({"p1": "Use x and look elsewhere."})
    assert doc.render({"p1": doc.masked()["p1"].replace("see", "read")}).text.endswith(
        "[target]: https://example.org/x\n")


def test_unsupported_input_and_empty_document():
    for text in ("# Heading only", "```py\nprint('only code')\n```", "a\x00b", "word " * 2401):
        with pytest.raises(ValueError):
            validate_source(text)
