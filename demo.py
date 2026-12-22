"""Build a three-page CLI guide for a local retrieval smoke test."""

from pathlib import Path

from reportlab.pdfgen.canvas import Canvas


def guide(path):
    c = Canvas(str(path))
    c.setTitle("Paper AI command guide")
    for heading, body in [
        ("Indexing", "Use the add command to index a PDF locally."),
        (
            "Removal",
            "Use the remove command with the full paper ID and --yes to delete a paper.",
        ),
        ("Queries", "Use the query command to retrieve evidence and page citations."),
    ]:
        c.setFont("Helvetica-Bold", 22)
        c.drawString(48, 730, heading)
        c.setFont("Helvetica", 12)
        c.drawString(48, 650, body)
        c.showPage()
    c.save()


if __name__ == "__main__":
    output = Path("artifacts/command-guide.pdf")
    output.parent.mkdir(exist_ok=True)
    if output.exists():
        raise SystemExit("Guide already exists")
    guide(output)
