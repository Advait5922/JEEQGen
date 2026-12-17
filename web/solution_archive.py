import os
import re
from datetime import datetime, timezone
from html.parser import HTMLParser


def _slug(value: str) -> str:
    value = re.sub(r"[^A-Za-z0-9._-]+", "_", (value or "").strip())
    return value.strip("._-") or "unspecified"


def _timestamp_slug(value: str) -> str:
    try:
        parsed = datetime.fromisoformat((value or "").replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.astimezone(timezone.utc).strftime("%Y%m%d_%H%M%S_%fZ")
    except (TypeError, ValueError):
        return datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%fZ")


class _HtmlToMarkdown(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts = []
        self.list_stack = []

    def handle_starttag(self, tag, attrs):
        if tag in {"h1", "h2", "h3", "h4", "h5", "h6"}:
            self.parts.append("\n\n" + "#" * int(tag[1]) + " ")
        elif tag in {"p", "div", "section", "blockquote"}:
            self.parts.append("\n\n")
        elif tag == "br":
            self.parts.append("  \n")
        elif tag == "hr":
            self.parts.append("\n\n---\n\n")
        elif tag in {"ul", "ol"}:
            self.list_stack.append(tag)
            self.parts.append("\n")
        elif tag == "li":
            self.parts.append("\n- ")
        elif tag in {"strong", "b"}:
            self.parts.append("**")
        elif tag in {"em", "i"}:
            self.parts.append("*")
        elif tag == "code":
            self.parts.append("` ")

    def handle_endtag(self, tag):
        if tag in {"h1", "h2", "h3", "h4", "h5", "h6", "p", "div", "section", "blockquote"}:
            self.parts.append("\n")
        elif tag in {"ul", "ol"} and self.list_stack:
            self.list_stack.pop()
            self.parts.append("\n")
        elif tag in {"strong", "b"}:
            self.parts.append("**")
        elif tag in {"em", "i"}:
            self.parts.append("*")
        elif tag == "code":
            self.parts.append("` ")

    def handle_data(self, data):
        self.parts.append(data)


def html_solution_to_markdown(solution_html: str) -> str:
    parser = _HtmlToMarkdown()
    parser.feed(solution_html or "")
    text = "".join(parser.parts)
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def archive_solution_markdown(
    *,
    username: str,
    goal: str,
    subject: str,
    topics: list[str],
    question: str,
    solution_markdown: str,
    question_number: int,
    analysis_id: int,
    created_at: str,
    output_root: str | None = None,
) -> str:
    root = output_root or os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "data",
        "solution_markdown",
    )
    topic_slug = "_".join(_slug(topic) for topic in topics if topic.strip()) or "unspecified"
    directory = os.path.join(
        root,
        _slug(username),
        "_".join((_slug(goal), _slug(subject), topic_slug)),
    )
    timestamp = _timestamp_slug(created_at)
    filename = f"Question_{question_number}_{timestamp}_analysis_{analysis_id}.md"
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, filename)
    if os.path.exists(path):
        return path

    document = (
        f"# Complete Solution: Question {question_number}\n\n"
        f"- **Username:** {username}\n"
        f"- **Goal:** {goal}\n"
        f"- **Subject:** {subject}\n"
        f"- **Topics:** {', '.join(topics) or 'Unspecified'}\n"
        f"- **Analysis ID:** {analysis_id}\n"
        f"- **Timestamp (UTC):** {created_at}\n\n"
        f"## Question\n\n{question.strip()}\n\n"
        f"## Solution\n\n{solution_markdown.strip()}\n"
    )
    with open(path, "w", encoding="utf-8", newline="\n") as output:
        output.write(document)
    return path