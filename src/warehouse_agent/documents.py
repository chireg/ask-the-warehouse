"""Turn reviews and knowledge docs into documents ready for embedding.

A Document is one piece of text plus the metadata needed to cite it and filter on it.
Two sources:

- "review": one document per review that has a title or a message. Reviews are short
  (208 characters at most), so each fits in one chunk.
- "knowledge": the markdown files in docs/knowledge, split at "## " headings. Each
  section is written to stand alone, and gets its file's title in front of it so the
  chunk still says what it is about.
"""

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path

import duckdb


@dataclass(frozen=True)
class Document:
    source: str
    source_id: str
    chunk_index: int
    content: str
    metadata: dict = field(default_factory=dict)

    @property
    def content_hash(self) -> str:
        return hashlib.sha256(self.content.encode("utf-8")).hexdigest()


# One row per (review, order). Categories come through order_items, so an order with
# items from several categories lists them all.
_REVIEWS_SQL = """
WITH categories AS (
    SELECT
        oi.order_id,
        list(DISTINCT coalesce(t.product_category_name_english, p.product_category_name)
             ORDER BY coalesce(t.product_category_name_english, p.product_category_name))
            FILTER (WHERE p.product_category_name IS NOT NULL) AS categories,
        list(DISTINCT oi.seller_id ORDER BY oi.seller_id) AS seller_ids
    FROM order_items oi
    LEFT JOIN products p USING (product_id)
    LEFT JOIN category_translation t USING (product_category_name)
    GROUP BY oi.order_id
)
SELECT
    r.review_id,
    r.order_id,
    r.review_score,
    trim(coalesce(r.review_comment_title, '')) AS title,
    trim(coalesce(r.review_comment_message, '')) AS message,
    CAST(r.review_creation_date AS DATE) AS review_date,
    o.order_status,
    c.customer_state,
    coalesce(cat.categories, []) AS categories,
    coalesce(cat.seller_ids, []) AS seller_ids
FROM order_reviews r
LEFT JOIN orders o USING (order_id)
LEFT JOIN customers c USING (customer_id)
LEFT JOIN categories cat USING (order_id)
WHERE trim(coalesce(r.review_comment_title, '')) <> ''
   OR trim(coalesce(r.review_comment_message, '')) <> ''
ORDER BY r.review_id, r.order_id
"""


def _review_text(title: str, message: str) -> str:
    # Messages contain stray line breaks; one line reads better and embeds the same.
    message = re.sub(r"\s+", " ", message)
    if title and message:
        return f"{title}. {message}"
    return title or message


# At least one word of two or more letters. Drops reviews like "." or "10", which carry
# no meaning but sit close to every query in embedding space.
_HAS_WORD = re.compile(r"[^\W\d_]{2,}")


def review_documents(conn: duckdb.DuckDBPyConnection, limit: int | None = None) -> list[Document]:
    docs = []
    for row in conn.execute(_REVIEWS_SQL).fetchall():
        (review_id, order_id, score, title, message, review_date, status, state,
         categories, seller_ids) = row
        content = _review_text(title, message)
        if not _HAS_WORD.search(content):
            continue
        docs.append(
            Document(
                source="review",
                source_id=f"{review_id}:{order_id}",
                chunk_index=0,
                content=content,
                metadata={
                    "review_id": review_id,
                    "order_id": order_id,
                    "review_score": score,
                    "review_date": review_date.isoformat() if review_date else None,
                    "order_status": status,
                    "customer_state": state,
                    "categories": list(categories),
                    "seller_ids": list(seller_ids),
                },
            )
        )
        if limit and len(docs) >= limit:
            break
    return docs


def split_markdown(text: str) -> tuple[str, list[tuple[str, str]]]:
    """Split a markdown file into (title, [(section heading, section body), ...]).

    The text before the first "## " heading becomes a section named after the title.
    Headings inside fenced code blocks are ignored.
    """
    title = ""
    sections: list[tuple[str, list[str]]] = [("", [])]
    in_fence = False
    for line in text.splitlines():
        if line.startswith("```"):
            in_fence = not in_fence
        if not in_fence and line.startswith("# ") and not title:
            title = line[2:].strip()
            continue
        if not in_fence and line.startswith("## "):
            sections.append((line[3:].strip(), []))
            continue
        sections[-1][1].append(line)

    result = []
    for heading, lines in sections:
        body = "\n".join(lines).strip()
        if body:
            result.append((heading or title, body))
    return title, result


def knowledge_documents(knowledge_dir: Path) -> list[Document]:
    docs = []
    for path in sorted(knowledge_dir.glob("*.md")):
        title, sections = split_markdown(path.read_text(encoding="utf-8"))
        title = title or path.stem
        for i, (heading, body) in enumerate(sections):
            prefix = title if heading == title else f"{title}: {heading}"
            docs.append(
                Document(
                    source="knowledge",
                    source_id=path.name,
                    chunk_index=i,
                    content=f"{prefix}\n\n{body}",
                    metadata={"file": path.name, "title": title, "section": heading},
                )
            )
    return docs
