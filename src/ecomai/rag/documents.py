"""Document loaders + text splitting.

* ``EcommerceTableLoader`` - custom LangChain ``BaseLoader`` that turns relational rows
  (products, sellers, reviews) into natural-language documents with rich metadata.
* ``load_knowledge_base``  - markdown policy files via LangChain's DirectoryLoader,
  split with a header-aware splitter + RecursiveCharacterTextSplitter.
"""
from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Literal

import pandas as pd
from langchain_core.document_loaders import BaseLoader
from langchain_core.documents import Document
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

from ecomai.core.config import PROJECT_ROOT, get_settings, hide_pii
from ecomai.data.loader import DataRepository, get_repository

KNOWLEDGE_DIR = PROJECT_ROOT / "data" / "knowledge"
Source = Literal["products", "sellers", "reviews"]


class EcommerceTableLoader(BaseLoader):
    """Lazy loader yielding one Document per entity."""

    def __init__(self, source: Source, repo: DataRepository | None = None, max_rows: int | None = None):
        self.source, self.repo, self.max_rows = source, repo or get_repository(), max_rows

    # Shared per-product review stats
    def _review_stats(self) -> pd.DataFrame:
        items = self.repo.load("order_items")[["order_id", "product_id", "seller_id"]]
        rev = self.repo.load("order_reviews")[["order_id", "review_score"]]
        return items.merge(rev, on="order_id")

    def lazy_load(self) -> Iterator[Document]:
        yield from getattr(self, f"_{self.source}")()

    def _products(self) -> Iterator[Document]:
        p = self.repo.load("products")
        stats = self._review_stats().groupby("product_id").review_score.agg(["mean", "count"])
        p = p.join(stats, on="product_id")
        cur = get_settings().currency_symbol
        for r in p.head(self.max_rows).itertuples():
            rating = f"{r.mean:.2f}/5 from {int(r.count)} reviews" if pd.notna(r.mean) else "no reviews yet"
            margin = (r.price - r.cost) / r.price * 100 if r.price else 0
            text = (f"Product: {r.product_name} (brand {r.product_brand}), category {r.product_category_name}. "
                    f"Price {cur}{r.price:,.2f}, unit cost {cur}{r.cost:,.2f} (gross margin {margin:.0f}%). "
                    f"Weight {r.product_weight_g} g, size {r.product_length_cm}x{r.product_width_cm}x"
                    f"{r.product_height_cm} cm. Customer rating {rating}.")
            yield Document(page_content=text, id=f"product:{r.product_id}", metadata={
                "doc_id": f"product:{r.product_id}", "type": "product", "product_name": r.product_name,
                "category": r.product_category_name, "brand": r.product_brand, "price": float(r.price),
                "avg_rating": float(r.mean) if pd.notna(r.mean) else -1.0})

    def _sellers(self) -> Iterator[Document]:
        s = self.repo.load("sellers")
        o = self.repo.load("orders")[["order_id", "order_delivered_customer_date", "order_estimated_delivery_date"]]
        o["late"] = o.order_delivered_customer_date > o.order_estimated_delivery_date
        st = (self._review_stats().merge(o[["order_id", "late"]], on="order_id")
              .groupby("seller_id").agg(score=("review_score", "mean"), orders=("order_id", "nunique"),
                                        late=("late", "mean")))
        s = s.join(st, on="seller_id")
        for r in s.head(self.max_rows).itertuples():
            contact = "" if hide_pii() else f" (contact {r.seller_contact_name})"
            text = (f"Seller {r.seller_company_name}{contact} based in {r.seller_city}, "
                    f"{r.seller_state}. Fulfilled {0 if pd.isna(r.orders) else int(r.orders)} reviewed orders with an "
                    f"average review score of {0 if pd.isna(r.score) else r.score:.2f} and a late-delivery rate of "
                    f"{0 if pd.isna(r.late) else r.late * 100:.1f}%.")
            yield Document(page_content=text, id=f"seller:{r.seller_id}", metadata={
                "doc_id": f"seller:{r.seller_id}", "type": "seller", "seller_name": r.seller_company_name,
                "state": r.seller_state, "avg_score": float(0 if pd.isna(r.score) else r.score)})

    def _reviews(self) -> Iterator[Document]:
        rev = self.repo.load("order_reviews").dropna(subset=["review_comment_message"])
        items = self.repo.load("order_items").drop_duplicates("order_id")[["order_id", "product_id", "seller_id"]]
        prod = self.repo.load("products")[["product_id", "product_name", "product_category_name"]]
        df = rev.merge(items, on="order_id", how="left").merge(prod, on="product_id", how="left")
        df = df.sort_values("review_creation_date", ascending=False).head(self.max_rows)
        for r in df.itertuples():
            title = r.review_comment_title if isinstance(r.review_comment_title, str) else ""
            text = (f"Review ({int(r.review_score)}/5) for {r.product_name} [{r.product_category_name}] "
                    f"on {r.review_creation_date:%Y-%m-%d}: {title}. {r.review_comment_message}")
            yield Document(page_content=text, id=f"review:{r.review_id}", metadata={
                "doc_id": f"review:{r.review_id}", "type": "review", "review_score": int(r.review_score),
                "order_id": r.order_id, "category": str(r.product_category_name),
                "product_name": str(r.product_name), "seller_id": str(r.seller_id)})


def load_knowledge_base(path: Path = KNOWLEDGE_DIR) -> list[Document]:
    """Markdown files -> header-aware chunks -> size-bounded chunks."""
    from langchain_community.document_loaders import DirectoryLoader, TextLoader

    s = get_settings()
    raw = DirectoryLoader(str(path), glob="*.md", loader_cls=TextLoader,
                          loader_kwargs={"encoding": "utf-8"}).load()
    header_splitter = MarkdownHeaderTextSplitter([("#", "title"), ("##", "section")], strip_headers=False)
    char_splitter = RecursiveCharacterTextSplitter(chunk_size=s.rag_chunk_size, chunk_overlap=s.rag_chunk_overlap)
    chunks: list[Document] = []
    for doc in raw:
        src = Path(doc.metadata["source"]).name
        for i, c in enumerate(char_splitter.split_documents(header_splitter.split_text(doc.page_content))):
            c.metadata.update({"type": "policy", "source": src, "doc_id": f"policy:{src}#{i}"})
            c.id = c.metadata["doc_id"]
            chunks.append(c)
    return chunks


def build_corpus(max_reviews: int | None = None) -> list[Document]:
    s = get_settings()
    docs = load_knowledge_base()
    docs += list(EcommerceTableLoader("products").lazy_load())
    docs += list(EcommerceTableLoader("sellers").lazy_load())
    docs += list(EcommerceTableLoader("reviews", max_rows=max_reviews or s.rag_max_reviews).lazy_load())
    return docs
