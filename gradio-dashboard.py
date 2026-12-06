from functools import lru_cache
from pathlib import Path

import gradio as gr
import pandas as pd
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

from ranking import select_books

ROOT = Path(__file__).resolve().parent
books = pd.read_csv(ROOT / "books_with_emotions.csv").drop_duplicates("isbn13").set_index("isbn13")
books["large_thumbnail"] = (books["thumbnail"] + "&fife=w800").fillna(
    str(ROOT / "cover-not-found.jpg")
)


@lru_cache(maxsize=1)
def book_index():
    lines = (ROOT / "tagged_description.txt").read_text(encoding="utf-8-sig").splitlines()
    documents = [Document(page_content=line) for line in lines if line.strip()]
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    return Chroma.from_documents(documents, embeddings)


def retrieve_semantic_recommendations(
        query: str,
        category: str = None,
        tone: str = None,
        initial_top_k: int = 50,
        final_top_k: int = 16,
) -> pd.DataFrame:

    if not query.strip():
        return books.iloc[:0]
    recs = book_index().similarity_search(query, k=initial_top_k)
    ids = []
    for record in recs:
        first = record.page_content.strip('"').split(maxsplit=1)[0]
        if first.isdecimal():
            ids.append(int(first))
    return select_books(books, ids, category, tone, final_top_k)


def recommend_books(
        query: str,
        category: str,
        tone: str
):
    recommendations = retrieve_semantic_recommendations(query, category, tone)
    results = []

    for _, row in recommendations.iterrows():
        description = row["description"] if pd.notna(row["description"]) else ""
        truncated_desc_split = description.split()
        truncated_description = " ".join(truncated_desc_split[:30]) + "..."

        authors = row["authors"] if pd.notna(row["authors"]) else "Unknown author"
        authors_split = authors.split(";")
        if len(authors_split) == 2:
            authors_str = f"{authors_split[0]} and {authors_split[1]}"
        elif len(authors_split) > 2:
            authors_str = f"{', '.join(authors_split[:-1])}, and {authors_split[-1]}"
        else:
            authors_str = authors

        caption = f"{row['title']} by {authors_str}: {truncated_description}"
        results.append((row["large_thumbnail"], caption))
    return results


categories = ["All"] + sorted(books["simple_categories"].dropna().unique())
tones = ["All"] + ["Happy", "Surprising", "Angry", "Suspenseful", "Sad"]

with gr.Blocks(theme=gr.themes.Glass()) as dashboard:
    gr.Markdown("# Semantic book recommender")

    with gr.Row():
        user_query = gr.Textbox(label="Please enter a description of a book:",
                                placeholder="e.g., A story about forgiveness")
        category_dropdown = gr.Dropdown(choices=categories, label="Select a category:", value="All")
        tone_dropdown = gr.Dropdown(choices=tones, label="Select an emotional tone:", value="All")
        submit_button = gr.Button("Find recommendations")

    gr.Markdown("## Recommendations")
    output = gr.Gallery(label="Recommended books", columns=8, rows=2)

    submit_button.click(fn=recommend_books,
                        inputs=[user_query, category_dropdown, tone_dropdown],
                        outputs=output)

if __name__ == "__main__":
    dashboard.launch()
