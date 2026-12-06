# Semantic Book Recommender

Describe the kind of book you want in natural language. The Gradio app retrieves descriptions with MiniLM embeddings and Chroma, then optionally filters by category or ranks results by an emotion score.

## Run locally

Use Python 3.11 or 3.12.

```sh
python -m pip install -r requirements.txt
python gradio-dashboard.py
```

Open the local link printed by Gradio. Try "a mystery about an isolated scientist" with category and tone set to All. The first nonempty search downloads the pretrained embedding model and builds an in-memory index. No API key is required.

Category filtering applies to the semantic shortlist. Choosing a tone sorts that shortlist by the matching description score before the app returns up to 16 books. With tone set to All, the app keeps the similarity order.

## Repository layout

| File | Purpose |
| --- | --- |
| [gradio-dashboard.py](gradio-dashboard.py) | Web UI, embeddings, and Chroma retrieval |
| [ranking.py](ranking.py) | ISBN deduplication, category filtering, and optional tone ranking |
| [vector-search.ipynb](vector-search.ipynb) | Vector search experiment |
| [sentiment analysis.ipynb](sentiment%20analysis.ipynb) | Emotion scoring experiment |
| books_with_emotions.csv and tagged_description.txt | Prepared catalog and descriptions keyed by ISBN-13 |

The catalog comes from a Kaggle book dataset. The included notebooks document its processing and classification. Tone scores describe the text in the dataset.
