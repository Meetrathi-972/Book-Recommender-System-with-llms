"""Select books from ranked semantic hits and apply category and tone."""
TONE_COLUMNS = {
    "Happy": "joy",
    "Surprising": "surprise",
    "Angry": "anger",
    "Suspenseful": "fear",
    "Sad": "sadness",
}


def select_books(books, ranked_ids, category, tone, limit):
    ids = [isbn for isbn in dict.fromkeys(ranked_ids) if isbn in books.index]
    results = books.loc[ids]
    if category not in (None, "All"):
        results = results[results["simple_categories"] == category]
    if tone in TONE_COLUMNS:
        results = results.sort_values(TONE_COLUMNS[tone], ascending=False, kind="stable")
    return results.head(limit)
