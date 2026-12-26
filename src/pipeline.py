"""Rank arXiv papers against a query with TF-IDF and cosine similarity.

python pipeline.py "speech recognition"             top 10 papers for a query
python pipeline.py "speech recognition" --top 5     top 5 papers
python pipeline.py --evaluate                       scores on the labelled queries
"""

import argparse
import re
from pathlib import Path

import pandas as pd
import spacy
from nltk.cluster.util import cosine_distance
from nltk.metrics import f_measure, precision, recall
from nltk.stem import PorterStemmer
from nltk.text import TextCollection
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

DATA = Path(__file__).resolve().parent.parent / "Data"
PAPERS_FILE = DATA / "arxiv_papers.csv"
LABELS_FILE = DATA / "relevance_labels.csv"

nlp = spacy.blank("en")      # word tokenizer only, no model to download
stemmer = PorterStemmer()


# ---------- 1. load ----------

def load_papers(path=PAPERS_FILE):
    papers = pd.read_csv(path).dropna(subset=["title", "abstract"])
    return papers.drop_duplicates(subset="id").reset_index(drop=True)


# ---------- 2. preprocess (same steps for papers and queries) ----------

def clean(text):
    """Remove links, LaTeX formulas and LaTeX commands."""
    return re.sub(r"https?://\S+|\$[^$]*\$|\\[a-zA-Z]+", " ", text)


def tokenize(text):
    return [token.text for token in nlp(" ".join(text.split()))]


def normalize(words):
    """Lowercase and strip punctuation at the edges of each word."""
    words = [re.sub(r"^[\W_]+|[\W_]+$", "", word.lower()) for word in words]
    return [word for word in words if word]


def preprocess(text):
    words = normalize(tokenize(clean(text)))
    return [stemmer.stem(word) for word in words if word not in ENGLISH_STOP_WORDS]


# ---------- 3. TF-IDF ----------

def tfidf_vector(words, collection):
    return {word: collection.tf_idf(word, words) for word in set(words)}


def build_tfidf(papers, queries):
    """Return the NLTK collection and a table with one row per paper, one column per word."""
    docs = [preprocess(text) for text in papers["title"] + " " + papers["abstract"]]
    collection = TextCollection(docs)
    query_words = {word for query in queries for word in preprocess(query)}
    vocabulary = sorted(set(collection.vocab()) | query_words)      # shared by papers and queries
    rows = [tfidf_vector(doc, collection) for doc in docs]
    return collection, pd.DataFrame(rows).reindex(columns=vocabulary).fillna(0)


# ---------- 4. rank ----------

def cosine_similarity(a, b):
    if not a.any() or not b.any():      # no known words
        return 0.0
    return 1 - cosine_distance(a, b)


def rank_papers(query, papers, collection, table, top_k=10):
    vector = pd.Series(tfidf_vector(preprocess(query), collection), dtype=float)
    vector = vector.reindex(table.columns).fillna(0).values
    ranked = papers.assign(score=[cosine_similarity(vector, paper) for paper in table.values])
    ranked = ranked[ranked["score"] > 0].sort_values("score", ascending=False).head(top_k)
    ranked.insert(0, "rank", range(1, len(ranked) + 1))
    return ranked


# ---------- 5. evaluate ----------

def evaluate(papers):
    """Rank the labelled queries again and compare the results with the labels."""
    labels = pd.read_csv(LABELS_FILE)
    queries = labels["query"].unique()
    collection, table = build_tfidf(papers, queries)
    ranked = pd.concat([rank_papers(query, papers, collection, table).assign(query=query) for query in queries])
    results = ranked.merge(labels[["query", "id", "label"]], on=["query", "id"], how="left")
    if results["label"].isna().any():
        print("Warning: results without a label, not counted:", results["label"].isna().sum())
        results = results.dropna(subset=["label"])

    true = results["label"]
    predicted = results["rank"].le(5).map({True: "relevant", False: "not relevant"})     # top 5 = relevant
    print(f"Accuracy: {(true == predicted).mean():.3f}")
    for label in ["relevant", "not relevant"]:
        t, p = set(results.index[true == label]), set(results.index[predicted == label])
        print(f"{label}: precision={precision(t, p):.3f}, recall={recall(t, p):.3f}, F1={f_measure(t, p):.3f}")
    print("\n", pd.crosstab(true, predicted, rownames=["true"], colnames=["predicted"]), "\n", sep="")

    relevant = results.assign(relevant=true == "relevant")
    for k in (5, 10):
        average = relevant[relevant["rank"] <= k].groupby("query")["relevant"].mean().mean()
        print(f"Average precision@{k}: {average:.2f}")


# ---------- run ----------

def main():
    parser = argparse.ArgumentParser(description="Rank arXiv papers against a query.")
    parser.add_argument("query", nargs="?", help="what you are looking for")
    parser.add_argument("--top", type=int, default=10, help="number of papers to show")
    parser.add_argument("--evaluate", action="store_true", help="score the ranking on the labelled queries")
    args = parser.parse_args()
    if not args.query and not args.evaluate:
        parser.error("give a query or use --evaluate")

    papers = load_papers()
    if args.query:
        collection, table = build_tfidf(papers, [args.query])
        ranked = rank_papers(args.query, papers, collection, table, args.top)
        if ranked.empty:
            print("No paper matches this query.")
        for paper in ranked.itertuples():
            print(f"{paper.rank:>2}  {paper.score:.3f}  [{paper.category}] {paper.title}\n           {paper.id}")
    if args.evaluate:
        evaluate(papers)


if __name__ == "__main__":
    main()
