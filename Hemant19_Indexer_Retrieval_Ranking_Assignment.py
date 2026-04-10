import math
import re
from collections import defaultdict

# -----------------------------
# MODULE 1: PREPROCESSING (STEM+CASEFOLD+TOKENIZE+STOPWORD)
# -----------------------------

# A small self defined stopword list.
# Stopwords are common words that usually do not add meaning to a search query.
stopwords = {
    "is", "the", "and", "of", "in", "to", "a", "for", "on",
    "with", "as", "by", "an", "be", "this", "that", "are"
}

def stem(word):
    """
    Performs simple rule-based stemming.
    This function reduces words to a base form by removing
    and replacing common suffixes. It is a very basic 
    stemming algorithm (not as advanced as Porter Stemmer).

    Parameters:
    ----------
    word : str
        The input word to be stemmed.

    Returns:
    -------
    word : str
        The stemmed version of the word.
    """

    suffix_rules = [      # examples:
        ("ies", "y"),     # studies -> study
        ("ing", ""),      # indexing -> index
        ("ed", ""),       # ranked -> rank
        ("tion", "te"),   # operation -> operate
        ("s", "")         # documents -> document (may be issue)
    ]

    for suffix, replacement in suffix_rules:
        if word.endswith(suffix) and len(word) > len(suffix) + 2:
            return word[:-len(suffix)] + replacement

    return word


def preprocess(text):
    """
    Preprocesses raw text for indexing and querying.

    The preprocessing module includes:
    1. Converting text to lowercase
    2. Tokenization using regex
    3. Stopword removal
    4. Stemming (Rule Based)

    Parameters:
    ----------
    text : str
        The raw input document or query.

    Returns:
    -------
    list[str]
        A list of processed (cleaned and stemmed) tokens.
    """

    # casefolding to lower, ensure case-insensitive matching
    text = text.lower()

    # Tokenize (regex removes only non-alphabetical words)
    # this is better than split() becoz it removes punctuations too
    words = re.findall(r'\b[a-z]+\b', text)

    processed = []
    for word in words:
        if word not in stopwords:   # stop-word removal
            processed.append(stem(word))

    return processed


# -----------------------------
# MODULE 2: INDEXER
# -----------------------------

class Indexer:
    """
    Builds and stores an inverted index for a document collection.

    Attributes:
    ----------
    inverted_index : dict
        Maps terms to a dictionary of document IDs and term frequencies.
    doc_lengths : dict
        Stores the total number of terms in each document.
    N : int
        Total number of documents in the collection.
    """

    def __init__(self):
        self.inverted_index = defaultdict(dict)  # term -> {doc_id: freq}
        self.doc_lengths = {}                   # doc_id -> number of terms in document)
        self.N = 0                              # n -> total number of documents

    def build_index(self, documents):
        self.N = len(documents)

        for doc_id, text in documents.items():
            words = preprocess(text)
            term_freq = defaultdict(int)

            for word in words:
                term_freq[word] += 1

            self.doc_lengths[doc_id] = len(words)

            for term, freq in term_freq.items():
                self.inverted_index[term][doc_id] = freq

    def display_inverted_index(self, limit=20):
        """
        Displays the inverted index.

        Parameters:
        ----------
        limit : int (optional, default = 20)
            Number of terms from the inverted index to display.
            Set limit=None to display the full index.
        """

        print("\n----- Inverted Index -----")
        count = 0

        for term, postings in self.inverted_index.items():
            print(f"{term:15s} -> {postings}")
            count += 1

            if limit is not None and count >= limit:
                print("\n... (index truncated)")
                break


# -----------------------------
# MODULE 3: QUERY RETRIEVAL + TF-IDF RANKING
# -----------------------------

class SearchEngine:
    """
    Implements query processing, query retrieval
    Performs search using TF-IDF scoring.
    Returns only top 11 ranked documents.
    Also prints TF-IDF values for explanation.
    """

    def __init__(self, indexer):
        """
        Initializes the search engine using a built index.

        Parameters:
        ----------
        indexer : Indexer
            An Indexer object containing the inverted index and metadata.
        """
        self.index = indexer.inverted_index
        self.doc_lengths = indexer.doc_lengths
        self.N = indexer.N

    def search(self, query, explain_docs=7):
        """
        Searches for documents relevant to a user query.

        The scoring function is based on TF-IDF:
        - TF is normalized by document length
        - IDF uses log-based smoothing

        Parameters:
        ----------
        query : str
            The user query.
        explain_docs : int (optional, default = 7)
            number of top-ranked documents for which individual
            TF-IDF values of query terms are displayed.


        Returns:
        -------
        list[tuple]
            A list of (doc_id, score) tuples ranked by relevance.
        """

        query_terms = preprocess(query) # preprocess user query for system
        scores = defaultdict(float)
        tfidf_values = defaultdict(dict)

        for term in query_terms:
            if term in self.index:
                df = len(self.index[term])
                idf = math.log((self.N + 1) / (df + 1)) + 1

                for doc_id, tf in self.index[term].items():
                    tf_weight = tf / self.doc_lengths[doc_id]
                    tfidf = tf_weight * idf

                    scores[doc_id] += tfidf
                    tfidf_values[doc_id][term] = round(tfidf, 4)

        # Ranks and keeps only top 11 documents
        ranked_results = sorted(
            scores.items(),
            key=lambda x: x[1],
            reverse=True
        )[:11]

        # Display TF-IDF explanation
        print("\nTF-IDF values (for top 7 documents):")
        for doc_id, _ in ranked_results[:explain_docs]:
            print(f"\nDoc {doc_id}:")
            for term, value in tfidf_values[doc_id].items():
                print(f"  {term:15s} -> {value}")

        return ranked_results


# -----------------------------
# MODULE 4: DOCUMENT COLLECTION
# -----------------------------

documents = {
    1: "information retrieval focuses on indexing and ranking",
    2: "search engines rely on efficient indexing techniques",
    3: "tf idf improves document ranking accuracy",
    4: "information retrieval models evaluate relevance",
    5: "ranking algorithms determine document order",

    6: "machine learning models require training data",
    7: "supervised learning uses labeled datasets",
    8: "unsupervised learning finds hidden patterns",
    9: "features influence machine learning performance",
    10: "model evaluation measures accuracy",

    11: "data science combines statistics and programming",
    12: "python is popular in data science projects",
    13: "data analysis involves preprocessing techniques",
    14: "visualization helps interpret data trends",
    15: "datasets must be cleaned before analysis",

    16: "natural language processing handles text data",
    17: "tokenization splits text into words",
    18: "stemming reduces words to base forms",
    19: "nlp improves search query understanding",
    20: "text mining extracts useful information",

    21: "databases store structured information efficiently",
    22: "sql queries retrieve data from tables",
    23: "indexing speeds up database queries",
    24: "transactions ensure data consistency",
    25: "normalization avoids redundancy",

    26: "computer networks enable data communication",
    27: "tcp ip protocols support internet traffic",
    28: "routing algorithms forward packets",
    29: "network latency affects performance",
    30: "bandwidth limits throughput",

    31: "operating systems manage system resources",
    32: "process scheduling allocates cpu time",
    33: "memory management controls allocation",
    34: "threads support concurrency",
    35: "deadlocks degrade system performance",

    36: "software engineering follows development models",
    37: "testing improves software reliability",
    38: "debugging removes program errors",
    39: "design patterns improve maintainability",
    40: "documentation supports code understanding",

    41: "cyber security protects digital data",
    42: "encryption secures sensitive information",
    43: "authentication verifies identity",
    44: "firewalls prevent unauthorized access",
    45: "network security reduces threats",

    46: "cloud computing enables scalability",
    47: "virtualization optimizes hardware usage",
    48: "distributed systems share workloads",
    49: "cloud services offer flexibility",
    50: "fault tolerance improves system reliability"
}


# -----------------------------
# MODULE 5: MAIN PROGRAM
# -----------------------------

if __name__ == "__main__":
    indexer = Indexer()
    indexer.build_index(documents)

    print("Index built successfully!")
    indexer.display_inverted_index(limit=20)

    search_engine = SearchEngine(indexer)

    while True:
        query = input("Enter your query (or 'exit'): ")

        if query.lower() == "exit":
            break

        results = search_engine.search(query)

        if not results:
            print("No relevant documents found.\n")
            continue

        print("\nTop 11 Ranked Results:")
        for doc_id, score in results:
            print(f"Doc {doc_id} | Score: {score:.4f}")
            print(f"Text: {documents[doc_id]}\n")