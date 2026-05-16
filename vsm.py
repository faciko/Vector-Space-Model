import sys
import os
import math
import string
from collections import Counter

# ========== NLTK Setup dengan Auto-Download ==========
try:
    import nltk
    from nltk.tokenize import word_tokenize
    from nltk.corpus import stopwords
    from nltk.stem import PorterStemmer
except ImportError:
    print("NLTK belum terinstal. Jalankan: pip install nltk")
    sys.exit(1)

# Download resource NLTK jika belum ada
def download_nltk_resources():
    resources = ['punkt', 'punkt_tab', 'stopwords']
    for res in resources:
        try:
            nltk.data.find(f'tokenizers/{res}')
        except LookupError:
            print(f"Mengunduh resource NLTK: {res}...")
            nltk.download(res, quiet=True)

download_nltk_resources()

# ========== Fungsi Preprocessing ==========
def preprocess(text):
    """
    Tokenisasi, case folding, hapus punctuation & stopwords, stemming.
    """
    if not text or not isinstance(text, str):
        return []
    # Case folding
    text = text.lower()
    # Tokenisasi
    try:
        tokens = word_tokenize(text)
    except LookupError:
        # Fallback jika punkt masih error
        tokens = text.split()
    # Hanya huruf (hapus angka & tanda baca)
    tokens = [t for t in tokens if t.isalpha()]
    # Hapus stopwords
    stop_words = set(stopwords.words('english'))
    tokens = [t for t in tokens if t not in stop_words]
    # Stemming
    stemmer = PorterStemmer()
    tokens = [stemmer.stem(t) for t in tokens]
    return tokens

# ========== Fungsi Bantuan ==========
def read_file_lines(filename):
    """Membaca file dan mengembalikan list baris (strip newline)."""
    if not os.path.exists(filename):
        print(f"Error: File {filename} tidak ditemukan.")
        return []
    with open(filename, 'r', encoding='utf-8') as f:
        return [line.strip() for line in f if line.strip()]

def read_document(filepath):
    """Membaca isi file teks."""
    if not os.path.exists(filepath):
        return None
    with open(filepath, 'r', encoding='utf-8') as f:
        return f.read()

# ========== TF-IDF dan Cosine Similarity ==========
def compute_tfidf_vectors(documents_terms, idf_dict):
    """
    Menghitung vektor TF-IDF untuk setiap dokumen.
    Returns: doc_vectors (list of dict), doc_norms (list of float)
    """
    doc_vectors = []
    doc_norms = []
    for terms in documents_terms:
        tf = Counter(terms)
        vec = {}
        norm_sq = 0.0
        for term, count in tf.items():
            if term in idf_dict:
                tfidf = count * idf_dict[term]
                vec[term] = tfidf
                norm_sq += tfidf * tfidf
        doc_vectors.append(vec)
        doc_norms.append(math.sqrt(norm_sq) if norm_sq > 0 else 0.0)
    return doc_vectors, doc_norms

def build_inverted_index(doc_vectors, doc_filenames):
    """Membangun inverted index."""
    inverted = {}
    for idx, vec in enumerate(doc_vectors):
        for term, weight in vec.items():
            if term not in inverted:
                inverted[term] = []
            inverted[term].append((idx + 1, weight))  # nomor dokumen mulai 1
    return inverted

def save_index_file(inverted, filename="index.txt"):
    with open(filename, 'w', encoding='utf-8') as f:
        for term in sorted(inverted.keys()):
            entries = " ".join([f"{doc},{weight:.4f}" for doc, weight in inverted[term]])
            f.write(f"{term}: {entries}\n")

def save_weights_file(doc_vectors, doc_filenames, filename="weights.txt"):
    with open(filename, 'w', encoding='utf-8') as f:
        for idx, vec in enumerate(doc_vectors):
            doc_name = doc_filenames[idx]
            terms_sorted = sorted(vec.items())
            term_str = " ".join([f"{term}, {weight:.4f}" for term, weight in terms_sorted])
            f.write(f"{doc_name}: {term_str}\n")

def process_query(query_text, idf_dict, doc_vectors, doc_norms, doc_filenames):
    """Memproses query, hitung cosine similarity, return ranking."""
    query_terms = preprocess(query_text)
    if not query_terms:
        return []
    tf_query = Counter(query_terms)
    query_vec = {}
    norm_sq = 0.0
    for term, count in tf_query.items():
        if term in idf_dict:
            tfidf = count * idf_dict[term]
            query_vec[term] = tfidf
            norm_sq += tfidf * tfidf
    norm_query = math.sqrt(norm_sq) if norm_sq > 0 else 0.0

    similarities = []
    for idx, vec in enumerate(doc_vectors):
        dot = 0.0
        for term, qval in query_vec.items():
            if term in vec:
                dot += vec[term] * qval
        if doc_norms[idx] > 0 and norm_query > 0:
            sim = dot / (doc_norms[idx] * norm_query)
        else:
            sim = 0.0
        similarities.append((idx, sim))

    # Filter similarity > 0.001
    filtered = [(doc_filenames[idx], sim) for idx, sim in similarities if sim > 0.001]
    filtered.sort(key=lambda x: x[1], reverse=True)
    return filtered

def save_response_file(results, filename="response.txt"):
    with open(filename, 'w', encoding='utf-8') as f:
        f.write(f"{len(results)}\n")
        for doc_name, sim in results:
            f.write(f"{doc_name} {sim:.4f}\n")

# ========== Main Program ==========
def main():
    if len(sys.argv) != 3:
        print("Usage: python vsm.py base.txt query.txt")
        sys.exit(1)

    base_file = sys.argv[1]
    query_file = sys.argv[2]

    # Baca daftar dokumen dari base.txt
    doc_filenames = read_file_lines(base_file)
    if not doc_filenames:
        print(f"Error: {base_file} kosong atau tidak ditemukan.")
        sys.exit(1)

    # Baca dan preprocess setiap dokumen (skip jika file tidak ada)
    documents_terms = []
    valid_doc_filenames = []
    for fname in doc_filenames:
        content = read_document(fname)
        if content is None:
            print(f"Warning: Dokumen {fname} tidak ditemukan, dilewati.")
            continue
        terms = preprocess(content)
        if terms:
            documents_terms.append(terms)
            valid_doc_filenames.append(fname)
        else:
            print(f"Warning: Dokumen {fname} kosong setelah preprocessing, dilewati.")

    if len(documents_terms) == 0:
        print("Error: Tidak ada dokumen valid yang bisa diproses.")
        sys.exit(1)

    N = len(documents_terms)
    print(f"Memproses {N} dokumen...")

    # Hitung DF (document frequency)
    df = {}
    for terms in documents_terms:
        unique_terms = set(terms)
        for term in unique_terms:
            df[term] = df.get(term, 0) + 1

    # Hitung IDF
    idf = {}
    for term, doc_count in df.items():
        idf[term] = math.log(N / doc_count)

    # Hitung vektor TF-IDF
    doc_vectors, doc_norms = compute_tfidf_vectors(documents_terms, idf)

    # Simpan inverted index dan weights
    inverted = build_inverted_index(doc_vectors, valid_doc_filenames)
    save_index_file(inverted, "index.txt")
    save_weights_file(doc_vectors, valid_doc_filenames, "weights.txt")
    print("File index.txt dan weights.txt telah dibuat.")

    # Baca query
    if not os.path.exists(query_file):
        print(f"Error: File query {query_file} tidak ditemukan.")
        sys.exit(1)
    with open(query_file, 'r', encoding='utf-8') as f:
        query_text = f.read().strip()
    if not query_text:
        print("Error: Query kosong.")
        sys.exit(1)

    # Proses query
    results = process_query(query_text, idf, doc_vectors, doc_norms, valid_doc_filenames)
    save_response_file(results, "response.txt")
    print(f"File response.txt telah dibuat. Jumlah dokumen relevan: {len(results)}")

if __name__ == "__main__":
    main()