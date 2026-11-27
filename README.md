### EX6 Information Retrieval Using Vector Space Model in Python
### AIM: To implement Information Retrieval Using Vector Space Model in Python.
### Description: 
<div align = "justify">
Implementing Information Retrieval using the Vector Space Model in Python involves several steps, including preprocessing text data, constructing a term-document matrix, 
calculating TF-IDF scores, and performing similarity calculations between queries and documents. Below is a basic example using Python and libraries like nltk and 
sklearn to demonstrate Information Retrieval using the Vector Space Model.

### Procedure:
1. Define sample documents.
2. Preprocess text data by tokenizing, removing stopwords, and punctuation.
3. Construct a TF-IDF matrix using TfidfVectorizer from sklearn.
4. Define a search function that calculates cosine similarity between a query and documents based on the TF-IDF matrix.
5. Execute a sample query and display the search results along with similarity scores.

### Program:
```
import string
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('stopwords')

# Step 1: Sample documents
documents = [
    "Python is a popular programming language",
    "Information retrieval deals with finding relevant information",
    "The vector space model represents documents as vectors",
    "Boolean models are used in information retrieval",
    "Python is used for data science and machine learning"
]

# Step 2: Preprocessing (tokenize, lowercase, remove stopwords and punctuation)
stop_words = set(stopwords.words('english'))

def preprocess(text):
    tokens = word_tokenize(text.lower())
    tokens = [t for t in tokens if t not in stop_words and t not in string.punctuation]
    return " ".join(tokens)

processed_docs = [preprocess(d) for d in documents]
print("Preprocessed documents:")
for i, d in enumerate(processed_docs, 1):
    print(f"Doc {i}: {d}")

# Step 3: TF-IDF matrix
vectorizer = TfidfVectorizer()
tfidf_matrix = vectorizer.fit_transform(processed_docs)
print("\nTerms:", list(vectorizer.get_feature_names_out()))
print("TF-IDF matrix shape:", tfidf_matrix.shape)

# Step 4: Search function using cosine similarity
def search(query, top_n=3):
    q = preprocess(query)
    q_vec = vectorizer.transform([q])
    scores = cosine_similarity(q_vec, tfidf_matrix).flatten()
    ranked = scores.argsort()[::-1][:top_n]
    return [(i, scores[i]) for i in ranked]

# Step 5: Run a sample query
query = "information retrieval model"
print("\nQuery:", query)
print("Search results:")
for i, score in search(query):
    print(f"Doc {i + 1} (score = {score:.4f}): {documents[i]}")
```
### Output:
<img width="891" height="564" alt="image" src="https://github.com/user-attachments/assets/34f04a09-f867-43ee-a370-f42b62a3c9d9" />

### Result:
Hence the program has been executed, and all the outputs have been verified successfully.
