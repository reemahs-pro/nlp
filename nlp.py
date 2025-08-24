import nltk, re, heapq
from nltk.corpus import stopwords

# Download once, comment out after first run
nltk.download('punkt')
nltk.download('stopwords')

text = """Artificial Intelligence is transforming industries worldwide.
It is being applied in healthcare for faster diagnosis, in finance for fraud detection,
and in education for personalized learning. With rapid progress,
AI continues to shape the future of technology and society."""

# Preprocess & tokenize
sentences = nltk.sent_tokenize(re.sub(r'\s+', ' ', text))
stop_words = set(stopwords.words('english'))

# Word frequency
freq = {}
for word in nltk.word_tokenize(text.lower()):
    if word.isalnum() and word not in stop_words:
        freq[word] = freq.get(word, 0) + 1
max_freq = max(freq.values())
freq = {w: f/max_freq for w, f in freq.items()}

# Sentence scoring
scores = {}
for sent in sentences:
    for word in nltk.word_tokenize(sent.lower()):
        if word in freq:
            scores[sent] = scores.get(sent, 0) + freq[word]

# Summary (top 3 sentences)
summary = ' '.join(heapq.nlargest(3, scores, key=scores.get))

print("Original Text:\n", text)
print("\n--- Summary ---\n", summary)
