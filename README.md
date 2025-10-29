# Install dependencies
# !pip install scikit-learn
from sklearn.feature_extraction.text import TfidfVectorizer
import numpy as np
# Example text
Text = "I love ice creams. They are delicious and come in many flavors."
# Initialize TF-IDF Vectorizer
vectorizer = TfidfVectorizer(stop_words='english')
# Fit and transform the text
tfidf_matrix = vectorizer.fit_transform([text])
# Get feature names (words)
feature_names = vectorizer.get_feature_names_out()
# Get TF-IDF scores
scores = tfidf_matrix.toarray()[0]
# Combine words with their scores
word_scores = list(zip(feature_names, scores))
# Sort by score descending
sorted_words = sorted(word_scores, key=lambda x: x[1], reverse=True)
# Extract top 5 keywords
top_keywords = [word for word, score in sorted_words[:5]]
print("Top Keywords (TF-IDF):")
print(top_keywords)
