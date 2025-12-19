import pickle

# Load model and vectorizer
with open("fake_news_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("tfidf_vectorizer.pkl", "rb") as f:
    tfidf = pickle.load(f)

# Function to predict
def predict_news(title, text):
    content = title + " " + text
    content_tfidf = tfidf.transform([content])
    prediction = model.predict(content_tfidf)[0]
    return "Real News ✅" if prediction == 1 else "Fake News ❌"

# ----------- USER INPUT ----------------
user_title = input("Enter the news title: ")
user_text = input("Enter the news content: ")

print("\nPrediction Result:")
print(predict_news(user_title, user_text))
