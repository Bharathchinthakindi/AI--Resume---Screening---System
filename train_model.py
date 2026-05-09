import pandas as pd
import pickle

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# loading dataset
df = pd.read_csv("dataset.csv")

# input and output
X = df["resume"]
y = df["category"]

# splitting
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# pipeline
pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(stop_words="english")),
    ("model", LogisticRegression())
])

# training
pipeline.fit(X_train, y_train)

# prediction
predictions = pipeline.predict(X_test)

# accuracy
accuracy = accuracy_score(y_test, predictions)

print("Accuracy:", accuracy)

# saving model
pickle.dump(pipeline, open("model.pkl", "wb"))

print("Model saved")