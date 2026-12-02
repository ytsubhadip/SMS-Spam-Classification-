import streamlit as st
import joblib
import re
import nltk

from nltk.corpus import stopwords, wordnet
from nltk.stem import WordNetLemmatizer
from nltk import pos_tag

# Download required NLTK resources
nltk.download("stopwords", quiet=True)
nltk.download("wordnet", quiet=True)
nltk.download("omw-1.4", quiet=True)
nltk.download("averaged_perceptron_tagger_eng", quiet=True)

# Load the trained model and vectorizer
model = joblib.load("spam_model.pkl")
tfidf = joblib.load("tfidf_vectorizer.pkl")

lemmatizer = WordNetLemmatizer()

stop_words = set(stopwords.words("english"))
stop_words -= {"no", "nor", "not"}


# Convert NLTK POS tags to WordNet POS tags
def get_wordnet_pos(tag):
    if tag.startswith("J"):
        return wordnet.ADJ
    elif tag.startswith("V"):
        return wordnet.VERB
    elif tag.startswith("N"):
        return wordnet.NOUN
    elif tag.startswith("R"):
        return wordnet.ADV
    else:
        return wordnet.NOUN


# Text preprocessing
def preprocess_text(text):
    text = text.lower()

    text = re.sub(r"[^a-z\s]", " ", text)

    tokens = text.split()

    tokens = [
        word for word in tokens
        if word not in stop_words
    ]

    tagged_words = pos_tag(tokens)

    lemmas = [
        lemmatizer.lemmatize(
            word, get_wordnet_pos(tag)
        )
        for word, tag in tagged_words
    ]

    return " ".join(lemmas)


# Streamlit interface
st.set_page_config(
    page_title="SMS Spam Detector",
    page_icon="📩",
    layout="centered"
)

st.title("📩 SMS Spam Detection System")

st.write(
    "Enter an SMS message to check whether "
    "it is spam or legitimate."
)

message = st.text_area(
    "Enter your SMS message:",
    placeholder="Example: Congratulations! You won a free prize."
)

if st.button("Check Message"):
    if not message.strip():
        st.warning("Please enter an SMS message.")
    else:
        processed_message = preprocess_text(message)

        if not processed_message:
            st.warning(
                "Please enter a message containing "
                "meaningful text."
            )
        else:
            message_tfidf = tfidf.transform(
                [processed_message]
            )

            prediction = model.predict(
                message_tfidf
            )[0]

            if prediction == "spam":
                st.error("🚨 This message is SPAM!")
            else:
                st.success(
                    "✅ This message is legitimate."
                )

            # Show model confidence
            probabilities = model.predict_proba(
                message_tfidf
            )[0]

            classes = list(model.classes_)
            spam_index = classes.index("spam")

            spam_probability = probabilities[spam_index]

            st.write(
                f"Spam probability: "
                f"{spam_probability:.2%}"
            )