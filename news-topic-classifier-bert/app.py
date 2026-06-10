import streamlit as st
from src.predict import predict_news

st.set_page_config(
    page_title="News Topic Classifier",
    page_icon="📰",
    layout="centered"
)

st.title(
    "📰 News Topic Classifier Using BERT"
)

st.write(
    "Enter a news headline and classify it."
)

headline = st.text_area(
    "News Headline"
)

if st.button("Predict"):

    if headline:

        category, confidence = predict_news(
            headline
        )

        st.success(
            f"Predicted Category: {category}"
        )

        st.progress(
            float(confidence)
        )

        st.write(
            f"Confidence: {confidence:.2%}"
        )

    else:

        st.warning(
            "Please enter a headline."
        )