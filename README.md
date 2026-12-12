
# FoodieHub AI FAQ Assistant

## Project Overview
FoodieHub AI FAQ Assistant is a simple NLP-based chatbot designed to answer customer questions about a sample restaurant.

## Features
- Answers frequently asked questions.
- Recognizes different ways of asking the same question.
- Provides information about menu items and sample prices.
- Answers questions about delivery, payments and opening hours.
- Handles unknown questions politely.
- Includes an interactive Gradio chat interface.

## Technologies Used
- Python
- Scikit-learn
- TF-IDF Vectorization
- Cosine Similarity
- Gradio
- Google Colab

## How It Works
The system uses TF-IDF to convert questions into numerical vectors.
Cosine similarity compares a customer's question with stored FAQ questions.
The most similar FAQ answer is returned if the similarity score meets the minimum threshold.
Otherwise, the chatbot provides a polite unknown-information response.

## How to Run

1. Install the required packages:

   pip install -r requirements.txt

2. Run the application:

   python app.py

3. Open the local Gradio link in your browser.

## Unknown Question Handling
If the chatbot cannot find a sufficiently similar FAQ, it responds politely that the information is unavailable and suggests contacting customer support.

## Sample Business
FoodieHub Restaurant is a fictional business created for this demonstration. All business details and prices are sample information.

## Project Limitation
This chatbot retrieves answers from a predefined FAQ database. It does not generate new answers using a large language model.
