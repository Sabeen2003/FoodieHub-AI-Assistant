
import gradio as gr
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Business information and FAQ database
faq_data = [
    {"question": "What is your restaurant name?", "answer": "Our restaurant name is FoodieHub Restaurant."},
    {"question": "Where is your restaurant located?", "answer": "We are located at 25 Main Street, Hyderabad, Pakistan."},
    {"question": "What are your opening hours?", "answer": "We are open every day from 10:00 AM to 11:00 PM."},
    {"question": "What food do you serve?", "answer": "We offer burgers, pizza, sandwiches, pasta, fries, and drinks."},
    {"question": "Do you provide home delivery?", "answer": "Yes, we provide home delivery within Hyderabad."},
    {"question": "How can I order food?", "answer": "Online ordering is not connected in this demo. Please contact the restaurant for ordering details."},
    {"question": "How can I book a table?", "answer": "Online table booking is not connected in this demo. Please contact the restaurant for reservation details."},
    {"question": "What payment methods do you accept?", "answer": "We accept cash and online bank transfers."},
    {"question": "How much does a burger cost?", "answer": "Our sample burger price is Rs. 450."},
    {"question": "What is the price of pizza?", "answer": "Our sample medium pizza price is Rs. 1,200."},
    {"question": "How much does pasta cost?", "answer": "Our sample pasta price is Rs. 650."},
    {"question": "Do you have sandwiches?", "answer": "Yes, sandwiches are available at a sample price of Rs. 350."},
    {"question": "Do you have vegetarian food?", "answer": "Yes, we offer vegetarian pizza and sandwiches."},
    {"question": "What drinks are available?", "answer": "We offer soft drinks and other beverages."},
    {"question": "How can I cancel my order?", "answer": "Please contact our support team as soon as possible to request an order cancellation."},
    {"question": "Do you offer takeaway?", "answer": "Yes, you can collect your food directly from the restaurant."},
    {"question": "Are you open on Sunday?", "answer": "Yes, we are open on Sunday from 10:00 AM to 11:00 PM."},
    {"question": "Do you accept online payments?", "answer": "Yes, we accept online bank transfers."},
    {"question": "How can I contact the restaurant?", "answer": "A phone number is not provided in this demo. Please contact the restaurant through its customer support channel."},
    {"question": "Do you provide catering services?", "answer": "We currently do not have confirmed information about catering services. Please contact our support team."},
    {"question": "Who is the owner of FoodieHub Restaurant?", "answer": "The owner of FoodieHub Restaurant is Sabeen Akhtar."}
]

# Alternative ways customers may ask questions
question_variations = {
    0: ["What is your business name?"],
    1: ["Where are you?", "What is your address?", "Where can I find you?"],
    2: ["When do you open?", "What time do you open?", "Tell me your restaurant timings", "What are your timings?"],
    3: ["What is on your menu?", "What dishes do you serve?"],
    4: ["Do you deliver?", "Can you deliver food to my home?", "Is food delivered to homes?", "Is home delivery available?"],
    5: ["How do I order food?", "Can I order online?", "Is online ordering available?"],
    6: ["Can I reserve a table?", "How do I make a reservation?"],
    7: ["How can I pay?", "Do you accept cash?", "Can I pay in cash?", "Which payment options are available?"],
    8: ["How much is a burger?", "What does a burger cost?"],
    9: ["How much is a pizza?", "What does pizza cost?"],
    10: ["What is the cost of pasta?", "How much is pasta?"],
    11: ["Are sandwiches available?", "Can I order a sandwich?"],
    12: ["Do you have vegetarian options?", "Is vegetarian food available?"],
    13: ["Do you sell beverages?", "What drinks can I get?"],
    14: ["How do I cancel my order?"],
    15: ["Can I collect my food?", "Do you offer food pickup?"],
    16: ["Do you work on Sundays?"],
    17: ["Can I pay through bank transfer?", "Do you accept bank payments?"],
    18: ["What is your contact information?", "How do I reach you?"],
    19: ["Do you offer catering?", "Can you arrange catering?", "Do you provide catering services?"],
    20: ["Who owns FoodieHub?", "Who is the restaurant owner?", "Who founded FoodieHub Restaurant?"]
}

# Prepare training questions
training_questions = []
faq_indexes = []

for index, faq in enumerate(faq_data):
    examples = [faq["question"]] + question_variations.get(index, [])

    for example in examples:
        training_questions.append(example)
        faq_indexes.append(index)

# Train the text-matching model
vectorizer = TfidfVectorizer(
    lowercase=True,
    stop_words="english",
    ngram_range=(1, 2)
)

faq_vectors = vectorizer.fit_transform(training_questions)

# Find the most relevant FAQ answer
def get_answer(user_question):
    user_vector = vectorizer.transform([user_question])
    similarities = cosine_similarity(user_vector, faq_vectors)[0]

    best_match_index = similarities.argmax()
    best_score = similarities[best_match_index]

    if best_score < 0.40:
        return "Sorry, I don't have that information. Please contact our support team."

    selected_faq_index = faq_indexes[best_match_index]
    return faq_data[selected_faq_index]["answer"]

# Chatbot response function
def chatbot_response(message, history):
    return get_answer(message)

# Create the Gradio interface
demo = gr.ChatInterface(
    fn=chatbot_response,
    title="FoodieHub AI Assistant",
    description="Ask me about our menu, prices, opening hours, delivery and more.",
    examples=[
        "Where are you located?",
        "When do you open?",
        "How much does a burger cost?",
        "Do you provide home delivery?",
        "Who is the owner?"
    ]
)

if __name__ == "__main__":
    demo.launch(share=True)
