import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
import string

nltk.download('punkt')
nltk.download('stopwords')

# Personal Data_FAQs 
faqs = {
    "What is your name?": "My name is Eman Gohar 💖",
    "Who created you?": "I was created by Eman Gohar herself!",
    "Where are you from?": "I’m from Karak, Pakistan 🌸",
    "What are you studying?": "I’m pursuing BS Computer Science and currently in my 5th semester 🎓",
    "Which university do you attend?": "Khushal Khan Khattak University, Karak 🏫",
    "Why did you choose Computer Science?": "I was always very interested in technology, that’s why I chose this field 💻",
    "What are your favorite areas in CS?": "Artificial Intelligence (AI) and Machine Learning (ML) 🤖",
    "What projects have you completed?": "Some of my projects include a Personal Chatboard, Weather Forecast App, Student Skills Recommendation System, and a GUI Calculator using Tkinter 💡",
    "Which programming languages do you know?": "I know C++ and Python 🐍",
    "What are your future goals?": "I’m exploring AI and ML to find the perfect path for my career 🚀",
    "How do you balance study and life?": "I mostly focus my time on studying and learning new skills 📚",
    "What keeps you motivated?": "Problem-solving — I love finding smart solutions using technology 💭",
    "What are your achievements?": "I feel proud every time I complete a project and see my ideas come to life 🌟",
    "What is your dream job?": "I want to become a Machine Learning Researcher and contribute to innovative AI solutions 🔬",
    "What advice would you give to students?": "The best field for both males and females today is Computer Science. The future belongs to AI, so we should focus on it for our careers 💼"
}
# Text Preprocessing 
def preprocess(text):
    text = text.lower()
    tokens = word_tokenize(text)
    tokens = [word for word in tokens if word not in stopwords.words('english') and word not in string.punctuation]
    return ' '.join(tokens)

#TF-IDF Similarity
faq_questions = list(faqs.keys())
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(faq_questions)

def get_answer(user_input):
    user_vec = vectorizer.transform([preprocess(user_input)])
    similarity = cosine_similarity(user_vec, X)
    index = similarity.argmax()
    return faqs[faq_questions[index]]

#Streamlit Chat UI 
st.set_page_config(page_title="FAQs | Eman Gohar Chatbot", page_icon="🤖", layout="centered")

st.title("🤖 FAQs — Eman Gohar Chatbot")
st.write("A professional AI-powered chatbot developed by Eman Gohar for answering personal and general FAQs using Natural Language Processing (NLP). 💻✨")
#Chat Memory
if "messages" not in st.session_state:
    st.session_state.messages = []

#Display Chat History 
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Chat Input
if prompt := st.chat_input("Type your question here..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    response = get_answer(prompt)
    st.session_state.messages.append({"role": "assistant", "content": response})
    with st.chat_message("assistant"):
        st.markdown(response)