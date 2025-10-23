
!pip install gradio SpeechRecognition datasets scikit-learn --quiet

import gradio as gr
import speech_recognition as sr
from datasets import load_dataset
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression


print("📂 Loading dataset...")
dataset = load_dataset("karenwky/pet-health-symptoms-dataset")
df = dataset['train'].to_pandas()


X_train, X_test, y_train, y_test = train_test_split(
    df['text'], df['condition'], test_size=0.2, random_state=42
)


vectorizer = TfidfVectorizer(stop_words='english', max_features=5000)
X_train_vec = vectorizer.fit_transform(X_train)

model = LogisticRegression(max_iter=1000)
model.fit(X_train_vec, y_train)
print("✅ Model trained successfully!")


def recognize_and_predict(audio):
    try:
        recognizer = sr.Recognizer()
        with sr.AudioFile(audio) as source:
            audio_data = recognizer.record(source)
        text = recognizer.recognize_google(audio_data)

        pred = model.predict(vectorizer.transform([text]))[0]

        return f"🗣️ Recognized Text: {text}\n\n💡 Predicted Condition: {pred}"

    except sr.UnknownValueError:
        return "❌ Could not understand the audio."
    except Exception as e:
        return f"⚠️ Error: {str(e)}"


demo = gr.Interface(
    fn=recognize_and_predict,
    inputs=gr.Audio(type="filepath", label="🎙️ Speak your symptoms"),
    outputs="text",
    title="🐶 Pet Symptom Voice Analyzer",
    description="Speak your pet's symptoms. The system will recognize your voice and predict the possible condition.",
    allow_flagging="never"
)


demo.launch(share=True)
