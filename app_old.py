# ============================================================
# IMPORTS
# ============================================================

from flask import Flask, render_template, request, jsonify
import pickle
import numpy as np
import os
import re

from google import genai
from dotenv import load_dotenv


# ============================================================
# FLASK APPLICATION
# ============================================================

app = Flask(__name__)


# ============================================================
# GEMINI CONFIGURATION WITH FALLBACK
# ============================================================

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

PRIMARY_MODEL_NAME = "gemini-3.5-flash-lite"
FALLBACK_MODEL_NAME = "Rule-Based Assistant"

client = None
ACTIVE_MODEL_NAME = FALLBACK_MODEL_NAME
CHATBOT_MODEL_NAME = FALLBACK_MODEL_NAME

if api_key:
    try:
        client = genai.Client(api_key=api_key)

        # Verify Gemini API availability
        test_response = client.models.generate_content(
            model=PRIMARY_MODEL_NAME,
            contents="Reply with only the word OK."
        )

        if test_response and test_response.text:
            ACTIVE_MODEL_NAME = PRIMARY_MODEL_NAME
            CHATBOT_MODEL_NAME = PRIMARY_MODEL_NAME

            print("=" * 50)
            print("GEMINI CONFIGURED SUCCESSFULLY")
            print("ACTIVE MODEL:", ACTIVE_MODEL_NAME)
            print("=" * 50)

        else:
            client = None
            print("Gemini returned an empty response.")
            print("Switching to Rule-Based Assistant.")

    except Exception as e:
        client = None
        print("Gemini configuration failed:", e)
        print("Switching to Rule-Based Assistant.")

else:
    print("GEMINI_API_KEY not found.")
    print("Switching to Rule-Based Assistant.")


# ============================================================
# LOAD MACHINE LEARNING MODEL
# ============================================================

with open("disease_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("symptoms_list.pkl", "rb") as f:
    symptoms_list = pickle.load(f)


# ============================================================
# DISEASE PRECAUTIONS
# ============================================================

disease_precautions = {

    'Fungal infection': [
        'Bathe regularly',
        'Use anti-fungal shampoo',
        'Wear loose-fitting clothes'
    ],

    'Allergy': [
        'Avoid allergens',
        'Use air purifiers',
        'Consult an allergist'
    ],

    'GERD': [
        'Avoid spicy and fatty foods',
        'Do not lie down after eating',
        'Elevate head while sleeping'
    ],

    'Drug Reaction': [
        'Seek medical advice immediately',
        'Do not take another dose until advised by a clinician',
        'Seek emergency help for breathing difficulty or swelling'
    ],

    'Jaundice': [
        'Rest',
        'Stay hydrated',
        'Follow a healthy diet',
        'Avoid alcohol'
    ],

    'Malaria': [
        'Seek medical help',
        'Follow prescribed treatment',
        'Use mosquito nets'
    ],

    'Chicken pox': [
        'Keep skin clean',
        'Use calamine lotion if advised',
        'Avoid scratching'
    ],

    'Dengue': [
        'Rest and stay hydrated',
        'Seek medical advice',
        'Watch for warning signs'
    ],

    'Typhoid': [
        'Drink clean water',
        'Follow prescribed treatment',
        'Practice good hygiene'
    ],

    'hepatitis A': [
        'Practice good hygiene',
        'Rest and recover',
        'Follow medical advice'
    ],

    'Hepatitis B': [
        'Get vaccinated',
        'Practice safe sex',
        'Do not share needles'
    ],

    'Hepatitis C': [
        'Avoid sharing needles',
        'Seek medical treatment',
        'Get regular liver check-ups'
    ],

    'Hepatitis D': [
        'Get Hepatitis B vaccine',
        'Avoid risk factors',
        'Follow medical advice'
    ],

    'Hepatitis E': [
        'Drink safe water',
        'Cook food thoroughly',
        'Practice good hygiene'
    ],

    'Alcoholic hepatitis': [
        'Avoid alcohol',
        'Follow a nutritious diet',
        'Seek medical advice'
    ],

    'Tuberculosis': [
        'Take prescribed treatment',
        'Cover mouth when coughing',
        'Ensure good ventilation'
    ],

    'Common Cold': [
        'Rest',
        'Drink plenty of fluids',
        'Use appropriate over-the-counter remedies'
    ],

    'Pneumonia': [
        'Seek medical advice',
        'Follow prescribed treatment',
        'Rest and drink fluids'
    ],

    'Dimorphic hemmorhoids(piles)': [
        'Eat a high-fiber diet',
        'Drink plenty of water',
        'Avoid straining'
    ],

    'Heart attack': [
        'Call emergency services immediately',
        'Stop physical activity',
        'Follow emergency medical instructions'
    ],

    'Varicose veins': [
        'Elevate legs',
        'Wear compression stockings if advised',
        'Exercise regularly'
    ],

    'Hypothyroidism': [
        'Follow prescribed treatment',
        'Get regular blood tests',
        'Maintain a healthy diet'
    ],

    'Hyperthyroidism': [
        'Follow prescribed treatment',
        'Manage symptoms with medical guidance',
        'Get regular check-ups'
    ],

    'Hypoglycemia': [
        'Check blood sugar',
        'Follow your diabetes care plan',
        'Seek urgent help if unconscious or unable to swallow'
    ],

    'Osteoarthristis': [
        'Stay active',
        'Maintain a healthy weight',
        'Seek medical advice for pain management'
    ],

    'Arthritis': [
        'Engage in joint-friendly exercises',
        'Manage weight',
        'Use hot and cold therapy if helpful'
    ],

    '(vertigo) Paroymsal  Positional Vertigo': [
        'Seek medical assessment',
        'Avoid sudden head movements',
        'Sit down during dizzy spells'
    ],

    'Acne': [
        'Keep skin clean',
        'Use non-comedogenic products',
        'Consult a dermatologist'
    ],

    'Urinary tract infection': [
        'Drink plenty of water',
        'Seek medical advice',
        'Follow prescribed treatment'
    ],

    'Psoriasis': [
        'Moisturize skin regularly',
        'Avoid triggers',
        'Use prescribed treatments'
    ],

    'Impetigo': [
        'Keep sores clean and covered',
        'Follow prescribed treatment',
        'Wash hands frequently'
    ],
}


# ============================================================
# RULE-BASED FALLBACK ASSISTANT
# ============================================================

def fallback_response(user_msg):

    lowered = user_msg.lower()

    # Disease precautions
    for disease, precautions in disease_precautions.items():

        if disease.lower() in lowered:
            return (
                f"Precautions for {disease}: "
                + ", ".join(precautions[:5])
            )

    # Greetings
    if re.search(
        r"\b(hi|hello|hey|good morning|good evening)\b",
        lowered
    ):
        return (
            "Hello! I am your health assistant. "
            "How can I help you?"
        )

    # Thanks
    if re.search(
        r"\b(thanks|thank you|thx)\b",
        lowered
    ):
        return "You're welcome! Stay healthy."

    # Help
    if re.search(
        r"\b(help|what can you do|what do you do)\b",
        lowered
    ):
        return (
            "I can explain predicted conditions, provide basic "
            "precautions, and help you understand health-related information."
        )

    return (
        "I am currently using the Rule-Based Assistant because "
        "Gemini is unavailable. Please consult a qualified doctor "
        "for medical advice."
    )


# ============================================================
# GEMINI RESPONSE FUNCTION WITH RUNTIME FALLBACK
# ============================================================

def generate_gemini_response(prompt):

    global client
    global ACTIVE_MODEL_NAME
    global CHATBOT_MODEL_NAME

    if client is None:
        return None

    try:
        response = client.models.generate_content(
            model=PRIMARY_MODEL_NAME,
            contents=prompt
        )

        if response and response.text:
            return response.text

        raise ValueError("Gemini returned an empty response.")

    except Exception as e:

        print("Gemini API request failed:", e)

        # Disable Gemini after an API failure
        client = None

        ACTIVE_MODEL_NAME = FALLBACK_MODEL_NAME
        CHATBOT_MODEL_NAME = FALLBACK_MODEL_NAME

        print("Switching to Rule-Based Assistant.")

        return None


def generate_ai_response(prompt):

    response_text = generate_gemini_response(prompt)

    if response_text:
        return {
            "reply": response_text,
            "model": PRIMARY_MODEL_NAME
        }

    return {
        "reply": fallback_response(prompt),
        "model": FALLBACK_MODEL_NAME
    }


# ============================================================
# CALCULATE RISK LEVEL
# ============================================================

def calculate_risk_level(disease, symptoms):

    emergency_diseases = [
        'heart attack',
        'stroke',
        'drug reaction'
    ]

    high_risk_diseases = [
        'tuberculosis',
        'hepatitis',
        'pneumonia',
        'malaria',
        'dengue'
    ]

    moderate_risk_diseases = [
        'jaundice',
        'typhoid',
        'chicken pox'
    ]

    disease_lower = disease.lower()

    emergency_symptoms = [
        'chest_pain',
        'breathlessness',
        'altered_sensorium',
        'fast_heart_rate'
    ]

    has_emergency_symptoms = any(
        symptom in symptoms
        for symptom in emergency_symptoms
    )

    if (
        any(ed in disease_lower for ed in emergency_diseases)
        or has_emergency_symptoms
    ):
        return 'critical'

    elif any(
        hrd in disease_lower
        for hrd in high_risk_diseases
    ):
        return 'high'

    elif any(
        mrd in disease_lower
        for mrd in moderate_risk_diseases
    ):
        return 'moderate'

    else:
        return 'low'


# ============================================================
# HOME PAGE
# ============================================================

@app.route('/')
def home():

    formatted_symptoms = [
        s.replace('_', ' ').title()
        for s in symptoms_list
    ]

    symptom_options = zip(
        symptoms_list,
        formatted_symptoms
    )

    return render_template(
        'index.html',
        symptoms=symptom_options,
        chat_model=ACTIVE_MODEL_NAME
    )


# ============================================================
# DISEASE PREDICTION
# ============================================================

@app.route('/predict', methods=['POST'])
def predict():

    global ACTIVE_MODEL_NAME
    global CHATBOT_MODEL_NAME

    selected_symptoms = request.form.getlist('symptoms')

    if not selected_symptoms:
        return jsonify({
            'error': 'Please select at least one symptom.'
        }), 400

    input_vector = np.zeros(len(symptoms_list))

    for symptom in selected_symptoms:

        if symptom in symptoms_list:
            input_vector[symptoms_list.index(symptom)] = 1

    # ML prediction
    prediction = model.predict([input_vector])[0]

    probabilities = model.predict_proba([input_vector])[0]

    disease_classes = model.classes_

    top_indices = np.argsort(probabilities)[-3:][::-1]

    top_predictions = []

    for idx in top_indices:

        disease = disease_classes[idx]

        probability = probabilities[idx] * 100

        if probability > 5:
            top_predictions.append({
                'disease': disease,
                'probability': round(probability, 1)
            })

    main_prediction = prediction

    main_probability = round(
        probabilities[
            list(disease_classes).index(prediction)
        ] * 100,
        1
    )

    precautions = disease_precautions.get(
        main_prediction,
        ['Consult a doctor for advice.']
    )

    # ========================================================
    # GEMINI DESCRIPTION WITH FALLBACK
    # ========================================================

    symptoms_text = ", ".join([
        s.replace('_', ' ')
        for s in selected_symptoms
    ])

    prompt = f"""
    Based on these reported symptoms: {symptoms_text}

    The machine learning model predicted:
    {main_prediction}

    Model confidence: {main_probability}%

    Provide:
    1. A brief patient-friendly explanation.
    2. What type of specialist may be consulted.
    3. General urgency guidance.
    4. One important warning sign.

    Important:
    - Do not claim this is a confirmed diagnosis.
    - Explain that ML predictions are not medical diagnoses.
    - Recommend professional medical assessment.
    - Do not prescribe medicines or dosages.
    - For possible emergency symptoms, advise immediate emergency care.

    Keep the response clear and concise.
    """

    description = generate_gemini_response(prompt)

    if description:

        prediction_model = PRIMARY_MODEL_NAME

    else:

        prediction_model = FALLBACK_MODEL_NAME

        description = (
            f"The machine learning model predicted "
            f"{main_prediction} with {main_probability}% confidence. "
            "This is only a preliminary prediction, not a confirmed "
            "diagnosis. Please consult a qualified healthcare "
            "professional for proper evaluation."
        )

    # Risk calculation
    risk_level = calculate_risk_level(
        main_prediction,
        selected_symptoms
    )

    return jsonify({

        'disease': main_prediction,

        'confidence': main_probability,

        'alternative_predictions': (
            top_predictions[1:]
            if len(top_predictions) > 1
            else []
        ),

        'precautions': precautions,

        'description': description,

        'risk_level': risk_level,

        'selected_symptoms': [
            s.replace('_', ' ').title()
            for s in selected_symptoms
        ],

        'model': prediction_model

    })


# ============================================================
# CHAT ROUTE - RULE-BASED ASSISTANT
# ============================================================

@app.route('/chat', methods=['POST'])
def chat():

    data = request.get_json(silent=True)

    if not data or 'message' not in data:
        return jsonify({
            'error': 'Missing message in request body.'
        }), 400

    user_msg = data.get('message', '').strip()

    if not user_msg:
        return jsonify({
            'reply': 'Please type a message.',
            'model': FALLBACK_MODEL_NAME
        })

    return jsonify({

        'reply': fallback_response(user_msg),

        'model': FALLBACK_MODEL_NAME

    })


# ============================================================
# CHAT2 ROUTE - GEMINI + AUTOMATIC FALLBACK
# ============================================================

@app.route('/chat2', methods=['POST'])
def chat2():

    data = request.get_json(silent=True)

    if not data or 'message' not in data:
        return jsonify({
            'error': 'Missing message in request body.'
        }), 400

    user_msg = data.get('message', '').strip()

    if not user_msg:
        return jsonify({
            'reply': 'Please type a message.',
            'model': ACTIVE_MODEL_NAME
        })

    prompt = f"""
    You are a friendly health and general assistant.

    Provide clear, helpful and medically responsible responses.

    Important:
    - Do not claim to diagnose diseases.
    - Do not replace professional medical advice.
    - Do not prescribe medicines or dosages.
    - Recommend emergency care when symptoms suggest an emergency.

    User: {user_msg}
    """

    result = generate_ai_response(prompt)

    return jsonify({

        'reply': result['reply'],

        'model': result['model']

    })


# ============================================================
# MODEL STATUS ROUTE
# ============================================================

@app.route('/model-status', methods=['GET'])
def model_status():

    return jsonify({

        'active_model': ACTIVE_MODEL_NAME,

        'primary_model': PRIMARY_MODEL_NAME,

        'fallback_model': FALLBACK_MODEL_NAME,

        'gemini_available': client is not None

    })


# ============================================================
# RUN APPLICATION
# ============================================================

if __name__ == '__main__':

    app.run(
        debug=True,
        host='127.0.0.1',
        port=5000
    )