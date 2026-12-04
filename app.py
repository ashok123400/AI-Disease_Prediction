# Import Flask for the website and other tools
from flask import Flask, render_template, request, jsonify
import pickle
import numpy as np
import os
try:
    import google.generativeai as genai
except Exception:
    genai = None
import re
from flask import abort

# --- Configure the Gemini API ---
api_key = os.getenv("GEMINI_API_KEY")

try:
    if not api_key:
        raise ValueError("GEMINI_API_KEY environment variable is not set")

    genai.configure(api_key=api_key)

    CHATBOT_MODEL_NAME = "gemini-3.6-flash"
    gemini_model = genai.GenerativeModel(CHATBOT_MODEL_NAME)

    print(f"Gemini API configured successfully! Using chatbot model: {CHATBOT_MODEL_NAME}")

except Exception as e:
    print(f"Error configuring Gemini API: {e}")
    gemini_model = None
    CHATBOT_MODEL_NAME = "rule-based fallback"
# Create the web application
app = Flask(__name__)

# --- Load the "Brain" and other saved files ---
model = pickle.load(open('disease_model.pkl', 'rb'))
symptoms_list = pickle.load(open('symptoms_list.pkl', 'rb'))

# --- Define a dictionary for precautions (the cures) ---
disease_precautions = {
    'Fungal infection': ['Bathe regularly', 'Use anti-fungal shampoo', 'Wear loose-fitting clothes'],
    'Allergy': ['Avoid allergens', 'Use air purifiers', 'Consult an allergist'],
    'GERD': ['Avoid spicy and fatty foods', 'Do not lie down after eating', 'Elevate head while sleeping'],
    'Drug Reaction': ['Stop taking the suspected drug', 'Consult your doctor immediately', 'Take antihistamines'],
    'Jaundice': ['Rest', 'Stay hydrated', 'Follow a healthy diet', 'Avoid alcohol'],
    'Malaria': ['Take anti-malarial drugs', 'Use mosquito nets', 'Seek medical help'],
    'Chicken pox': ['Keep skin clean', 'Use calamine lotion', 'Avoid scratching'],
    'Dengue': ['Rest and stay hydrated', 'Take fever reducers', 'Monitor for warning signs'],
    'Typhoid': ['Get vaccinated', 'Drink clean water', 'Take antibiotics'],
    'hepatitis A': ['Get vaccinated', 'Practice good hygiene', 'Rest and recover'],
    'Hepatitis B': ['Get vaccinated', 'Practice safe sex', 'Do not share needles'],
    'Hepatitis C': ['Avoid sharing needles', 'Take antiviral medications', 'Get regular liver check-ups'],
    'Hepatitis D': ['Get Hepatitis B vaccine', 'Avoid risk factors', 'Follow medical advice'],
    'Hepatitis E': ['Drink safe water', 'Cook food thoroughly', 'Practice good hygiene'],
    'Alcoholic hepatitis': ['Stop drinking alcohol', 'Follow a nutritious diet', 'Seek counseling'],
    'Tuberculosis': ['Take antibiotics for the full course', 'Cover mouth when coughing', 'Ensure good ventilation'],
    'Common Cold': ['Rest', 'Drink plenty of fluids', 'Use over-the-counter remedies'],
    'Pneumonia': ['Take antibiotics as prescribed', 'Rest and drink fluids', 'Get vaccinated'],
    'Dimorphic hemmorhoids(piles)': ['Eat a high-fiber diet', 'Drink plenty of water', 'Avoid straining'],
    'Heart attack': ['Call emergency services immediately', 'Chew aspirin if recommended', 'Rest'],
    'Varicose veins': ['Elevate legs', 'Wear compression stockings', 'Exercise regularly'],
    'Hypothyroidism': ['Take thyroid hormone medication', 'Get regular blood tests', 'Maintain a healthy diet'],
    'Hyperthyroidism': ['Take antithyroid medications', 'Manage symptoms', 'Get regular check-ups'],
    'Hypoglycemia': ['Consume fast-acting carbs', 'Monitor blood sugar', 'Eat regular meals'],
    'Osteoarthristis': ['Stay active', 'Maintain a healthy weight', 'Use pain relief medication'],
    'Arthritis': ['Engage in joint-friendly exercises', 'Manage weight', 'Use hot and cold therapy'],
    '(vertigo) Paroymsal  Positional Vertigo': ['Perform canalith repositioning procedures', 'Avoid sudden head movements', 'Sit down during dizzy spells'],
    'Acne': ['Keep skin clean', 'Use non-comedogenic products', 'Consult a dermatologist'],
    'Urinary tract infection': ['Drink plenty of water', 'Take antibiotics as prescribed', 'Wipe from front to back'],
    'Psoriasis': ['Moisturize skin regularly', 'Avoid triggers', 'Use prescribed treatments'],
    'Impetigo': ['Keep sores clean and covered', 'Take antibiotics as prescribed', 'Wash hands frequently'],
}

# --- Define the main page of the website ---
@app.route('/')
def home():
    formatted_symptoms = [s.replace('_', ' ').title() for s in symptoms_list]
    symptom_options = zip(symptoms_list, formatted_symptoms)
    # Pass the chatbot model name so the frontend can display which model is active
    return render_template('index.html', symptoms=symptom_options, chat_model=CHATBOT_MODEL_NAME)

# --- Define the prediction page ---
@app.route('/predict', methods=['POST'])
def predict():
    selected_symptoms = request.form.getlist('symptoms')
    
    if not selected_symptoms:
        return jsonify({'error': 'Please select at least one symptom.'}), 400
    
    input_vector = np.zeros(len(symptoms_list))
    for symptom in selected_symptoms:
        if symptom in symptoms_list:
            input_vector[symptoms_list.index(symptom)] = 1
    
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
    
    # Use the top prediction as main result
    main_prediction = prediction
    main_probability = round(probabilities[list(disease_classes).index(prediction)] * 100, 1)
    
    precautions = disease_precautions.get(main_prediction, ['Consult a doctor for advice.'])
    
    # Enhanced Gemini prompt with more comprehensive information
    description = "Could not retrieve information from the ML model. Please consult a doctor."
    if gemini_model:
        try:
            # Create a more detailed prompt
            symptoms_text = ", ".join([s.replace('_', ' ') for s in selected_symptoms])
            prompt = f"""
            Based on these symptoms: {symptoms_text}
            
            The MI model predicted: {main_prediction} with {main_probability}% confidence.
            
            Please provide:
            1. A brief, patient-friendly explanation of {main_prediction} (40-50 words)
            2. What type of specialist doctor should be consulted
            3. Urgency level (routine, urgent, or emergency)
            4. One key warning sign to watch for
            
            Keep the response clear, concise, and reassuring while being medically accurate.
            """
            response = gemini_model.generate_content(prompt)
            description = response.text
        except Exception as e:
            print(f"Gemini API call failed: {e}")
    
    # Determine risk level based on disease type and symptoms
    risk_level = calculate_risk_level(main_prediction, selected_symptoms)
    
    return jsonify({
        'disease': main_prediction,
        'confidence': main_probability,
        'alternative_predictions': top_predictions[1:] if len(top_predictions) > 1 else [],
        'precautions': precautions,
        'description': description,
        'risk_level': risk_level,
        'selected_symptoms': [s.replace('_', ' ').title() for s in selected_symptoms]
    })

def calculate_risk_level(disease, symptoms):
    """Calculate risk level based on disease and symptoms"""
    emergency_diseases = ['heart attack', 'stroke', 'drug reaction']
    high_risk_diseases = ['tuberculosis', 'hepatitis', 'pneumonia', 'malaria', 'dengue']
    moderate_risk_diseases = ['jaundice', 'typhoid', 'chicken pox']

    disease_lower = disease.lower()

    # Check for emergency symptoms
    emergency_symptoms = ['chest_pain', 'breathlessness', 'altered_sensorium', 'fast_heart_rate']
    has_emergency_symptoms = any(symptom in symptoms for symptom in emergency_symptoms)

    if any(ed in disease_lower for ed in emergency_diseases) or has_emergency_symptoms:
        return 'critical'
    elif any(hrd in disease_lower for hrd in high_risk_diseases):
        return 'high'
    elif any(mrd in disease_lower for mrd in moderate_risk_diseases):
        return 'moderate'
    else:
        return 'low'


@app.route('/chat', methods=['POST'])
def chat():
    """Simple chatbot endpoint. Accepts JSON {"message": "..."} and returns {"reply": "..."}.
    Uses Gemini if configured; otherwise falls back to a rule-based responder that can
    answer greetings and provide precautions for known diseases.
    """
    data = request.get_json()
    if not data or 'message' not in data:
        return jsonify({'error': 'Missing message in request body.'}), 400

    user_msg = data.get('message', '').strip()
    if not user_msg:
        return jsonify({'reply': "Please type a message so I can help."})

    # 1) Try to detect if user asked about a known disease in our precautions dict
    disease_match = None
    lowered = user_msg.lower()
    for disease in disease_precautions.keys():
        if disease.lower() in lowered:
            disease_match = disease
            break

    if disease_match:
        precautions = disease_precautions.get(disease_match, [])
        reply = f"Precautions for {disease_match}: " + ", ".join(precautions[:5])
        # If Gemini is available, we can ask it to expand on this safely
        if gemini_model:
            try:
                prompt = (
                    f"A user asked about precautions for {disease_match}.\n"
                    f"Provide a short, patient-friendly summary (30-60 words) and one important warning sign to watch for."
                )
                response = gemini_model.generate_content(prompt)
                if hasattr(response, 'text') and response.text:
                    return jsonify({'reply': response.text})
                elif isinstance(response, str) and response:
                    return jsonify({'reply': response})
            except Exception as e:
                print(f"Gemini call in /chat failed: {e}")

        return jsonify({'reply': reply})

    # 2) If no disease mention, try simple intent matching (greetings, thanks, help)
    greetings = re.compile(r"\b(hi|hello|hey|good morning|good evening)\b", re.I)
    thanks = re.compile(r"\b(thanks|thank you|thx)\b", re.I)
    help_re = re.compile(r"\b(help|how|what can you do|what do you do|assist)\b", re.I)

    if greetings.search(user_msg):
        return jsonify({'reply': "Hello! I'm a health assistant. You can ask me about symptoms, precautions for conditions, or request a disease prediction by selecting symptoms on the main page."})
    if thanks.search(user_msg):
        return jsonify({'reply': "You're welcome — glad to help! If you need anything else, ask away."})
    if help_re.search(user_msg):
        return jsonify({'reply': "I can explain predicted conditions, list basic precautions for many diseases, and guide you to use the symptom selector. Try asking: 'What precautions for malaria?' or 'I have fever and cough, what should I do?'"})

    # 3) Last resort: use Gemini for a conversational reply if available
    if gemini_model:
        try:
            prompt = (
                f"You are a concise, friendly medical assistant. A user said: '{user_msg}'."
                " Provide a short helpful response and, if appropriate, recommend seeing a doctor."
            )
            response = gemini_model.generate_content(prompt)
            # response may have .text
            if hasattr(response, 'text') and response.text:
                return jsonify({'reply': response.text})
            elif isinstance(response, str) and response:
                return jsonify({'reply': response})
        except Exception as e:
            print(f"Gemini API call failed in /chat: {e}")

    # 4) Default fallback
    fallback = (
        "I didn't quite understand that. Try asking about a specific disease (e.g., 'malaria') "
        "or say 'help' to see what I can do."
    )
    return jsonify({'reply': fallback})

@app.route('/chat2', methods=['POST'])
def chat2():
    """
    PURE GEMINI CHATBOT
    Works exactly like the real Gemini model.
    No rule-based logic.
    """
    data = request.get_json()
    if not data or 'message' not in data:
        return jsonify({'error': 'Missing message in request body.'}), 400

    user_msg = data.get('message', '').strip()
    if not user_msg:
        return jsonify({'reply': "Please type a message so I can respond."})

    # If Gemini is not configured
    if not gemini_model:
        return jsonify({
            'reply': "Gemini model not available. Please check API key."
        })

    try:
        prompt = (
            f"You are a friendly, intelligent medical + general assistant. "
            f"Reply conversationally and helpfully.\n\n"
            f"User: {user_msg}"
        )

        response = gemini_model.generate_content(prompt)

        if hasattr(response, 'text') and response.text:
            return jsonify({'reply': response.text})

        return jsonify({'reply': "Gemini returned an unexpected response."})

    except Exception as e:
        print("Gemini Error:", e)
        return jsonify({
            'reply': "Gemini could not process your request. Try again later."
        })

# --- Run the application ---
if __name__ == '__main__':
    app.run(debug=True)
