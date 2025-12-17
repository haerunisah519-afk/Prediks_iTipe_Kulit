from flask import Flask, render_template, request, jsonify
import pickle
import numpy as np
import pandas as pd

app = Flask(__name__)

# Load model
MODEL_PATH = 'model_random_forest_2.pkl'

try:
    with open(MODEL_PATH, 'rb') as f:
        model = pickle.load(f)
    print("✅ Model berhasil dimuat!")
except Exception as e:
    print(f"❌ Error loading model: {e}")
    model = None

# Mapping untuk encoding
GENDER_MAP = {'Male': 0, 'Female': 1}
HYDRATION_MAP = {'Low': 0, 'Medium': 1, 'High': 2}
OIL_MAP = {'Low': 0, 'Medium': 1, 'High': 2}
SENSITIVITY_MAP = {'Low': 0, 'Medium': 1, 'High': 2}

# Reverse mapping untuk hasil prediksi
SKIN_TYPE_MAP = {0: 'Dry', 1: 'Oily', 2: 'Normal', 3: 'Combination'}

# Mapping untuk humidity
HUMIDITY_MAP = {'Low': 0, 'Medium': 1, 'High': 2}

def encode_humidity(humidity_value):
    """Convert humidity to category - handles both dropdown and number input"""
    if isinstance(humidity_value, str) and humidity_value in HUMIDITY_MAP:
        return HUMIDITY_MAP[humidity_value]
    
    humidity_value = float(humidity_value)
    if humidity_value < 40:
        return 0  # Low
    elif humidity_value < 70:
        return 1  # Medium
    else:
        return 2  # High

# ✅ ULTRA AGGRESSIVE FIX - Prioritas berdasarkan rule-based logic
def adjust_probability(probabilities, data, prediction_idx):
    """
    ULTRA AGGRESSIVE FIX untuk Oily vs Combination
    Gunakan rule-based logic yang lebih kuat daripada model
    """
    # Get original probabilities
    prob_dict = {}
    for idx, prob in enumerate(probabilities[0]):
        skin_name = SKIN_TYPE_MAP.get(idx, f'Class {idx}')
        prob_dict[skin_name] = float(prob) * 100
    
    # Get input characteristics
    hydration = data['hydration_level']
    oil = data['oil_level']
    sensitivity = data['sensitivity']
    
    # Handle humidity
    humidity_input = data.get('humidity', 'Medium')
    if isinstance(humidity_input, str) and humidity_input in ['Low', 'Medium', 'High']:
        humidity_map_to_percent = {'Low': 30, 'Medium': 60, 'High': 80}
        humidity_raw = humidity_map_to_percent[humidity_input]
    else:
        humidity_raw = float(humidity_input)
    
    temperature = float(data['temperature'])
    age = float(data['age'])
    
    # ========================================
    # RULE-BASED DECISION - OVERRIDE MODEL
    # ========================================
    
    # Rule 1: Oil=High + Hydration=Low = PURE OILY (>80%)
    if oil == 'High' and hydration == 'Low':
        prob_dict['Oily'] = 75.0
        prob_dict['Combination'] = 10.0
        prob_dict['Normal'] = 8.0
        prob_dict['Dry'] = 7.0
        print("🎯 RULE: Pure Oily detected")
    
    # Rule 2: Oil=High + Hydration=Medium = MOSTLY OILY (>65%)
    elif oil == 'High' and hydration == 'Medium':
        prob_dict['Oily'] = 65.0
        prob_dict['Combination'] = 20.0
        prob_dict['Normal'] = 10.0
        prob_dict['Dry'] = 5.0
        print("🎯 RULE: Mostly Oily detected")
    
    # Rule 3: Oil=High + Hydration=High = COULD BE COMBINATION
    elif oil == 'High' and hydration == 'High':
        prob_dict['Oily'] = 45.0
        prob_dict['Combination'] = 40.0
        prob_dict['Normal'] = 10.0
        prob_dict['Dry'] = 5.0
        print("🎯 RULE: Oily-Combination borderline")
    
    # Rule 4: Hydration=Low + Oil=Low = PURE DRY (>70%)
    elif hydration == 'Low' and oil == 'Low':
        prob_dict['Dry'] = 70.0
        prob_dict['Normal'] = 15.0
        prob_dict['Combination'] = 10.0
        prob_dict['Oily'] = 5.0
        print("🎯 RULE: Pure Dry detected")
    
    # Rule 5: Hydration=Medium + Oil=Medium = PURE NORMAL (>65%)
    elif hydration == 'Medium' and oil == 'Medium':
        prob_dict['Normal'] = 65.0
        prob_dict['Combination'] = 15.0
        prob_dict['Oily'] = 10.0
        prob_dict['Dry'] = 10.0
        print("🎯 RULE: Pure Normal detected")
    
    # Rule 6: TRUE COMBINATION = Oil Medium + (Hydration Low OR High)
    elif oil == 'Medium' and (hydration == 'Low' or hydration == 'High'):
        prob_dict['Combination'] = 50.0
        prob_dict['Normal'] = 25.0
        prob_dict['Oily'] = 15.0 if hydration == 'High' else 10.0
        prob_dict['Dry'] = 10.0 if hydration == 'Low' else 10.0
        print("🎯 RULE: True Combination detected")
    
    # Otherwise, use adjusted model predictions
    else:
        print("📊 Using adjusted model predictions")
        # Calculate adjustment multipliers
        multipliers = {
            'Dry': 1.0,
            'Oily': 1.0,
            'Normal': 1.0,
            'Combination': 1.0
        }
        
        # AGGRESSIVE OILY BOOST
        if oil == 'High':
            multipliers['Oily'] *= 2.5  # SUPER BOOST
            multipliers['Combination'] *= 0.4  # HEAVY CUT
            multipliers['Normal'] *= 0.5
        
        # AGGRESSIVE DRY BOOST
        if hydration == 'Low' and oil == 'Low':
            multipliers['Dry'] *= 2.5
            multipliers['Combination'] *= 0.4
        
        # AGGRESSIVE NORMAL BOOST
        if hydration == 'Medium' and oil == 'Medium':
            multipliers['Normal'] *= 2.0
            multipliers['Combination'] *= 0.5
        
        # COMBINATION only if truly mixed
        if oil == 'Medium':
            if hydration == 'Low' or hydration == 'High':
                multipliers['Combination'] *= 1.5
        else:
            # If oil is NOT medium, heavily penalize combination
            multipliers['Combination'] *= 0.3
        
        # Apply multipliers
        for skin_type in prob_dict:
            prob_dict[skin_type] *= multipliers[skin_type]
            prob_dict[skin_type] = max(0, prob_dict[skin_type])
        
        # Normalize to 100%
        total = sum(prob_dict.values())
        if total > 0:
            for skin_type in prob_dict:
                prob_dict[skin_type] = (prob_dict[skin_type] / total) * 100
    
    # FINAL SAFETY CHECK: If Oil=High, Oily MUST be >= Combination
    if oil == 'High':
        if prob_dict['Combination'] > prob_dict['Oily']:
            print("⚠️ SAFETY OVERRIDE: Combination > Oily when Oil=High!")
            # Swap them
            temp = prob_dict['Oily']
            prob_dict['Oily'] = prob_dict['Combination']
            prob_dict['Combination'] = temp * 0.6  # Cut combination by 40%
            
            # Redistribute
            total = sum(prob_dict.values())
            for skin_type in prob_dict:
                prob_dict[skin_type] = (prob_dict[skin_type] / total) * 100
    
    # Get new prediction (highest probability)
    new_prediction = max(prob_dict, key=prob_dict.get)
    
    # Find the index for new prediction
    new_prediction_idx = 0
    for idx, name in SKIN_TYPE_MAP.items():
        if name == new_prediction:
            new_prediction_idx = idx
            break
    
    return prob_dict, new_prediction, new_prediction_idx

# Rekomendasi skincare berdasarkan tipe kulit
SKINCARE_RECOMMENDATIONS = {
    'Dry': {
        'description': 'Kulit kering membutuhkan hidrasi ekstra dan pelembab yang kaya untuk menjaga kelembaban alami kulit.',
        'ingredients': [
            {'name': 'Hyaluronic Acid', 'benefit': 'Menarik dan mengikat kelembaban hingga 1000x beratnya', 'icon': '💧'},
            {'name': 'Ceramides', 'benefit': 'Memperkuat skin barrier dan mencegah kehilangan kelembaban', 'icon': '🛡️'},
            {'name': 'Glycerin', 'benefit': 'Humektan yang menarik air ke lapisan kulit', 'icon': '💦'},
            {'name': 'Niacinamide', 'benefit': 'Meningkatkan produksi ceramides dan memperbaiki tekstur kulit', 'icon': '✨'},
            {'name': 'Squalane', 'benefit': 'Melembabkan tanpa terasa berat dan menyerupai sebum alami', 'icon': '🌿'}
        ],
        'avoid': ['Alkohol tinggi', 'Sulfat keras', 'Astringen kuat'],
        'tips': [
            'Gunakan pembersih berbasis krim atau oil-based',
            'Aplikasikan serum hyaluronic acid pada kulit yang masih lembab',
            'Gunakan pelembab kaya 2x sehari',
            'Jangan lupa sunscreen dengan SPF minimal 30'
        ]
    },
    'Oily': {
        'description': 'Kulit berminyak membutuhkan keseimbangan untuk mengontrol sebum tanpa membuat kulit kering berlebihan.',
        'ingredients': [
            {'name': 'Niacinamide', 'benefit': 'Mengontrol produksi sebum dan meminimalkan pori-pori', 'icon': '🎯'},
            {'name': 'Salicylic Acid', 'benefit': 'Membersihkan pori-pori dari dalam dan mencegah jerawat', 'icon': '🧪'},
            {'name': 'Tea Tree Oil', 'benefit': 'Antimikroba alami yang mengontrol bakteri penyebab jerawat', 'icon': '🌱'},
            {'name': 'Zinc', 'benefit': 'Mengontrol produksi minyak dan menenangkan kulit', 'icon': '⚡'},
            {'name': 'Clay (Bentonite/Kaolin)', 'benefit': 'Menyerap minyak berlebih tanpa mengeringkan kulit', 'icon': '🏺'}
        ],
        'avoid': ['Minyak berat', 'Pelembab oklusif tebal', 'Produk komedogenik'],
        'tips': [
            'Gunakan pembersih gel atau foam yang lembut',
            'Gunakan toner untuk mengontrol minyak',
            'Pilih pelembab water-based atau gel',
            'Gunakan clay mask 1-2x seminggu',
            'Tetap gunakan sunscreen oil-free'
        ]
    },
    'Normal': {
        'description': 'Kulit normal memiliki keseimbangan yang baik. Fokus pada maintenance dan perlindungan.',
        'ingredients': [
            {'name': 'Vitamin C', 'benefit': 'Antioksidan yang mencerahkan dan melindungi dari radikal bebas', 'icon': '🍊'},
            {'name': 'Hyaluronic Acid', 'benefit': 'Menjaga hidrasi optimal tanpa membuat berminyak', 'icon': '💧'},
            {'name': 'Retinol', 'benefit': 'Anti-aging dan memperbaiki tekstur kulit', 'icon': '⭐'},
            {'name': 'Peptides', 'benefit': 'Merangsang produksi kolagen untuk kulit kenyal', 'icon': '🔬'},
            {'name': 'Niacinamide', 'benefit': 'Serba guna untuk mencerahkan dan menjaga kesehatan kulit', 'icon': '✨'}
        ],
        'avoid': ['Produk yang terlalu keras', 'Eksfoliasi berlebihan'],
        'tips': [
            'Rutin membersihkan wajah 2x sehari',
            'Gunakan serum sesuai kebutuhan kulit',
            'Aplikasikan pelembab ringan',
            'Jangan lupa sunscreen SPF 30-50 setiap hari',
            'Eksfoliasi 1-2x seminggu dengan AHA/BHA ringan'
        ]
    },
    'Combination': {
        'description': 'Kulit kombinasi memiliki area berminyak (T-zone) dan kering/normal (pipi). Butuh perawatan zona-spesifik.',
        'ingredients': [
            {'name': 'Niacinamide', 'benefit': 'Menyeimbangkan produksi minyak di seluruh wajah', 'icon': '⚖️'},
            {'name': 'Salicylic Acid', 'benefit': 'Membersihkan pori di T-zone yang berminyak', 'icon': '🎯'},
            {'name': 'Hyaluronic Acid', 'benefit': 'Hidrasi ringan untuk area kering tanpa membuat T-zone berminyak', 'icon': '💧'},
            {'name': 'Tea Tree Oil', 'benefit': 'Mengontrol minyak dan bakteri di area T-zone', 'icon': '🌿'},
            {'name': 'Centella Asiatica', 'benefit': 'Menenangkan dan menyeimbangkan kulit', 'icon': '🍃'}
        ],
        'avoid': ['Produk terlalu berat untuk seluruh wajah', 'Pembersih yang terlalu keras'],
        'tips': [
            'Gunakan pembersih gel yang lembut',
            'Aplikasikan toner ringan di T-zone',
            'Gunakan pelembab lebih banyak di area pipi',
            'Pertimbangkan multi-masking (mask berbeda di zona berbeda)',
            'Gunakan blotting paper untuk T-zone saat siang hari'
        ]
    }
}

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        if model is None:
            return jsonify({'error': 'Model tidak ditemukan'}), 500
        
        data = request.get_json()
        
        # Ambil data dari form
        age = float(data['age'])
        gender = GENDER_MAP[data['gender']]
        hydration = HYDRATION_MAP[data['hydration_level']]
        oil = OIL_MAP[data['oil_level']]
        sensitivity = SENSITIVITY_MAP[data['sensitivity']]
        humidity = encode_humidity(data['humidity'])
        temperature = float(data['temperature'])
        
        # Buat array fitur sesuai urutan kolom dalam dataset
        features = np.array([[age, gender, hydration, oil, sensitivity, humidity, temperature]])
        
        print(f"✅ Features: {features}")
        print(f"📊 Input: Oil={data['oil_level']}, Hydration={data['hydration_level']}")
        
        # Prediksi
        prediction = model.predict(features)
        prediction_idx = int(prediction[0])
        
        # Dapatkan probabilitas
        try:
            probability = model.predict_proba(features)
            
            print(f"📊 Original model prediction: {SKIN_TYPE_MAP[prediction_idx]}")
            print(f"📊 Original probabilities: {[f'{SKIN_TYPE_MAP[i]}={prob[0]*100:.1f}%' for i, prob in enumerate(probability.T)]}")
            
            # ✅ ULTRA AGGRESSIVE FIX
            adjusted_prob_dict, adjusted_prediction, adjusted_idx = adjust_probability(
                probability, data, prediction_idx
            )
            
            # Gunakan hasil yang sudah di-adjust
            skin_type = adjusted_prediction
            prob_dict = adjusted_prob_dict
            
            print(f"✅ Final Prediction: {skin_type}")
            print(f"✅ Final Probabilities: {prob_dict}")
            
        except Exception as prob_error:
            print(f"⚠️ Probability error: {prob_error}")
            skin_type = SKIN_TYPE_MAP.get(prediction_idx, 'Unknown')
            prob_dict = None
        
        # Dapatkan rekomendasi skincare
        recommendations = SKINCARE_RECOMMENDATIONS.get(skin_type, {})
        
        # Buat response
        result = {
            'prediction': skin_type,
            'recommendations': recommendations
        }
        
        if prob_dict:
            result['probability'] = {k: round(v, 1) for k, v in prob_dict.items()}
            
        return jsonify(result)
            
    except Exception as e:
        print(f"❌ Error: {str(e)}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 400

if __name__ == '__main__':
    print("\n" + "="*60)
    print("🚀 SKIN TYPE ANALYZER - SERVER STARTING")
    print("="*60)
    print("📍 URL: http://127.0.0.1:5000")
    print("="*60 + "\n")
    app.run(debug=True, host='0.0.0.0', port=5000)