import os
import re
import joblib
import pandas as pd
import whois
from datetime import datetime
from urllib.parse import urlparse
from flask import Flask, render_template, request

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, 'models')

try:
    final_model = joblib.load(os.path.join(MODEL_DIR, 'final_model.pkl'))
    scaler_selected = joblib.load(os.path.join(MODEL_DIR, 'scaler_selected.pkl'))
except FileNotFoundError:
    print("Error: Pastikan file 'final_model.pkl' dan 'scaler_selected.pkl' ada di dalam folder 'models'.")
    exit()

SELECTED_FEATURES = [
    'qty_slash_url', 'length_url', 'qty_dot_domain', 'qty_dot_directory', 'qty_hyphen_directory',
    'qty_underline_directory', 'qty_slash_directory', 'qty_equal_directory', 'qty_at_directory',
    'qty_comma_directory', 'directory_length', 'qty_hyphen_file', 'qty_underline_file',
    'qty_comma_file', 'qty_questionmark_params', 'qty_at_params', 'qty_plus_params',
    'tld_present_params', 'qty_params', 'time_domain_activation'
]


def get_time_domain_activation(domain):
    """Mendapatkan umur domain dalam hari."""
    try:
        parsed_url = urlparse(domain)
        main_domain = parsed_url.netloc
        
        w = whois.whois(main_domain)
        creation_date = w.creation_date
        
        if isinstance(creation_date, list):
            creation_date = creation_date[0]
        
        if creation_date:
            return (datetime.now() - creation_date).days
        else:
            return -1  # Data tidak tersedia
    except Exception as e:
        print(f"WHOIS Error: {e}")
        return -1  # Gagal mengambil data

def extract_features_from_url(url):
    """Mengekstrak fitur dari satu URL."""
        
    parsed_url = urlparse(url)
    path = parsed_url.path
    query = parsed_url.query
    netloc = parsed_url.netloc
    
    features = {
        'qty_slash_url': url.count('/'),
        'length_url': len(url),
        'qty_dot_domain': netloc.count('.'),
        'qty_dot_directory': path.count('.'),
        'qty_hyphen_directory': path.count('-'),
        'qty_underline_directory': path.count('_'),
        'qty_slash_directory': path.count('/'),
        'qty_equal_directory': path.count('='),
        'qty_at_directory': path.count('@'),
        'qty_comma_directory': path.count(','),
        'directory_length': len(path),
        'qty_hyphen_file': os.path.basename(path).count('-'),
        'qty_underline_file': os.path.basename(path).count('_'),
        'qty_comma_file': os.path.basename(path).count(','),
        'qty_questionmark_params': query.count('?'),
        'qty_at_params': query.count('@'),
        'qty_plus_params': query.count('+'),
        'tld_present_params': 1 if re.search(r'\.(com|net|org|edu|id)$', netloc) else 0,
        'qty_params': len(query.split('&')) if query else 0,
        'time_domain_activation': get_time_domain_activation(url)
    }

    print(f"Extracted features: {features}")  # Debugging output
    return features

def predict_phishing(model, scaler, url):
    """Melakukan prediksi pada URL yang diberikan."""
    extracted_features = extract_features_from_url(url)
    
    input_data = {feature: extracted_features.get(feature, 0) for feature in SELECTED_FEATURES}
    
    df_input = pd.DataFrame([input_data], columns=SELECTED_FEATURES)
    
    df_input_scaled = scaler.transform(df_input)
    
    prediction = model.predict(df_input_scaled)
    probability = model.predict_proba(df_input_scaled)
    
    confidence = probability[0][prediction[0]] * 100
    result_text = "Phishing" if prediction[0] == 1 else "Legitimate"
    
    return result_text, confidence


@app.route('/', methods=['GET', 'POST'])
def index():
    prediction_result = None
    prediction_confidence = None
    url_tested = None
    error_message = None


    if request.method == 'POST':
        url = request.form.get('url')
        if url:
            url_tested = url
            try:
                result, confidence = predict_phishing(final_model, scaler_selected, url)
                prediction_result = result
                prediction_confidence = f"{confidence:.2f}"
            except Exception as e:
                error_message = f"Terjadi kesalahan saat memproses URL: {e}"
                print(error_message)
        else:
            error_message = "Silakan masukkan URL."

    return render_template(
        'index.html',
        prediction_result=prediction_result,
        prediction_confidence=prediction_confidence,
        url_tested=url_tested,
        error_message=error_message
    )


if __name__ == '__main__':
    app.run(debug=True)
