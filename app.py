import os
from flask import Flask, request, jsonify, render_template
import results_data
from werkzeug.utils import secure_filename
from ml_pipeline import process_media, MODEL_VERSION, ENSEMBLE_WEIGHTS, CLASSIFICATION_THRESHOLD

try:   # Phase 2: face + voice analysis with a timeline (needs the models/av_* files)
    import av_pipeline
except Exception as e:  # app still works with the Phase 1 face models only
    av_pipeline = None
    print("Audio-visual analysis disabled:", e)

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['MAX_CONTENT_LENGTH'] = 100 * 1024 * 1024 # Max 100MB upload

os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'mp4', 'avi', 'mov'}

@app.context_processor
def model_info():
    """Footer text: the running version's ensemble, from ensemble_config.py."""
    names = {"mesonet": "MesoNet", "xception": "XceptionNet", "capsnet": "CapsNet"}
    used = [(names[m], w) for m, w in ENSEMBLE_WEIGHTS.items() if w > 0]
    return {"ensemble_text": " + ".join(n for n, _ in used) + " (" + " / ".join(f"{w:.2f}" for _, w in used) + ")",
            "threshold": CLASSIFICATION_THRESHOLD}


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

@app.route('/')
def index():
    return render_template('index.html', version=MODEL_VERSION, page='analyze')


@app.route('/results')
def results():
    return render_template('results.html', version=MODEL_VERSION, page='results',
                           datasets=results_data.collect(), phone=results_data.phone_check(), names=results_data.NAMES)

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'No file part'})
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No selected file'})
        
    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        is_video = filename.rsplit('.', 1)[1].lower() in {'mp4', 'avi', 'mov'}
        
        try:
            results = process_media(filepath, is_video=is_video)
            if is_video and av_pipeline is not None and 'error' not in results:
                try:
                    results['av'] = av_pipeline.analyse_video(filepath)
                except Exception as e:
                    results['av'] = {'error': str(e)}
        except Exception as e:
            results = {'error': str(e)}
        finally:
            if os.path.exists(filepath):
                os.remove(filepath)
                
        return jsonify(results)
        
    return jsonify({'error': 'Invalid file type'})

if __name__ == '__main__':
    # no debug reloader: it starts a second process that loads every model again
    app.run(debug=False, port=5050)   # macOS AirPlay Receiver already listens on 5000