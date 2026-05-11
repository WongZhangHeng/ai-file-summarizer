import io
import os
import docx
from pathlib import Path
from typing import Tuple, Optional

from flask import Flask, render_template, request, jsonify
from werkzeug.utils import secure_filename
from werkzeug.datastructures import FileStorage
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

class Config:
    """Application configuration constants."""
    UPLOAD_FOLDER = Path('uploads')
    MAX_CONTENT_LENGTH = 16 * 1024 * 1024  # 16MB
    ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'pdf', 'docx'}
    GEMINI_MODEL = "gemini-2.5-flash"  # Updated to a stable model ID

app = Flask(__name__)
app.config.from_object(Config)

# Ensure upload directory exists
Config.UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)

# Initialize Gemini Client
api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    print("WARNING: GEMINI_API_KEY not found in environment variables.")
client = genai.Client(api_key=api_key)

def is_allowed_file(filename: str) -> bool:
    """Check if the file extension is supported."""
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in Config.ALLOWED_EXTENSIONS

def extract_docx_text(file_stream: io.BytesIO) -> str:
    """Extracts plain text from a .docx file buffer."""
    try:
        doc = docx.Document(file_stream)
        return '\n'.join([para.text for para in doc.paragraphs])
    except Exception as e:
        return f"Error reading DOCX: {str(e)}"

async def get_gemini_analysis(
    file_data: Optional[bytes] = None, 
    mime_type: Optional[str] = None, 
    text_content: Optional[str] = None
) -> str:
    """
    Interfaces with Gemini API. 
    Handles both raw text (for DOCX) and binary data (PDF/Images).
    """
    prompt = (
        "Provide a professional and comprehensive summary. "
        "1. Identify the file type. "
        "2. Detail the primary contents. "
        "3. Highlight key takeaways or data points. "
        "Format using Markdown."
    )

    try:
        if text_content:
            # Analyze extracted text
            response = client.models.generate_content(
                model=Config.GEMINI_MODEL,
                contents=[f"{prompt}\n\nDocument Content:\n{text_content}"]
            )
        else:
            # Analyze binary file (PDF/Image)
            response = client.models.generate_content(
                model=Config.GEMINI_MODEL,
                contents=[
                    types.Part.from_bytes(data=file_data, mime_type=mime_type),
                    prompt
                ]
            )
        return response.text
    except Exception as e:
        return f"AI Analysis Error: {str(e)}"

@app.route('/')
def index():
    """Render the main UI."""
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
async def handle_upload():
    """Handles file upload and triggers analysis."""
    # Validate file presence
    if 'file' not in request.files:
        return jsonify({"error": "No file part in request"}), 400
    
    file: FileStorage = request.files['file']
    if file.filename == '':
        return jsonify({"error": "No file selected"}), 400

    if not is_allowed_file(file.filename):
        return jsonify({"error": f"Supported types: {', '.join(Config.ALLOWED_EXTENSIONS)}"}), 400

    try:
        filename = secure_filename(file.filename)
        mime_type = file.content_type
        file_bytes = file.read()
        
        summary = ""
        display_content = ""

        # Processing logic based on file type
        if filename.lower().endswith('.docx'):
            extracted_text = extract_docx_text(io.BytesIO(file_bytes))
            display_content = extracted_text[:1000] + "..." if len(extracted_text) > 1000 else extracted_text
            summary = await get_gemini_analysis(text_content=extracted_text)
        else:
            # PDF or Images
            display_content = f"[{mime_type.upper()} processed via Vision API]"
            summary = await get_gemini_analysis(file_data=file_bytes, mime_type=mime_type)

        return jsonify({
            "status": "success",
            "filename": filename,
            "summary": summary,
            "preview": display_content
        })

    except Exception as e:
        return jsonify({"error": f"Server processing error: {str(e)}"}), 500

if __name__ == '__main__':
    app.run(host="0.0.0.0", port=5000, debug=True)
