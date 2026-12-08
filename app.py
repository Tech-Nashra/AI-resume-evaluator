import os
from pathlib import Path

from dotenv import load_dotenv
from flask import Flask, render_template, request
from pypdf import PdfReader
from docx import Document
from werkzeug.utils import secure_filename
from google import genai


load_dotenv()

app = Flask(__name__)

UPLOAD_FOLDER = Path("uploads")
UPLOAD_FOLDER.mkdir(exist_ok=True)

ALLOWED_EXTENSIONS = {"pdf", "docx"}

gemini_api_key = os.getenv("GEMINI_API_KEY")

if not gemini_api_key:
    raise RuntimeError(
        "GEMINI_API_KEY is missing. Add it to your .env file."
    )

client = genai.Client(api_key=gemini_api_key)


def allowed_file(filename):
    """Return True when the uploaded file is PDF or DOCX."""
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower()
        in ALLOWED_EXTENSIONS
    )


def extract_pdf_text(file_path):
    """Extract text from a PDF file."""
    reader = PdfReader(str(file_path))

    pages = []

    for page in reader.pages:
        page_text = page.extract_text() or ""
        pages.append(page_text)

    return "\n".join(pages)


def extract_docx_text(file_path):
    """Extract text from a DOCX file."""
    document = Document(str(file_path))

    paragraphs = [
        paragraph.text
        for paragraph in document.paragraphs
        if paragraph.text.strip()
    ]

    return "\n".join(paragraphs)


def extract_resume_text(file_path):
    """Choose the correct text extractor based on the file extension."""
    extension = file_path.suffix.lower()

    if extension == ".pdf":
        return extract_pdf_text(file_path)

    if extension == ".docx":
        return extract_docx_text(file_path)

    return ""


def analyze_resume(resume_text):
    """Send resume text to Gemini and return structured feedback."""
    prompt = f"""
You are an expert resume reviewer helping an internship applicant.

Analyze the resume below and provide useful, honest, beginner-friendly feedback.

Return the response using exactly these headings:

OVERALL SCORE
Give a score from 0 to 100 and explain it briefly.

SUMMARY
Write a short summary of the candidate's profile.

STRENGTHS
List the strongest parts of the resume.

SKILLS FOUND
List technical and soft skills found in the resume.

AREAS TO IMPROVE
List specific weaknesses or missing information.

ACTIONABLE SUGGESTIONS
Give practical improvements the candidate can make.

IMPORTANT:
- Do not invent experience that is not written in the resume.
- If information is missing, say that it is missing.
- Focus on skills, structure, clarity, grammar, and internship readiness.
- Keep the response organized and easy to read.

RESUME TEXT:
{resume_text}
"""

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt,
    )

    return response.text


@app.route("/", methods=["GET", "POST"])
def home():
    feedback = None
    error = None
    filename = None

    if request.method == "POST":
        uploaded_file = request.files.get("resume")

        if not uploaded_file:
            error = "Please choose a resume file."
            return render_template(
                "index.html",
                feedback=feedback,
                error=error,
                filename=filename,
            )

        if uploaded_file.filename == "":
            error = "Please choose a resume file."
            return render_template(
                "index.html",
                feedback=feedback,
                error=error,
                filename=filename,
            )

        if not allowed_file(uploaded_file.filename):
            error = "Only PDF and DOCX files are supported."
            return render_template(
                "index.html",
                feedback=feedback,
                error=error,
                filename=filename,
            )

        safe_filename = secure_filename(uploaded_file.filename)
        file_path = UPLOAD_FOLDER / safe_filename
        uploaded_file.save(file_path)

        filename = safe_filename
        resume_text = extract_resume_text(file_path)

        if not resume_text.strip():
            error = (
                "The resume text could not be extracted. "
                "Try a text-based PDF or DOCX file."
            )

            return render_template(
                "index.html",
                feedback=feedback,
                error=error,
                filename=filename,
            )

        try:
            feedback = analyze_resume(resume_text)
        except Exception as exception:
            print("Gemini error:", exception)
            error = (
                "The resume was read, but Gemini could not analyze it. "
                "Check your API key and terminal for details."
            )

    return render_template(
        "index.html",
        feedback=feedback,
        error=error,
        filename=filename,
    )


if __name__ == "__main__":
    app.run(debug=True)