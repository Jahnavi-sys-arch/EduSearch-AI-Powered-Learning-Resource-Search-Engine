from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import os
import traceback

from ranking import retrieve_with_ranking
from query_expansion import expand_query
from skill_graph import get_skill_recommendations
from search_engine import retrieve_documents

app = Flask(__name__)
CORS(app)

UPLOAD_FOLDER = os.path.join(os.getcwd(), 'uploads')
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

@app.route("/", methods=["GET"])
def home():
    return jsonify({"message": "Welcome to the EduSearch API!"})

@app.route("/search", methods=["POST"])
def search():
    try:
        data = request.get_json()
        query = data.get("query", "")
        print(f"Received query: {query}")

        if not query:
            return jsonify({"error": "Empty query"}), 400

        expanded_query = expand_query(query)
        print(f"Expanded query: {expanded_query}")

        documents = retrieve_documents(expanded_query, top_k=10)

        # ✅ Filter non-educational documents
        allowed_categories = ["Math", "Science", "Physics", "Programming", "Chemistry", "Biology", "GK", "Social Studies"]
        documents = [doc for doc in documents if doc.get("category") in allowed_categories]

        results = retrieve_with_ranking(expanded_query, documents)

        formatted_results = []
        for result in results:
            try:
                formatted_result = {
                    "id": result.get("id", ""),
                    "title": result.get("title", "Untitled"),
                    "content": result.get("content", "No content available."),
                    "skills": get_skill_recommendations(result),
                    "source": result.get("source", "#"),
                    "category": result.get("category", "Uncategorized")
                }
                formatted_results.append(formatted_result)
            except Exception as inner_e:
                print("Error formatting result:", inner_e)
                print(traceback.format_exc())

        return jsonify(formatted_results)

    except Exception as e:
        print("Error in /search route:", e)
        print(traceback.format_exc())
        return jsonify({"error": str(e)}), 500

@app.route("/upload", methods=["POST"])
def upload_file():
    if 'file' not in request.files:
        return jsonify({"error": "No file part"}), 400

    file = request.files['file']
    if file.filename == "":
        return jsonify({"error": "No selected file"}), 400

    filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
    file.save(filepath)
    return jsonify({
        "message": "File uploaded successfully",
        "filename": file.filename,
        "url": f"/uploads/{file.filename}"
    })

@app.route('/uploads/<path:filename>')
def serve_uploaded_file(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)

if __name__ == "__main__":
    app.run(debug=True)
