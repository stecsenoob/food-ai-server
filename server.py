import base64
import json
import os

from flask import Flask, request, jsonify
from flask_cors import CORS
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

app = Flask(__name__)
CORS(app)

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))


@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "message": "Food AI server is running"
    })


@app.route("/analyze-food", methods=["POST"])
def analyze_food():
    try:
        if "image" not in request.files:
            return jsonify({
                "error": "No image file provided"
            }), 400

        image_file = request.files["image"]
        image_bytes = image_file.read()

        if not image_bytes:
            return jsonify({
                "error": "Empty image file"
            }), 400

        image_base64 = base64.b64encode(image_bytes).decode("utf-8")

        prompt = """
Analyze the food in this image.

Return ONLY valid JSON, without markdown, without explanation.

Use this exact format:
{
  "food_name": "string",
  "estimated_quantity_grams": number,
  "calories": number,
  "protein_g": number,
  "carbs_g": number,
  "fat_g": number,
  "confidence": "low/medium/high",
  "note": "nutrition insight (give info if it's healthy/unhealthy high in calories, fat, carbs or good source of protein and don't forget to name the food)"
}

If the picture is black, white, blank, mostly one color, or no food is visible, return only:
{
  "food_name": "Food not recognized"
}

Return JSON only.
"""

        response = client.responses.create(
            model="gpt-4.1-mini",
            input=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "input_text",
                            "text": prompt
                        },
                        {
                            "type": "input_image",
                            "image_url": f"data:image/jpeg;base64,{image_base64}"
                        }
                    ]
                }
            ]
        )

        ai_text = response.output_text.strip()

        try:
            result_json = json.loads(ai_text)
        except json.JSONDecodeError:
            return jsonify({
                "error": "AI did not return valid JSON",
                "raw_response": ai_text
            }), 500

        return jsonify(result_json)

    except Exception as e:
        return jsonify({
            "error": str(e)
        }), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)