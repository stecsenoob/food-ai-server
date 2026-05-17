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
  "note": "short nutrition insight"
}

Important rules:
- Estimate the food type from the image.
- Estimate quantity in grams.
- Estimate total nutrition values for the estimated quantity, not per 100g.
- If the image is unclear, use confidence "low".
- Nutrition values are estimates, not medical advice.

Very important for the "note":
- The note must be a short nutrition insight, NOT a visual description.
- Do NOT describe what is visible in the image.
- Do NOT write things like "three pieces on a plate" or "food is shown in the image".
- The note should explain the nutrition meaning of the food.
- Mention if the food is high in calories, high in carbs, high in fat, high in sugar if obvious, or has good protein.
- Use neutral wording. Do not be too judgmental.
- Avoid strict words like "healthy" or "unhealthy" unless it is phrased carefully.
- Prefer phrases like "watch portion", "calorie-dense", "high in carbohydrates", "high in fat", "better as an occasional treat", "good protein source", "light option".

Examples of good notes:
- "Watch portion: This food is high in calories, carbs, and fat for the estimated quantity. It is better as an occasional treat if you are tracking calories."
- "This meal provides a good amount of protein and moderate calories, which can make it a balanced option depending on your daily goals."
- "This food is high in carbohydrates and can provide energy, but portion size matters if you are tracking calories."
- "This drink is very low in calories, but water is still the better everyday choice."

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