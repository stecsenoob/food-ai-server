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
  "note": "Start the sentense with the food/drink name (for example: Spaghetti is a carbohydrate-rich food...) and give nutrition insight. Tell the user if the food or drink is healthy or unhealthy. Tell the user if it's high in calories, carbs, fat or a good source of protein and don't mention the weight or numbers for the macro nutrients (example: 100g of spaghetti has 12.5 grams of protein)"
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


@app.route("/analyze-barcode-product", methods=["POST"])
def analyze_barcode_product():
    try:
        data = request.get_json(silent=True)

        if not data:
            return jsonify({
                "error": "No JSON body provided"
            }), 400

        product_name = data.get("product_name", "Unknown product")
        barcode = data.get("barcode", "")
        grams = data.get("grams", 100)
        calories = data.get("calories", 0)
        protein_g = data.get("protein_g", 0)
        carbs_g = data.get("carbs_g", 0)
        fat_g = data.get("fat_g", 0)

        prompt = f"""
Analyze this barcode food product based on its nutrition data.

Product data:
- product_name: {product_name}
- barcode: {barcode}
- grams: {grams}
- calories: {calories}
- protein_g: {protein_g}
- carbs_g: {carbs_g}
- fat_g: {fat_g}

Return ONLY valid JSON, without markdown, without explanation.

Use this exact format:
{{
  "note": "Start the sentense with the food/drink name (for example: Spaghetti is a carbohydrate-rich food...) and give nutrition insight. Tell the user if the food or drink is healthy or unhealthy. Tell the user if it's high in calories, carbs, fat or a good source of protein and don't mention the weight or numbers for the macro nutrients (example: 100g of spaghetti has 12.5 grams of protein)"
}}

- Return JSON only.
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