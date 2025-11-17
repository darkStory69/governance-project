from openai import OpenAI
import os, json

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

def call_chat_model(system, user):
    try:
        resp = client.chat.completions.create(
            model="ft:gpt-5:governance-drift-v1",
            messages=[
                {"role":"system","content":system},
                {"role":"user","content":user}
            ],
            max_tokens=300
        )
        content = resp.choices[0].message.content
        return json.loads(content) if content.startswith("{") else content
    except Exception as e:
        return {"error": str(e)}