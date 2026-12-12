from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:9090/v1", api_key="local")

resp = client.chat.completions.create(
    model="qwen4-35b-a3b",
    messages=[{"role": "user", "content": "Summarize three SRE incident triage checks."}],
    max_tokens=500,
)

print(resp.choices[0].message.content)
