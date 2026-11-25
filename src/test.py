from pi169 import Pi169Client

client = Pi169Client(api_key="pi-AxCTL0pZiC20FLiVjNdgtkHUTntuuZpk")

response = client.chat.completions.create(
    model="alpie-32b",
    messages=[{"role": "user", "content": "My name is Alice."}],
    memory=True,
    session_id="test-session",
)

print(response.choices[0].message.content)