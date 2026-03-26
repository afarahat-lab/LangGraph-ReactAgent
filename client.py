import os

class Client:
    # create a static lookup of client types
    clients = [
        "ollama",
        "openai"
    ]

    # Creare a static method to create the client based on environment variable
    @staticmethod
    def create(selected_model=1):
        if selected_model == 0:
            base_url = os.getenv("OLLAMA_BASE_URL") or "http://localhost:11434"
            return OllamaClient(base_url)
        else:
            return OpenAIClient()
        
    def __init__(self):
        return
    
    def chat(self, messages) -> str | None:
        return None

class OllamaClient(Client):
    def __init__(self, base_url):
        import httpx
        self.client = httpx.Client(base_url=base_url)

    def chat(self, messages) -> str | None:
        response = self.client.post("/api/chat", json={
            "model": os.getenv("OLLAMA_MODEL_NAME") or "gpt-4o",
            "messages": messages,
            "stream": False
        })
        return response.json()['message']['content']

class OpenAIClient(Client):
    def __init__(self):
        from openai import OpenAI
        self.client = OpenAI()

    def chat(self, messages) -> str | None:
        return self.client.chat.completions.create(
                        model="gpt-4o", 
                        temperature=0,
                        messages=messages).choices[0].message.content