from langchain_core.prompts import ChatPromptTemplate
from langchain.chat_models import init_chat_model
from dotenv import load_dotenv
load_dotenv()

system = ("system", "Você é um assistente que responde a perguntas em um {style} estilo.")
user = ("user", "{question}")

chat_prompt = ChatPromptTemplate.from_messages([system, user])

messages = chat_prompt.format_messages(style="engracado", question="Em poucas palavras, quem é Airton Senna?")

for msg in messages:
    print(f"{msg.type}: {msg.content}")

gemini = init_chat_model(model="gemini-2.5-flash", model_provider="google_genai")
answer_gemini = gemini.invoke(messages)

print(answer_gemini.content)
