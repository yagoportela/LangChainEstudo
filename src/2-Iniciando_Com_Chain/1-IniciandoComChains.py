from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
load_dotenv()

template = PromptTemplate(
    input_variables=["name"],
    template="Ola, Eu sou {name}! Conte-me uma piada com o meu nome!"
)

model = ChatGoogleGenerativeAI(model="gemini-3-flash-preview", temperature=0.7)

chain = template | model

text =  chain.invoke({"name": "Katia"}).content
print(text)
