from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.runnables import chain
from dotenv import load_dotenv
load_dotenv()

@chain
def Calcular_Quadrado(x: int) -> dict:
    return {"numero": x, "resultado": x * x}

template = PromptTemplate(
    input_variables=["numero", "resultado"],
    template="Explique matematicamente por que o quadrado de {numero} é {resultado}."
)

model = ChatGoogleGenerativeAI(model="gemini-3-flash-preview", temperature=0.5)

chain = Calcular_Quadrado | template | model
result = chain.invoke(5).content
print(result)
