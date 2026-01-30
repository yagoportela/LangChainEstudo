from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.runnables import RunnableLambda
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
load_dotenv()

def Calcular_Quadrado(x: int) -> dict:
    return {"numero": x, "resultado": x * x}

parse_runnable = RunnableLambda(Calcular_Quadrado)

template = PromptTemplate(
    input_variables=["numero", "resultado"],
    template="Explique matematicamente por que o quadrado de {numero} é {resultado}."
)

model = ChatGoogleGenerativeAI(model="gemini-3-flash-preview", temperature=0.5)

full_chain = parse_runnable | template | model | StrOutputParser()

result = full_chain.invoke(5)
print(result)
