from langchain.agents import create_agent
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.tools import tool
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv

load_dotenv()

# decorator do python
@tool("calculator")
def calculator(expression: str) -> str:
    """Evaluate a simple mathematical expression and return the result as a string."""
    try:
        # Nota de segurança: em produção usamos numexpr ou parsers específicos
        result = eval(expression) 
        return str(result)
    except Exception as e:
        return f"Error: {e}"

@tool("web_search_mock")
def web_search_mock(query: str) -> str:
    """Return the capital of a given country if it exists in the mock data."""
    data = {
        "Brazil": "Brasília", "France": "Paris", "Germany": "Berlin",
        "Italy": "Rome", "Spain": "Madrid", "United States": "Washington, D.C."
    }
    for country, capital in data.items():
        if country.lower() in query.lower():
            return f"The capital of {country} is {capital}."
    return "I don't know the capital of that country."

model = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)
tools = [calculator, web_search_mock]

prompt_template = PromptTemplate.from_template(
    """Você é um assistente técnico especializado. 
    Regras estritas:
    1. Use APENAS as informações das ferramentas.
    2. Se não encontrar a resposta nas ferramentas, diga categoricamente que não sabe.
    3. Contexto atual: {contexto_adicional}
    
    Pergunta do usuário: {input}"""
)

system_instructions = prompt_template.format(
    contexto_adicional="Ambiente de testes",
    input="{input}"
)

agent = create_agent(
    model=model,
    tools=tools,
    system_prompt=system_instructions
)

print("--- Teste 1: Capital do Irã ---")
result = agent.invoke({"messages": [("user", "Qual a capital do ira?")]})
print(result)

print("\n--- Teste 2: Matemática ---")
result = agent.invoke({"messages": [("user", "How much is 10 + 10?")]})
print(result["messages"][-1].content)
