from langchain.agents import create_agent
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.tools import tool
from langchain_classic import hub
from dotenv import load_dotenv

load_dotenv()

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

model = ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite", temperature=0)
tools = [calculator, web_search_mock]

prompt = hub.pull("hwchase17/openai-tools-agent")

if hasattr(prompt.messages[0], 'prompt'):
    instrucoes_limpas = prompt.messages[0].prompt.template
else:
    instrucoes_limpas = prompt.messages[0].content

agent = create_agent(
    model=model,
    tools=tools,
    system_prompt=instrucoes_limpas
)

print("--- Teste 1: Capital do Irã ---")
response = agent.invoke({"messages": [("user", "Qual a capital de Israel?")]})
print(response)

print("\n--- Teste 2: Matemática ---")
result = agent.invoke({"messages": [("user", "How much is 10 + 10?")]})
print(result["messages"][-1].content)
