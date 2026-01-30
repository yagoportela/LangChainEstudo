from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.messages import trim_messages
from langchain_core.runnables import RunnableLambda

load_dotenv()

prompt = ChatPromptTemplate.from_messages([
    ("system", "Você é um assistente prestativo que responde com uma piadinha sempre que possível."),
    MessagesPlaceholder("history"),
    ("human", "{input}"),
])

model = ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite", temperature=0)

# Função para processar a entrada antes de chegar ao Prompt
def prepare_inputs(payload: dict) -> dict:
    # O RunnableWithMessageHistory injeta o histórico completo em 'raw_history'
    raw_history = payload.get("raw_history", [])
    # trim_messages reduz o histórico para economizar tokens
    trimmed = trim_messages(
        raw_history,
        token_counter=len, # Em produção, usaríamos o contador do modelo, aqui usa len() simples
        max_tokens=2,      # EXTREMAMENTE BAIXO: Mantém apenas ~2 mensagens/tokens finais
        strategy="last",   # Mantém as últimas mensagens
        start_on="human",  # Garante que o corte não deixe uma resposta de IA órfã no início
        include_system=True,
        allow_partial=False,
    )
    # Retorna o input original e o histórico JÁ CORTADO para o prompt usar
    return {"input": payload.get("input",""), "history": trimmed}

# Cria um RunnableLambda para usar a função na chain
prepare = RunnableLambda(prepare_inputs)

# A Chain agora inclui o passo de preparação (corte de histórico)
chain = prepare | prompt | model

session_store: dict[str, InMemoryChatMessageHistory] = {}

def get_session_history(session_id: str) -> InMemoryChatMessageHistory:
    if session_id not in session_store:
        session_store[session_id] = InMemoryChatMessageHistory()
    return session_store[session_id]

conversational_chain = RunnableWithMessageHistory(
    chain,
    get_session_history,
    input_messages_key="input",
    history_messages_key="raw_history" # Importante: Injeta o histórico em 'raw_history', não direto no prompt
)

config = {"configurable": {"session_id": "demo-session"}}

# 1. O modelo aprende o nome (salvo no session_store)
resp1 = conversational_chain.invoke({"input": "Meu nome é Robson. Responda apenas com 'OK' e não mencione meu nome."}, config=config)
print("Assistant:", resp1.content)

# 2. Mais conversa é adicionada ao histórico
resp2 = conversational_chain.invoke({"input": "Me diga um fato divertido de uma única frase. Não mencione meu nome."}, config=config)
print("Assistant:", resp2.content)

# 3. O teste do corte: O modelo provavelmente NÃO saberá o nome, pois o trim_messages(max_tokens=2) removeu o início da conversa
resp3 = conversational_chain.invoke({"input": "Qual é o meu nome?"}, config=config)
print("Assistant:", resp3.content)
