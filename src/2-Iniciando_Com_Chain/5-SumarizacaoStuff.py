from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_classic.chains.summarize import load_summarize_chain
from dotenv import load_dotenv
load_dotenv()

long_text = """
A Inteligência Artificial (IA) não é um conceito moderno, mas sim o ápice de séculos de pensamento matemático e filosófico. O ponto de virada formal ocorreu em 1956, na Conferência de Dartmouth, onde nomes como John McCarthy e Marvin Minsky cunharam o termo e estabeleceram as bases do campo. Naquela época, a crença era de que uma máquina capaz de simular qualquer aspecto da inteligência humana seria criada em poucas décadas. No entanto, o entusiasmo inicial encontrou barreiras tecnológicas, levando aos períodos conhecidos como 'Invernos da IA', onde o financiamento e o interesse acadêmico minguaram devido à falta de poder computacional.
O cenário começou a mudar drasticamente nos anos 90 e 2000. O marco do Deep Blue, da IBM, derrotando o campeão mundial de xadrez Garry Kasparov em 1997, provou que máquinas podiam superar humanos em tarefas lógicas complexas. Com o advento da internet e a explosão de dados (Big Data), algoritmos de aprendizado de máquina começaram a ter 'combustível' suficiente para evoluir. O surgimento das Redes Neurais Profundas (Deep Learning) e o uso de GPUs para processamento acelerado permitiram que a visão computacional e o processamento de linguagem natural (PLN) dessem saltos gigantescos.
Atualmente, vivemos a era da IA Generativa. Modelos de Linguagem de Grande Escala (LLMs), como o GPT e o Gemini, transformaram a interação humano-computador. Eles não apenas processam informações, mas criam conteúdo novo, resolvem problemas de lógica e auxiliam na escrita de código. Contudo, essa evolução traz desafios éticos sem precedentes: a questão da privacidade dos dados, os vieses algorítmicos que podem perpetuar preconceitos e o impacto no mercado de trabalho global. O futuro da IA aponta para a busca da Inteligência Artificial Geral (AGI), um sistema que possa aprender qualquer tarefa intelectual que um ser humano possa realizar, mantendo o equilíbrio entre inovação e segurança."
"""

splitter = RecursiveCharacterTextSplitter(
    chunk_size=250, chunk_overlap=70, 
)

parts = splitter.create_documents([long_text])

for part in parts:
    print(part.page_content)
    print("-"*30)

model = ChatGoogleGenerativeAI(model="gemini-3-flash-preview", temperature=0.5)

chain_sumarize = load_summarize_chain(model, chain_type="stuff", verbose=False)

result = chain_sumarize.invoke({"input_documents": parts})
print(result["output_text"])
