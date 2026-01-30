from langchain_openai import ChatOpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda
from dotenv import load_dotenv
load_dotenv()

long_text = """
Bloco 1: A Corrida Espacial do Século XX "A exploração espacial começou como uma extensão da Guerra Fria, uma competição tecnológica e ideológica entre os Estados Unidos e a União Soviética. O lançamento do Sputnik em 1957 marcou o início dessa era, seguido pelo feito histórico de Yuri Gagarin, o primeiro humano no espaço. O ápice desse período foi o programa Apollo da NASA, que culminou na chegada do homem à Lua em 1969. Essa fase foi caracterizada por investimentos governamentais massivos e um foco em prestígio nacional e superioridade militar."
"""

splitter = RecursiveCharacterTextSplitter(chunk_size=250, chunk_overlap=70)
model = ChatOpenAI(model="gpt-5-nano", temperature=0)

# Define explicitamente o passo de MAP
map_prompt = PromptTemplate.from_template("Escreva um resumo conciso do seguinte texto:\n{context}")
map_chain = map_prompt | model | StrOutputParser()

prepare_map_inputs = RunnableLambda(lambda docs: [{"context": d.page_content} for d in docs])
map_stage = prepare_map_inputs | map_chain.map()

# Define explicitamente o passo de REDUCE
reduce_prompt = PromptTemplate.from_template("Combine os seguintes resumos em um unico resumo conciso:\n{context}")
reduce_chain = reduce_prompt | model | StrOutputParser()

# Conecta tudo manualmente
prepare_reduce_input = RunnableLambda(lambda summaries: {"context": "\n".join(summaries)})
pipeline = map_stage | prepare_reduce_input | reduce_chain

parts = splitter.create_documents([long_text])

result = pipeline.invoke(parts)
print(result)
