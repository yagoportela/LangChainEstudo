from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_classic.chains.summarize import load_summarize_chain
from dotenv import load_dotenv
load_dotenv()

long_text = """
Bloco 1: A Corrida Espacial do Século XX "A exploração espacial começou como uma extensão da Guerra Fria, uma competição tecnológica e ideológica entre os Estados Unidos e a União Soviética. O lançamento do Sputnik em 1957 marcou o início dessa era, seguido pelo feito histórico de Yuri Gagarin, o primeiro humano no espaço. O ápice desse período foi o programa Apollo da NASA, que culminou na chegada do homem à Lua em 1969. Essa fase foi caracterizada por investimentos governamentais massivos e um foco em prestígio nacional e superioridade militar."

Bloco 2: A Transição para a Cooperação Internacional "Com o fim da Guerra Fria, o foco mudou da competição para a colaboração. O maior símbolo dessa mudança é a Estação Espacial Internacional (ISS), um projeto conjunto que envolve agências espaciais dos EUA, Rússia, Europa, Japão e Canadá. A ISS permitiu a presença humana contínua no espaço por mais de duas décadas, servindo como um laboratório único para pesquisas em microgravidade, medicina espacial e testes de sistemas de suporte à vida necessários para viagens mais longas."

Bloco 3: A Ascensão do Setor Privado "No século XXI, testemunhamos a 'Democratização do Espaço' com a entrada de empresas privadas como SpaceX, Blue Origin e Virgin Galactic. O desenvolvimento de foguetes reutilizáveis, liderado pela empresa de Elon Musk, reduziu drasticamente o custo de colocar cargas em órbita. O espaço deixou de ser um domínio exclusivo de governos e passou a ser um mercado comercial pujante, abrangendo desde megaconstelações de satélites de internet até planos para o turismo espacial suborbital."

Bloco 4: O Futuro e a Colonização de Marte "Os objetivos atuais da exploração espacial são muito mais ambiciosos: o retorno sustentável à Lua através do programa Artemis e, eventualmente, a exploração humana de Marte. Cientistas e engenheiros enfrentam desafios colossais, como a radiação cósmica prolongada, a produção de combustível em outros planetas e a sustentabilidade psicológica de tripulações em missões de anos. A visão de longo prazo evoluiu de 'visitar' o espaço para 'habitar' o espaço, buscando tornar a humanidade uma espécie multiplanetária.
"""

splitter = RecursiveCharacterTextSplitter(
    chunk_size=250, chunk_overlap=70, 
)

parts = splitter.create_documents([long_text])

for part in parts:
    print(part.page_content)
    print("-"*30)

model = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.5)

chain_sumarize = load_summarize_chain(model, chain_type="map_reduce", verbose=False)

result = chain_sumarize.invoke({"input_documents": parts})
print(result["output_text"])
