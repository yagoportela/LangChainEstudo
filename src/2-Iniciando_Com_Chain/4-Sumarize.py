from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
load_dotenv()

template_translate = PromptTemplate(
    input_variables=["initial_text"],
    template="Traduza o seguinte texto para o inglês:\n ```{initial_text}````"
)

template_summary = PromptTemplate(
    input_variables=["text"],
    template="Resuma o seguinte texto em 4 palavras:\n ```{text}```"
)

model = ChatGoogleGenerativeAI(model="gemini-3-flash-preview", temperature=0.5)

translate = template_translate | model | StrOutputParser()
pipeline = {"text": translate} | template_summary | model | StrOutputParser()

result = pipeline.invoke({"initial_text": "LangChain é um framework para desenvolvimento de aplicações de IA"})
print(result)
