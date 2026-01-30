from langchain_core.prompts import PromptTemplate

template = PromptTemplate(
    input_variables=["name"],
    template="Ola, Eu sou {name}! Conte-me uma piada com o meu nome!"
)

text = template.format(name="Teste")
print(text)
