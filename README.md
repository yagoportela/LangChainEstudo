# Estudo LangChain

## Descrição

Este projeto contém uma série de exemplos e estudos sobre a biblioteca LangChain, explorando seus principais conceitos e funcionalidades.

## Estrutura do Projeto

O projeto está organizado da seguinte forma:

```
/
├── src/
│   ├── 1-Fundamentos/
│   ├── 2-Iniciando_Com_Chain/
│   ├── 3-Agents/
│   └── 4-Memoria/
├── .env.example
├── pyproject.toml
└── README.md
```

- **src/**: Contém os códigos de exemplo, divididos em módulos.
  - **1-Fundamentos/**: Exemplos que introduzem os conceitos básicos do LangChain.
  - **2-Iniciando_Com_Chain/**: Exemplos que exploram o uso de `Chains` no LangChain.
  - **3-Agents/**: Exemplos de como utilizar `Agents` para criar aplicações mais complexas.
  - **4-Memoria/**: Exemplos sobre como adicionar memória às `Chains` e `Agents`.
- **.env.example**: Arquivo de exemplo para configurar as variáveis de ambiente (e.g., API keys).
- **pyproject.toml**: Arquivo de configuração do projeto, que inclui as dependências.
- **README.md**: Documentação do projeto.

## Exemplos

### 1-Fundamentos

- `1-HelloWord.py`: Exemplo introdutório.
- `2-InitChatModel.py`: Como inicializar um modelo de chat.
- `3-PromptTemplate.py`: Uso de templates de prompt.
- `4-ChatPromptTemplate.py`: Uso de templates de prompt para chat.

### 2-Iniciando_Com_Chain

- `1-IniciandoComChains.py`: Introdução ao uso de `Chains`.
- `2-ChainsComDecorator.py`: Criação de `Chains` com decoradores.
- `3-RunnableLambda.py`: Uso de `RunnableLambda` em `Chains`.
- `4-Sumarize.py`: Exemplo de sumarização de texto.
- `5-SumarizacaoStuff.py`: Sumarização utilizando o método "stuff".
- `6-SumarizacaoMapReduce.py`: Sumarização utilizando o método "map reduce".
- `7-PipelineSumarizacao.py`: Criação de um pipeline de sumarização.

### 3-Agents

- `1-AgenteReactTools.py`: Criação de um `Agent` com ferramentas (tools).
- `2-AgenteReactToolsHub.py`: Exemplo de `Agent` utilizando o `Hub`.

### 4-Memoria

- `1-ArmazenamentoHistorico.py`: Como armazenar o histórico de conversas.
- `2-Historico.py`: Exemplo de como utilizar o histórico em uma `Chain`.

## Como executar os exemplos

1. **Clone o repositório:**
   ```bash
   git clone <url-do-repositorio>
   cd estudolangchain
   ```

2. **Instale as dependências:**
   Certifique-se de ter o [Poetry](https://python-poetry.org/) instalado.
   ```bash
   poetry install
   ```

3. **Configure as variáveis de ambiente:**
   Renomeie o arquivo `.env.example` para `.env` e adicione suas chaves de API.
   ```bash
   cp .env.example .env
   ```

4. **Execute um exemplo:**
   Navegue até o diretório do exemplo e execute o arquivo Python.
   ```bash
   poetry run python src/1-Fundamentos/1-HelloWord.py
   ```

## Dependências

As dependências do projeto estão listadas no arquivo `pyproject.toml` e incluem:

- `langchain`
- `langchain-google-genai`
- `python-dotenv`
- `langchain-core`
- `langchain-text-splitters`
- `langchain-classic`
- `langchain-openai`
