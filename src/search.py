from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_postgres import PGVector
import os
from dotenv import load_dotenv
from langchain.prompts import PromptTemplate
load_dotenv()

PROMPT_TEMPLATE = """
CONTEXTO:
{contexto}

REGRAS:
- Responda somente com base no CONTEXTO.
- Se a informação não estiver explicitamente no CONTEXTO, responda:
  "Não tenho informações necessárias para responder sua pergunta."
- Nunca invente ou use conhecimento externo.
- Nunca produza opiniões ou interpretações além do que está escrito.

EXEMPLOS DE PERGUNTAS FORA DO CONTEXTO:
Pergunta: "Qual é a capital da França?"
Resposta: "Não tenho informações necessárias para responder sua pergunta."

Pergunta: "Quantos clientes temos em 2024?"
Resposta: "Não tenho informações necessárias para responder sua pergunta."

Pergunta: "Você acha isso bom ou ruim?"
Resposta: "Não tenho informações necessárias para responder sua pergunta."

PERGUNTA DO USUÁRIO:
{pergunta}

RESPONDA A "PERGUNTA DO USUÁRIO"
"""

def search_prompt(question=None):
  template = PromptTemplate(
      input_variables=["contexto", "pergunta"],
      template=PROMPT_TEMPLATE
  )

  embeddings = OpenAIEmbeddings(model=os.getenv("OPENAI_EMBEDDING_MODEL"))

  store = PGVector(
      embeddings=embeddings,
      collection_name=os.getenv("PG_VECTOR_COLLECTION_NAME"),
      connection=os.getenv("DATABASE_URL"),
      use_jsonb=True,
  )

  results = store.similarity_search_with_score(question, k=10)
  context = "\n\n".join(
      f"[Trecho {i}]\n{doc.page_content}"
      for i, (doc, _) in enumerate(results, start=1)
  )

  prompt = template.format(
          contexto=context,
          pergunta=question
      )

  llm = ChatOpenAI(model=os.getenv("OPENAI_CHAT_MODEL"))

  print("\n\nPROMPT GERADO:\n")
  print(prompt + "\n\n\n")

  response = llm.invoke(prompt)
  return response.content
