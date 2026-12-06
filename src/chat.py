from search import search_prompt

def main():
    print("Faça sua pergunta (digite 'sair' para encerrar):")

    while True:
        try:
            question = input("PERGUNTA: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return

        if question.lower() == "sair":
            return

        if not question:
            continue

        answer = search_prompt(question)
        print(f"RESPOSTA: {answer}")


if __name__ == "__main__":
    main()
