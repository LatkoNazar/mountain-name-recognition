if __package__ in {None, ""}:
    from script_bootstrap import ensure_project_root_on_path
else:
    from NER.script_bootstrap import ensure_project_root_on_path

ensure_project_root_on_path()

from NER.inference import recognize_named_entities


def main():
    texts = [
        "The Julian Alps in Slovenia offer pristine lakes and picturesque landscapes.",
        "Говерла та Петрос - це гори в Карпатах."
    ]

    for text in texts:
        print(f"Result for: {text}")
        words, labels = recognize_named_entities(text)
        for pair in zip(words, labels):
            print(f"{pair[0]:<15} -> {pair[1]}")
        print()


if __name__ == "__main__":
    main()
