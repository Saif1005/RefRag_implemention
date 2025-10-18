import wikipediaapi
import os

def get_wikipedia_text(topic, language='fr', save=True) -> str:
    # ⚙️ Corrigé : user_agent en premier, puis language
    wiki = wikipediaapi.Wikipedia(
        user_agent="SaifRefRAGBot/1.0 (https://github.com/Saif1005; contact: saifakkari.sa@gmail.com)",
        language=language
    )

    page = wiki.page(topic)
    if not page.exists():
        raise ValueError(f"La page Wikipedia pour le sujet '{topic}' n'existe pas en langue '{language}'.")

    text = page.summary

    if save:
        os.makedirs('data/wikipedia', exist_ok=True)
        file_path = f"data/wikipedia/{topic.replace(' ', '_')}_{language}.txt"
        with open(file_path, 'w', encoding='utf-8') as f:
            f.write(text)

    return text
