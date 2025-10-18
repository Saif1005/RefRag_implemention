from src.data_fetcher.scrape_wikipedia import get_wikipedia_text
from src.evaluation.compare_metrics import evaluate_models

if __name__ == "__main__":
    topic = "Apprentissage fédéré"
    question = "Pourquoi protège-t-il la vie privée ?"
    context = get_wikipedia_text(topic)
    results = evaluate_models(question, context)
    print(results)
