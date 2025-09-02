from typing import List, Dict

import pandas as pd
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TextClassificationPipeline
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer


class FinSentiment:
    def __init__(self, model_name: str = "ProsusAI/finbert"):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self.pipeline = TextClassificationPipeline(model=self.model, tokenizer=self.tokenizer, return_all_scores=True, truncation=True)
        self.vader = SentimentIntensityAnalyzer()

    def score_text(self, text: str) -> Dict[str, float]:
        if not text or not isinstance(text, str):
            return {"label": "neutral", "finbert_pos": 0.0, "finbert_neg": 0.0, "finbert_neu": 1.0, "vader": 0.0}

        # FinBERT scores
        outputs = self.pipeline(text[:2000])
        scores = {o["label"].lower(): o["score"] for o in outputs[0]}
        label = max(scores, key=scores.get)

        # VADER compound
        vader_score = self.vader.polarity_scores(text).get("compound", 0.0)

        return {
            "label": label,
            "finbert_pos": float(scores.get("positive", 0.0)),
            "finbert_neg": float(scores.get("negative", 0.0)),
            "finbert_neu": float(scores.get("neutral", 0.0)),
            "vader": float(vader_score),
        }

    def score_dataframe(self, df: pd.DataFrame, text_cols: List[str]) -> pd.DataFrame:
        texts = []
        for _, row in df.iterrows():
            pieces = [str(row.get(c, "")) for c in text_cols if pd.notna(row.get(c))]
            texts.append(". ".join(pieces))
        results = [self.score_text(t) for t in texts]
        scored = pd.DataFrame(results)
        out = pd.concat([df.reset_index(drop=True), scored], axis=1)
        # Uppercase columns for Snowflake
        out.rename(columns={
            "label": "SENTIMENT_LABEL",
            "finbert_pos": "FINBERT_POS",
            "finbert_neg": "FINBERT_NEG",
            "finbert_neu": "FINBERT_NEU",
            "vader": "VADER_COMPOUND",
        }, inplace=True)
        return out


