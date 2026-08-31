
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from typing import List, Set, Dict

class AnalysisEngine:
    def __init__(self):
        self.vectorizer = TfidfVectorizer(stop_words='english', ngram_range=(1, 3))

    def calculate_hybrid_score(self, resume_text: str, job_text: str, resume_skills: List[str], job_skills: List[str]) -> float:
        """Calculates score based 70% on skill matching and 30% on semantic text similarity."""
        try:
            # 1. Semantic Similarity
            tfidf_matrix = self.vectorizer.fit_transform([resume_text, job_text])
            semantic_sim = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0]
            
            # 2. Hard Skill Overlap
            if not job_skills:
                skill_score = 0.5
            else:
                res_set = {s.lower().strip() for s in resume_skills}
                match_count = 0
                for js in job_skills:
                    js_clean = js.lower().strip()
                    if js_clean in res_set or any(js_clean in rs for rs in res_set):
                        match_count += 1
                skill_score = match_count / len(job_skills)

            # Combined Score
            combined = (semantic_sim * 0.3) + (skill_score * 0.7)
            
            # Penalize heavily if most job skills are missing
            if skill_score < 0.2:
                combined *= 0.6

            return float(np.round(combined * 100, 1))
        except Exception as e:
            print(f"Engine Error: {e}")
            return 50.0

    def detect_gaps(self, resume_skills: List[str], job_skills: List[str]) -> Dict[str, List[str]]:
        res_set = {s.lower().strip() for s in resume_skills}
        matched, gaps = [], []
        for js in job_skills:
            js_clean = js.lower().strip()
            if js_clean in res_set or any(js_clean in rs for rs in res_set):
                matched.append(js)
            else:
                gaps.append(js)
        return {"matched": matched, "gaps": gaps}

engine = AnalysisEngine()
