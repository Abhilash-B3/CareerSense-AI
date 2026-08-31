
import os
import json
import re
import asyncio
from typing import List, Dict, Optional
from dotenv import load_dotenv
from google import genai
from google.genai import types

# Load environment variables
load_dotenv()

class GeminiLogic:
    def __init__(self):
        # The new SDK prefers GOOGLE_API_KEY or just passing it to the client
        self.api_key = os.getenv("API_KEY") or os.getenv("GOOGLE_API_KEY")
        
        if self.api_key:
            # Initialize the new GenAI client
            self.client = genai.Client(api_key=self.api_key)
            print("Gemini AI: New GenAI Client initialized successfully.")
        else:
            self.client = None
            print("WARNING: No Gemini API Key found in .env file (looked for API_KEY or GOOGLE_API_KEY)")
            
        self.model_id = "gemini-2.0-flash" # Optimized model for speed and JSON

    def _clean_json(self, text: str) -> str:
        """Removes markdown code blocks and non-JSON garbage."""
        if not text: return "[]"
        text = re.sub(r'```json\s*', '', text)
        text = re.sub(r'\s*```', '', text)
        start_idx = min(text.find('['), text.find('{')) if ('[' in text or '{' in text) else -1
        end_idx = max(text.rfind(']'), text.rfind('}')) if (']' in text or '}' in text) else -1
        if start_idx != -1 and end_idx != -1:
            return text[start_idx:end_idx+1].strip()
        return text.strip()

    async def extract_skills_via_ai(self, text: str, context_type: str) -> List[str]:
        if not text.strip() or not self.client: return []
        
        prompt = (
            f"Extract the top 10 technical/professional skills from this {context_type}. "
            f"Return ONLY a JSON array of strings. Text: {text[:3000]}"
        )
        try:
            # Using the new SDK's generate content method
            response = self.client.models.generate_content(
                model=self.model_id,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json"
                )
            )
            cleaned = self._clean_json(response.text)
            data = json.loads(cleaned)
            return [str(s) for s in data if s][:10]
        except Exception as e:
            print(f"Skill Extraction Error: {e}")
            return []

    async def extract_job_title(self, text: str) -> str:
        if not text.strip() or not self.client: return "Role"
        prompt = f"Identify the Job Title from this text. Output only the title string: {text[:500]}"
        try:
            response = self.client.models.generate_content(model=self.model_id, contents=prompt)
            return response.text.strip().replace('"', '')
        except:
            return "Professional"

    async def get_grounded_explanation(self, score: float, matched: List[str], gaps: List[str], job_title: str) -> str:
        if not self.client: return f"Analysis match score: {score}%"
        prompt = (
            f"Write a 1-sentence assessment for a {job_title} candidate. Match: {score}%. "
            f"Matches: {', '.join(matched[:3])}. Gaps: {', '.join(gaps[:3])}."
        )
        try:
            response = self.client.models.generate_content(model=self.model_id, contents=prompt)
            return response.text.strip()
        except:
            return f"Match completed for {job_title}."

    async def generate_adaptive_quiz(self, matched: List[str], gaps: List[str], job_description: Optional[str] = None) -> List[Dict]:
        if not self.client: return []
        context = job_description[:3000] if job_description else f"Required Skills: {matched} {gaps}"
        prompt = (
            f"Create 10 technical multiple-choice questions for a {context}. "
            "Return ONLY a JSON array: {id, skill, question, options(4), correctIndex(0-3), explanation}."
        )
        try:
            response = self.client.models.generate_content(
                model=self.model_id,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json"
                )
            )
            cleaned = self._clean_json(response.text)
            return json.loads(cleaned)[:10]
        except Exception as e:
            print(f"Quiz Generation Error: {e}")
            return []

    async def recommend_courses(self, gaps: List[str], current_skills: List[str]) -> List[Dict]:
        if not self.client: return []
        prompt = f"List 3 course objects for these skill gaps: {gaps[:5]}. JSON format with: id, title, platform, description, skill, duration, isFree, url."
        try:
            response = self.client.models.generate_content(
                model=self.model_id,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json"
                )
            )
            cleaned = self._clean_json(response.text)
            return json.loads(cleaned)
        except Exception as e:
            print(f"Course Recommendation Error: {e}")
            return []

gemini_ai = GeminiLogic()
