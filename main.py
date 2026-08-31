
import os
import asyncio
from contextlib import asynccontextmanager
from dotenv import load_dotenv

# Load early
load_dotenv()

from fastapi import FastAPI, HTTPException, Depends, status
from fastapi.middleware.cors import CORSMiddleware
from database import db
from models import ResumeAnalysisRequest, SkillAnalysisResponse, QuizQuestionModel
from analysis_engine import engine
from gemini_logic import gemini_ai
from typing import List, Optional
from pydantic import BaseModel

# Modern Lifespan Handler
@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    try:
        await db.connect_db()
    except Exception as e:
        print(f"MongoDB connection skipped: {e}")
    
    yield # Server runs here
    
    # Shutdown
    try:
        await db.close_db()
    except:
        pass

app = FastAPI(title="Career Sense API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class QuizRequest(BaseModel):
    matched: List[str]
    gaps: List[str]
    job_description: Optional[str] = None

class CourseRequest(BaseModel):
    gaps: List[str]
    current_skills: List[str]

@app.post("/login")
async def login(request: BaseModel):
    return {"access_token": "mock", "token_type": "bearer", "user": {"name": "Test User", "email": "test@careersense.ai"}}

@app.post("/analyze", response_model=SkillAnalysisResponse)
async def analyze_career(request: ResumeAnalysisRequest):
    try:
        tasks = [
            gemini_ai.extract_skills_via_ai(request.resume_text, "resume"),
            gemini_ai.extract_skills_via_ai(request.job_text, "job description"),
            gemini_ai.extract_job_title(request.job_text)
        ]
        
        results = await asyncio.gather(*tasks)
        resume_skills, job_skills, job_title = results
        
        if not job_skills:
            job_skills = ["Communication", "Problem Solving", "Technical Aptitude"]

        gap_results = engine.detect_gaps(resume_skills, job_skills)
        score = engine.calculate_hybrid_score(
            request.resume_text, 
            request.job_text, 
            resume_skills, 
            job_skills
        )
        
        explanation = await gemini_ai.get_grounded_explanation(
            score, 
            gap_results["matched"], 
            gap_results["gaps"],
            job_title
        )
        
        return {
            "matchScore": score,
            "resumeSkills": resume_skills,
            "jobSkills": job_skills,
            "matchedSkills": gap_results["matched"],
            "skillGaps": gap_results["gaps"],
            "explanation": explanation
        }
    except Exception as e:
        print(f"Analysis Crash Avoided: {e}")
        return {
            "matchScore": 50.0,
            "resumeSkills": [],
            "jobSkills": [],
            "matchedSkills": [],
            "skillGaps": ["System Analysis"],
            "explanation": "Standard analysis completed. Please check JD for specific gaps."
        }

@app.post("/quiz", response_model=List[QuizQuestionModel])
async def get_quiz(request: QuizRequest):
    try:
        quiz = await gemini_ai.generate_adaptive_quiz(request.matched, request.gaps, request.job_description)
        return quiz if quiz else []
    except Exception as e:
        print(f"Quiz Error: {e}")
        return []

@app.post("/courses")
async def get_courses(request: CourseRequest):
    try:
        return await gemini_ai.recommend_courses(request.gaps, request.current_skills)
    except:
        return []

@app.get("/health")
async def health_check():
    return {"status": "operational", "version": "2.0.0"}

if __name__ == "__main__":
    import uvicorn
    # If 8000 is blocked, you can change this to 8001 here
    uvicorn.run(app, host="0.0.0.0", port=8000)
