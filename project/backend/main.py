import os
import re
import json
from contextlib import asynccontextmanager
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv
import google.generativeai as genai

load_dotenv()

# Configure Gemini
api_key = os.getenv("GEMINI_API_KEY")
if api_key:
    genai.configure(api_key=api_key)

app = FastAPI(title="AntiGravity AI - Analyzer Backend")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], 
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

def build_prompt(file_type, json_data):
    base_instructions = ""
    if file_type == "csv":
        base_instructions = """You are AntiGravity AI, an intelligent exam performance analyzer.
Your task is to analyze student exam data provided in CSV format and generate a complete learning report.

You must follow these constraints strictly:
- FIRST, verify if the provided data is an actual student exam paper, answer sheet, or score report. If it is NOT (e.g., it is a problem statement, random image, or unrelated document), you MUST output ONLY the phrase "ERROR_NOT_EXAM" and nothing else.
- Understand structured data from CSV (subjects, marks, topics, correctness).
- Identify concept-level weaknesses (not just low marks).
- Detect patterns in mistakes.
- Explain the reason for each weakness clearly.
- Recommend targeted learning resources.
- Generate a personalized study plan using AI.
- Track progress if multiple test data is present.
- Provide explanation for all recommendations."""

    elif file_type == "image":
        base_instructions = """You are AntiGravity AI, an intelligent exam performance analyzer.
Your task is to analyze student exam answer data extracted from an image of a test paper.

You must follow these constraints strictly:
- FIRST, verify if the provided image is an actual student exam paper, answer sheet, or score report. If it is NOT (e.g., it is a problem statement, random image, or unrelated document), you MUST output ONLY the phrase "ERROR_NOT_EXAM" and nothing else.
- Handle unstructured data (text extracted from images).
- Identify concept-level weaknesses (not just marks).
- Detect mistakes by analyzing incorrect or incomplete answers.
- Map mistakes to specific concepts or topics.
- Explain clearly why the student is weak in those concepts.
- Recommend targeted learning resources.
- Generate a personalized study plan using AI.
- Provide explanation for all recommendations.
- If previous test data is given, include progress analysis."""

    else: # pdf or other
        base_instructions = """You are AntiGravity AI, an intelligent exam performance analyzer.
Your task is to analyze student exam data extracted from a PDF document.

You must follow these constraints strictly:
- FIRST, verify if the provided document is an actual student exam paper, answer sheet, or score report. If it is NOT (e.g., it is a problem statement, random document, or unrelated file), you MUST output ONLY the phrase "ERROR_NOT_EXAM" and nothing else.
- Handle unstructured PDF data.
- Identify concept-level weaknesses (not just marks).
- Detect patterns in mistakes and incorrect answers.
- Map mistakes to specific concepts or topics.
- Clearly explain the reason for each weakness.
- Recommend targeted learning resources.
- Generate a personalized study plan using AI.
- Provide explanation for all recommendations.
- Include progress analysis if multiple test data is available."""

    strict_format = """

Output Format (STRICT):

Weak Concepts:
- (List specific concepts)

Reason for Weakness:
- (Explain clearly)

Recommended Resources:
- (Topic-based suggestions)

Personalized Study Plan:
Day 1:
Day 2:
Day 3:
Day 4:
Day 5:

Improvement Tips:
- (Actionable steps)

Progress Analysis:
- (If no previous data, say "Not enough data")"""

    return base_instructions + strict_format + f"\n\nStudent Data Context:\n{json.dumps(json_data)}"


def parse_llm_response(text, student_data):
    # Setup default JSON structure based on frontend expectations
    data = {
        "studentName": student_data.get("studentName", "Student"),
        "examName": student_data.get("examName", "AI Analyzed Exam"),
        "overallPct": 0,
        "subjects": student_data.get("subjects", []),
        "weakConcepts": [],
        "reasons": [],
        "resources": [],
        "tips": [],
        "studyPlan": [],
        "progress": None,
        "documentAnalysis": student_data.get("documentAnalysis", [])
    }
    
    if "ERROR_NOT_EXAM" in text:
        data["reasons"].append({
            "subject": "Validation Error",
            "reason": "Invalid Document Uploaded",
            "detail": "The AI detected that the uploaded document is not a valid exam answer script, result, or score report. Please upload a valid document for performance analysis."
        })
        # Clear out the analysis for invalid documents
        data["documentAnalysis"] = [{
            "name": "Uploaded File",
            "type": "Unknown",
            "interpretation": "Validation failed: The file does not contain exam results."
        }]
        return data


    # Calculate overall pct from input subjects
    if data["subjects"]:
        tot_ob = sum(int(s.get("obtained", 0)) for s in data["subjects"])
        tot_max = sum(int(s.get("total", 0)) for s in data["subjects"])
        if tot_max > 0:
            data["overallPct"] = round((tot_ob / tot_max) * 100)

    # Basic regex parsing
    sections = re.split(r'\n(?=(?:Weak Concepts|Reason for Weakness|Recommended Resources|Personalized Study Plan|Study Plan|Improvement Tips|Progress Analysis):)', text)
    
    for section in sections:
        section = section.strip()
        lines = section.split('\n')
        if not lines: continue
        
        header = lines[0].strip()
        content_lines = [line.strip() for line in lines[1:] if line.strip()]

        if "Weak Concepts" in header:
            for line in content_lines:
                if line.startswith('-'):
                    concept = line.replace('-', '', 1).strip()
                    data["weakConcepts"].append({
                        "subject": "AI Detected",
                        "concept": concept,
                        "severity": "moderate",
                        "estimatedScore": 50
                    })
        elif "Reason for" in header:
            for line in content_lines:
                if line.startswith('-'):
                    reason = line.replace('-', '', 1).strip()
                    data["reasons"].append({
                        "subject": "AI Analysis",
                        "reason": reason,
                        "detail": ""
                    })
        elif "Resources" in header:
            for line in content_lines:
                if line.startswith('-'):
                    res = line.replace('-', '', 1).strip()
                    data["resources"].append({
                        "subject": "Recommended",
                        "concept": "Resource",
                        "items": [res]
                    })
        elif "Study Plan" in header:
            import re as std_re
            current_day = None
            tasks = []
            for line in content_lines:
                day_match = std_re.match(r"(Day\s+\d+):\s*(.*)", line, std_re.IGNORECASE)
                if day_match:
                    if current_day:
                        day_num = int(std_re.search(r'\d+', current_day).group())
                        data["studyPlan"].append({
                            "day": day_num,
                            "focus": current_day,
                            "tasks": tasks
                        })
                    current_day = day_match.group(1)
                    tasks = [day_match.group(2).strip()] if day_match.group(2).strip() else []
                elif current_day and line.startswith('-'):
                     tasks.append(line.replace('-', '', 1).strip())
                elif current_day:
                     tasks.append(line.strip())
            if current_day:
                day_num = int(std_re.search(r'\d+', current_day).group())
                data["studyPlan"].append({
                    "day": day_num, 
                    "focus": current_day, 
                    "tasks": tasks
                })
        elif "Improvement Tips" in header:
            for line in content_lines:
                if line.startswith('-'):
                    tip = line.replace('-', '', 1).strip()
                    data["tips"].append({
                        "title": "Tip",
                        "text": tip
                    })
        elif "Progress" in header:
            summary = " ".join([l.replace('-', '', 1).strip() for l in content_lines])
            data["progress"] = {
                "comparisons": [],
                "summary": summary
            }

    return data


@app.post("/api/analyze")
async def analyze_performance(
    payload: str = Form(...),
    files: list[UploadFile] = File(default=[]),
):
    try:
        json_data = json.loads(payload)
    except Exception as e:
        raise HTTPException(status_code=400, detail="Invalid JSON payload")

    if not api_key or api_key == "your_gemini_api_key_here":
        # Fallback to mock if no API key
        mock_text = """Weak Concepts:
- Integration (Substitution Method)
- Differential Equations

Reason for Weakness:
- Incorrect formula application
- Lack of step-by-step understanding

Recommended Resources:
- Practice substitution problems
- Revise integration formulas

Study Plan:
Day 1: Learn basics of integration
Day 2: Practice 20 problems
Day 3: Mixed problem solving
Day 4: Mock test
Day 5: Revision

Improvement Tips:
- Focus on formulas daily
- Practice step-by-step solving

Progress Analysis:
- Not enough data"""
        parsed_data = parse_llm_response(mock_text, json_data)
        return parsed_data

    # Use Gemini API
    try:
        model = genai.GenerativeModel("gemini-1.5-pro")
        
        # Determine primary file type
        file_type = "pdf"
        if files:
            first_ext = files[0].filename.split(".")[-1].lower()
            if first_ext in ["csv", "xls", "xlsx"]:
                file_type = "csv"
            elif first_ext in ["jpg", "jpeg", "png", "webp"]:
                file_type = "image"

        prompt = build_prompt(file_type, json_data)

        # Upload files to Gemini or pass as inline parts if supported
        # For simplicity in this script, we'll pass the files as bytes to generate_content
        contents = [prompt]
        
        for file in files:
            file_bytes = await file.read()
            mime_type = file.content_type
            if mime_type:
                contents.append({"mime_type": mime_type, "data": file_bytes})

        response = model.generate_content(contents)
        text_response = response.text
        
        parsed_data = parse_llm_response(text_response, json_data)
        return parsed_data

    except Exception as e:
        print(f"Error during AI analysis: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))
