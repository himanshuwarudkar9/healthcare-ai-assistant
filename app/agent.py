"""
agent.py
Simple intent-based router:
  - Appointment-related questions → mock scheduling tool
  - Everything else → RAG pipeline
"""

import logging
import random
from datetime import datetime, timedelta
from typing import Dict, Any

from app.config import APPOINTMENT_KEYWORDS
from app.rag import ask as rag_ask

logger = logging.getLogger(__name__)


# ── Mock appointment tool ─────────────────────────────────────────────────────

DEPARTMENTS = {
    "cardiology": "Cardiology",
    "dermatology": "Dermatology",
    "neurology": "Neurology",
    "orthopedics": "Orthopedics",
    "pediatrics": "Pediatrics",
    "psychiatry": "Psychiatry / Mental Health",
    "oncology": "Oncology",
    "gynecology": "Obstetrics & Gynecology",
    "general": "General Medicine / Primary Care",
    "urgent care": "Urgent Care",
}

SLOT_TIMES = ["9:00 AM", "9:30 AM", "10:00 AM", "11:00 AM",
              "11:30 AM", "2:00 PM", "2:30 PM", "3:00 PM", "4:00 PM"]


def check_available_slots(department: str, days_ahead: int = 3) -> Dict[str, Any]:
    """
    Mock tool: returns fake available appointment slots.
    In production this would call a real scheduling system.
    """
    dept_display = DEPARTMENTS.get(department.lower(), department.title())
    slots = []
    for offset in range(days_ahead, days_ahead + 3):
        date = datetime.now() + timedelta(days=offset)
        if date.weekday() < 5:  # weekdays only
            num_slots = random.randint(2, 4)
            times = random.sample(SLOT_TIMES, num_slots)
            slots.append({
                "date": date.strftime("%A, %B %d, %Y"),
                "times": sorted(times),
            })

    logger.info(f"Mock scheduling tool called — department: {dept_display}, slots found: {len(slots)}")
    return {"department": dept_display, "available_slots": slots}


# ── Intent detection ──────────────────────────────────────────────────────────

def detect_department(question: str) -> str:
    """Extract the most specific department keyword from the question."""
    q = question.lower()
    for dept in DEPARTMENTS:
        if dept in q:
            return dept
    return "general"


def is_appointment_question(question: str) -> bool:
    q = question.lower()
    return any(kw in q for kw in APPOINTMENT_KEYWORDS)


# ── Main agent entry point ────────────────────────────────────────────────────

def handle_question(question: str) -> Dict[str, Any]:
    """
    Route the question to the appropriate handler and return a structured response.
    """
    logger.info(f"Agent received question: '{question[:100]}'")

    if is_appointment_question(question):
        logger.info("Intent detected: APPOINTMENT — routing to mock scheduling tool")
        department = detect_department(question)
        slots_data = check_available_slots(department)

        # Format a natural-language answer from the mock data
        slot_lines = []
        for slot in slots_data["available_slots"]:
            times_str = ", ".join(slot["times"])
            slot_lines.append(f"  • {slot['date']}: {times_str}")

        slots_text = "\n".join(slot_lines) if slot_lines else "  No available slots found in the next few days."

        answer = (
            f"I can check mock appointment availability for {slots_data['department']}.\n\n"
            f"Available slots:\n{slots_text}\n\n"
            f"To confirm a booking, please call 1-800-SCHEDULE or use the Patient Portal."
        )

        return {
            "answer": answer,
            "sources": [],
            "confidence": "high",
            "intent": "appointment_booking",
            "tool_used": "check_available_slots",
            "tool_result": slots_data,
        }

    # Default: RAG pipeline
    logger.info("Intent detected: KNOWLEDGE — routing to RAG pipeline")
    result = rag_ask(question)
    result["intent"] = "knowledge_retrieval"
    result["tool_used"] = "rag_pipeline"
    return result
