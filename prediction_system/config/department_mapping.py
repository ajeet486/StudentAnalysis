"""Approved 12-department routing configuration for StudentWell AI.

IMPORTANT:
The `department` column in the student dataset represents the student's academic
branch (e.g., Computer Science, Mechanical Engineering). It is completely
distinct from the 12 university support/administrative routing departments
defined here.

The AI module only recommends routing destinations based on observable
evidence and approved resource mappings. Actual alert routing and staff
assignment are performed by the main backend with human oversight.
"""

from dataclasses import dataclass


APPROVED_ROUTING_DEPARTMENTS: tuple[str, ...] = (
    "Admissions Office",
    "Registrar & Academic Records",
    "Examination Cell",
    "Finance & Accounts",
    "Scholarships & Financial Aid",
    "Academic Advising & Mentoring",
    "Counselling & Wellness Center",
    "Student Affairs & Grievance Redressal",
    "Training & Placement Cell",
    "Library & Digital Resources",
    "IT & Learning Management Systems",
    "Hostel, Transport & Campus Facilities",
)


@dataclass(frozen=True)
class DepartmentResource:
    """Approved mapping between a support category and a routing department."""

    category: str
    department: str
    description: str
    trigger_keywords: tuple[str, ...]


DEPARTMENT_SUPPORT_MAPPING: dict[str, DepartmentResource] = {
    "admissions": DepartmentResource(
        category="admissions",
        department="Admissions Office",
        description="Enrollment, admission documentation, and onboarding inquiries.",
        trigger_keywords=("admission", "enrollment", "onboarding", "transfer credit"),
    ),
    "academic_records": DepartmentResource(
        category="academic_records",
        department="Registrar & Academic Records",
        description="Transcripts, course registration, and official academic records.",
        trigger_keywords=("registrar", "transcript", "registration", "academic record"),
    ),
    "examination_admin": DepartmentResource(
        category="examination_admin",
        department="Examination Cell",
        description="Exam scheduling, hall tickets, re-evaluation, and exam administration.",
        trigger_keywords=("exam", "examination", "hall ticket", "re-evaluation", "timetable"),
    ),
    "finance_billing": DepartmentResource(
        category="finance_billing",
        department="Finance & Accounts",
        description="Tuition billing, fee receipts, and payment schedule inquiries.",
        trigger_keywords=("fee", "tuition", "billing", "payment", "invoice"),
    ),
    "financial_aid": DepartmentResource(
        category="financial_aid",
        department="Scholarships & Financial Aid",
        description="Scholarships, grants, stipends, and financial aid assistance.",
        trigger_keywords=("scholarship", "financial aid", "grant", "stipend", "bursary"),
    ),
    "academic_engagement": DepartmentResource(
        category="academic_engagement",
        department="Academic Advising & Mentoring",
        description="Study planning, coursework mentoring, and academic engagement check-ins.",
        trigger_keywords=("academic", "attendance", "assignment", "coursework", "mentoring", "advising"),
    ),
    "voluntary_wellbeing_support": DepartmentResource(
        category="voluntary_wellbeing_support",
        department="Counselling & Wellness Center",
        description="Voluntary student counselling and campus wellness support resources.",
        trigger_keywords=("wellbeing", "wellness", "counselling", "counseling", "personal support"),
    ),
    "grievance_redressal": DepartmentResource(
        category="grievance_redressal",
        department="Student Affairs & Grievance Redressal",
        description="Student affairs coordination and formal campus grievance support.",
        trigger_keywords=("grievance", "complaint", "student affairs", "accommodation"),
    ),
    "career_placement": DepartmentResource(
        category="career_placement",
        department="Training & Placement Cell",
        description="Internships, career readiness, and placement support.",
        trigger_keywords=("placement", "internship", "career", "recruitment"),
    ),
    "library_resources": DepartmentResource(
        category="library_resources",
        department="Library & Digital Resources",
        description="Textbook access, research databases, and digital learning materials.",
        trigger_keywords=("library", "textbook", "journal", "ebook", "digital resource"),
    ),
    "it_lms_access": DepartmentResource(
        category="it_lms_access",
        department="IT & Learning Management Systems",
        description="LMS login, portal access, technical issues, and campus IT support.",
        trigger_keywords=("lms", "portal", "login", "password", "internet", "software", "it support"),
    ),
    "campus_facilities": DepartmentResource(
        category="campus_facilities",
        department="Hostel, Transport & Campus Facilities",
        description="Hostel housing, campus transport, dining, and facility concerns.",
        trigger_keywords=("hostel", "dorm", "transport", "bus", "housing", "facility"),
    ),
}
