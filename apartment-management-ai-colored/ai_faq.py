
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

FAQS = [
    ("What are office hours?", "Office hours are 9:30am–6:00pm (Mon–Sat). You can email office@example.com."),
    ("When is rent due?", "Rent is due on the 5th of each month with a 3-day grace period."),
    ("How to request maintenance?", "Go to the Tickets page and submit your issue with your flat number and preferred time."),
    ("What are gym timings?", "Gym is open 6am–10pm daily."),
    ("Pool schedule", "Pool is open 7am–7pm; closed on Mondays for cleaning."),
    ("How do I get a visitor pass?", "Use the Visitors page to generate a QR pass for your guest."),
    ("Parking rules", "Parking is by permit only; one spot per flat unless otherwise approved."),
    ("Community events", "Check the Announcements page for the latest events and notices."),
]

_docs = [q for q, _ in FAQS]
_answers = [a for _, a in FAQS]
_vectorizer = TfidfVectorizer(stop_words='english')
_matrix = _vectorizer.fit_transform(_docs)

def best_answer(query: str, threshold: float = 0.18):
    if not query:
        return None
    vec = _vectorizer.transform([query])
    sims = cosine_similarity(vec, _matrix)[0]
    best_idx = sims.argmax()
    if sims[best_idx] >= threshold:
        return _answers[best_idx]
    return None
