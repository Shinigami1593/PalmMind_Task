"""Validation and storage of interview bookings."""

import re
from datetime import date, datetime, time

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models import Booking
from app.services.llm import BookingDetails

_EMAIL_PATTERN = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def handle_booking(db: Session, session_id: str, details: BookingDetails) -> str:
    """Save a complete booking, or reply asking for what is missing."""
    name, email = details.name, details.email
    if not (name and email and details.date and details.time):
        missing = [field for field, value in details.model_dump().items() if not value]
        return f"To book the interview, please share your {', '.join(missing)}."

    if not _EMAIL_PATTERN.match(email):
        return "That email address looks invalid. Please send it again."

    try:
        day: date = date.fromisoformat(details.date)
        slot: time = time.fromisoformat(details.time)
    except ValueError:
        return "I couldn't read the date or time. Please send them again."

    if datetime.combine(day, slot) <= datetime.now():
        return "That time is in the past. Please choose a future date and time."

    existing = db.scalar(
        select(Booking).where(
            Booking.session_id == session_id,
            Booking.email == email,
            Booking.interview_date == day,
            Booking.interview_time == slot,
        )
    )
    if existing is None:
        db.add(
            Booking(
                session_id=session_id,
                name=name,
                email=email,
                interview_date=day,
                interview_time=slot,
            )
        )
        db.commit()

    return f"Interview booked for {name} ({email}) on {day} at {slot:%H:%M}."