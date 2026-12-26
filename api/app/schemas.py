from pydantic import BaseModel


class RegisterRequest(BaseModel):
    name: str
    email: str
    password: str
    consent: bool = False
    role: str = "student"


class LoginRequest(BaseModel):
    email: str
    password: str
    role: str


class SubjectCreate(BaseModel):
    name: str
    code: str


class JoinRequest(BaseModel):
    subject_code: str


class EnrolRequest(BaseModel):
    photos: list[str]


class ClassPhotoRequest(BaseModel):
    photo: str


class ReviewRequest(BaseModel):
    action: str
    student_id: str | None = None


class LivenessSubmitRequest(BaseModel):
    straight_photo: str
    turned_photo: str


class LiveCheckInRequest(BaseModel):
    session_id: str
    straight_photo: str
    turned_photo: str
