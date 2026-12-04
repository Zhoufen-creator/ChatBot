from typing import Annotated, Literal

from pydantic import BaseModel, Field, StringConstraints, field_validator


class DocumentSource(BaseModel):
    filename: str
    excerpt: str
    page: int | None = None
    memory_id: int | None = None
    context: str = Field(default="", exclude=True)
    score: float | None = Field(default=None, exclude=True)


class MessageFile(BaseModel):
    document_id: int | None = None
    filename: str
    byte_size: int


class DocumentSection(BaseModel):
    text: str
    page: int | None = None


class DocumentRead(BaseModel):
    filename: str
    sections: list[DocumentSection]
    review_reason: str | None = None


class DocumentChatResponse(BaseModel):
    answer: str
    sources: list[DocumentSource] = Field(default_factory=list)


ConversationTitle = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100)]


class CreateConversation(BaseModel):
    title: ConversationTitle = "Cuộc trò chuyện mới"


class RenameConversation(BaseModel):
    title: ConversationTitle


class Conversation(BaseModel):
    id: int
    title: str
    created_at: str


class StoredMessage(BaseModel):
    id: int
    role: Literal["user", "assistant"]
    content: str
    sources: list[DocumentSource]
    created_at: str
    attachments: list[MessageFile] = Field(default_factory=list)
    read_documents: list[DocumentRead] = Field(default_factory=list)


class ConversationDetail(Conversation):
    messages: list[StoredMessage]


class ConversationQuestion(BaseModel):
    question: str = Field(max_length=1500)

    @field_validator("question")
    @classmethod
    def validate_question(cls, question: str) -> str:
        question = question.strip()
        if not question:
            raise ValueError("Vui lòng nhập câu hỏi.")
        return question


class SavedReply(DocumentChatResponse):
    cached: bool = False
    attachments: list[MessageFile] = Field(default_factory=list)
    read_documents: list[DocumentRead] = Field(default_factory=list)
    route: Literal["grounded", "normal"] | None = None
