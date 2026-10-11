from multiprocessing.reduction import steal_handle
from typing import TypedDict
from typing import Literal,List
from pydantic import BaseModel, Field
from langchain_core.documents import Document
class RouteDecision(BaseModel):
    route: Literal["kb", "direct"] = Field(description="kb for IT/support questions; direct for greetings/simple chat")



class EvidenceGrade(BaseModel):
    grade: Literal["good", "weak"] = Field(description="Whether evidence is sufficient to answer")


class AgentState(TypedDict):
    questions:str
    current_query:str
    kb_docs:List[Document]
    web_result:str
    kb_grade:str
    web_grade:str
    answer: str
    source_used: str
    retry_count: int
    trace: List[str]
    citations: List[dict]
