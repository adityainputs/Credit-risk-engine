from typing import Literal, Optional
from pydantic import BaseModel, Field, model_validator
from uuid import UUID

class LoanApplication(BaseModel):
    person_age: int = Field(..., ge=18, le=100, description="Applicant age in years")
    person_income: float = Field(..., gt=0, description="Annual income")
    person_home_ownership: Literal["RENT", "OWN", "MORTGAGE", "OTHER"]
    person_emp_length: Optional[float] = Field(
        None, ge=0, le=60, description="Employment length in years (optional)"
    )
    loan_intent: Literal[
        "PERSONAL",
        "EDUCATION",
        "MEDICAL",
        "VENTURE",
        "HOMEIMPROVEMENT",
        "DEBTCONSOLIDATION",
    ]
    loan_grade: Literal["A", "B", "C", "D", "E", "F", "G"]
    loan_amnt: float = Field(..., gt=0, description="Requested loan amount")
    loan_int_rate: Optional[float] = Field(
        None, ge=0, le=40, description="Loan interest rate % (optional)"
    )
    loan_percent_income: Optional[float] = Field(
        None, ge=0, le=1.0, description="Loan amount divided by annual income"
    )
    cb_person_default_on_file: Literal["Y", "N"]
    cb_person_cred_hist_length: int = Field(..., ge=0, le=80)

    @model_validator(mode="after")
    def validate_business_rules(self) -> "LoanApplication":
        if (
            self.person_emp_length is not None
            and self.person_emp_length > self.person_age - 14
        ):
            raise ValueError("person_emp_length cannot exceed person_age - 14")

        if self.loan_percent_income is None:
            ratio = round(self.loan_amnt / self.person_income, 4)
            if ratio > 1.0:
                raise ValueError("Computed loan_percent_income exceeds 1.0")
            self.loan_percent_income = ratio

        return self


class RiskDriver(BaseModel):
    feature: str
    shap_impact: float
    direction: Literal["increases_risk", "decreases_risk"]


class PredictionResponse(BaseModel):
    request_id: str
    default_probability: float
    risk_tier: Literal["LOW", "MEDIUM", "HIGH"]
    decision: Literal["APPROVE", "REVIEW_OR_REJECT"]
    threshold_used: float
    top_risk_drivers: list[RiskDriver]
    latency_ms: float

class FeedbackRequest(BaseModel):
    request_id: UUID
    actual_default: Literal[0, 1] = Field(
        ..., description="Ground-truth outcome: 0 = paid, 1 = defaulted"
    )
    notes: Optional[str] = Field(None, max_length=500)


class FeedbackResponse(BaseModel):
    request_id: str
    actual_default: int
    status: Literal["recorded"]