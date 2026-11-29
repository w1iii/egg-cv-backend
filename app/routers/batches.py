"""Save groups of existing inspections without changing their decisions."""
from datetime import datetime
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field
from sqlalchemy import exists, func, or_
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.database import get_db
from app.models import Batch, BatchInspection, DetectionBox, Prediction, User
from app.operator import get_operator

router = APIRouter(prefix="/batches", tags=["batches"])


class BatchRequest(BaseModel):
    inspection_ids: list[int] = Field(min_length=1, max_length=500)


def serialize(batch, db):
    ids = [item.prediction_id for item in batch.inspections]
    predictions = db.query(Prediction).filter(Prediction.id.in_(ids)).all()
    return {"id": batch.id, "created_at": batch.created_at, "inspection_ids": ids,
            "total_detections": sum(p.total_detections for p in predictions),
            "acceptable_count": sum(p.acceptable_count for p in predictions),
            "reject_count": sum(p.reject_count for p in predictions),
            "needs_review_count": sum(p.needs_review_count for p in predictions)}


@router.post("", status_code=201)
def create_batch(payload: BatchRequest, db: Session = Depends(get_db), operator: User = Depends(get_operator)):
    ids = payload.inspection_ids
    if len(set(ids)) != len(ids):
        raise HTTPException(422, "Duplicate inspection IDs")
    predictions = db.query(Prediction).filter(Prediction.id.in_(ids), Prediction.user_id == operator.id).all()
    if len(predictions) != len(ids):
        raise HTTPException(404, "Inspection not found")
    if any(p.status != "completed" for p in predictions):
        raise HTTPException(409, "Only completed inspections can be saved")
    batch = Batch(user_id=operator.id, inspections=[BatchInspection(prediction_id=i) for i in ids])
    db.add(batch)
    try:
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        raise HTTPException(409, "An inspection already belongs to a batch") from exc
    db.refresh(batch)
    return serialize(batch, db)


@router.get("")
def list_batches(db: Session = Depends(get_db), operator: User = Depends(get_operator)):
    batches = db.query(Batch).filter_by(user_id=operator.id).order_by(Batch.id.desc()).limit(100).all()
    return [serialize(batch, db) for batch in batches]


@router.get("/history")
def batch_history(
    skip: int = Query(0, ge=0),
    limit: int = Query(5, ge=1, le=100),
    search: str = Query("", max_length=255),
    since: datetime | None = None,
    decision: Literal["Acceptable", "Reject", "Needs Review"] | None = None,
    review_reason: str | None = Query(None, max_length=64, pattern=r"^[a-z_]+$"),
    db: Session = Depends(get_db),
    operator: User = Depends(get_operator),
):
    """Return matching batches and totals over whole batches, not matching eggs alone."""
    query = db.query(Batch).filter(Batch.user_id == operator.id)
    members = db.query(BatchInspection.batch_id).join(
        Prediction, Prediction.id == BatchInspection.prediction_id
    ).filter(Prediction.user_id == operator.id)
    if search.strip():
        term = search.strip()
        member_match = members.filter(or_(
            Prediction.file_name.icontains(term, autoescape=True),
            Prediction.inspection_code.icontains(term, autoescape=True),
        ))
        conditions = [Batch.id.in_(member_match)]
        if term.isdigit() and len(term) <= 10 and int(term) <= 2147483647:
            conditions.append(Batch.id == int(term))
        query = query.filter(or_(*conditions))
    if since is not None:
        query = query.filter(Batch.created_at >= since)
    if decision:
        query = query.filter(Batch.id.in_(members.filter(exists().where(
            DetectionBox.prediction_id == Prediction.id, DetectionBox.decision == decision
        ))))
    if review_reason:
        query = query.filter(Batch.id.in_(members.filter(exists().where(
            DetectionBox.prediction_id == Prediction.id,
            DetectionBox.decision_reason.contains(review_reason, autoescape=True),
        ))))

    matching_ids = query.with_entities(Batch.id).subquery()
    totals = db.query(
        func.count(Prediction.id),
        func.coalesce(func.sum(Prediction.total_detections), 0),
        func.coalesce(func.sum(Prediction.acceptable_count), 0),
        func.coalesce(func.sum(Prediction.reject_count), 0),
        func.coalesce(func.sum(Prediction.needs_review_count), 0),
    ).join(BatchInspection, BatchInspection.prediction_id == Prediction.id).filter(
        BatchInspection.batch_id.in_(db.query(matching_ids.c.id)),
        Prediction.user_id == operator.id,
    ).one()
    count = query.count()
    batches = query.order_by(Batch.id.desc()).offset(skip).limit(limit).all()
    items = []
    for batch in batches:
        item = serialize(batch, db)
        predictions = db.query(Prediction).filter(
            Prediction.id.in_(item["inspection_ids"]), Prediction.user_id == operator.id
        ).order_by(Prediction.id).all()
        item["inspections"] = [
            {"id": p.id, "inspection_code": p.inspection_code, "file_name": p.file_name}
            for p in predictions
        ]
        items.append(item)
    return {"items": items, "total": count, "totals": {
        "inspections": totals[0], "eggs": totals[1], "acceptable": totals[2],
        "reject": totals[3], "review": totals[4],
    }}
