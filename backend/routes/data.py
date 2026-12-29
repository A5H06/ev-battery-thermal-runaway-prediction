"""CSV checking and sample data."""
from fastapi import APIRouter, HTTPException, UploadFile

from backend.config import MAX_CSV_BYTES
from backend.schemas.responses import CsvCheck, Sample, SampleInfo
from backend.services import samples
from backend.services.readings import read_csv

router = APIRouter(tags=["Data"])


@router.post("/data/check-csv", response_model=CsvCheck, summary="Check and preview a CSV file")
def check_csv(file: UploadFile):
    """Nothing is predicted or stored. Send the returned readings to a /predict endpoint."""
    content = file.file.read(MAX_CSV_BYTES + 1)
    if len(content) > MAX_CSV_BYTES:
        raise HTTPException(413, f"The file is too large. The limit is {MAX_CSV_BYTES // 1_000_000} MB.")
    return read_csv(content)


@router.get("/samples", response_model=list[SampleInfo], summary="List the sample recordings")
def list_samples():
    return samples.list_samples()


@router.get("/samples/{sample_id}", response_model=Sample, summary="Readings of one sample")
def get_sample(sample_id: str):
    if sample_id not in samples.SAMPLES:
        raise HTTPException(404, "There is no sample with that name.")
    try:
        return samples.get_sample(sample_id)
    except FileNotFoundError as error:
        raise HTTPException(503, "The sample data file is missing.") from error
